#!/usr/bin/env python3
"""Round 6 Act 2 Cross-Architecture Power Suite (Dual Xeon 8352V, n=10 traces):
Evaluates Fixed c=2 vs No-Op under Clean (isolated physical core, idle HT sibling)
vs Symmetric HT-Sibling Contention (co-scheduled 512x512 GEMV stressor on HT sibling c+64)
across 10 independent traces (abrupt_s05..s09 on NUMA-0, gradual_s05..s09 on NUMA-1),
logging Check-P 192 KB L2-GEMV probe slowdown and wall/CPU ratio on every run.
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qbam_io as qio  # noqa: E402

SIFT_DATA = Path(os.environ.get("DYNVEC_DRIFT_DIR", "data/sift100k_u10_q2500_v2"))
OUT_DIR = Path(os.environ.get("DYNVEC_ACT2_OUT", "results/exp12"))
BASE_PROBE_MS = 17.56
K_BLOCK = 4

FIELDNAMES = [
    "host", "numa_node", "phys_core", "ht_sibling", "trace_family", "trace",
    "regime", "policy", "cpu_s", "wall_s", "wall_cpu_ratio",
    "ru_nivcsw", "sched_wait_ms", "probe_ms_mean", "probe_slowdown", "loadavg_end",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_load1m() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def read_schedstat_wait_ns() -> int:
    try:
        parts = Path("/proc/self/schedstat").read_text().strip().split()
        return int(parts[1]) if len(parts) >= 2 else 0
    except Exception:
        return 0


def run_micro_probe_ms(iters: int = 160) -> float:
    rng = np.random.default_rng(12345)
    a = rng.standard_normal((256, 128), dtype=np.float32)
    b = rng.standard_normal((128, 128), dtype=np.float32)
    _ = a @ b
    t0 = time.perf_counter_ns()
    acc = 0.0
    for _ in range(iters):
        c = a @ b
        acc += float(c[0, 0])
    if acc == 1e30:
        print("", end="")
    return (time.perf_counter_ns() - t0) / 1e6


def _pick_idle_core_on_numa(numa_node: int, min_idle: float = 0.90) -> int:
    def snap() -> Dict[int, Tuple[int, int]]:
        d: Dict[int, Tuple[int, int]] = {}
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                p = line.split()
                cid = int(p[0][3:])
                vals = list(map(int, p[1:8]))
                d[cid] = (sum(vals), vals[3] + vals[4])
        return d

    s1 = snap()
    time.sleep(0.45)
    s2 = snap()
    base = 0 if numa_node == 0 else 32
    best = (-1.0, base)
    for c in range(base, base + 32):
        t1, i1 = s1.get(c, (0, 0))
        t2, i2 = s2.get(c, (0, 0))
        f_p = (i2 - i1) / max(1, t2 - t1)
        st1, si1 = s1.get(c + 64, (0, 0))
        st2, si2 = s2.get(c + 64, (0, 0))
        f_h = (si2 - si1) / max(1, st2 - st1)
        score = min(f_p, f_h)
        if score > best[0]:
            best = (score, c)
    if best[0] < min_idle:
        log(f"[WARN] NUMA-{numa_node} best core {best[1]} idle={best[0]:.3f}")
    return best[1]


def worker_b4(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss

    faiss.omp_set_num_threads(1)
    tr_name = cfg["trace"]
    policy = cfg["policy"]
    pool, ph = qio.read_pool(SIFT_DATA / "pool.bin")
    init, ih = qio.read_init(SIFT_DATA / "init.bin")
    ev, th = qio.read_trace(SIFT_DATA / "traces" / tr_name / "trace.bin")
    dim, R, n_win = int(ph.fields["dim"]), int(ih.fields["R"]), int(th.fields["n_windows"])
    centroids = qio.read_centroids(SIFT_DATA / "centroids.f32", R, dim)
    c_norm2 = np.sum(centroids ** 2, axis=1)

    base_shards = [[] for _ in range(R)]
    for row in init:
        base_shards[int(row["shard"])].append(int(row["vec_ref"]))
    win_ins_vecs: List[List[Optional[np.ndarray]]] = []
    win_qvecs: List[Tuple[np.ndarray, np.ndarray]] = []
    for w, crud, qm in qio.window_events(ev, n_win):
        cm = crud[crud["type"] == qio.EV_INSERT]
        per_r: List[List[np.ndarray]] = [[] for _ in range(R)]
        if len(cm) > 0:
            iv = pool[cm["vec_ref"].astype(np.int64)]
            top1 = np.argmin(-2.0 * (iv @ centroids.T) + c_norm2[None, :], axis=1)
            for k_i, rr in enumerate(top1.tolist()):
                per_r[rr].append(iv[k_i : k_i + 1])
        win_ins_vecs.append([np.vstack(x) if x else None for x in per_r])
        qv = pool[qm["vec_ref"].astype(np.int64)]
        top4 = np.argpartition(-2.0 * (qv @ centroids.T) + c_norm2[None, :], 3, axis=1)[:, :4]
        win_qvecs.append((qv, top4))

    shard_base = [np.ascontiguousarray(pool[base_shards[r]], np.float32) for r in range(R)]
    shard_delta = [np.empty((0, dim), dtype=np.float32) for _ in range(R)]
    spent = 0
    rr_ptr = 0

    probes = [run_micro_probe_ms()]
    sched0 = read_schedstat_wait_ns()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    for w in range(n_win):
        if w > 0 and w % K_BLOCK == 0 and spent < 9 and policy != "noop":
            j = w // K_BLOCK
            cur_d = np.array([len(shard_delta[r]) for r in range(R)], dtype=np.float64)
            sel = -1
            if policy == "fixed_c2":
                if (j - 1) % 2 == 0:
                    sel = rr_ptr % R
                    rr_ptr += 1
            if sel >= 0 and cur_d[sel] > 0:
                shard_base[sel] = np.vstack([shard_base[sel], shard_delta[sel]])
                shard_delta[sel] = np.empty((0, dim), dtype=np.float32)
                spent += 1

        for r in range(R):
            if win_ins_vecs[w][r] is not None:
                shard_delta[r] = np.vstack([shard_delta[r], win_ins_vecs[w][r]])

        qv, top4 = win_qvecs[w]
        d_idxs = []
        for r in range(R):
            if len(shard_delta[r]) > 0:
                fi = faiss.IndexFlatL2(dim)
                fi.add(shard_delta[r])
                d_idxs.append(fi)
            else:
                d_idxs.append(None)
        for i in range(len(qv)):
            q_row = qv[i : i + 1]
            for rr in top4[i].tolist():
                if d_idxs[rr] is not None:
                    d_idxs[rr].search(q_row, min(10, len(shard_delta[rr])))
        if w in (n_win // 2, n_win - 1):
            probes.append(run_micro_probe_ms())

    cpu_s = time.process_time() - t_c0
    wall_s = time.perf_counter() - t_w0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    sched1 = read_schedstat_wait_ns()
    pmean = float(np.mean(probes))
    return {
        "host": "xeon_8352v",
        "numa_node": int(cfg["numa_node"]),
        "phys_core": int(cfg["phys_core"]),
        "ht_sibling": int(cfg["ht_sibling"]),
        "trace_family": tr_name.split("_")[0],
        "trace": tr_name,
        "regime": cfg["regime"],
        "policy": policy,
        "cpu_s": round(cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(cpu_s, 1e-6), 4),
        "ru_nivcsw": int(ru1.ru_nivcsw - ru0.ru_nivcsw),
        "sched_wait_ms": round(max(0, sched1 - sched0) / 1e6, 3),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / BASE_PROBE_MS, 4),
        "loadavg_end": round(read_load1m(), 2),
    }


def _start_gemv_stressor(core: int) -> subprocess.Popen:
    code = (
        "import os; "
        "[os.environ.__setitem__(k,'1') for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')]; "
        "import numpy as np; r=np.random.default_rng(7); a=r.standard_normal((512,512),dtype=np.float32); "
        "b=r.standard_normal((512,512),dtype=np.float32)\n"
        "while True: c=a@b\n"
    )
    return subprocess.Popen(["taskset", "-c", str(core), sys.executable, "-c", code])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--numa", type=int, default=0)
    ap.add_argument("--traces", default="abrupt_s05,abrupt_s06,abrupt_s07,abrupt_s08,abrupt_s09")
    ap.add_argument("--tag", default="numa0_abrupt")
    args = ap.parse_args()

    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker_b4(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"r6_xeon_act2_{args.tag}.csv"
    flag_p = OUT_DIR / f"DONE_{args.tag}.flag"
    if flag_p.exists():
        flag_p.unlink()

    rows: List[Dict[str, Any]] = []
    if out_p.exists():
        with out_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(r["trace"], r["regime"], r["policy"]) for r in rows}

    traces = [t.strip() for t in args.traces.split(",") if t.strip()]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    jobs = [(tr, reg, pol) for tr in traces for reg in ("clean_iso", "sym_dirty_ht_only") for pol in ("noop", "fixed_c2")]
    log(f"Starting Act2 Xeon [{args.tag}] on NUMA-{args.numa} ({len(jobs)} total, resumed={len(done)})")

    for tr, reg, pol in jobs:
        if (tr, reg, pol) in done:
            continue
        last_r = None
        for att in range(1, 4):
            core = _pick_idle_core_on_numa(args.numa)
            sib = core + 64
            stressor = None
            if reg == "sym_dirty_ht_only":
                stressor = _start_gemv_stressor(sib)
                time.sleep(0.5)
            try:
                cfg = {"numa_node": args.numa, "phys_core": core, "ht_sibling": sib, "trace": tr, "regime": reg, "policy": pol}
                cmd = ["taskset", "-c", str(core), sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
                pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
            finally:
                if stressor is not None:
                    stressor.terminate()
                    try:
                        stressor.wait(timeout=5)
                    except Exception:
                        stressor.kill()
            if pr.returncode != 0:
                log(f"[ERR] {tr}/{reg}/{pol} att={att}: {pr.stderr[-250:]}")
                continue
            r = next((json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON=")), None)
            if r is None:
                continue
            last_r = r
            if reg == "clean_iso" and float(r["probe_slowdown"]) > 1.18:
                log(f"[RETRY Clean Check-P] {tr}/{pol} core={core} probe={r['probe_slowdown']}x")
                time.sleep(5)
                continue
            if reg == "sym_dirty_ht_only" and float(r["probe_slowdown"]) < 1.40:
                log(f"[RETRY HT Stressor] {tr}/{pol} core={core}/{sib} probe={r['probe_slowdown']}x")
                time.sleep(5)
                continue
            break
        if last_r is None:
            raise RuntimeError(f"Failed {tr}/{reg}/{pol}")
        rows.append(last_r)
        done.add((tr, reg, pol))
        with out_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            w.writeheader()
            w.writerows(rows)
        log(
            f"[OK {len(rows)}/{len(jobs)}] [{args.tag}] {tr} {reg} {pol} "
            f"core={last_r['phys_core']} cpu={last_r['cpu_s']}s w/C={last_r['wall_cpu_ratio']} probe={last_r['probe_slowdown']}x"
        )

    flag_p.write_text("ok\n", encoding="utf-8")
    log(f"DONE [{args.tag}] ({len(rows)}/{len(jobs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
