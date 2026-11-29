#!/usr/bin/env python3
"""Round 5 Follow-up 2 (bare-metal Ryzen host Core-10): Second-Regime & Second-Dataset Q/u Crossover Validation.

Empirically validates the analytical Q/u* break-even formula beyond SIFT-128 u=2% (Table 10)
across two distinct regimes already on `./data/`:
  Block A (8 runs, ~19 min): SIFT-128 u=10% (5x corpus growth, `sift100k_u10_q2500_v2`,
      `uniform_s05`), sweeping Q/u in {0.25, 0.5, 1.0, 2.0} (q_repeat in {1, 2, 4, 8})
      for Check-Q floor-compliant `faiss_ivf np32` vs `hnswlib ef128` (analytical Q/u* ~ 0.75).
  Block B (6 runs, ~36 min): GloVe-100 u=10% (`glove100_u10_q2500`, `uniform_s00`),
      sweeping Q/u in {0.25, 1.0, 2.0} (q_repeat in {1, 4, 8})
      for Check-Q floor-compliant `faiss_ivf np96` vs `hnswlib ef512` (analytical Q/u* ~ 1.2).

Single-threaded on isolated Core-10 (HT Core-26 idle) with Check-P pre-flight idle gating
and pre/post 192 KB L2-GEMV probes. Writes `results/exp12/r5_qu_second_dataset.csv`.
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
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

DATA_BASE = Path(os.environ.get("DYNVECAUDIT_DATA_BASE", str(ROOT / "data")))
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp12")))
CLEAN_CORE = "10"
BASE_PROBE_MS = 5.973

FIELDNAMES = [
    "block", "dataset", "trace", "q_to_u_ratio", "q_per_win", "q_repeat",
    "system", "param_tag", "build_cpu_s", "query_cpu_s", "maint_cpu_s",
    "total_cpu_s", "wall_s", "wall_cpu_ratio", "mean_recall", "min_recall",
    "att_0965_pct", "p99_us", "peak_rss_mb", "probe_ms_mean", "probe_slowdown",
    "loadavg_end",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_load1m() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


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


def probe_on_core(core: str) -> float:
    cmd = ["taskset", "-c", core, sys.executable, str(Path(__file__).resolve()), "--probe-only"]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    if pr.returncode != 0:
        return 99.0
    for line in pr.stdout.splitlines():
        if line.startswith("PROBE_X="):
            return float(line.split("=", 1)[1])
    return 99.0


def wait_until_idle(max_load: float = 1.2, max_probe_x: float = 1.10, poll_s: int = 30) -> None:
    waited = False
    while True:
        ld = read_load1m()
        px = probe_on_core(CLEAN_CORE) if ld <= max_load else 99.0
        if ld <= max_load and px <= max_probe_x:
            if waited:
                log(f"[IDLE_GATE] host clear (load1m={ld:.2f}, probe={px:.3f}x)")
            return
        if not waited:
            log(f"[IDLE_GATE] waiting for host idle (load1m={ld:.2f}, probe={px:.3f}x)")
            waited = True
        else:
            log(f"[IDLE_GATE] still busy (load1m={ld:.2f}, probe={px:.3f}x)")
        time.sleep(poll_s)


def worker_qu(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib

    faiss.omp_set_num_threads(1)
    data_root = DATA_BASE / cfg["dataset"]
    tr_dir = data_root / "traces" / cfg["trace"]
    system, ptag, param = cfg["system"], cfg["param_tag"], int(cfg["param"])
    q_repeat = int(cfg["q_repeat"])

    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, _ = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(tr_dir / "trace.bin")
    gt_ids, _, gh = qio.read_gt(tr_dir / "gt.bin")
    dim = int(ph.fields["dim"])
    k = int(gh.fields["k"])
    n_win = int(th.fields["n_windows"])

    ids0 = np.ascontiguousarray(init["id"], dtype=np.int64)
    vecs0 = np.ascontiguousarray(pool[init["vec_ref"]], dtype=np.float32)
    n_ins = int(np.sum(ev["type"] == qio.EV_INSERT))

    p0 = run_micro_probe_ms()
    t_wall0 = time.perf_counter()
    tb0 = time.process_time()
    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256, faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = param
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=len(ids0) + n_ins + 4096, ef_construction=200, M=16)
        idx.set_num_threads(1)
        idx.set_ef(param)
        idx.add_items(vecs0, ids0, num_threads=1)
    else:
        raise ValueError(system)
    build_cpu_s = time.process_time() - tb0

    query_cpu_s = maint_cpu_s = 0.0
    recalls: List[float] = []
    lat_us: List[float] = []
    q_off = 0
    q_base_win = 0

    for w, crud, qe in qio.window_events(ev, n_win):
        if len(crud) > 0:
            iv = np.ascontiguousarray(pool[crud["vec_ref"]], dtype=np.float32)
            ii = np.ascontiguousarray(crud["id"], dtype=np.int64)
            c0 = time.process_time()
            if system == "faiss_ivf":
                idx.add_with_ids(iv, ii)
            else:
                idx.add_items(iv, ii, num_threads=1)
            maint_cpu_s += time.process_time() - c0

        nq_base = int(len(qe))
        q_base_win = nq_base
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq_base]
        q_off += nq_base
        pred = np.full((nq_base, k), -1, dtype=np.int64)
        c0 = time.process_time()
        for rep in range(q_repeat):
            for qi in range(nq_base):
                tq0 = time.perf_counter_ns()
                if system == "faiss_ivf":
                    _, row = idx.search(qvecs[qi : qi + 1], k)
                    if rep == 0:
                        pred[qi] = row[0]
                else:
                    row, _ = idx.knn_query(qvecs[qi : qi + 1], k=k, num_threads=1)
                    if rep == 0:
                        pred[qi] = row[0]
                if rep == 0:
                    lat_us.append((time.perf_counter_ns() - tq0) / 1000.0)
        query_cpu_s += time.process_time() - c0
        recalls.append(float(qio.mean_recall_at_k(pred, gt_w, k)))

    wall_s = time.perf_counter() - t_wall0
    p1 = run_micro_probe_ms()
    probe_mean = 0.5 * (p0 + p1)
    tot_cpu_s = query_cpu_s + maint_cpu_s
    ins_per_win = n_ins / float(max(n_win, 1))
    p99 = float(np.percentile(lat_us, 99.0)) if lat_us else 0.0
    return {
        "block": cfg["block"],
        "dataset": cfg["dataset"],
        "trace": cfg["trace"],
        "q_to_u_ratio": round((q_base_win * q_repeat) / max(ins_per_win, 1.0), 2),
        "q_per_win": q_base_win * q_repeat,
        "q_repeat": q_repeat,
        "system": system,
        "param_tag": ptag,
        "build_cpu_s": round(build_cpu_s, 4),
        "query_cpu_s": round(query_cpu_s, 4),
        "maint_cpu_s": round(maint_cpu_s, 4),
        "total_cpu_s": round(tot_cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-9), 4),
        "mean_recall": round(float(np.mean(recalls)), 5),
        "min_recall": round(float(np.min(recalls)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recalls) / max(len(recalls), 1), 1),
        "p99_us": round(p99, 2),
        "peak_rss_mb": peak_rss_mb(),
        "probe_ms_mean": round(probe_mean, 3),
        "probe_slowdown": round(probe_mean / BASE_PROBE_MS, 4),
        "loadavg_end": round(read_load1m(), 2),
    }


def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--max-load", type=float, default=1.2)
    args = ap.parse_args()

    if args.probe_only:
        px = run_micro_probe_ms() / BASE_PROBE_MS
        print(f"PROBE_X={px:.4f}", flush=True)
        return 0
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker_qu(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "r5_qu_second_dataset.csv"
    flag_p = OUT_DIR / "R5_QU_SECOND_DATASET_DONE.flag"
    if flag_p.exists():
        flag_p.unlink()

    rows: List[Dict[str, Any]] = []
    if out_p.exists():
        with out_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(r["dataset"], r["trace"], str(r["q_repeat"]), r["system"], r["param_tag"]) for r in rows}

    jobs: List[Dict[str, Any]] = []
    # Block A: SIFT-128 u=10% (5x growth), Q/u in {0.25, 0.5, 1.0, 2.0} -> 8 runs (~19 min)
    for rep in (1, 2, 4, 8):
        for sysn, pt, prm in (("faiss_ivf", "np32", 32), ("hnswlib", "ef128", 128)):
            jobs.append({
                "block": "sift128_u10_5x", "dataset": "sift100k_u10_q2500_v2",
                "trace": "uniform_s05", "q_repeat": rep,
                "system": sysn, "param_tag": pt, "param": prm,
            })
    # Block B: GloVe-100 u=10% (2nd dataset), Q/u in {0.25, 1.0, 2.0} -> 6 runs (~36 min)
    for rep in (1, 4, 8):
        for sysn, pt, prm in (("faiss_ivf", "np96", 96), ("hnswlib", "ef512", 512)):
            jobs.append({
                "block": "glove100_u10", "dataset": "glove100_u10_q2500",
                "trace": "uniform_s00", "q_repeat": rep,
                "system": sysn, "param_tag": pt, "param": prm,
            })

    env = dict(
        os.environ,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    log(f"Starting R5 Q/u 2nd-regime & 2nd-dataset sweep on Core-{CLEAN_CORE} ({len(jobs)} total, resumed={len(done)})")

    for i, cfg in enumerate(jobs, 1):
        key = (cfg["dataset"], cfg["trace"], str(cfg["q_repeat"]), cfg["system"], cfg["param_tag"])
        if key in done:
            continue
        last_r = None
        for att in range(1, 4):
            wait_until_idle(max_load=args.max_load)
            cmd = ["taskset", "-c", CLEAN_CORE, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
            pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
            if pr.returncode != 0:
                log(f"[ERR] {key} att={att}: {pr.stderr[-300:]}")
                continue
            r = next((json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON=")), None)
            if r is None:
                log(f"[ERR] missing WORKER_JSON {key}")
                continue
            last_r = r
            if float(r["wall_cpu_ratio"]) <= 1.05 and float(r["probe_slowdown"]) <= 1.15:
                break
            log(f"[RETRY] {key} att={att} w/C={r['wall_cpu_ratio']} probe={r['probe_slowdown']}x load={r['loadavg_end']}")
        if last_r is None:
            raise RuntimeError(f"Failed job {key}")
        rows.append(last_r)
        done.add(key)
        _save_csv(out_p, rows)
        log(
            f"[OK {len(rows)}/{len(jobs)}] {last_r['block']} Q/u={last_r['q_to_u_ratio']} "
            f"{last_r['system']}:{last_r['param_tag']} cpu={last_r['total_cpu_s']}s "
            f"(q={last_r['query_cpu_s']} m={last_r['maint_cpu_s']}) att={last_r['att_0965_pct']}% "
            f"p99={last_r['p99_us']}us probe={last_r['probe_slowdown']}x"
        )

    flag_p.write_text("ok\n", encoding="utf-8")
    log(f"R5_QU_SECOND_DATASET_ALL_DONE ({len(rows)}/{len(jobs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
