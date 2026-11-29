#!/usr/bin/env python3
"""Round 5 Act-2 Real-Engine Near-Tie n=3 Supplement (Ryzen 9 9950X Core-10 + HT Core-26).

Runs n=3 independent trials across:
  3 traces (abrupt_s05, gradual_s05, hotspot_s05)
  x 6 near-tie engine configs (faiss_ivf np24/np32, hnswlib ef64/ef96, usearch ef64/ef96)
  x 2 placement regimes (clean_iso10 vs sym_dirty_ht_only)
= 108 runs, with Check-P pre-flight idle gating and automatic retry on external load spikes.
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

DATA_BASE = Path(os.environ.get("DYNVECAUDIT_DATA_BASE", str(ROOT / "data")))
SIFT_DATA = DATA_BASE / "sift100k_u10_q2500_v2"
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp12")))
CLEAN_CORE = "10"
SIBLING_CORE = "26"
BASE_PROBE_MS = 5.973
TRACES = ("abrupt_s05", "gradual_s05", "hotspot_s05")
ENG_CFGS = (
    ("faiss_ivf", "np24", 24),
    ("faiss_ivf", "np32", 32),
    ("hnswlib", "ef64", 64),
    ("hnswlib", "ef96", 96),
    ("usearch", "ef64", 64),
    ("usearch", "ef96", 96),
)
FIELDNAMES = [
    "rep", "regime", "trace", "system", "param_tag", "query_cpu_s", "maint_cpu_s",
    "total_cpu_s", "wall_s", "wall_cpu_ratio", "mean_recall", "att_0965_pct",
    "p99_us", "sched_wait_ms", "probe_ms_mean", "probe_slowdown", "loadavg_end",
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


def probe_on_core(core: str) -> float:
    """Measure isolated L2-GEMV probe slowdown on `core` before launching a run."""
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


def _read_ccd1_stat() -> Dict[str, Tuple[int, int]]:
    cpus = {f"cpu{i}" for i in list(range(8, 16)) + list(range(24, 32))}
    out: Dict[str, Tuple[int, int]] = {}
    for ln in Path("/proc/stat").read_text().splitlines():
        parts = ln.split()
        if parts and parts[0] in cpus:
            vals = [int(x) for x in parts[1:9]]
            idle_all = vals[3] + (vals[4] if len(vals) > 4 else 0)
            out[parts[0]] = (sum(vals), idle_all)
    return out


def ccd1_busy_pct(sample_s: float = 1.0) -> float:
    """Measure aggregate busy percentage across all 16 logical CPUs of CCD1."""
    s0 = _read_ccd1_stat()
    time.sleep(sample_s)
    s1 = _read_ccd1_stat()
    d_tot = sum(s1[k][0] - s0[k][0] for k in s0)
    d_idle = sum(s1[k][1] - s0[k][1] for k in s0)
    if d_tot <= 0:
        return 100.0
    return 100.0 * (1.0 - (d_idle / d_tot))


def wait_until_idle(
    max_load: float = 1.5,
    max_ccd1_busy: float = 5.0,
    max_probe_x: float = 1.08,
    poll_s: int = 30,
) -> None:
    """Block cleanly until host load1m, whole CCD1 busy%, and Core-10 GEMV probe are quiet."""
    waited = False
    while True:
        ld = read_load1m()
        cb = ccd1_busy_pct(1.0) if ld <= max_load else 100.0
        px = probe_on_core(CLEAN_CORE) if (ld <= max_load and cb <= max_ccd1_busy) else 99.0
        if ld <= max_load and cb <= max_ccd1_busy and px <= max_probe_x:
            if waited:
                log(f"[IDLE_GATE] CCD1 clear (load1m={ld:.2f}, ccd1_busy={cb:.1f}%, probe={px:.3f}x)")
            return
        msg = f"(load1m={ld:.2f}, ccd1_busy={cb:.1f}%, probe={px:.3f}x)"
        if not waited:
            log(f"[IDLE_GATE] waiting for CCD1 idle {msg}")
            waited = True
        else:
            log(f"[IDLE_GATE] still busy {msg}")
        time.sleep(poll_s)


def worker_neartie(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib
    from usearch.index import Index as UIndex

    faiss.omp_set_num_threads(1)
    tr_name, system, ptag, regime = cfg["trace"], cfg["system"], cfg["param_tag"], cfg["regime"]
    rep = int(cfg["rep"])
    prm = int(cfg["param"])
    pool, ph = qio.read_pool(SIFT_DATA / "pool.bin")
    init, _ = qio.read_init(SIFT_DATA / "init.bin")
    ev, th = qio.read_trace(SIFT_DATA / "traces" / tr_name / "trace.bin")
    gt_ids, _, gh = qio.read_gt(SIFT_DATA / "traces" / tr_name / "gt.bin")
    dim, k, n_win = int(ph.fields["dim"]), int(gh.fields["k"]), int(th.fields["n_windows"])

    ids0 = np.ascontiguousarray(init["id"], dtype=np.int64)
    vecs0 = np.ascontiguousarray(pool[init["vec_ref"]], dtype=np.float32)
    n_ins = int(np.sum(ev["type"] == qio.EV_INSERT))

    probes = [run_micro_probe_ms()]
    sched0 = read_schedstat_wait_ns()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256, faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = prm
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=len(ids0) + n_ins + 1024, ef_construction=200, M=16)
        idx.set_num_threads(1)
        idx.set_ef(prm)
        idx.add_items(vecs0, ids0, num_threads=1)
    elif system == "usearch":
        idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=200, expansion_search=prm)
        idx.add(ids0.astype(np.uint64), vecs0, threads=1)
    else:
        raise ValueError(system)

    q_cpu = m_cpu = 0.0
    recs: List[float] = []
    lat_us: List[float] = []
    q_off = 0
    for w, crud, qe in qio.window_events(ev, n_win):
        if len(crud) > 0:
            iv = np.ascontiguousarray(pool[crud["vec_ref"]], dtype=np.float32)
            ii = np.ascontiguousarray(crud["id"], dtype=np.int64)
            tc0 = time.process_time()
            if system == "faiss_ivf":
                idx.add_with_ids(iv, ii)
            elif system == "hnswlib":
                idx.add_items(iv, ii, num_threads=1)
            elif system == "usearch":
                idx.add(ii.astype(np.uint64), iv, threads=1)
            m_cpu += time.process_time() - tc0
        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq
        pred = np.full((nq, k), -1, dtype=np.int64)
        tc0 = time.process_time()
        for qi in range(nq):
            tq0 = time.perf_counter_ns()
            if system == "faiss_ivf":
                _, r = idx.search(qvecs[qi : qi + 1], k)
                pred[qi] = r[0]
            elif system == "hnswlib":
                r, _ = idx.knn_query(qvecs[qi : qi + 1], k=k, num_threads=1)
                pred[qi] = r[0]
            elif system == "usearch":
                m = idx.search(qvecs[qi], k, threads=1)
                ks = np.asarray(m.keys, dtype=np.int64)
                pred[qi, : min(k, len(ks))] = ks[:k]
            lat_us.append((time.perf_counter_ns() - tq0) / 1000.0)
        q_cpu += time.process_time() - tc0
        recs.append(float(qio.mean_recall_at_k(pred, gt_w, k)))
        if w in (n_win // 2, n_win - 1):
            probes.append(run_micro_probe_ms())

    cpu_s = time.process_time() - t_c0
    wall_s = time.perf_counter() - t_w0
    sched1 = read_schedstat_wait_ns()
    pmean = float(np.mean(probes))
    return {
        "rep": rep,
        "regime": regime,
        "trace": tr_name,
        "system": system,
        "param_tag": ptag,
        "query_cpu_s": round(q_cpu, 4),
        "maint_cpu_s": round(m_cpu, 4),
        "total_cpu_s": round(cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(cpu_s, 1e-6), 4),
        "mean_recall": round(float(np.mean(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / len(recs), 1),
        "p99_us": round(float(np.percentile(lat_us, 99.0)) if lat_us else 0.0, 2),
        "sched_wait_ms": round(max(0, sched1 - sched0) / 1e6, 3),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / BASE_PROBE_MS, 4),
        "loadavg_end": round(read_load1m(), 2),
    }


def _start_gemv_stressor(cores: str) -> subprocess.Popen:
    code = (
        "import os; "
        "[os.environ.__setitem__(k,'1') for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')]; "
        "import numpy as np; r=np.random.default_rng(7); a=r.standard_normal((512,512),dtype=np.float32); "
        "b=r.standard_normal((512,512),dtype=np.float32)\n"
        "while True: c=a@b\n"
    )
    return subprocess.Popen(["taskset", "-c", cores, sys.executable, "-c", code])


def _stop_stressor(st: Optional[subprocess.Popen]) -> None:
    if st is None:
        return
    try:
        st.terminate()
        st.wait(timeout=5)
    except Exception:
        try:
            st.kill()
            st.wait(timeout=5)
        except Exception:
            pass


def _run_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cmd = ["taskset", "-c", CLEAN_CORE, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if pr.returncode != 0:
        raise RuntimeError(f"worker failed: {pr.stderr[-400:]}")
    for line in pr.stdout.splitlines():
        if line.startswith("WORKER_JSON="):
            return json.loads(line.split("=", 1)[1])
    raise RuntimeError(f"Missing WORKER_JSON: {pr.stdout[-400:]}")


def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


def _valid_result(regime: str, r: Dict[str, Any]) -> Tuple[bool, str]:
    wc = float(r["wall_cpu_ratio"])
    px = float(r["probe_slowdown"])
    ld = float(r["loadavg_end"])
    if regime == "clean_iso10":
        ok = wc <= 1.05 and px <= 1.15 and ld <= 2.2
        return ok, f"w/C={wc:.4f}, probe={px:.3f}x, load={ld:.2f}"
    ok = wc <= 1.05 and px >= 1.50 and ld <= 3.5
    return ok, f"w/C={wc:.4f}, probe={px:.3f}x, load={ld:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()
    if args.probe_only:
        px = run_micro_probe_ms() / BASE_PROBE_MS
        print(f"PROBE_X={px:.4f}", flush=True)
        return 0
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker_neartie(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "r5_act2_neartie_n3.csv"
    flag_p = OUT_DIR / "R5_NEARTIE_N3_DONE.flag"
    if flag_p.exists():
        flag_p.unlink()

    rows: List[Dict[str, Any]] = []
    if out_p.exists():
        with out_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(int(r["rep"]), r["regime"], r["trace"], r["system"], r["param_tag"]) for r in rows}
    log(f"Starting Act-2 near-tie n=3 queue on Core-{CLEAN_CORE}/HT-{SIBLING_CORE} (resumed={len(done)}/108)")

    for rep in (1, 2, 3):
        for tr in TRACES:
            # 1) Clean isolated regime
            for sysn, pt, prm in ENG_CFGS:
                if (rep, "clean_iso10", tr, sysn, pt) in done:
                    continue
                last_r = None
                for attempt in range(1, 21):
                    wait_until_idle()
                    r = _run_worker({"rep": rep, "regime": "clean_iso10", "trace": tr, "system": sysn, "param_tag": pt, "param": prm})
                    ok, reason = _valid_result("clean_iso10", r)
                    last_r = r
                    if ok:
                        break
                    log(f"[RETRY clean] rep={rep} {tr} {sysn}:{pt} attempt={attempt}/20 failed ({reason}); sleeping 60s")
                    time.sleep(60)
                if not _valid_result("clean_iso10", last_r)[0]:
                    raise RuntimeError(f"clean_iso10 failed Check-P after 20 attempts: rep={rep} {tr} {sysn}:{pt}")
                rows.append(last_r)
                done.add((rep, "clean_iso10", tr, sysn, pt))
                _save_csv(out_p, rows)
                log(f"[OK {len(rows)}/108] rep={rep} clean {tr} {sysn}:{pt} cpu={last_r['total_cpu_s']}s probe={last_r['probe_slowdown']}x load={last_r['loadavg_end']}")

            # 2) Symmetric HT sibling contention regime
            todo_ht = [(sysn, pt, prm) for sysn, pt, prm in ENG_CFGS if (rep, "sym_dirty_ht_only", tr, sysn, pt) not in done]
            for sysn, pt, prm in todo_ht:
                last_r = None
                for attempt in range(1, 21):
                    wait_until_idle()
                    st = _start_gemv_stressor(SIBLING_CORE)
                    time.sleep(0.5)
                    try:
                        r = _run_worker({"rep": rep, "regime": "sym_dirty_ht_only", "trace": tr, "system": sysn, "param_tag": pt, "param": prm})
                    finally:
                        _stop_stressor(st)
                    ok, reason = _valid_result("sym_dirty_ht_only", r)
                    last_r = r
                    if ok:
                        break
                    log(f"[RETRY ht] rep={rep} {tr} {sysn}:{pt} attempt={attempt}/20 failed ({reason}); sleeping 60s")
                    time.sleep(60)
                if not _valid_result("sym_dirty_ht_only", last_r)[0]:
                    raise RuntimeError(f"sym_dirty_ht_only failed Check-P after 20 attempts: rep={rep} {tr} {sysn}:{pt}")
                rows.append(last_r)
                done.add((rep, "sym_dirty_ht_only", tr, sysn, pt))
                _save_csv(out_p, rows)
                log(f"[OK {len(rows)}/108] rep={rep} HT    {tr} {sysn}:{pt} cpu={last_r['total_cpu_s']}s probe={last_r['probe_slowdown']}x load={last_r['loadavg_end']}")

    flag_p.write_text("ok\n", encoding="utf-8")
    log("R5_NEARTIE_N3_ALL_DONE (108/108)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
