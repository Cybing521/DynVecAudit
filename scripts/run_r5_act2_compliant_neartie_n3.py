#!/usr/bin/env python3
"""Round 5 Follow-up 3 (bare-metal Ryzen host Core-10 / HT Core-26): 100% Check-Q-Compliant Act-2 Graph Near-Ties (n=3).

Addresses the audit finding that `hnswlib:ef64` (17.5% att.) and `usearch:ef64` (17.5-27.5% att.)
fail Check Q on `abrupt_s05` and `hotspot_s05` (and `hnswlib:ef96` scores 92.5% on `abrupt_s05`).
Runs BOTH adjacent configs of every pair back-to-back within each rep (zero Check-P cross-batch
pooling) across n=3 independent trials:
  - `abrupt_s05`: `hnswlib` (ef128 vs ef192, both 100% att.), `usearch` (ef96 vs ef128, 95-100% att.)
  - `hotspot_s05`: `hnswlib` (ef96 vs ef128, both 100% att.), `usearch` (ef96 vs ef128, both 100% att.)
  x 2 placement regimes (`clean_iso10` on Core-10 vs `sym_dirty_ht_only` on Core-10 + GEMV stressor on HT-26)
= 48 runs with Check-P pre-flight idle gating and automatic retry on external load spikes.
Writes `results/exp12/r5_act2_compliant_neartie_n3.csv`.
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
from typing import Any, Dict, List, Tuple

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

TRACE_PAIRS: Dict[str, Tuple[Tuple[str, str, int], ...]] = {
    "abrupt_s05": (
        ("hnswlib", "ef128", 128),
        ("hnswlib", "ef192", 192),
        ("usearch", "ef96", 96),
        ("usearch", "ef128", 128),
    ),
    "hotspot_s05": (
        ("hnswlib", "ef96", 96),
        ("hnswlib", "ef128", 128),
        ("usearch", "ef96", 96),
        ("usearch", "ef128", 128),
    ),
}

FIELDNAMES = [
    "rep", "regime", "trace", "system", "param_tag", "query_cpu_s", "maint_cpu_s",
    "total_cpu_s", "wall_s", "wall_cpu_ratio", "mean_recall", "min_recall",
    "att_0965_pct", "p99_us", "sched_wait_ms", "probe_ms_mean", "probe_slowdown",
    "loadavg_end",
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


def worker_neartie(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import hnswlib
    from usearch.index import Index as UIndex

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

    if system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=len(ids0) + n_ins + 4096, ef_construction=200, M=16)
        idx.set_num_threads(1)
        idx.add_items(vecs0, ids0, num_threads=1)
        idx.set_ef(prm)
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
            if system == "hnswlib":
                idx.add_items(iv, ii, num_threads=1)
            else:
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
            if system == "hnswlib":
                r, _ = idx.knn_query(qvecs[qi : qi + 1], k=k, num_threads=1)
                pred[qi] = r[0]
            else:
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
        "min_recall": round(float(np.min(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / max(len(recs), 1), 1),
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
        "import numpy as np; rng=np.random.default_rng(7); "
        "a=rng.standard_normal((512,512),dtype=np.float32); b=rng.standard_normal((512,512),dtype=np.float32)\n"
        "while True:\n"
        "    c=a@b\n"
    )
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    return subprocess.Popen(
        ["taskset", "-c", cores, sys.executable, "-c", code],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _stop_stressor(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    cmd = ["taskset", "-c", CLEAN_CORE, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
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
    ap.add_argument("--max-load", type=float, default=1.2)
    args = ap.parse_args()

    if args.probe_only:
        px = run_micro_probe_ms() / BASE_PROBE_MS
        print(f"PROBE_X={px:.4f}", flush=True)
        return 0
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker_neartie(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "r5_act2_compliant_neartie_n3.csv"
    flag_p = OUT_DIR / "R5_ACT2_COMPLIANT_NEARTIE_DONE.flag"
    if flag_p.exists():
        flag_p.unlink()

    rows: List[Dict[str, Any]] = []
    if out_p.exists():
        with out_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(int(r["rep"]), r["regime"], r["trace"], r["system"], r["param_tag"]) for r in rows}
    total_jobs = 3 * sum(len(v) for v in TRACE_PAIRS.values()) * 2
    log(f"Starting R5 Compliant Act-2 Graph Near-Tie n=3 on Core-{CLEAN_CORE}/HT-{SIBLING_CORE} (resumed={len(done)}/{total_jobs})")

    for rep in (1, 2, 3):
        for tr, cfgs in TRACE_PAIRS.items():
            for sysn, pt, prm in cfgs:
                if (rep, "clean_iso10", tr, sysn, pt) in done:
                    continue
                last_r = None
                for att in range(1, 5):
                    wait_until_idle(max_load=args.max_load)
                    r = _run_worker({"rep": rep, "regime": "clean_iso10", "trace": tr, "system": sysn, "param_tag": pt, "param": prm})
                    ok, reason = _valid_result("clean_iso10", r)
                    last_r = r
                    if ok:
                        break
                    log(f"[RETRY clean] rep={rep} {tr} {sysn}:{pt} att={att} ({reason})")
                if not _valid_result("clean_iso10", last_r)[0]:
                    raise RuntimeError(f"clean_iso10 failed Check-P after 4 attempts: rep={rep} {tr} {sysn}:{pt}")
                rows.append(last_r)
                done.add((rep, "clean_iso10", tr, sysn, pt))
                _save_csv(out_p, rows)
                log(f"[OK {len(rows)}/{total_jobs}] rep={rep} clean {tr} {sysn}:{pt} cpu={last_r['total_cpu_s']}s att={last_r['att_0965_pct']}% probe={last_r['probe_slowdown']}x")

            for sysn, pt, prm in cfgs:
                if (rep, "sym_dirty_ht_only", tr, sysn, pt) in done:
                    continue
                last_r = None
                for att in range(1, 5):
                    wait_until_idle(max_load=args.max_load)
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
                    log(f"[RETRY ht] rep={rep} {tr} {sysn}:{pt} att={att} ({reason})")
                if not _valid_result("sym_dirty_ht_only", last_r)[0]:
                    raise RuntimeError(f"sym_dirty_ht_only failed Check-P after 4 attempts: rep={rep} {tr} {sysn}:{pt}")
                rows.append(last_r)
                done.add((rep, "sym_dirty_ht_only", tr, sysn, pt))
                _save_csv(out_p, rows)
                log(f"[OK {len(rows)}/{total_jobs}] rep={rep} HT    {tr} {sysn}:{pt} cpu={last_r['total_cpu_s']}s att={last_r['att_0965_pct']}% probe={last_r['probe_slowdown']}x")

    flag_p.write_text("ok\n", encoding="utf-8")
    log(f"R5_ACT2_COMPLIANT_NEARTIE_ALL_DONE ({len(rows)}/{total_jobs})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
