#!/usr/bin/env python3
"""Round 5 Follow-up 1 (bare-metal Ryzen host CCD1 physical cores 8-15): Concurrent Read/Write Benchmark.

Ports the _RWLock concurrent reader/writer architecture from the concurrent RW benchmark harness
to the bare-metal Ryzen host's existing SIFT-128 datasets (`sift100k_u10_q2500_v2` and
`sift100k_u10_q2500_crud30v2`, trace `abrupt_s05`), pinning exclusively to CCD1 physical
cores 8-15 (HT siblings 24-31 idle) with OMP_NUM_THREADS=1 and Check-P L2-GEMV probes.

Matrix (24 runs total, ~18-22 min when host is idle):
  - Main concurrency sweep (18 runs):
      2 workloads (sift100k_drift, sift100k_crud30)
      x 3 Check-Q floor-compliant engines (faiss_ivf np32, hnswlib ef128, usearch ef128)
      x 3 modes (seq_1t on Core-8, conc_rw_4t [3R+1W] on Cores 8-11, conc_rw_8t [7R+1W] on Cores 8-15)
      with write micro-batch size bs=500.
  - Write lock-granularity sensitivity (6 runs):
      sift100k_crud30, conc_rw_4t (3R+1W, Cores 8-11)
      x 3 engines x write batch size bs in {50, 250} (paired against bs=500 above).

Separately logs total reader p50/p95/p99/p99.9, lock-acquire wait p99, index-search p99,
concurrent writer overlap fraction, QPS, updates/s, total CPU, and per-window Recall@10.
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import csv
import json
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

DATA_BASE = Path(os.environ.get("DYNVECAUDIT_DATA_BASE", str(ROOT / "data")))
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp12")))
BASE_PROBE_MS = 5.973
PROBE_CORE = "8"

FIELDNAMES = [
    "workload", "dataset", "trace", "regime", "threads", "readers", "write_batch_size",
    "system", "param_tag", "build_cpu_s", "query_cpu_s", "maint_cpu_s", "total_cpu_s",
    "query_wall_s", "maint_wall_s", "dyn_wall_s", "wall_s", "wall_cpu_ratio",
    "mean_recall", "min_recall", "att_0965_pct", "query_qps", "end_to_end_qps",
    "updates_per_s", "p50_us", "p95_us", "p99_us", "p999_us",
    "lock_wait_p99_us", "search_p99_us", "overlap_pct",
    "peak_rss_mb", "probe_ms_mean", "probe_slowdown", "loadavg_end",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_load1m() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pct(xs: List[float], p: float) -> float:
    return round(float(np.percentile(xs, p)), 2) if xs else 0.0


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


def wait_until_idle(max_load: float = 1.2, max_probe_x: float = 1.12, poll_s: int = 30) -> None:
    waited = False
    while True:
        ld = read_load1m()
        px = probe_on_core(PROBE_CORE) if ld <= max_load else 99.0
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


class _RWLock:
    """Writer-preference reader-writer lock for concurrent search + mutation."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writers_waiting = 0
        self._writer = False

    def acquire_read(self) -> None:
        with self._cond:
            while self._writer or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        with self._cond:
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_write(self) -> None:
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer or self._readers > 0:
                    self._cond.wait()
                self._writer = True
            finally:
                self._writers_waiting -= 1

    def release_write(self) -> None:
        with self._cond:
            self._writer = False
            self._cond.notify_all()


def worker_concurrent(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib
    from usearch.index import Index as UIndex

    faiss.omp_set_num_threads(1)
    data_root = DATA_BASE / cfg["dataset"]
    tr_name = cfg["trace"]
    system, ptag, prm = cfg["system"], cfg["param_tag"], int(cfg["param"])
    threads = int(cfg["threads"])
    concurrent_rw = bool(cfg["concurrent_rw"])
    bs = int(cfg["write_batch_size"])

    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, _ = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(data_root / "traces" / tr_name / "trace.bin")
    gt_ids, _, gh = qio.read_gt(data_root / "traces" / tr_name / "gt.bin")
    dim = int(ph.fields["dim"])
    k = int(gh.fields["k"])
    n_win = int(th.fields["n_windows"])

    ids0 = np.ascontiguousarray(init["id"], dtype=np.int64)
    vecs0 = np.ascontiguousarray(pool[init["vec_ref"]], dtype=np.float32)
    n_ins_tot = int(np.sum((ev["type"] == qio.EV_INSERT) | (ev["type"] == qio.EV_UPDATE)))
    n_era_tot = int(np.sum((ev["type"] == qio.EV_ERASE) | (ev["type"] == qio.EV_UPDATE)))
    n_crud_tot = n_ins_tot + n_era_tot

    p0 = run_micro_probe_ms()
    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256, faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = prm
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(
            max_elements=len(ids0) + n_ins_tot + 50000,
            ef_construction=200, M=16, allow_replace_deleted=True,
        )
        idx.set_num_threads(1)
        idx.add_items(vecs0, ids0, num_threads=1)
        idx.set_ef(prm)
    elif system == "usearch":
        idx = UIndex(
            ndim=dim, metric="l2sq", dtype="f32",
            connectivity=16, expansion_add=200, expansion_search=prm,
        )
        idx.add(ids0.astype(np.uint64), vecs0, threads=1)
    else:
        raise ValueError(system)
    build_cpu_s = time.process_time() - t_b0

    q_cpu_s = m_cpu_s = q_wall_s = m_wall_s = dyn_wall_s = 0.0
    recs: List[float] = []
    all_tot_us: List[float] = []
    all_wait_us: List[float] = []
    all_search_us: List[float] = []
    overlap_q = 0
    total_q = 0
    q_off = 0
    has_del = False
    rwlock = _RWLock()

    for w, crud, qe in qio.window_events(ev, n_win):
        del_m = (crud["type"] == qio.EV_UPDATE) | (crud["type"] == qio.EV_ERASE)
        ins_m = (crud["type"] == qio.EV_INSERT) | (crud["type"] == qio.EV_UPDATE)
        era_ids = np.ascontiguousarray(crud["id"][del_m], dtype=np.int64) if np.any(del_m) else np.empty(0, dtype=np.int64)
        if np.any(ins_m):
            ins_ids = np.ascontiguousarray(crud["id"][ins_m], dtype=np.int64)
            ins_vecs = np.ascontiguousarray(pool[crud["vec_ref"][ins_m]], dtype=np.float32)
        else:
            ins_ids = np.empty(0, dtype=np.int64)
            ins_vecs = np.empty((0, dim), dtype=np.float32)
        if len(era_ids) > 0:
            has_del = True

        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq
        total_q += nq

        tw_dyn0 = time.perf_counter()
        if concurrent_rw and threads > 1:
            start_evt = threading.Event()
            writer_done = threading.Event()

            def _writer() -> Tuple[float, float]:
                start_evt.wait()
                tw0 = time.perf_counter()
                tc0 = time.thread_time()
                try:
                    for s0 in range(0, len(era_ids), bs):
                        chunk = era_ids[s0 : s0 + bs]
                        rwlock.acquire_write()
                        try:
                            if system == "faiss_ivf":
                                idx.remove_ids(chunk)
                            elif system == "hnswlib":
                                for eid in chunk.tolist():
                                    try:
                                        idx.mark_deleted(int(eid))
                                    except Exception:
                                        pass
                            elif system == "usearch":
                                idx.remove(chunk.astype(np.uint64))
                        finally:
                            rwlock.release_write()
                    for s0 in range(0, len(ins_ids), bs):
                        c_ids = ins_ids[s0 : s0 + bs]
                        c_vecs = ins_vecs[s0 : s0 + bs]
                        rwlock.acquire_write()
                        try:
                            if system == "faiss_ivf":
                                idx.add_with_ids(c_vecs, c_ids)
                            elif system == "hnswlib":
                                idx.add_items(c_vecs, c_ids, num_threads=1, replace_deleted=has_del)
                            elif system == "usearch":
                                idx.add(c_ids.astype(np.uint64), c_vecs, threads=1)
                        finally:
                            rwlock.release_write()
                finally:
                    writer_done.set()
                return time.thread_time() - tc0, time.perf_counter() - tw0

            def _reader(sl: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[float], List[float], List[float], int, float, float]:
                start_evt.wait()
                tw0 = time.perf_counter()
                tc0 = time.thread_time()
                pred_s = np.full((len(sl), k), -1, dtype=np.int64)
                l_tot: List[float] = []
                l_wait: List[float] = []
                l_srch: List[float] = []
                ov = 0
                for j_i, qi in enumerate(sl):
                    if not writer_done.is_set():
                        ov += 1
                    t0 = time.perf_counter_ns()
                    rwlock.acquire_read()
                    t1 = time.perf_counter_ns()
                    try:
                        if system == "faiss_ivf":
                            _, r = idx.search(qvecs[qi : qi + 1], k)
                            pred_s[j_i] = r[0]
                        elif system == "hnswlib":
                            r, _ = idx.knn_query(qvecs[qi : qi + 1], k=k, num_threads=1)
                            pred_s[j_i] = r[0]
                        elif system == "usearch":
                            m = idx.search(qvecs[qi], k, threads=1)
                            ks = np.asarray(m.keys, dtype=np.int64)
                            pred_s[j_i, : min(k, len(ks))] = ks[:k]
                    finally:
                        t2 = time.perf_counter_ns()
                        rwlock.release_read()
                    l_wait.append((t1 - t0) / 1000.0)
                    l_srch.append((t2 - t1) / 1000.0)
                    l_tot.append((t2 - t0) / 1000.0)
                return sl, pred_s, l_tot, l_wait, l_srch, ov, time.thread_time() - tc0, time.perf_counter() - tw0

            pred = np.full((nq, k), -1, dtype=np.int64)
            n_r = max(1, threads - 1)
            slices = np.array_split(np.arange(nq), n_r)
            with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
                wf = ex.submit(_writer)
                rfs = [ex.submit(_reader, sl) for sl in slices]
                start_evt.set()
                w_cpu, w_w = wf.result()
                m_cpu_s += w_cpu
                m_wall_s += w_w
                r_walls = []
                for rf in rfs:
                    sl, ps, lt, lw, ls, ov, r_cpu, r_w = rf.result()
                    pred[sl] = ps
                    all_tot_us.extend(lt)
                    all_wait_us.extend(lw)
                    all_search_us.extend(ls)
                    overlap_q += ov
                    q_cpu_s += r_cpu
                    r_walls.append(r_w)
                q_wall_s += max(r_walls) if r_walls else 0.0
        else:
            tm_w0 = time.perf_counter()
            tm0 = time.process_time()
            if len(era_ids) > 0:
                if system == "faiss_ivf":
                    idx.remove_ids(era_ids)
                elif system == "hnswlib":
                    for eid in era_ids.tolist():
                        try:
                            idx.mark_deleted(int(eid))
                        except Exception:
                            pass
                elif system == "usearch":
                    idx.remove(era_ids.astype(np.uint64))
            if len(ins_ids) > 0:
                if system == "faiss_ivf":
                    idx.add_with_ids(ins_vecs, ins_ids)
                elif system == "hnswlib":
                    idx.add_items(ins_vecs, ins_ids, num_threads=1, replace_deleted=has_del)
                elif system == "usearch":
                    idx.add(ins_ids.astype(np.uint64), ins_vecs, threads=1)
            m_cpu_s += time.process_time() - tm0
            m_wall_s += time.perf_counter() - tm_w0

            pred = np.full((nq, k), -1, dtype=np.int64)
            tq_w0 = time.perf_counter()
            tq0 = time.process_time()
            for qi in range(nq):
                t0 = time.perf_counter_ns()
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
                dt = (time.perf_counter_ns() - t0) / 1000.0
                all_tot_us.append(dt)
                all_wait_us.append(0.0)
                all_search_us.append(dt)
            q_cpu_s += time.process_time() - tq0
            q_wall_s += time.perf_counter() - tq_w0

        dyn_wall_s += time.perf_counter() - tw_dyn0
        recs.append(float(qio.mean_recall_at_k(pred, gt_w, k)))

    wall_s = time.perf_counter() - t_w0
    p1 = run_micro_probe_ms()
    probe_mean = 0.5 * (p0 + p1)
    tot_cpu_s = q_cpu_s + m_cpu_s
    return {
        "workload": cfg["workload"],
        "dataset": cfg["dataset"],
        "trace": tr_name,
        "regime": cfg["regime"],
        "threads": threads,
        "readers": max(1, threads - 1) if concurrent_rw and threads > 1 else 1,
        "write_batch_size": bs if concurrent_rw else 0,
        "system": system,
        "param_tag": ptag,
        "build_cpu_s": round(build_cpu_s, 4),
        "query_cpu_s": round(q_cpu_s, 4),
        "maint_cpu_s": round(m_cpu_s, 4),
        "total_cpu_s": round(tot_cpu_s, 4),
        "query_wall_s": round(q_wall_s, 4),
        "maint_wall_s": round(m_wall_s, 4),
        "dyn_wall_s": round(dyn_wall_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-6), 4),
        "mean_recall": round(float(np.mean(recs)), 5),
        "min_recall": round(float(np.min(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / max(len(recs), 1), 1),
        "query_qps": round(total_q / max(q_wall_s, 1e-6), 1),
        "end_to_end_qps": round(total_q / max(dyn_wall_s, 1e-6), 1),
        "updates_per_s": round(n_crud_tot / max(m_wall_s, 1e-6), 1),
        "p50_us": _pct(all_tot_us, 50.0),
        "p95_us": _pct(all_tot_us, 95.0),
        "p99_us": _pct(all_tot_us, 99.0),
        "p999_us": _pct(all_tot_us, 99.9),
        "lock_wait_p99_us": _pct(all_wait_us, 99.0),
        "search_p99_us": _pct(all_search_us, 99.0),
        "overlap_pct": round(100.0 * overlap_q / max(total_q, 1), 1),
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
        print("WORKER_JSON=" + json.dumps(worker_concurrent(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "r5_concurrent_rw.csv"
    flag_p = OUT_DIR / "R5_CONCURRENT_RW_DONE.flag"
    if flag_p.exists():
        flag_p.unlink()

    rows: List[Dict[str, Any]] = []
    if out_p.exists():
        with out_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {
        (r["workload"], r["trace"], r["regime"], str(r["write_batch_size"]), r["system"], r["param_tag"])
        for r in rows
    }

    engines = [
        ("faiss_ivf", "np32", 32),
        ("hnswlib", "ef128", 128),
        ("usearch", "ef128", 128),
    ]
    workloads = [
        ("sift100k_drift", "sift100k_u10_q2500_v2", "abrupt_s05"),
        ("sift100k_crud30", "sift100k_u10_q2500_crud30v2", "abrupt_s05"),
    ]
    regimes = [
        ("seq_1t", 1, False, 0, "8"),
        ("conc_rw_4t", 4, True, 500, "8,9,10,11"),
        ("conc_rw_8t", 8, True, 500, "8,9,10,11,12,13,14,15"),
    ]

    jobs: List[Tuple[Dict[str, Any], str]] = []
    for wl, ds, tr in workloads:
        for reg, th, crw, bs, cores in regimes:
            for sysn, pt, prm in engines:
                jobs.append(({
                    "workload": wl, "dataset": ds, "trace": tr, "regime": reg,
                    "threads": th, "concurrent_rw": crw, "write_batch_size": bs,
                    "system": sysn, "param_tag": pt, "param": prm,
                }, cores))
    # Write micro-batch lock-granularity sensitivity on crud30 conc_rw_4t (bs=50, bs=250; paired with bs=500 above)
    for bs in (50, 250):
        for sysn, pt, prm in engines:
            jobs.append(({
                "workload": "sift100k_crud30", "dataset": "sift100k_u10_q2500_crud30v2",
                "trace": "abrupt_s05", "regime": f"conc_rw_4t_bs{bs}",
                "threads": 4, "concurrent_rw": True, "write_batch_size": bs,
                "system": sysn, "param_tag": pt, "param": prm,
            }, "8,9,10,11"))

    env = dict(
        os.environ,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    log(f"Starting R5 Concurrent RW sweep on CCD1 Cores 8-15 ({len(jobs)} total, resumed={len(done)})")

    for i, (cfg, cores) in enumerate(jobs, 1):
        key = (cfg["workload"], cfg["trace"], cfg["regime"], str(cfg["write_batch_size"]), cfg["system"], cfg["param_tag"])
        if key in done:
            continue
        last_r = None
        for att in range(1, 4):
            wait_until_idle(max_load=args.max_load)
            cmd = ["taskset", "-c", cores, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
            pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            if pr.returncode != 0:
                log(f"[ERR] {key} att={att}: {pr.stderr[-300:]}")
                continue
            r = next((json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON=")), None)
            if r is None:
                log(f"[ERR] missing WORKER_JSON {key}")
                continue
            last_r = r
            if float(r["probe_slowdown"]) <= 1.18:
                break
            log(f"[RETRY] {key} att={att} probe={r['probe_slowdown']}x load={r['loadavg_end']}")
        if last_r is None:
            raise RuntimeError(f"Failed job {key}")
        rows.append(last_r)
        done.add(key)
        _save_csv(out_p, rows)
        log(
            f"[OK {len(rows)}/{len(jobs)}] {last_r['workload']} {last_r['regime']} {last_r['system']}:{last_r['param_tag']} "
            f"cpu={last_r['total_cpu_s']}s dyn_w={last_r['dyn_wall_s']}s p99={last_r['p99_us']}us "
            f"(wait={last_r['lock_wait_p99_us']}us srch={last_r['search_p99_us']}us) "
            f"rec={last_r['mean_recall']} att={last_r['att_0965_pct']}% ov={last_r['overlap_pct']}% probe={last_r['probe_slowdown']}x"
        )

    flag_p.write_text("ok\n", encoding="utf-8")
    log(f"R5_CONCURRENT_RW_ALL_DONE ({len(rows)}/{len(jobs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
