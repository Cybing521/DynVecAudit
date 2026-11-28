#!/usr/bin/env python3
"""R3-Exp 4 (Ryzen-9950X clean Core-8): Q/u x Locality Engine-Level Flip & Regime Map.

Sweeps Q/u in {2.5, 3.75, 5.0, 6.25, 7.5, 10.0} x {hotspot_s07, uniform_s07} across:
  - faiss_ivf np16 & np32
  - faiss_ivf_sq8 np32 & np64
  - hnswlib ef64 & ef128
  - usearch_f32 ef128
Explicitly sets the true nprobe/ef per config (unlike legacy _worker_m3) and logs a co-scheduled
160x L2-GEMV probe slowdown (baseline 5.973 ms on idle Core-8) for strict Check-P compliance.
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
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, "./external/tools")
import qbam_io as qio  # noqa: E402

DATA_BASE = Path("data")
OUT_DIR = Path("./results/r3_exp4_qu_regime")
BASE_PROBE_MS = 5.973


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_load1m() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def wait_quiet_host(max_load: float = 2.0) -> None:
    ok = 0
    while ok < 2:
        if read_load1m() <= max_load:
            ok += 1
            if ok >= 2:
                return
        else:
            ok = 0
        time.sleep(8.0)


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


def worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib

    faiss.omp_set_num_threads(1)
    data_root = DATA_BASE / cfg["dataset"]
    tr_dir = data_root / "traces" / cfg["trace"]
    system = cfg["system"]
    ptag = cfg["param_tag"]
    param = int(cfg["param"])
    q_repeat = int(cfg["query_repeat"])
    q_per_win = int(cfg["q_per_win"])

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
    tb0 = time.process_time()
    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256, faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = param
    elif system == "faiss_ivf_sq8":
        idx = faiss.IndexIVFScalarQuantizer(
            faiss.IndexFlatL2(dim), dim, 256, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2
        )
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = param
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=len(ids0) + n_ins + 1024, ef_construction=200, M=16)
        idx.set_num_threads(1)
        idx.set_ef(param)
        idx.add_items(vecs0, ids0, num_threads=1)
    elif system == "usearch_f32":
        from usearch.index import Index

        idx = Index(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=200, expansion_search=param)
        idx.add(np.ascontiguousarray(ids0, dtype=np.uint64), vecs0, threads=1)
    else:
        raise ValueError(system)
    build_cpu_s = time.process_time() - tb0

    t_wall0 = time.perf_counter()
    query_cpu_s = maint_cpu_s = 0.0
    recalls: List[float] = []
    lat_us: List[float] = []
    q_off = 0

    for w, crud, qe in qio.window_events(ev, n_win):
        if len(crud) > 0:
            iv = np.ascontiguousarray(pool[crud["vec_ref"]], dtype=np.float32)
            ii = np.ascontiguousarray(crud["id"], dtype=np.int64)
            c0 = time.process_time()
            if system in ("faiss_ivf", "faiss_ivf_sq8"):
                idx.add_with_ids(iv, ii)
            elif system == "hnswlib":
                idx.add_items(iv, ii, num_threads=1)
            elif system == "usearch_f32":
                idx.add(np.ascontiguousarray(ii, dtype=np.uint64), iv, threads=1)
            maint_cpu_s += time.process_time() - c0

        nq_base = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq_base]
        q_off += nq_base
        pred = np.full((nq_base, k), -1, dtype=np.int64)
        c0 = time.process_time()
        for rep in range(q_repeat):
            for qi in range(nq_base):
                tq0 = time.perf_counter_ns()
                if system in ("faiss_ivf", "faiss_ivf_sq8"):
                    _, row = idx.search(qvecs[qi : qi + 1], k)
                    if rep == 0:
                        pred[qi] = row[0]
                elif system == "hnswlib":
                    row, _ = idx.knn_query(qvecs[qi : qi + 1], k=k, num_threads=1)
                    if rep == 0:
                        pred[qi] = row[0]
                elif system == "usearch_f32":
                    m = idx.search(qvecs[qi], k, threads=1)
                    if rep == 0:
                        keys = np.asarray(m.keys, dtype=np.int64)
                        pred[qi, : min(k, len(keys))] = keys[:k]
                lat_us.append((time.perf_counter_ns() - tq0) / 1000.0)
        query_cpu_s += time.process_time() - c0
        recalls.append(float(qio.mean_recall_at_k(pred, gt_w, k)))

    wall_s = time.perf_counter() - t_wall0
    p1 = run_micro_probe_ms()
    probe_mean = 0.5 * (p0 + p1)
    tot_cpu_s = query_cpu_s + maint_cpu_s
    ins_per_win = n_ins / float(n_win)
    lat_s = sorted(lat_us)
    p99 = lat_s[min(len(lat_s) - 1, int(0.99 * (len(lat_s) - 1)))] if lat_s else 0.0
    return {
        "q_to_u_ratio": round((q_per_win * q_repeat) / max(ins_per_win, 1.0), 2),
        "q_per_win": q_per_win * q_repeat,
        "trace": cfg["trace"],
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
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recalls) / len(recalls), 1),
        "p99_us": round(float(p99), 2),
        "probe_ms_mean": round(probe_mean, 3),
        "probe_slowdown": round(probe_mean / BASE_PROBE_MS, 4),
        "loadavg_end": round(read_load1m(), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--core", type=int, default=8)
    ap.add_argument("--max-load", type=float, default=2.0)
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "r3_exp4_qu_regime_map.csv"
    rows: List[Dict[str, Any]] = []
    if out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(str(r["q_to_u_ratio"]), r["trace"], r["system"], r["param_tag"]) for r in rows}

    # u_pct=2 => 2000 inserts/window
    qu_cells = [
        (5000, "sift100k_u02_q5000_v2", 1, "2.5"),
        (2500, "sift100k_u02_q2500_v2", 3, "3.75"),
        (5000, "sift100k_u02_q5000_v2", 2, "5.0"),
        (2500, "sift100k_u02_q2500_v2", 5, "6.25"),
        (5000, "sift100k_u02_q5000_v2", 3, "7.5"),
        (5000, "sift100k_u02_q5000_v2", 4, "10.0"),
    ]
    engines = [
        ("faiss_ivf", "np16", 16),
        ("faiss_ivf", "np32", 32),
        ("faiss_ivf_sq8", "np32", 32),
        ("faiss_ivf_sq8", "np64", 64),
        ("hnswlib", "ef64", 64),
        ("hnswlib", "ef128", 128),
        ("usearch_f32", "ef128", 128),
    ]
    traces = ["hotspot_s07", "uniform_s07"]
    total = len(qu_cells) * len(traces) * len(engines)
    idx = 0
    for tr in traces:
        for q_pw, ds, rep, qtag in qu_cells:
            for sys_n, ptag, prm in engines:
                idx += 1
                if (qtag, tr, sys_n, ptag) in done:
                    continue
                wait_quiet_host(max_load=args.max_load)
                payload = json.dumps({"dataset": ds, "trace": tr, "system": sys_n, "param_tag": ptag, "param": prm, "q_per_win": q_pw, "query_repeat": rep})
                cmd = ["taskset", "-c", str(args.core), "python3", str(Path(__file__).resolve()), "--worker-json", payload]
                pr = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
                if pr.returncode != 0:
                    log(f"[{idx}/{total}] FAIL {tr} Q/u={qtag} {sys_n} {ptag}: {pr.stderr[-250:]}")
                    continue
                for line in pr.stdout.splitlines():
                    if line.startswith("WORKER_JSON="):
                        res = json.loads(line.split("WORKER_JSON=", 1)[1])
                        rows.append(res)
                        with out_csv.open("w", newline="", encoding="utf-8") as f:
                            w = csv.DictWriter(f, fieldnames=list(res.keys()))
                            w.writeheader()
                            w.writerows(rows)
                        log(f"[{idx}/{total}] OK {tr} Q/u={res['q_to_u_ratio']} {sys_n} {ptag}: cpu={res['total_cpu_s']}s rec={res['mean_recall']} att={res['att_0965_pct']}% probe={res['probe_slowdown']}x")
                        break
    (OUT_DIR / "R3_EXP4_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("R3_EXP4_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
