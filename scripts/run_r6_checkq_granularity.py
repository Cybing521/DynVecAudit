#!/usr/bin/env python3
"""Round 6 Reviewer-3 Experiment 1 (bare-metal Xeon): Per-Query / Per-Window Recall Matrix Collector.

Collects exact per-query Recall@10 arrays of shape (n_windows=40, n_queries=2500)
across 9 configurations (FAISS-IVF np16/24/32, hnswlib ef64/96/128, USearch ef64/96/128)
on SIFT-128 drift (`sift100k_drift`, NUMA-0) and CRUD-30% (`sift100k_crud30`, NUMA-1).

Enables exact post-hoc Check-Q sensitivity analysis over:
  1. Window count & width re-aggregation: T in {40, 20, 10, 5} (1x, 2x, 4x, 8x width)
  2. Equal-tolerance thresholds: >=90% vs >=95% vs 100% across T=40 and T=10
  3. Query-sampling stochastic fluctuation: n_q in {250, 500, 1000, 2500} x 500 bootstraps
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qbam_io as qio  # noqa: E402

WORKLOAD_DIRS = {
    "sift100k_drift": Path(os.environ.get("DYNVEC_DATA_ROOT", "./data")) / "sift100k_u10_q2500_v2",
    "sift100k_crud30": Path(os.environ.get("DYNVEC_DATA_ROOT", "./data")) / "sift100k_u10_q2500_crud30v2",
}
OUT_DIR = Path(os.environ.get("DYNVEC_OUT_DIR", "./results/exp12"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_one(wl: str, system: str, ptag: str, prm: int, tr_name: str = "abrupt_s05") -> Dict[str, Any]:
    import faiss
    import hnswlib
    from usearch.index import Index as UIndex

    faiss.omp_set_num_threads(1)
    data_root = WORKLOAD_DIRS[wl]
    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, _ = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(data_root / "traces" / tr_name / "trace.bin")
    gt_ids, _, gh = qio.read_gt(data_root / "traces" / tr_name / "gt.bin")
    dim, k, n_win = int(ph.fields["dim"]), int(gh.fields["k"]), int(th.fields["n_windows"])

    ids0 = np.ascontiguousarray(init["id"], dtype=np.int64)
    vecs0 = np.ascontiguousarray(pool[init["vec_ref"]], dtype=np.float32)
    n_ins_tot = int(np.sum((ev["type"] == qio.EV_INSERT) | (ev["type"] == qio.EV_UPDATE)))

    t0 = time.process_time()
    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256, faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = prm
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=len(ids0) + n_ins_tot + 50000, ef_construction=200, M=16, allow_replace_deleted=True)
        idx.set_num_threads(1)
        idx.add_items(vecs0, ids0, num_threads=1)
        idx.set_ef(prm)
    elif system == "usearch":
        idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=200, expansion_search=prm)
        idx.add(ids0.astype(np.uint64), vecs0, threads=1)
    else:
        raise ValueError(system)
    build_cpu = time.process_time() - t0

    q_off = 0
    has_del = False
    per_query_hits: List[np.ndarray] = []  # each (nq,) uint8 in [0..k]
    t_dyn0 = time.process_time()

    for w, crud, qe in qio.window_events(ev, n_win):
        del_m = (crud["type"] == qio.EV_UPDATE) | (crud["type"] == qio.EV_ERASE)
        ins_m = (crud["type"] == qio.EV_INSERT) | (crud["type"] == qio.EV_UPDATE)
        if np.any(del_m):
            has_del = True
            era_ids = np.ascontiguousarray(crud["id"][del_m], dtype=np.int64)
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
        if np.any(ins_m):
            ins_ids = np.ascontiguousarray(crud["id"][ins_m], dtype=np.int64)
            ins_vecs = np.ascontiguousarray(pool[crud["vec_ref"][ins_m]], dtype=np.float32)
            if system == "faiss_ivf":
                idx.add_with_ids(ins_vecs, ins_ids)
            elif system == "hnswlib":
                idx.add_items(ins_vecs, ins_ids, num_threads=1, replace_deleted=has_del)
            elif system == "usearch":
                idx.add(ins_ids.astype(np.uint64), ins_vecs, threads=1)

        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq

        # Batch search (exact same algorithm, much faster for per-query hit extraction)
        if system == "faiss_ivf":
            _, pred = idx.search(qvecs, k)
        elif system == "hnswlib":
            pred, _ = idx.knn_query(qvecs, k=k, num_threads=1)
        elif system == "usearch":
            matches = idx.search(qvecs, k, threads=1)
            pred = np.asarray(matches.keys, dtype=np.int64).reshape(nq, k)
        # Exact per-query recall@k hit count (0..k)
        hits = np.empty(nq, dtype=np.uint8)
        for i in range(nq):
            hits[i] = len(set(pred[i].tolist()) & set(gt_w[i].tolist()))
        per_query_hits.append(hits)

    dyn_cpu = time.process_time() - t_dyn0
    mat = np.stack(per_query_hits, axis=0)  # (40, 2500) uint8
    win_rec = mat.mean(axis=1) / float(k)
    return {
        "workload": wl,
        "system": system,
        "param_tag": ptag,
        "cpu_s": round(dyn_cpu, 4),
        "build_cpu_s": round(build_cpu, 4),
        "mean_recall": round(float(win_rec.mean()), 5),
        "min_recall": round(float(win_rec.min()), 5),
        "att_0965_pct": round(100.0 * float(np.mean(win_rec >= 0.965)), 2),
        "att_0950_pct": round(100.0 * float(np.mean(win_rec >= 0.950)), 2),
        "hits_mat": mat,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True, choices=list(WORKLOAD_DIRS.keys()))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configs = [
        ("faiss_ivf", "np16", 16),
        ("faiss_ivf", "np24", 24),
        ("faiss_ivf", "np32", 32),
        ("hnswlib", "ef64", 64),
        ("hnswlib", "ef96", 96),
        ("hnswlib", "ef128", 128),
        ("usearch", "ef64", 64),
        ("usearch", "ef96", 96),
        ("usearch", "ef128", 128),
    ]
    meta = []
    arrays: Dict[str, np.ndarray] = {}
    log(f"Starting Check-Q per-query matrix collection for {args.workload} ({len(configs)} configs)")
    for i, (sysn, pt, prm) in enumerate(configs, 1):
        r = run_one(args.workload, sysn, pt, prm)
        key = f"{sysn}__{pt}"
        arrays[key] = r.pop("hits_mat")
        meta.append(r)
        log(f"[{i}/{len(configs)}] {args.workload} {key}: cpu={r['cpu_s']}s mean={r['mean_recall']} min={r['min_recall']} att965={r['att_0965_pct']}% att950={r['att_0950_pct']}%")

    np.savez_compressed(OUT_DIR / f"perquery_hits_{args.workload}.npz", **arrays)
    (OUT_DIR / f"meta_{args.workload}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT_DIR / f"DONE_{args.workload}.flag").write_text("ok\n", encoding="utf-8")
    log(f"ALL DONE {args.workload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
