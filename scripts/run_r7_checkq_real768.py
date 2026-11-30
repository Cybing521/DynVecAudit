#!/usr/bin/env python3
"""R7 Check-Q High-Dim Real-Timestamp Per-Query Recall Matrix Collector (Wikipedia-768d).

Extends the Check-Q window-width (T in {10, 5}) and 500-draw query-sampling bootstrap
(n_q in {100, 250, 500}) audit from SIFT-128 (T=40) to real-timestamp 768-d Wikipedia
embeddings (real768_140k_drift_s0 and real768_500k_crud20_s0, T=10, 500 queries/window).
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REAL768_SRC = Path(os.environ.get("DYNVEC_REAL768_SRC", "./data/real10m_768/base.f32"))
REAL768_WL = Path(os.environ.get("DYNVEC_REAL768_WL", "./data/real768_workloads"))
OUT_DIR = Path(os.environ.get("DYNVEC_OUT_DIR", "./results/exp12"))

CONFIGS = [
    ("faiss_ivf", "np16", {"nlist": 512, "nprobe": 16}),
    ("faiss_ivf", "np32", {"nlist": 512, "nprobe": 32}),
    ("faiss_ivf", "np64", {"nlist": 512, "nprobe": 64}),
    ("hnswlib", "ef64", {"M": 16, "ef_c": 100, "ef": 64}),
    ("hnswlib", "ef96", {"M": 16, "ef_c": 100, "ef": 96}),
    ("hnswlib", "ef128", {"M": 16, "ef_c": 100, "ef": 128}),
    ("usearch", "ef64", {"M": 16, "ef_c": 100, "ef": 64}),
    ("usearch", "ef96", {"M": 16, "ef_c": 100, "ef": 96}),
    ("usearch", "ef128", {"M": 16, "ef_c": 100, "ef": 128}),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_workload(wl_name: str, npz_name: str) -> None:
    import faiss
    import hnswlib
    import usearch.index as ui

    faiss.omp_set_num_threads(1)
    z = np.load(REAL768_WL / npz_name)
    gidx = z["pool_global_idx"]
    queries = np.ascontiguousarray(z["queries"], dtype=np.float32)
    init_ids = z["init_ids"].astype(np.int64)
    win_ins = z["win_inserts"].astype(np.int64)
    win_era = z["win_erases"].astype(np.int64)
    gt_ids = z["gt_ids"].astype(np.int64)

    base_mm = np.memmap(REAL768_SRC, dtype=np.float32, mode="r", shape=(10_000_000, 768))
    pool = np.ascontiguousarray(base_mm[gidx], dtype=np.float32)
    dim = 768
    n_win, q_pw, k = gt_ids.shape
    max_vecs = len(pool) + 10_000

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    meta: List[Dict[str, Any]] = []
    log(f"Starting Check-Q real768 per-query collection for {wl_name} ({len(CONFIGS)} configs, T={n_win}, q={q_pw})")

    for ci, (eng, ptag, params) in enumerate(CONFIGS, 1):
        key = f"{eng}__{ptag}"
        t_c0 = time.process_time()
        if eng == "faiss_ivf":
            idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, int(params["nlist"]), faiss.METRIC_L2)
            idx.train(pool[init_ids[: min(100_000, len(init_ids))]])
            idx.add_with_ids(pool[init_ids], init_ids)
            idx.nprobe = int(params["nprobe"])
        elif eng == "hnswlib":
            idx = hnswlib.Index(space="l2", dim=dim)
            idx.init_index(max_elements=max_vecs, ef_construction=int(params["ef_c"]), M=int(params["M"]), allow_replace_deleted=True)
            idx.set_num_threads(1)
            idx.add_items(pool[init_ids], init_ids, num_threads=1)
            idx.set_ef(int(params["ef"]))
        elif eng == "usearch":
            idx = ui.Index(ndim=dim, metric="l2sq", dtype="f32", connectivity=int(params["M"]), expansion_add=int(params["ef_c"]), expansion_search=int(params["ef"]))
            idx.add(init_ids, pool[init_ids], threads=1)
        else:
            raise ValueError(eng)

        hits = np.zeros((n_win, q_pw), dtype=np.uint8)
        win_recs: List[float] = []
        for w in range(n_win):
            if win_era.ndim == 2 and win_era.shape[1] > 0:
                eids = win_era[w]
                if eng == "faiss_ivf":
                    idx.remove_ids(eids)
                elif eng == "hnswlib":
                    for eid in eids.tolist():
                        try:
                            idx.mark_deleted(int(eid))
                        except Exception:
                            pass
                elif eng == "usearch":
                    idx.remove(eids)
            iids = win_ins[w]
            if len(iids) > 0:
                if eng == "faiss_ivf":
                    idx.add_with_ids(pool[iids], iids)
                elif eng == "hnswlib":
                    idx.add_items(pool[iids], iids, num_threads=1, replace_deleted=True)
                elif eng == "usearch":
                    idx.add(iids, pool[iids], threads=1)

            qv = queries[w * q_pw : (w + 1) * q_pw]
            if eng == "faiss_ivf":
                _, pred = idx.search(qv, k)
            elif eng == "hnswlib":
                pred, _ = idx.knn_query(qv, k=k, num_threads=1)
            elif eng == "usearch":
                m = idx.search(qv, k, threads=1)
                pred = np.asarray(m.keys, dtype=np.int64).reshape(q_pw, k)
            gt_w = gt_ids[w]
            for qi in range(q_pw):
                gset = set(int(x) for x in gt_w[qi] if x >= 0)
                cnt = 0
                for pid in pred[qi]:
                    if int(pid) in gset:
                        cnt += 1
                hits[w, qi] = min(cnt, k)
            win_recs.append(float(hits[w].mean() / float(k)))

        cpu_s = time.process_time() - t_c0
        arrays[key] = hits
        rec_mean = float(np.mean(win_recs))
        rec_min = float(np.min(win_recs))
        att965 = 100.0 * sum(r >= 0.965 for r in win_recs) / n_win
        att950 = 100.0 * sum(r >= 0.950 for r in win_recs) / n_win
        meta.append({
            "workload": wl_name,
            "key": key,
            "engine": eng,
            "family": "IVF" if eng == "faiss_ivf" else "Graph",
            "param": ptag,
            "cpu_s": round(cpu_s, 4),
            "mean_recall": round(rec_mean, 5),
            "min_recall": round(rec_min, 5),
            "att_0965_pct": round(att965, 2),
            "att_0950_pct": round(att950, 2),
            "win_recalls": [round(r, 5) for r in win_recs],
        })
        log(f"  [{ci}/{len(CONFIGS)}] {wl_name} {key}: cpu={cpu_s:.2f}s mean={rec_mean:.5f} min={rec_min:.5f} att965={att965:.1f}% att950={att950:.1f}%")

    np.savez_compressed(OUT_DIR / f"perquery_hits_{wl_name}.npz", **arrays)
    (OUT_DIR / f"meta_{wl_name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT_DIR / f"DONE_{wl_name}.flag").write_text("ok\n", encoding="utf-8")
    log(f"ALL DONE {wl_name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default="real768_140k_drift_s0")
    args = ap.parse_args()
    for wl in [w.strip() for w in args.workloads.split(",") if w.strip()]:
        run_workload(wl, f"{wl}.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
