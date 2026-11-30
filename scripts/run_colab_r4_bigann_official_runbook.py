#!/usr/bin/env python3
"""Round 4 Track A (Colab Ultra A100 High-RAM GPU): Official NeurIPS'23 Big-ANN Streaming Runbook Re-Audit
+ 1M From-Scratch Final-Window Rebuild Control.

Uses the official 2M-vector prefix of BigANN-10M (or falls back to SIFT-1M 500K-active / 1M pool if CDN blocked),
computes EXACT brute-force Top-10 L2 ground truth at every streaming step on CUDA A100 (verified against
faiss.IndexFlatL2 >= 0.999 on Step 0), and evaluates:
  - FAISS-IVF (nlist=1024): np16, np32, np64, np128
  - hnswlib (M=16, ef_c=100): ef64, ef128, ef192
  - USearch (connectivity=16, exp_add=100): ef64, ef128, ef192
  - FreshDiskANN (diskannpy.DynamicMemoryIndex, R=32, Lbuild=100, cons_every=2): L64, L96, L128
across both official-style runbooks:
  1. clustered_4_4_1 (40 steps, 25K cluster-ordered inserts, 15K-30K oldest/cluster evictions, ~1M active)
  2. sliding_window (20 steps, 50K FIFO deletes + 50K inserts = 100% turnover over 1M active)
Also runs a 1M from-scratch final-window rebuild control for hnswlib, USearch, and FreshDiskANN
with identical build/search knobs on the exact final live set.

Output metrics reported strictly as hardware-invariant recall/attainment/ranking flips and
SAME-VM normalized CPU ratios (never compared in raw seconds against bare-metal hosts).
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

import argparse
import concurrent.futures
import csv
import json
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pct(xs: List[float], p: float) -> float:
    return round(float(np.percentile(xs, p)), 2) if xs else 0.0


def _mean_recall(pred: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    hits = 0
    for i in range(len(pred)):
        hits += len(set(pred[i, :k].tolist()) & set(gt[i, :k].tolist()))
    return hits / float(max(len(pred) * k, 1))


def load_source_vectors(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load 2M x 128 uint8 pool + 1000 x 128 float32 queries from BigANN-10M slice (or fallback SIFT-1M)."""
    base_sl = data_dir / "base_2m_slice.u8bin"
    q_sl = data_dir / "query_10k.u8bin"
    if base_sl.exists() and q_sl.exists():
        n_b, d_b = struct.unpack("<II", base_sl.open("rb").read(8))
        n_q, d_q = struct.unpack("<II", q_sl.open("rb").read(8))
        n_avail = (base_sl.stat().st_size - 8) // d_b
        assert d_b == 128 and d_q == 128 and n_avail >= 2_000_000, (n_b, d_b, n_avail)
        pool_u8 = np.fromfile(base_sl, dtype=np.uint8, offset=8, count=2_000_000 * 128).reshape(2_000_000, 128)
        queries_u8 = np.fromfile(q_sl, dtype=np.uint8, offset=8, count=min(1000, n_q) * 128).reshape(-1, 128)
        return np.ascontiguousarray(pool_u8), np.ascontiguousarray(queries_u8, dtype=np.float32), "bigann10m_2m_1m_active"

    sift_h5 = data_dir / "sift-128-euclidean.hdf5"
    if sift_h5.exists():
        import h5py

        with h5py.File(sift_h5, "r") as f:
            train = np.asarray(f["train"][:], dtype=np.float32)
            test = np.asarray(f["test"][:1000], dtype=np.float32)
        return np.ascontiguousarray(train, dtype=np.uint8), np.ascontiguousarray(test, dtype=np.float32), "sift1m_500k_active"

    raise FileNotFoundError(f"Neither BigANN slice nor sift-128-euclidean.hdf5 found in {data_dir}")


def compute_exact_gt_gpu(
    pool_f32: np.ndarray,
    queries_f32: np.ndarray,
    active_lists: List[np.ndarray],
    k: int = 10,
) -> np.ndarray:
    """Compute exact brute-force Top-10 L2 GT for each step on PyTorch CUDA GPU (no FAISS/C++ ANN libs imported here)."""
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required for fast 1M step GT"
    device = torch.device("cuda")
    q_t = torch.from_numpy(np.ascontiguousarray(queries_f32, dtype=np.float32)).to(device)
    q_norm2 = (q_t * q_t).sum(dim=1, keepdim=True)
    n_steps = len(active_lists)
    nq = len(queries_f32)
    gt_all = np.empty((n_steps, nq, k), dtype=np.int64)
    chunk_sz = 250_000

    with torch.no_grad():
        for st, act_ids in enumerate(active_lists):
            best_d = torch.full((nq, k), float("inf"), dtype=torch.float32, device=device)
            best_i = torch.full((nq, k), -1, dtype=torch.int64, device=device)
            for s0 in range(0, len(act_ids), chunk_sz):
                sub_ids = act_ids[s0 : s0 + chunk_sz]
                sub_vecs = torch.from_numpy(np.ascontiguousarray(pool_f32[sub_ids], dtype=np.float32)).to(device)
                sub_norm2 = (sub_vecs * sub_vecs).sum(dim=1).unsqueeze(0)
                k_pre = min(64, len(sub_ids))
                d2_approx = q_norm2 + sub_norm2 - 2.0 * (q_t @ sub_vecs.T)
                _, cand_loc = torch.topk(d2_approx, k_pre, dim=1, largest=False)
                cand_vecs = sub_vecs[cand_loc]
                exact_d2 = ((q_t.unsqueeze(1) - cand_vecs) ** 2).sum(dim=2)
                cd, pos_loc = torch.topk(exact_d2, min(k, k_pre), dim=1, largest=False)
                ci = torch.from_numpy(sub_ids.astype(np.int64)).to(device)[torch.gather(cand_loc, 1, pos_loc)]
                cat_d = torch.cat([best_d, cd], dim=1)
                cat_i = torch.cat([best_i, ci], dim=1)
                top_d, pos = torch.topk(cat_d, k, dim=1, largest=False)
                best_d = top_d
                best_i = torch.gather(cat_i, 1, pos)
                del sub_vecs, sub_norm2, d2_approx, cand_loc, cand_vecs, exact_d2, cd, ci, cat_d, cat_i
            gt_all[st] = best_i.cpu().numpy()
        if (st + 1) % 10 == 0 or st == n_steps - 1:
            log(f"  [GT] computed {st + 1}/{n_steps} steps")
    return gt_all


def _prep_step_clusters_and_schedules(data_dir: Path, prep_dir: Path, n_queries: int = 1000) -> None:
    """FAISS-only prep step: save pool, queries, and active_lists schedules without importing PyTorch."""
    import faiss

    prep_dir.mkdir(parents=True, exist_ok=True)
    pool_u8, queries_all, tag = load_source_vectors(data_dir)
    queries = np.ascontiguousarray(queries_all[:n_queries], dtype=np.float32)
    n_pool_total, dim = pool_u8.shape
    n_base = 1_000_000 if n_pool_total >= 2_000_000 else 500_000
    n_pool = 2_000_000 if n_base == 1_000_000 else 1_000_000
    pool_u8 = np.ascontiguousarray(pool_u8[:n_pool])
    pool_f32 = np.ascontiguousarray(pool_u8, dtype=np.float32)

    np.save(prep_dir / "pool_u8.npy", pool_u8)
    np.save(prep_dir / "queries.npy", queries)

    log(f"Clustering {n_pool} pool vectors into 64 Voronoi partitions (tag={tag}, n_base={n_base})...")
    km = faiss.Kmeans(dim, 64, niter=15, verbose=False, seed=2023)
    km.train(pool_f32[: min(100_000, n_pool)])
    _, cl_ids = km.index.search(pool_f32, 1)
    cl_ids = cl_ids.ravel()

    rng = np.random.default_rng(2023)
    scale = n_base / 1_000_000.0

    # Runbook 1: clustered_4_4_1
    active = np.zeros(n_pool, dtype=bool)
    active[:n_base] = True
    ins_cand = np.arange(n_base, n_pool, dtype=np.int64)
    ins_order = ins_cand[np.argsort(cl_ids[ins_cand], kind="stable")]
    ptr = 0
    s_ins, s_era, acts = [], [], []
    step_ins = int(round(25_000 * scale))
    step_del_reg = int(round(15_000 * scale))
    step_del_clust = int(round(30_000 * scale))
    floor_n = int(round(850_000 * scale))
    for st in range(40):
        ib = ins_order[ptr : ptr + step_ins]
        ptr += step_ins
        cur = np.flatnonzero(active)
        if st % 5 == 4:
            tcl = (st * 7) % 64
            mask = cl_ids[cur] == tcl
            cdel = cur[mask]
            if len(cdel) < step_del_clust:
                extra = rng.choice(cur[~mask], size=step_del_clust - len(cdel), replace=False)
                eb = np.concatenate([cdel, extra])
            else:
                eb = cdel[:step_del_clust]
        else:
            eb = cur[:step_del_reg] if len(cur) > floor_n else np.empty(0, dtype=np.int64)
        active[eb] = False
        active[ib] = True
        s_ins.append(ib.astype(np.int64))
        s_era.append(eb.astype(np.int64))
        acts.append(np.flatnonzero(active).astype(np.int64))
    np.savez(
        prep_dir / "clustered_4_4_1_sched.npz",
        ins_all=np.concatenate(s_ins), era_all=np.concatenate(s_era),
        ins_len=np.array([len(x) for x in s_ins], dtype=np.int64),
        era_len=np.array([len(x) for x in s_era], dtype=np.int64),
        acts=np.array(acts, dtype=object),
    )

    # Runbook 2: sliding_window
    active2 = np.zeros(n_pool, dtype=bool)
    active2[:n_base] = True
    sw_step = int(round(50_000 * scale))
    s_ins2, s_era2, acts2 = [], [], []
    for st in range(20):
        eb = np.arange(st * sw_step, (st + 1) * sw_step, dtype=np.int64)
        ib = np.arange(n_base + st * sw_step, n_base + (st + 1) * sw_step, dtype=np.int64)
        active2[eb] = False
        active2[ib] = True
        s_ins2.append(ib.astype(np.int64))
        s_era2.append(eb.astype(np.int64))
        acts2.append(np.flatnonzero(active2).astype(np.int64))
    np.savez(
        prep_dir / "sliding_window_sched.npz",
        ins_all=np.concatenate(s_ins2), era_all=np.concatenate(s_era2),
        ins_len=np.array([len(x) for x in s_ins2], dtype=np.int64),
        era_len=np.array([len(x) for x in s_era2], dtype=np.int64),
        acts=np.array(acts2, dtype=object),
    )
    meta = {"dataset_tag": tag, "n_base": n_base, "n_pool": n_pool, "dim": dim, "n_queries": len(queries)}
    (prep_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _prep_step_gpu_gt(prep_dir: Path) -> None:
    """PyTorch-CUDA-only prep step (never imports faiss/hnswlib/diskannpy in same process)."""
    pool_u8 = np.load(prep_dir / "pool_u8.npy")
    pool_f32 = np.ascontiguousarray(pool_u8, dtype=np.float32)
    queries = np.load(prep_dir / "queries.npy")
    for name in ("clustered_4_4_1", "sliding_window"):
        sched = np.load(prep_dir / f"{name}_sched.npz", allow_pickle=True)
        acts = [np.asarray(a, dtype=np.int64) for a in sched["acts"]]
        log(f"Computing exact CUDA GT for {name} ({len(acts)} steps)...")
        gt_all = compute_exact_gt_gpu(pool_f32, queries, acts, k=10)
        np.savez(
            prep_dir / f"{name}.npz",
            ins_all=sched["ins_all"], era_all=sched["era_all"],
            ins_len=sched["ins_len"], era_len=sched["era_len"],
            final_active=acts[-1], step0_active=acts[0], gt_ids=gt_all,
        )
        log(f"Saved {name}.npz (final_active={len(acts[-1])})")


def _prep_step_verify_gt(prep_dir: Path) -> None:
    """FAISS-only cross-check verifying GPU Step-0 Top-10 GT matches exact faiss.IndexFlatL2 >= 0.999."""
    import faiss

    pool_u8 = np.load(prep_dir / "pool_u8.npy")
    queries = np.load(prep_dir / "queries.npy")
    for name in ("clustered_4_4_1", "sliding_window"):
        z = np.load(prep_dir / f"{name}.npz")
        act0 = z["step0_active"].astype(np.int64)
        sub_v = np.ascontiguousarray(pool_u8[act0], dtype=np.float32)
        fi = faiss.IndexIDMap2(faiss.IndexFlatL2(queries.shape[1]))
        fi.add_with_ids(sub_v, act0)
        _, f_ids = fi.search(np.ascontiguousarray(queries[:50], dtype=np.float32), 10)
        agree = _mean_recall(z["gt_ids"][0, :50], f_ids, 10)
        log(f"[GT verify] {name} Step 0 GPU vs FAISS FlatL2 (50 queries): {agree:.6f}")
        assert agree >= 0.999, f"GPU GT mismatch on {name}: {agree}"
    (prep_dir / "DONE.flag").write_text("ok\n", encoding="utf-8")


def prep_runbooks(data_dir: Path, prep_dir: Path, n_queries: int = 1000) -> str:
    meta_p = prep_dir / "prep_meta.json"
    if (prep_dir / "DONE.flag").exists() and meta_p.exists():
        return json.loads(meta_p.read_text())["dataset_tag"]
    script = str(Path(__file__).resolve())
    for stage in ("prep_sched", "prep_gt", "prep_verify"):
        cmd = [sys.executable, script, "--worker-mode", stage, "--data-dir", str(data_dir), "--prep-dir", str(prep_dir)]
        pr = subprocess.run(cmd, check=False)
        if pr.returncode != 0:
            raise RuntimeError(f"Prep stage {stage} failed rc={pr.returncode}")
    return json.loads(meta_p.read_text())["dataset_tag"]


def worker_runbook(cfg: Dict[str, Any]) -> Dict[str, Any]:
    prep_dir = Path(cfg["prep_dir"])
    rb_name, system, ptag, params = cfg["runbook"], cfg["system"], cfg["param_tag"], cfg["params"]
    meta = json.loads((prep_dir / "prep_meta.json").read_text())
    n_base, n_pool, dim = int(meta["n_base"]), int(meta["n_pool"]), int(meta["dim"])

    pool_u8 = np.load(prep_dir / "pool_u8.npy", mmap_mode="r")
    queries = np.load(prep_dir / "queries.npy")
    z = np.load(prep_dir / f"{rb_name}.npz")
    ins_all, era_all, ins_len, era_len, gt_ids = z["ins_all"], z["era_all"], z["ins_len"], z["era_len"], z["gt_ids"]
    n_steps = len(ins_len)

    init_ids = np.arange(n_base, dtype=np.int64)
    init_vecs = np.ascontiguousarray(pool_u8[:n_base], dtype=np.float32)

    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    tmp_dir = None
    if system == "faiss_ivf":
        import faiss

        faiss.omp_set_num_threads(1)
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, int(params["nlist"]), faiss.METRIC_L2)
        idx.train(init_vecs[: min(100_000, n_base)])
        idx.add_with_ids(init_vecs, init_ids)
        idx.nprobe = int(params["nprobe"])
    elif system == "hnswlib":
        import hnswlib

        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=n_pool + 50_000, ef_construction=100, M=16, allow_replace_deleted=True)
        idx.set_num_threads(1)
        idx.add_items(init_vecs, init_ids, num_threads=1)
        idx.set_ef(int(params["ef"]))
    elif system == "usearch":
        from usearch.index import Index as UIndex

        idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=100, expansion_search=int(params["ef"]))
        idx.add(init_ids.astype(np.uint64), init_vecs, threads=1)
    elif system == "diskann":
        import diskannpy

        tmp_dir = tempfile.TemporaryDirectory(prefix="colab_da_")
        diskannpy.build_memory_index(
            init_vecs, "l2", tmp_dir.name, complexity=100, graph_degree=32, num_threads=1,
            tags=(init_ids + 1).astype(np.uint32),
        )
        idx = diskannpy.DynamicMemoryIndex.from_file(
            tmp_dir.name, max_vectors=n_pool + 50_000, complexity=100, graph_degree=32,
            num_threads=1, initial_search_complexity=int(params["search_L"]), search_threads=1,
            concurrent_consolidation=False,
        )
    else:
        raise ValueError(system)
    build_cpu_s = time.process_time() - t_b0

    q_cpu_s = m_cpu_s = 0.0
    recs: List[float] = []
    p99s: List[float] = []
    ins_off = era_off = 0
    n_ops_crud = 0
    try:
        for st in range(n_steps):
            li, le = int(ins_len[st]), int(era_len[st])
            ib = ins_all[ins_off : ins_off + li]
            eb = era_all[era_off : era_off + le]
            ins_off += li
            era_off += le
            n_ops_crud += li + le
            ivecs = np.ascontiguousarray(pool_u8[ib], dtype=np.float32) if li > 0 else np.empty((0, dim), dtype=np.float32)

            tm0 = time.process_time()
            if le > 0:
                if system == "faiss_ivf":
                    idx.remove_ids(eb.astype(np.int64))
                elif system == "hnswlib":
                    for eid in eb.tolist():
                        idx.mark_deleted(int(eid))
                elif system == "usearch":
                    for eid in eb.tolist():
                        idx.remove(int(eid))
                elif system == "diskann":
                    for eid in eb.tolist():
                        idx.mark_deleted(int(eid) + 1)
            if li > 0:
                if system == "faiss_ivf":
                    idx.add_with_ids(ivecs, ib.astype(np.int64))
                elif system == "hnswlib":
                    idx.add_items(ivecs, ib.astype(np.int64), num_threads=1, replace_deleted=(le > 0))
                elif system == "usearch":
                    idx.add(ib.astype(np.uint64), ivecs, threads=1)
                elif system == "diskann":
                    for k_i in range(li):
                        idx.insert(ivecs[k_i], int(ib[k_i]) + 1)
                    if (st + 1) % int(params.get("cons_every", 2)) == 0:
                        idx.consolidate_delete()
            m_cpu_s += time.process_time() - tm0

            tq0 = time.process_time()
            pred = np.full((len(queries), 10), -1, dtype=np.int64)
            lat: List[float] = []
            for qi in range(len(queries)):
                t0 = time.perf_counter_ns()
                if system == "faiss_ivf":
                    _, r = idx.search(queries[qi : qi + 1], 10)
                    pred[qi] = r[0]
                elif system == "hnswlib":
                    r, _ = idx.knn_query(queries[qi : qi + 1], k=10, num_threads=1)
                    pred[qi] = r[0]
                elif system == "usearch":
                    ks = np.asarray(idx.search(queries[qi], 10).keys, dtype=np.int64)
                    pred[qi, : min(10, len(ks))] = ks[:10]
                elif system == "diskann":
                    res = idx.search(queries[qi], 10, int(params["search_L"]))
                    ids = np.asarray(res.identifiers, dtype=np.int64) - 1
                    pred[qi, : min(10, len(ids))] = ids[:10]
                lat.append((time.perf_counter_ns() - t0) / 1000.0)
            q_cpu_s += time.process_time() - tq0
            recs.append(_mean_recall(pred, gt_ids[st], 10))
            p99s.append(_pct(lat, 99.0))
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    wall_s = time.perf_counter() - t_w0
    tot_cpu_s = q_cpu_s + m_cpu_s
    rss_mb = peak_rss_mb()
    return {
        "dataset_tag": meta["dataset_tag"],
        "n_base": n_base,
        "runbook": rb_name,
        "system": system,
        "param_tag": ptag,
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(q_cpu_s, 3),
        "maint_cpu_s": round(m_cpu_s, 3),
        "total_cpu_s": round(tot_cpu_s, 3),
        "wall_s": round(wall_s, 3),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-6), 4),
        "mean_recall": round(float(np.mean(recs)), 5),
        "min_recall": round(float(np.min(recs)), 5),
        "first_third_recall": round(float(np.mean(recs[: max(1, n_steps // 3)])), 5),
        "last_third_recall": round(float(np.mean(recs[-max(1, n_steps // 3) :])), 5),
        "final_window_recall": round(float(recs[-1]), 5),
        "att_0950_pct": round(100.0 * sum(1 for r in recs if r >= 0.950) / n_steps, 1),
        "att_0965_pct": round(100.0 * sum(1 for r in recs if r >= 0.965) / n_steps, 1),
        "att_0980_pct": round(100.0 * sum(1 for r in recs if r >= 0.980) / n_steps, 1),
        "att_0990_pct": round(100.0 * sum(1 for r in recs if r >= 0.990) / n_steps, 1),
        "mean_p99_us": round(float(np.mean(p99s)), 2),
        "peak_rss_mb": rss_mb,
        "within_8gb_cap": bool(rss_mb <= 8192.0),
        "step_recalls_json": json.dumps([round(x, 4) for x in recs]),
    }


def worker_rebuild_control(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build fresh from-scratch graph index on exact final active vector set and evaluate final GT."""
    prep_dir = Path(cfg["prep_dir"])
    rb_name, system, ptag, params = cfg["runbook"], cfg["system"], cfg["param_tag"], cfg["params"]
    meta = json.loads((prep_dir / "prep_meta.json").read_text())
    dim = int(meta["dim"])

    pool_u8 = np.load(prep_dir / "pool_u8.npy", mmap_mode="r")
    queries = np.load(prep_dir / "queries.npy")
    z = np.load(prep_dir / f"{rb_name}.npz")
    act_ids = z["final_active"].astype(np.int64)
    gt_last = z["gt_ids"][-1]
    act_vecs = np.ascontiguousarray(pool_u8[act_ids], dtype=np.float32)

    tmp_dir = None
    tb0 = time.process_time()
    try:
        if system == "hnswlib":
            import hnswlib

            idx = hnswlib.Index(space="l2", dim=dim)
            idx.init_index(max_elements=len(act_ids) + 1000, ef_construction=100, M=16)
            idx.set_num_threads(1)
            idx.add_items(act_vecs, act_ids, num_threads=1)
            idx.set_ef(int(params["ef"]))
        elif system == "usearch":
            from usearch.index import Index as UIndex

            idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=100, expansion_search=int(params["ef"]))
            idx.add(act_ids.astype(np.uint64), act_vecs, threads=1)
        elif system == "diskann":
            import diskannpy

            tmp_dir = tempfile.TemporaryDirectory(prefix="colab_rb_")
            diskannpy.build_memory_index(
                act_vecs, "l2", tmp_dir.name, complexity=100, graph_degree=32, num_threads=1,
                tags=(np.arange(len(act_ids), dtype=np.uint32) + 1),
            )
            idx = diskannpy.DynamicMemoryIndex.from_file(
                tmp_dir.name, max_vectors=len(act_ids) + 1000, complexity=100, graph_degree=32,
                num_threads=1, initial_search_complexity=int(params["search_L"]), search_threads=1,
                concurrent_consolidation=False,
            )
        else:
            raise ValueError(system)
        build_cpu_s = time.process_time() - tb0

        pred = np.full((len(queries), 10), -1, dtype=np.int64)
        for qi in range(len(queries)):
            if system == "hnswlib":
                r, _ = idx.knn_query(queries[qi : qi + 1], k=10, num_threads=1)
                pred[qi] = r[0]
            elif system == "usearch":
                ks = np.asarray(idx.search(queries[qi], 10).keys, dtype=np.int64)
                pred[qi, : min(10, len(ks))] = ks[:10]
            elif system == "diskann":
                res = idx.search(queries[qi], 10, int(params["search_L"]))
                loc = np.asarray(res.identifiers, dtype=np.int64) - 1
                mapped = [int(act_ids[i]) if 0 <= i < len(act_ids) else -1 for i in loc[:10]]
                pred[qi, : len(mapped)] = mapped
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    return {
        "runbook": rb_name,
        "system": system,
        "param_tag": ptag,
        "n_final_active": len(act_ids),
        "from_scratch_build_cpu_s": round(build_cpu_s, 3),
        "from_scratch_final_recall": round(_mean_recall(pred, gt_last, 10), 5),
    }


def summarize_audit(rows: List[Dict[str, Any]], rb_rows: List[Dict[str, Any]], out_path: Path) -> None:
    rb_map = {(r["runbook"], r["system"], r["param_tag"]): r for r in rb_rows}
    for r in rows:
        match = rb_map.get((r["runbook"], r["system"], r["param_tag"]))
        if match:
            r["from_scratch_final_recall"] = match["from_scratch_final_recall"]
            r["rebuild_delta_recall"] = round(match["from_scratch_final_recall"] - r["final_window_recall"], 5)

    summary: Dict[str, Any] = {"runbooks": {}, "note": "VM timings reported strictly as same-VM ratios"}
    for rb in sorted({r["runbook"] for r in rows}):
        sub = [r for r in rows if r["runbook"] == rb]
        cap8 = [r for r in sub if r["within_8gb_cap"]]
        # Criterion 1: Official Big-ANN'23 (highest mean recall within 8GB RSS)
        off_rank = sorted(cap8, key=lambda x: (-x["mean_recall"], x["total_cpu_s"]))
        # Criterion 2: Uncalibrated cost (cheapest total_cpu_s with mean_recall >= 0.95)
        uncal = sorted([r for r in cap8 if r["mean_recall"] >= 0.95], key=lambda x: x["total_cpu_s"])
        # Criterion 3: Check Q compliant (>=95% windows >= 0.965)
        comp965 = sorted([r for r in cap8 if r["att_0965_pct"] >= 95.0], key=lambda x: x["total_cpu_s"])
        comp980 = sorted([r for r in cap8 if r["att_0980_pct"] >= 95.0], key=lambda x: x["total_cpu_s"])
        comp990 = sorted([r for r in cap8 if r["att_0990_pct"] >= 95.0], key=lambda x: x["total_cpu_s"])

        best_ivf = next((r for r in comp965 if r["system"] == "faiss_ivf"), None)
        best_graph = next((r for r in comp965 if r["system"] != "faiss_ivf"), None)
        ivf_vs_graph_cpu = (
            round(best_graph["total_cpu_s"] / best_ivf["total_cpu_s"], 2)
            if (best_ivf and best_graph and best_ivf["total_cpu_s"] > 0)
            else None
        )
        graph_vs_ivf_p99 = (
            round(best_ivf["mean_p99_us"] / best_graph["mean_p99_us"], 2)
            if (best_ivf and best_graph and best_graph["mean_p99_us"] > 0)
            else None
        )
        summary["runbooks"][rb] = {
            "official_mean_recall_top1": f"{off_rank[0]['system']}:{off_rank[0]['param_tag']} ({off_rank[0]['mean_recall']})" if off_rank else None,
            "uncalibrated_cost_top1": f"{uncal[0]['system']}:{uncal[0]['param_tag']} (rec={uncal[0]['mean_recall']}, att965={uncal[0]['att_0965_pct']}%)" if uncal else None,
            "checkq_0965_top1": f"{comp965[0]['system']}:{comp965[0]['param_tag']} (att={comp965[0]['att_0965_pct']}%)" if comp965 else None,
            "checkq_0980_top1": f"{comp980[0]['system']}:{comp980[0]['param_tag']}" if comp980 else None,
            "checkq_0990_top1": f"{comp990[0]['system']}:{comp990[0]['param_tag']}" if comp990 else None,
            "compliant_0965_cpu_ratio_graph_over_ivf": ivf_vs_graph_cpu,
            "compliant_0965_p99_ratio_ivf_over_graph": graph_vs_ivf_p99,
            "uncalibrated_missed_floor": bool(uncal and uncal[0]["att_0965_pct"] < 95.0),
        }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/bigann_data")
    ap.add_argument("--out-dir", default="/content/results_exp12a")
    ap.add_argument("--prep-dir", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--worker-mode", default="")
    args = ap.parse_args()

    if args.worker_mode == "prep_sched":
        _prep_step_clusters_and_schedules(Path(args.data_dir), Path(args.prep_dir), n_queries=1000)
        return 0
    if args.worker_mode == "prep_gt":
        _prep_step_gpu_gt(Path(args.prep_dir))
        return 0
    if args.worker_mode == "prep_verify":
        _prep_step_verify_gt(Path(args.prep_dir))
        return 0

    if args.worker_json:
        cfg = json.loads(args.worker_json)
        if args.worker_mode == "rebuild":
            out = worker_rebuild_control(cfg)
        else:
            out = worker_runbook(cfg)
        print("WORKER_JSON=" + json.dumps(out), flush=True)
        return 0

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    prep_dir = Path(args.prep_dir) if args.prep_dir else (out_dir / "prep")
    (out_dir / "cache").mkdir(parents=True, exist_ok=True)
    (out_dir / "rebuild_cache").mkdir(parents=True, exist_ok=True)

    prep_runbooks(data_dir, prep_dir, n_queries=1000)

    cfgs = [
        ("faiss_ivf", "np16", {"nlist": 1024, "nprobe": 16}),
        ("faiss_ivf", "np32", {"nlist": 1024, "nprobe": 32}),
        ("faiss_ivf", "np64", {"nlist": 1024, "nprobe": 64}),
        ("faiss_ivf", "np128", {"nlist": 1024, "nprobe": 128}),
        ("hnswlib", "ef64", {"ef": 64}),
        ("hnswlib", "ef128", {"ef": 128}),
        ("hnswlib", "ef192", {"ef": 192}),
        ("usearch", "ef64", {"ef": 64}),
        ("usearch", "ef128", {"ef": 128}),
        ("usearch", "ef192", {"ef": 192}),
        ("diskann", "L64_cons5", {"search_L": 64, "cons_every": 5}),
        ("diskann", "L96_cons5", {"search_L": 96, "cons_every": 5}),
        ("diskann", "L128_cons5", {"search_L": 128, "cons_every": 5}),
    ]
    todo = []
    for rb in ("clustered_4_4_1", "sliding_window"):
        for sysn, ptag, prm in cfgs:
            key = f"{rb}__{sysn}__{ptag}"
            if not (out_dir / "cache" / f"{key}.json").exists():
                todo.append((key, {"prep_dir": str(prep_dir), "runbook": rb, "system": sysn, "param_tag": ptag, "params": prm}))

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    def _exec(item: Tuple[str, Dict[str, Any]], mode: str) -> Dict[str, Any]:
        key, cfg = item
        py_exe = "/content/py311_da/bin/python" if (cfg.get("system") == "diskann" and Path("/content/py311_da/bin/python").exists()) else sys.executable
        cmd = [py_exe, str(Path(__file__).resolve()), "--worker-mode", mode, "--worker-json", json.dumps(cfg)]
        pr = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        for line in reversed(pr.stdout.splitlines()):
            if line.startswith("WORKER_JSON="):
                return json.loads(line.split("=", 1)[1])
        raise RuntimeError(f"{mode} {key} failed rc={pr.returncode}: {pr.stderr[-400:]}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_exec, it, "runbook"): it[0] for it in todo}
        for fut in concurrent.futures.as_completed(futs):
            key = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                log(f"[RUNBOOK_FAIL] {key}: {exc}")
                continue
            (out_dir / "cache" / f"{key}.json").write_text(json.dumps(res) + "\n", encoding="utf-8")
            log(f"[RUNBOOK] {key} cpu={res['total_cpu_s']}s mean={res['mean_recall']} last3={res['last_third_recall']} att965={res['att_0965_pct']}% rss={res['peak_rss_mb']}MB w/C={res['wall_cpu_ratio']}")

    rb_cfgs = [
        ("hnswlib", "ef64", {"ef": 64}),
        ("hnswlib", "ef128", {"ef": 128}),
        ("usearch", "ef64", {"ef": 64}),
        ("usearch", "ef128", {"ef": 128}),
        ("diskann", "L64_cons5", {"search_L": 64}),
        ("diskann", "L96_cons5", {"search_L": 96}),
    ]
    todo_rb = []
    for rb in ("clustered_4_4_1", "sliding_window"):
        for sysn, ptag, prm in rb_cfgs:
            key = f"{rb}__{sysn}__{ptag}"
            if not (out_dir / "rebuild_cache" / f"{key}.json").exists():
                todo_rb.append((key, {"prep_dir": str(prep_dir), "runbook": rb, "system": sysn, "param_tag": ptag, "params": prm}))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_exec, it, "rebuild"): it[0] for it in todo_rb}
        for fut in concurrent.futures.as_completed(futs):
            key = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                log(f"[REBUILD_FAIL] {key}: {exc}")
                continue
            (out_dir / "rebuild_cache" / f"{key}.json").write_text(json.dumps(res) + "\n", encoding="utf-8")
            log(f"[REBUILD] {key} scratch_rec={res['from_scratch_final_recall']} build_cpu={res['from_scratch_build_cpu_s']}s")

    rows = [json.loads(p.read_text()) for p in sorted((out_dir / "cache").glob("*.json"))]
    rb_rows = [json.loads(p.read_text()) for p in sorted((out_dir / "rebuild_cache").glob("*.json"))]
    summarize_audit(rows, rb_rows, out_dir / "exp12a_protocol_audit_summary.json")

    if rows:
        with (out_dir / "exp12a_bigann_official_runbook.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
    if rb_rows:
        with (out_dir / "exp12a_1m_rebuild_control.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rb_rows for k in r}))
            w.writeheader()
            w.writerows(rb_rows)

    (out_dir / "EXP12A_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("ALL EXP12A DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
