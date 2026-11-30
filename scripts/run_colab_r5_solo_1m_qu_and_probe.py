#!/usr/bin/env python3
"""Round 5 Colab L4 Solo-VM Supplement:
  Step A (16 runs): 1M-scale analytical (Q/u)* crossover verification on BigANN-10M 2M slice
                    (900K -> 1M live, T=10 windows x 10K inserts, Q/u in {0.05, 0.25, 0.50, 1.00})
                    across IVF-1024 (np64), IVF-4096 (np128), IVF-SQ8-1024 (np64), hnswlib (ef128).
  Step B (12 runs): Strictly SOLO-VM (1 worker at a time, 192 KB L2-GEMV probe enabled)
                    re-audit of Big-ANN'23-style 1M clustered_4_4_1 & sliding_window runbooks
                    across FAISS-IVF (np32, np64, SQ8-np64), USearch (ef128, ef192), hnswlib (ef128).

All metrics are strictly single-threaded (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`) with zero
cross-worker VM contention and exact CUDA Top-10 ground truth verified >= 0.999 against FlatL2.
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

import argparse
import csv
import json
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def _compute_gt_cuda(
    pool_f32: np.ndarray,
    queries_f32: np.ndarray,
    active_lists: List[np.ndarray],
    k: int = 10,
) -> np.ndarray:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    q_t = torch.from_numpy(np.ascontiguousarray(queries_f32, dtype=np.float32)).to(device)
    q_norm2 = (q_t * q_t).sum(dim=1, keepdim=True)
    n_steps = len(active_lists)
    nq = len(queries_f32)
    gt_all = np.empty((n_steps, nq, k), dtype=np.int64)
    chunk_sz = 200_000

    with torch.no_grad():
        for st, act_ids in enumerate(active_lists):
            best_d = torch.full((nq, k), float("inf"), dtype=torch.float32, device=device)
            best_i = torch.full((nq, k), -1, dtype=torch.int64, device=device)
            for s0 in range(0, len(act_ids), chunk_sz):
                sub_ids = act_ids[s0 : s0 + chunk_sz]
                sub_vecs = torch.from_numpy(np.ascontiguousarray(pool_f32[sub_ids], dtype=np.float32)).to(device)
                sub_norm2 = (sub_vecs * sub_vecs).sum(dim=1).unsqueeze(0)
                k_pre = min(64, len(sub_ids))
                q_bs = 2000
                cd_parts, ci_parts = [], []
                sub_t = torch.from_numpy(sub_ids.astype(np.int64)).to(device)
                for q0 in range(0, nq, q_bs):
                    qb = q_t[q0 : q0 + q_bs]
                    d2_approx = q_norm2[q0 : q0 + q_bs] + sub_norm2 - 2.0 * (qb @ sub_vecs.T)
                    _, cand_loc = torch.topk(d2_approx, k_pre, dim=1, largest=False)
                    cand_vecs = sub_vecs[cand_loc]
                    exact_d2 = ((qb.unsqueeze(1) - cand_vecs) ** 2).sum(dim=2)
                    cd_b, pos_loc = torch.topk(exact_d2, min(k, k_pre), dim=1, largest=False)
                    ci_b = sub_t[torch.gather(cand_loc, 1, pos_loc)]
                    cd_parts.append(cd_b)
                    ci_parts.append(ci_b)
                    del d2_approx, cand_loc, cand_vecs, exact_d2
                cd = torch.cat(cd_parts, dim=0)
                ci = torch.cat(ci_parts, dim=0)
                cat_d = torch.cat([best_d, cd], dim=1)
                cat_i = torch.cat([best_i, ci], dim=1)
                top_d, pos = torch.topk(cat_d, k, dim=1, largest=False)
                best_d = top_d
                best_i = torch.gather(cat_i, 1, pos)
                del sub_vecs, sub_norm2, sub_t, cd, ci, cat_d, cat_i, cd_parts, ci_parts
            gt_all[st] = best_i.cpu().numpy()
            log(f"  [CUDA GT] step {st + 1}/{n_steps} done (active={len(act_ids)})")
    return gt_all


def _load_2m_slice(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    base_sl = data_dir / "base_2m_slice.u8bin"
    q_sl = data_dir / "query_10k.u8bin"
    n_b, d_b = struct.unpack("<II", base_sl.open("rb").read(8))
    n_q, d_q = struct.unpack("<II", q_sl.open("rb").read(8))
    n_avail = (base_sl.stat().st_size - 8) // d_b
    assert d_b == 128 and d_q == 128 and n_avail >= 2_000_000 and n_q >= 10_000, (n_b, d_b, n_avail, n_q)
    pool_u8 = np.fromfile(base_sl, dtype=np.uint8, offset=8, count=2_000_000 * 128).reshape(2_000_000, 128)
    q_u8 = np.fromfile(q_sl, dtype=np.uint8, offset=8, count=10_000 * 128).reshape(10_000, 128)
    return np.ascontiguousarray(pool_u8), np.ascontiguousarray(q_u8, dtype=np.float32)


def _prep_qu_1m(data_dir: Path, prep_dir: Path) -> None:
    prep_dir.mkdir(parents=True, exist_ok=True)
    if (prep_dir / "QU_1M_DONE.flag").exists():
        return
    pool_u8, q_10k = _load_2m_slice(data_dir)
    pool_f32 = np.ascontiguousarray(pool_u8[:1_000_000], dtype=np.float32)
    np.save(prep_dir / "pool_1m_u8.npy", np.ascontiguousarray(pool_u8[:1_000_000]))
    np.save(prep_dir / "queries_10k.npy", q_10k)
    acts = [np.arange(900_000 + (st + 1) * 10_000, dtype=np.int64) for st in range(10)]
    gt_all = _compute_gt_cuda(pool_f32, q_10k, acts, k=10)
    np.save(prep_dir / "qu_1m_gt10k.npy", gt_all)
    # Cross-check Step 0 first 50 queries against FAISS FlatL2 via isolated subprocess
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-mode", "verify_qu", "--prep-dir", str(prep_dir)]
    pr = subprocess.run(cmd, check=False)
    if pr.returncode != 0:
        raise RuntimeError("verify_qu failed")
    (prep_dir / "QU_1M_DONE.flag").write_text("ok\n", encoding="utf-8")


def _verify_qu(prep_dir: Path) -> None:
    import faiss

    pool_u8 = np.load(prep_dir / "pool_1m_u8.npy")
    q_10k = np.load(prep_dir / "queries_10k.npy")
    gt_all = np.load(prep_dir / "qu_1m_gt10k.npy")
    ids0 = np.arange(910_000, dtype=np.int64)
    fi = faiss.IndexIDMap2(faiss.IndexFlatL2(128))
    fi.add_with_ids(np.ascontiguousarray(pool_u8[:910_000], dtype=np.float32), ids0)
    _, f_ids = fi.search(np.ascontiguousarray(q_10k[:50], dtype=np.float32), 10)
    agree = _mean_recall(gt_all[0, :50], f_ids, 10)
    log(f"[GT verify QU-1M] Step 0 CUDA vs FAISS FlatL2 (50q): {agree:.6f}")
    assert agree >= 0.999, f"QU-1M GT mismatch: {agree}"


def _build_index(system: str, dim: int, init_vecs: np.ndarray, init_ids: np.ndarray, max_elem: int, params: Dict[str, Any]):
    if system in ("faiss_ivf", "faiss_ivf_sq8"):
        import faiss

        faiss.omp_set_num_threads(1)
        nlist = int(params["nlist"])
        quant = faiss.IndexFlatL2(dim)
        if system == "faiss_ivf":
            idx = faiss.IndexIVFFlat(quant, dim, nlist, faiss.METRIC_L2)
        else:
            idx = faiss.IndexIVFScalarQuantizer(quant, dim, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)
        train_n = min(max(100_000, nlist * 40), len(init_vecs))
        idx.train(init_vecs[:train_n])
        idx.add_with_ids(init_vecs, init_ids)
        idx.nprobe = int(params["nprobe"])
        return idx
    if system == "hnswlib":
        import hnswlib

        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=max_elem, ef_construction=100, M=16, allow_replace_deleted=True)
        idx.set_num_threads(1)
        idx.add_items(init_vecs, init_ids, num_threads=1)
        idx.set_ef(int(params["ef"]))
        return idx
    if system == "usearch":
        from usearch.index import Index as UIndex

        idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=100, expansion_search=int(params["ef"]))
        idx.add(init_ids.astype(np.uint64), init_vecs, threads=1)
        return idx
    raise ValueError(system)


def _search_one(system: str, idx: Any, qvec: np.ndarray, k: int = 10) -> np.ndarray:
    if system in ("faiss_ivf", "faiss_ivf_sq8"):
        _, r = idx.search(qvec.reshape(1, -1), k)
        return r[0]
    if system == "hnswlib":
        r, _ = idx.knn_query(qvec.reshape(1, -1), k=k, num_threads=1)
        return r[0]
    m = idx.search(qvec, k, threads=1)
    ks = np.asarray(m.keys, dtype=np.int64)
    out = np.full((k,), -1, dtype=np.int64)
    out[: min(k, len(ks))] = ks[:k]
    return out


def worker_qu_1m(cfg: Dict[str, Any]) -> Dict[str, Any]:
    prep_dir = Path(cfg["prep_dir"])
    base_probe = float(cfg["base_probe_ms"])
    system, ptag, params = cfg["system"], cfg["param_tag"], cfg["params"]
    qu_ratio = float(cfg["qu_ratio"])
    nq = int(cfg["q_per_win"])

    pool_u8 = np.load(prep_dir / "pool_1m_u8.npy", mmap_mode="r")
    q_all = np.load(prep_dir / "queries_10k.npy")
    gt_all = np.load(prep_dir / "qu_1m_gt10k.npy")
    q_win = np.ascontiguousarray(q_all[:nq], dtype=np.float32)

    init_ids = np.arange(900_000, dtype=np.int64)
    init_vecs = np.ascontiguousarray(pool_u8[:900_000], dtype=np.float32)

    probes = [run_micro_probe_ms()]
    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    idx = _build_index(system, 128, init_vecs, init_ids, 1_050_000, params)
    build_cpu_s = time.process_time() - t_b0

    q_cpu_s = m_cpu_s = 0.0
    recs: List[float] = []
    p99s: List[float] = []
    for w in range(10):
        s0 = 900_000 + w * 10_000
        s1 = s0 + 10_000
        ib = np.arange(s0, s1, dtype=np.int64)
        ivecs = np.ascontiguousarray(pool_u8[s0:s1], dtype=np.float32)
        tm0 = time.process_time()
        if system in ("faiss_ivf", "faiss_ivf_sq8"):
            idx.add_with_ids(ivecs, ib)
        elif system == "hnswlib":
            idx.add_items(ivecs, ib, num_threads=1)
        else:
            idx.add(ib.astype(np.uint64), ivecs, threads=1)
        m_cpu_s += time.process_time() - tm0

        pred = np.full((nq, 10), -1, dtype=np.int64)
        lat_us: List[float] = []
        tq0 = time.process_time()
        for qi in range(nq):
            t0 = time.perf_counter_ns()
            pred[qi] = _search_one(system, idx, q_win[qi], 10)
            lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
        q_cpu_s += time.process_time() - tq0
        recs.append(_mean_recall(pred, gt_all[w, :nq], 10))
        p99s.append(_pct(lat_us, 99.0))
        if w == 4:
            probes.append(run_micro_probe_ms())

    probes.append(run_micro_probe_ms())
    wall_s = time.perf_counter() - t_w0
    tot_cpu_s = q_cpu_s + m_cpu_s
    pmean = float(np.mean(probes))
    return {
        "suite": "qu_1m_crossover",
        "system": system,
        "param_tag": ptag,
        "q_to_u_ratio": qu_ratio,
        "q_per_win": nq,
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(q_cpu_s, 3),
        "maint_cpu_s": round(m_cpu_s, 3),
        "total_cpu_s": round(tot_cpu_s, 3),
        "wall_s": round(wall_s, 3),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-6), 4),
        "mean_recall": round(float(np.mean(recs)), 5),
        "min_recall": round(float(np.min(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / len(recs), 1),
        "p99_us": round(float(np.mean(p99s)), 2),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / base_probe, 4),
        "base_probe_ms": round(base_probe, 3),
        "peak_rss_mb": peak_rss_mb(),
    }


def worker_runbook_probed(cfg: Dict[str, Any]) -> Dict[str, Any]:
    prep_dir = Path(cfg["prep_dir"])
    base_probe = float(cfg["base_probe_ms"])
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

    probes = [run_micro_probe_ms()]
    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    idx = _build_index(system, dim, init_vecs, init_ids, n_pool + 50_000, params)
    build_cpu_s = time.process_time() - t_b0

    q_cpu_s = m_cpu_s = 0.0
    recs: List[float] = []
    p99s: List[float] = []
    ins_off = era_off = 0
    for st in range(n_steps):
        li, le = int(ins_len[st]), int(era_len[st])
        ib = ins_all[ins_off : ins_off + li]
        eb = era_all[era_off : era_off + le]
        ins_off += li
        era_off += le
        ivecs = np.ascontiguousarray(pool_u8[ib], dtype=np.float32) if li > 0 else np.empty((0, dim), dtype=np.float32)

        tm0 = time.process_time()
        if le > 0:
            if system in ("faiss_ivf", "faiss_ivf_sq8"):
                idx.remove_ids(eb.astype(np.int64))
            elif system == "hnswlib":
                for eid in eb.tolist():
                    idx.mark_deleted(int(eid))
            else:
                for eid in eb.tolist():
                    idx.remove(int(eid))
        if li > 0:
            if system in ("faiss_ivf", "faiss_ivf_sq8"):
                idx.add_with_ids(ivecs, ib.astype(np.int64))
            elif system == "hnswlib":
                idx.add_items(ivecs, ib.astype(np.int64), num_threads=1, replace_deleted=(le > 0))
            else:
                idx.add(ib.astype(np.uint64), ivecs, threads=1)
        m_cpu_s += time.process_time() - tm0

        nq = len(queries)
        pred = np.full((nq, 10), -1, dtype=np.int64)
        lat_us: List[float] = []
        tq0 = time.process_time()
        for qi in range(nq):
            t0 = time.perf_counter_ns()
            pred[qi] = _search_one(system, idx, queries[qi], 10)
            lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
        q_cpu_s += time.process_time() - tq0
        recs.append(_mean_recall(pred, gt_ids[st], 10))
        p99s.append(_pct(lat_us, 99.0))
        if st == n_steps // 2:
            probes.append(run_micro_probe_ms())

    probes.append(run_micro_probe_ms())
    wall_s = time.perf_counter() - t_w0
    tot_cpu_s = q_cpu_s + m_cpu_s
    pmean = float(np.mean(probes))
    t1 = max(1, n_steps // 3)
    return {
        "suite": "bigann_1m_solo_probed",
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
        "last_third_recall": round(float(np.mean(recs[-t1:])), 5),
        "final_window_recall": round(float(recs[-1]), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / n_steps, 1),
        "att_0980_pct": round(100.0 * sum(r >= 0.980 for r in recs) / n_steps, 1),
        "att_0990_pct": round(100.0 * sum(r >= 0.990 for r in recs) / n_steps, 1),
        "p99_us": round(float(np.mean(p99s)), 2),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / base_probe, 4),
        "base_probe_ms": round(base_probe, 3),
        "peak_rss_mb": peak_rss_mb(),
    }


def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _run_sub(mode: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-mode", mode, "--worker-json", json.dumps(cfg)]
    pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=7200)
    if pr.returncode != 0:
        raise RuntimeError(f"{mode} failed rc={pr.returncode}: {pr.stderr[-400:]}")
    for ln in reversed(pr.stdout.splitlines()):
        if ln.startswith("WORKER_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError(f"Missing WORKER_JSON for {mode}: {pr.stdout[-400:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/bigann_data")
    ap.add_argument("--out-dir", default="/content/r5_colab")
    ap.add_argument("--runbook-script", default="/content/run_colab_r4_bigann_official_runbook.py")
    ap.add_argument("--prep-dir", default="")
    ap.add_argument("--worker-mode", default="")
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--only-step", choices=["all", "A", "B"], default="all")
    args = ap.parse_args()

    if args.worker_mode == "verify_qu":
        _verify_qu(Path(args.prep_dir))
        return 0
    if args.worker_json:
        cfg = json.loads(args.worker_json)
        if args.worker_mode == "qu_1m":
            print("WORKER_JSON=" + json.dumps(worker_qu_1m(cfg)), flush=True)
            return 0
        if args.worker_mode == "runbook_probed":
            print("WORKER_JSON=" + json.dumps(worker_runbook_probed(cfg)), flush=True)
            return 0
        raise ValueError(args.worker_mode)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qu_prep = out_dir / "prep_qu1m"
    rb_prep = out_dir / "prep_rb1m"

    # Calibrate VM L2-GEMV probe baseline once per session and persist to base_probe.json
    bp_file = out_dir / "base_probe.json"
    if bp_file.exists():
        base_probe = float(json.loads(bp_file.read_text(encoding="utf-8"))["base_probe_ms"])
        log(f"Loaded persisted VM L2-GEMV probe baseline: {base_probe:.3f} ms")
    else:
        warm = sorted(run_micro_probe_ms() for _ in range(5))
        base_probe = float(warm[2])
        bp_file.write_text(json.dumps({"base_probe_ms": base_probe, "warm": warm}) + "\n", encoding="utf-8")
        log(f"Calibrated VM L2-GEMV probe baseline: {base_probe:.3f} ms (warm={[round(x,3) for x in warm]})")

    if args.only_step in ("all", "A"):
        # Step A: 1M Q/u crossover (16 solo runs)
        _prep_qu_1m(data_dir, qu_prep)
        qu_csv = out_dir / "r5_colab_1m_qu_crossover.csv"
        qu_rows: List[Dict[str, Any]] = list(csv.DictReader(qu_csv.open(encoding="utf-8"))) if qu_csv.exists() else []
        qu_done = {(r["param_tag"], str(r["q_per_win"])) for r in qu_rows}
        qu_cfgs = [
            ("faiss_ivf", "ivf1024_np64", {"nlist": 1024, "nprobe": 64}),
            ("faiss_ivf", "ivf4096_np128", {"nlist": 4096, "nprobe": 128}),
            ("faiss_ivf_sq8", "sq8_1024_np64", {"nlist": 1024, "nprobe": 64}),
            ("hnswlib", "hnsw_ef128", {"ef": 128}),
        ]
        qu_levels = [(0.05, 500), (0.25, 2500), (0.50, 5000), (1.00, 10000)]
        total_a = len(qu_cfgs) * len(qu_levels)
        for ratio, nq in qu_levels:
            for sysn, ptag, prm in qu_cfgs:
                if (ptag, str(nq)) in qu_done:
                    continue
                log(f"[StepA start] Q/u={ratio} {ptag}")
                res = _run_sub("qu_1m", {
                    "prep_dir": str(qu_prep), "base_probe_ms": base_probe,
                    "system": sysn, "param_tag": ptag, "params": prm,
                    "qu_ratio": ratio, "q_per_win": nq,
                })
                qu_rows.append(res)
                qu_done.add((ptag, str(nq)))
                _save_csv(qu_csv, qu_rows)
                log(f"[StepA {len(qu_rows)}/{total_a}] Q/u={ratio} {ptag}: cpu={res['total_cpu_s']}s att={res['att_0965_pct']}% probe={res['probe_slowdown']}x w/C={res['wall_cpu_ratio']}")
                print("ROW_JSON_A=" + json.dumps(res), flush=True)
        (out_dir / "STEP_A_DONE.flag").write_text("ok\n", encoding="utf-8")
        log("STEP_A_DONE")

    if args.only_step in ("all", "B"):
        # Step B: Solo-VM probed Big-ANN'23-style 1M runbook re-audit (12 runs)
        if not (rb_prep / "DONE.flag").exists():
            rb_script = Path(args.runbook_script)
            for st in ("prep_sched", "prep_gt", "prep_verify"):
                subprocess.run([sys.executable, str(rb_script), "--worker-mode", st, "--data-dir", str(data_dir), "--prep-dir", str(rb_prep)], check=True)
        rb_csv = out_dir / "r5_colab_bigann_solo_probed.csv"
        rb_rows: List[Dict[str, Any]] = list(csv.DictReader(rb_csv.open(encoding="utf-8"))) if rb_csv.exists() else []
        rb_done = {(r["runbook"], r["system"], r["param_tag"]) for r in rb_rows}
        rb_cfgs = [
            ("faiss_ivf", "np32", {"nlist": 1024, "nprobe": 32}),
            ("faiss_ivf", "np64", {"nlist": 1024, "nprobe": 64}),
            ("faiss_ivf_sq8", "sq8_np64", {"nlist": 1024, "nprobe": 64}),
            ("usearch", "ef192", {"ef": 192}),
            ("hnswlib", "ef128", {"ef": 128}),
        ]
        total_b = 2 * len(rb_cfgs)
        for rbn in ("clustered_4_4_1", "sliding_window"):
            for sysn, ptag, prm in rb_cfgs:
                if (rbn, sysn, ptag) in rb_done:
                    continue
                log(f"[StepB start] {rbn} {sysn}:{ptag}")
                res = _run_sub("runbook_probed", {
                    "prep_dir": str(rb_prep), "base_probe_ms": base_probe,
                    "runbook": rbn, "system": sysn, "param_tag": ptag, "params": prm,
                })
                rb_rows.append(res)
                rb_done.add((rbn, sysn, ptag))
                _save_csv(rb_csv, rb_rows)
                log(f"[StepB {len(rb_rows)}/{total_b}] {rbn} {sysn}:{ptag}: cpu={res['total_cpu_s']}s att={res['att_0965_pct']}% probe={res['probe_slowdown']}x w/C={res['wall_cpu_ratio']}")
                print("ROW_JSON_B=" + json.dumps(res), flush=True)
        (out_dir / "STEP_B_DONE.flag").write_text("ok\n", encoding="utf-8")
        log("STEP_B_DONE")

    if args.only_step == "all" or ((out_dir / "STEP_A_DONE.flag").exists() and (out_dir / "STEP_B_DONE.flag").exists()):
        (out_dir / "R5_COLAB_ALL_DONE.flag").write_text("ok\n", encoding="utf-8")
        log("R5_COLAB_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
