#!/usr/bin/env python3
"""GPU Prep: Build n=3 disjoint real 768-d Wikipedia (all-mpnet-base-v2)
workloads at 140K, 500K, and 1M scales (insert-drift + CRUD-20%) with exact RTX 4090 D Top-10 GT.

Disk-frugal layout: stores compact int32 index pointers into existing
real10m_768/base.f32 (29 GB) plus sampled query vectors (FP32)
and GPU-verified exact Top-10 GT IDs + float64 spot-check verification (< 120 MB total).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

SRC_DIR = Path(os.environ.get("DYNVECAUDIT_REAL768_DIR", "./data/real10m_768"))
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_REAL768_WL", "./data/real768_workloads"))
DIM = 768
K = 10


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def compute_gpu_gt_and_verify(
    base_mm: np.memmap,
    seed_offset: int,
    n_pool: int,
    n_init: int,
    n_win: int,
    ins_pw: int,
    era_pw: int,
    q_pw: int,
    seed_id: int,
    out_npz: Path,
) -> Dict[str, Any]:
    """Create one realistic semantic drift + optional CRUD workload slice and exact GPU GT."""
    rng = np.random.default_rng(10_000 + seed_id * 101 + n_init)

    # Disjoint slice of base.f32 per seed:
    # We use contiguous blocks to preserve natural topical locality shifts in Wikipedia,
    # while carving out queries from the stream distribution (every window samples queries
    # concentrated around the newly arriving topical block + persistent background).
    slice_end = seed_offset + n_pool
    assert slice_end <= 10_000_000, f"Slice overflow: {slice_end}"

    # Reserve total_q = n_win * q_pw rows from the tail of this slice as queries
    total_q = n_win * q_pw
    pool_cap = n_pool - total_q
    pool_global_idx = np.arange(seed_offset, seed_offset + pool_cap, dtype=np.int64)
    q_global_idx = np.arange(seed_offset + pool_cap, seed_offset + n_pool, dtype=np.int64)
    rng.shuffle(q_global_idx)

    assert n_init + n_win * ins_pw <= pool_cap, "Insufficient pool vectors for init + inserts"
    init_local_ids = np.arange(0, n_init, dtype=np.int64)

    win_ins: List[np.ndarray] = []
    win_era: List[np.ndarray] = []
    live_list = init_local_ids.tolist()
    live_set = set(live_list)
    cursor = n_init

    # Load entire pool slice (~3 GB at 1M? Wait: 1M * 768 * 4B = 3.07 GB; fits easily in 24GB 4090D & 413GB RAM)
    vecs_pool = np.ascontiguousarray(base_mm[pool_global_idx], dtype=np.float32)
    vecs_q = np.ascontiguousarray(base_mm[q_global_idx], dtype=np.float32)

    device = torch.device("cuda")
    pool_t = torch.from_numpy(vecs_pool).to(device=device, dtype=torch.float32)
    q_t = torch.from_numpy(vecs_q).to(device=device, dtype=torch.float32)

    # Note: vectors in real10m_768 are already unit-normed; compute exact L2^2 = ||a||^2 + ||b||^2 - 2 a.b
    pool_norm2 = (pool_t * pool_t).sum(dim=1)
    q_norm2 = (q_t * q_t).sum(dim=1)

    gt_ids = np.empty((n_win, q_pw, K), dtype=np.int64)
    live_mask = np.zeros(pool_cap, dtype=bool)
    live_mask[init_local_ids] = True

    t0 = time.perf_counter()
    for w in range(n_win):
        if era_pw > 0:
            live_now = np.flatnonzero(live_mask)
            era_idx = rng.choice(live_now, size=min(era_pw, len(live_now)), replace=False).astype(np.int64)
            live_mask[era_idx] = False
        else:
            era_idx = np.empty(0, dtype=np.int64)

        ins_idx = np.arange(cursor, cursor + ins_pw, dtype=np.int64)
        cursor += ins_pw
        live_mask[ins_idx] = True
        win_ins.append(ins_idx)
        win_era.append(era_idx)

        live_now = np.flatnonzero(live_mask)
        live_t = torch.from_numpy(live_now).to(device=device, dtype=torch.long)

        qs = slice(w * q_pw, (w + 1) * q_pw)
        qw_t = q_t[qs]
        qwn = q_norm2[qs].unsqueeze(1)

        # Compute exact L2^2 in chunks to keep VRAM < 8 GB
        chunk = 250_000
        best_d = None
        best_id = None
        for cs in range(0, len(live_now), chunk):
            c_t = live_t[cs : cs + chunk]
            b_sub = pool_t.index_select(0, c_t)
            bn = pool_norm2.index_select(0, c_t).unsqueeze(0)
            dist = (qwn + bn - 2.0 * (qw_t @ b_sub.T)).clamp_min_(0.0)
            vals, pos = torch.topk(dist, k=K, dim=1, largest=False)
            cand_ids = c_t[pos]
            if best_d is None:
                best_d, best_id = vals, cand_ids
            else:
                md = torch.cat([best_d, vals], dim=1)
                mi = torch.cat([best_id, cand_ids], dim=1)
                best_d, mp = torch.topk(md, k=K, dim=1, largest=False)
                best_id = torch.gather(mi, 1, mp)

        gt_ids[w] = best_id.cpu().numpy()

        # Float64 exactness spot check on first & last windows
        if w in (0, n_win - 1):
            live_64 = vecs_pool[live_now].astype(np.float64)
            hits = 0
            nchk = 8
            for qi in range(nchk):
                qv = vecs_q[w * q_pw + qi].astype(np.float64)
                d64 = ((live_64 - qv[None, :]) ** 2).sum(axis=1)
                top10 = set(live_now[np.argpartition(d64, K)[:K]].tolist())
                hits += len(top10 & set(gt_ids[w, qi].tolist()))
            ov = hits / float(nchk * K)
            if ov < 0.999:
                raise RuntimeError(f"Float64 verify failed on {out_npz.name} w={w}: {ov}")

    del pool_t, q_t, pool_norm2, q_norm2
    torch.cuda.empty_cache()

    np.savez(
        out_npz,
        pool_global_idx=pool_global_idx,
        queries=vecs_q,
        init_ids=init_local_ids,
        win_inserts=np.stack(win_ins, axis=0),
        win_erases=np.stack(win_era, axis=0) if era_pw > 0 else np.empty((n_win, 0), dtype=np.int64),
        gt_ids=gt_ids,
    )
    dt = time.perf_counter() - t0
    return {
        "file": out_npz.name,
        "seed_id": seed_id,
        "seed_offset": seed_offset,
        "n_init": n_init,
        "n_win": n_win,
        "ins_pw": ins_pw,
        "era_pw": era_pw,
        "q_pw": q_pw,
        "final_live": int(live_mask.sum()),
        "prep_s": round(dt, 2),
        "size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_mm = np.memmap(SRC_DIR / "base.f32", dtype=np.float32, mode="r", shape=(10_000_000, DIM))
    log(f"Loaded {SRC_DIR / 'base.f32'} (CUDA={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0)})")

    # 3 disjoint seeds at offsets 0, 3_000_000, 6_000_000 across 140K, 500K, 1M (drift + 500K CRUD20)
    # 10 windows x 500 queries = 5,000 queries per workload -> tiny disk footprint (~20 MB/npz)
    specs = []
    for sd, off in [(0, 0), (1, 3_000_000), (2, 6_000_000)]:
        # 140K drift: 60K init + 10 * 8K ins = 140K + 5K queries
        specs.append(("real768_140k_drift", sd, off, 160_000, 60_000, 10, 8_000, 0, 500))
        # 500K drift: 300K init + 10 * 20K ins = 500K + 5K queries
        specs.append(("real768_500k_drift", sd, off + 200_000, 520_000, 300_000, 10, 20_000, 0, 500))
        # 500K CRUD20: 300K init + 10 * 20K ins + 10 * 4K erases (20% churn)
        specs.append(("real768_500k_crud20", sd, off + 800_000, 520_000, 300_000, 10, 20_000, 4_000, 500))
        # 1M drift: 600K init + 10 * 40K ins = 1M + 5K queries (starting at off + 1_400_000, stays within 3M seed band!)
        specs.append(("real768_1m_drift", sd, off + 1_400_000, 1_020_000, 600_000, 10, 40_000, 0, 500))

    manifest: List[Dict[str, Any]] = []
    for name, sd, off, n_pool, n_init, n_win, ins_pw, era_pw, q_pw in specs:
        out_npz = OUT_DIR / f"{name}_s{sd}.npz"
        if out_npz.exists():
            log(f"Skip existing {out_npz.name}")
            continue
        log(f"Computing GPU GT: {out_npz.name} (offset={off}, live_end={n_init + n_win*(ins_pw-era_pw)})...")
        info = compute_gpu_gt_and_verify(base_mm, off, n_pool, n_init, n_win, ins_pw, era_pw, q_pw, sd, out_npz)
        manifest.append(info)
        log(f"  DONE {info['file']}: prep={info['prep_s']}s size={info['size_mb']}MB live={info['final_live']}")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "REAL768_PREP_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("REAL768_PREP_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
