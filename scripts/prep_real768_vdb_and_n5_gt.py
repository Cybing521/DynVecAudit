#!/usr/bin/env python3
"""GPU Prep for Bare-Metal VectorDB CRUD-30% & n=5 Real-768d Slices:
Builds from real10m_768/base.f32 (all-mpnet-base-v2 768-d):
  1. vdb_real768_80k_crud30.npz : 40K init + 10w x (4K ins + 1.2K erase = 30% CRUD), 300 queries/win
  2. real768_n5_slice_{0..4}.npz : n=5 disjoint slices (offsets 0, 1.8M, 3.6M, 5.4M, 7.2M),
                                   40K init + 10w x 4K ins, 500 queries/win each
Every GT file is float64 spot-verified on windows 0 and n_win-1.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

SRC_F32 = Path(os.environ.get("DYNVECAUDIT_REAL768_SRC", "./data/real10m_768/base.f32"))
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_VDB_WL", "./data/vdb_workloads"))
DIM = 768
K = 10


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def build_slice(
    base_mm: np.memmap,
    offset: int,
    n_init: int,
    n_win: int,
    ins_pw: int,
    era_pw: int,
    q_pw: int,
    seed: int,
    out_npz: Path,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_stream = n_init + n_win * ins_pw
    n_q_tot = n_win * q_pw
    pool_gidx = np.arange(offset, offset + n_stream, dtype=np.int64)
    q_gidx = np.arange(offset + n_stream, offset + n_stream + n_q_tot, dtype=np.int64)
    rng.shuffle(q_gidx)

    pool = np.ascontiguousarray(base_mm[pool_gidx], dtype=np.float32)
    queries = np.ascontiguousarray(base_mm[q_gidx], dtype=np.float32)

    dev = torch.device("cuda")
    pt = torch.from_numpy(pool).to(device=dev, dtype=torch.float32)
    qt = torch.from_numpy(queries).to(device=dev, dtype=torch.float32)
    pn2 = (pt * pt).sum(dim=1)
    qn2 = (qt * qt).sum(dim=1)

    init_ids = np.arange(n_init, dtype=np.int64)
    live_mask = np.zeros(n_stream, dtype=bool)
    live_mask[init_ids] = True
    cur = n_init
    win_ins: List[np.ndarray] = []
    win_era: List[np.ndarray] = []
    gt_ids = np.empty((n_win, q_pw, K), dtype=np.int64)

    t0 = time.perf_counter()
    for w in range(n_win):
        if era_pw > 0:
            live_now = np.flatnonzero(live_mask)
            era = rng.choice(live_now, size=min(era_pw, len(live_now)), replace=False).astype(np.int64)
            live_mask[era] = False
        else:
            era = np.empty(0, dtype=np.int64)
        ins = np.arange(cur, cur + ins_pw, dtype=np.int64)
        cur += ins_pw
        live_mask[ins] = True
        win_ins.append(ins)
        win_era.append(era)

        live_now = np.flatnonzero(live_mask)
        lt = torch.from_numpy(live_now).to(device=dev, dtype=torch.long)
        qs = slice(w * q_pw, (w + 1) * q_pw)
        qw = qt[qs]
        qwn = qn2[qs].unsqueeze(1)
        sub = pt.index_select(0, lt)
        d = (qwn + pn2.index_select(0, lt).unsqueeze(0) - 2.0 * (qw @ sub.T)).clamp_min_(0.0)
        _, pos = torch.topk(d, k=K, dim=1, largest=False)
        gt_ids[w] = lt[pos].cpu().numpy()

        if w in (0, n_win - 1):
            live64 = pool[live_now].astype(np.float64)
            hits = 0
            for qi in range(8):
                qv = queries[w * q_pw + qi].astype(np.float64)
                d64 = ((live64 - qv[None, :]) ** 2).sum(axis=1)
                top10 = set(live_now[np.argpartition(d64, K)[:K]].tolist())
                hits += len(top10 & set(gt_ids[w, qi].tolist()))
            if hits / 80.0 < 0.999:
                raise RuntimeError(f"float64 verify failed on {out_npz.name} w={w}: {hits/80.0}")

    del pt, qt, pn2, qn2
    torch.cuda.empty_cache()

    np.savez(
        out_npz,
        pool_global_idx=pool_gidx,
        queries=queries,
        init_ids=init_ids,
        win_inserts=np.stack(win_ins, axis=0),
        win_erases=np.stack(win_era, axis=0) if era_pw > 0 else np.empty((n_win, 0), dtype=np.int64),
        gt_ids=gt_ids,
    )
    return {
        "file": out_npz.name,
        "offset": offset,
        "final_live": int(live_mask.sum()),
        "prep_s": round(time.perf_counter() - t0, 2),
        "size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_mm = np.memmap(SRC_F32, dtype=np.float32, mode="r", shape=(10_000_000, DIM))
    log(f"Loaded {SRC_F32} (CUDA={torch.cuda.is_available()})")

    man: List[Dict[str, Any]] = []
    # 1. VectorDB CRUD-30% slice at offset 8_800_000 (disjoint from all B1 slices!)
    p_vdb = OUT_DIR / "vdb_real768_80k_crud30.npz"
    if not p_vdb.exists():
        info = build_slice(base_mm, 8_800_000, 40_000, 10, 4_000, 1_200, 300, 777, p_vdb)
        man.append(info)
        log(f"  DONE {info['file']}: {info['prep_s']}s size={info['size_mb']}MB")

    # 2. n=5 disjoint slices (offsets 0, 1.8M, 3.6M, 5.4M, 7.2M)
    for s_idx, off in enumerate([0, 1_800_000, 3_600_000, 5_400_000, 7_200_000]):
        p_sl = OUT_DIR / f"real768_n5_slice_{s_idx}.npz"
        if not p_sl.exists():
            info = build_slice(base_mm, off, 40_000, 10, 4_000, 0, 500, 800 + s_idx, p_sl)
            man.append(info)
            log(f"  DONE {info['file']}: {info['prep_s']}s size={info['size_mb']}MB")

    (OUT_DIR / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "VDB_PREP_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("VDB_PREP_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
