#!/usr/bin/env python3
"""Prepare BigANN-10M (1M/2M/5M/10M) Dynamic Drift/CRUD Workloads & R=16 Partition Traces with RTX 4090 D Exact GPU GT."""
from __future__ import annotations

import argparse
import os
import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_u8_bin(path: Path) -> Tuple[np.memmap, int, int]:
    n, d = struct.unpack("<II", path.open("rb").read(8))
    arr = np.memmap(path, dtype=np.uint8, mode="r", offset=8, shape=(n, d))
    return arr, int(n), int(d)


def read_u32_bin(path: Path) -> Tuple[np.memmap, int, int]:
    n, d = struct.unpack("<II", path.open("rb").read(8))
    arr = np.memmap(path, dtype=np.uint32, mode="r", offset=8, shape=(n, d))
    return arr, int(n), int(d)


@torch.no_grad()
def gpu_exact_topk_l2(
    q_u8: np.ndarray,
    live_ids: np.ndarray,
    live_src: np.ndarray,
    live_rows: np.ndarray,
    base_mm: np.memmap,
    ins_mm: np.memmap,
    k: int = 10,
    chunk_size: int = 1_000_000,
    device: str = "cuda",
) -> np.ndarray:
    """Compute exact L2 Top-k IDs for q_u8 against currently live (src, row) vectors on GPU (FP32, no TF32)."""
    nq = len(q_u8)
    q_t = torch.from_numpy(np.ascontiguousarray(q_u8)).to(device=device, dtype=torch.float32)
    q_norm2 = (q_t * q_t).sum(dim=1, keepdim=True)  # [nq, 1]

    best_dists = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
    best_ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)

    n_live = len(live_ids)
    for start in range(0, n_live, chunk_size):
        end = min(n_live, start + chunk_size)
        s_chunk = live_src[start:end]
        r_chunk = live_rows[start:end]
        id_chunk = live_ids[start:end]

        if bool(np.all(s_chunk == 0)):
            xb_np = np.asarray(base_mm[r_chunk], dtype=np.uint8)
        elif bool(np.all(s_chunk == 1)):
            xb_np = np.asarray(ins_mm[r_chunk], dtype=np.uint8)
        else:
            xb_np = np.empty((end - start, q_u8.shape[1]), dtype=np.uint8)
            m0 = s_chunk == 0
            if np.any(m0):
                xb_np[m0] = base_mm[r_chunk[m0]]
            m1 = ~m0
            if np.any(m1):
                xb_np[m1] = ins_mm[r_chunk[m1]]

        xb_t = torch.from_numpy(np.ascontiguousarray(xb_np)).to(device=device, dtype=torch.float32)
        b_norm2 = (xb_t * xb_t).sum(dim=1).unsqueeze(0)  # [1, C]
        dists = q_norm2 + b_norm2 - 2.0 * (q_t @ xb_t.T)

        top_d, top_loc = torch.topk(dists, k=min(k, end - start), dim=1, largest=False)
        id_t = torch.from_numpy(np.ascontiguousarray(id_chunk)).to(device=device, dtype=torch.int64)
        top_id = id_t[top_loc]

        cand_d = torch.cat([best_dists, top_d], dim=1)
        cand_i = torch.cat([best_ids, top_id], dim=1)
        best_dists, sel = torch.topk(cand_d, k=k, dim=1, largest=False)
        best_ids = torch.gather(cand_i, 1, sel)

    return best_ids.cpu().numpy().astype(np.uint64)


def verify_bigann_layout(base_mm: np.memmap, query_mm: np.memmap, gt_mm: np.memmap, out_dir: Path) -> float:
    log("Verifying BigANN base_11m[:10M] vs gt_10m.bin on RTX 4090 D (first 200 queries, Top-10)...")
    n_chk = 200
    k = 10
    live_ids = np.arange(10_000_000, dtype=np.int64)
    live_src = np.zeros(10_000_000, dtype=np.uint8)
    live_rows = np.arange(10_000_000, dtype=np.uint32)
    q_sub = np.asarray(query_mm[:n_chk], dtype=np.uint8)
    pred = gpu_exact_topk_l2(q_sub, live_ids, live_src, live_rows, base_mm, base_mm, k=k, chunk_size=1_000_000)
    gt_ref = np.asarray(gt_mm[:n_chk, :k], dtype=np.int64)
    hits = 0
    for i in range(n_chk):
        hits += len(set(pred[i].tolist()) & set(gt_ref[i].tolist()))
    overlap_pct = 100.0 * hits / float(n_chk * k)
    log(f"Sanity verification Top-10 overlap vs gt_10m.bin: {overlap_pct:.4f}% ({hits}/{n_chk*k})")
    (out_dir / "sanity_gt10m.json").write_text(
        json.dumps({"n_queries": n_chk, "k": k, "hits": hits, "overlap_pct": overlap_pct}, indent=2),
        encoding="utf-8",
    )
    if overlap_pct < 99.9:
        raise RuntimeError(f"BigANN layout check failed: {overlap_pct:.2f}% < 99.9%")
    return overlap_pct


def write_workload_files(
    wl_dir: Path,
    dim: int,
    n_win: int,
    nq_per_win: int,
    k: int,
    init_ids: np.ndarray,
    init_src: np.ndarray,
    init_rows: np.ndarray,
    ev_win: np.ndarray,
    ev_type: np.ndarray,
    ev_id: np.ndarray,
    ev_src: np.ndarray,
    ev_row: np.ndarray,
    q_rows: np.ndarray,
    gt_ids: np.ndarray,
) -> None:
    wl_dir.mkdir(parents=True, exist_ok=True)

    init_dtype = np.dtype([("id", "<u8"), ("src", "u1"), ("row", "<u4")], align=False)
    init_rec = np.empty(len(init_ids), dtype=init_dtype)
    init_rec["id"] = init_ids.astype(np.uint64)
    init_rec["src"] = init_src.astype(np.uint8)
    init_rec["row"] = init_rows.astype(np.uint32)
    with (wl_dir / "init.bin").open("wb") as f:
        f.write(b"BGNTINIT")
        f.write(struct.pack("<QII", len(init_rec), dim, 0))
        init_rec.tofile(f)

    ev_dtype = np.dtype(
        [("window", "<u4"), ("type", "u1"), ("id", "<u8"), ("src", "u1"), ("row", "<u4")], align=False
    )
    ev_rec = np.empty(len(ev_id), dtype=ev_dtype)
    ev_rec["window"] = ev_win.astype(np.uint32)
    ev_rec["type"] = ev_type.astype(np.uint8)
    ev_rec["id"] = ev_id.astype(np.uint64)
    ev_rec["src"] = ev_src.astype(np.uint8)
    ev_rec["row"] = ev_row.astype(np.uint32)
    with (wl_dir / "events.bin").open("wb") as f:
        f.write(b"BGNTEVNT")
        f.write(struct.pack("<IIII", len(ev_rec), n_win, nq_per_win, k))
        ev_rec.tofile(f)

    with (wl_dir / "gt.bin").open("wb") as f:
        f.write(b"BGNTGT10")
        f.write(struct.pack("<IIII", n_win, nq_per_win, k, 0))
        np.ascontiguousarray(q_rows, dtype="<u4").tofile(f)
        np.ascontiguousarray(gt_ids, dtype="<u8").tofile(f)


def build_dynamic_workloads(
    base_mm: np.memmap,
    ins_mm: np.memmap,
    query_mm: np.memmap,
    dim: int,
    out_root: Path,
) -> None:
    rng = np.random.default_rng(20261127)
    n_win = 10
    nq_per_win = 500
    k = 10
    scales = [
        ("1m", 1_000_000),
        ("2m", 2_000_000),
        ("5m", 5_000_000),
        ("10m", 10_000_000),
    ]

    for tag, n_total in scales:
        n_init = int(round(0.9 * n_total))
        step_ins = (n_total - n_init) // n_win  # 1% of n_total per window -> +10% growth total

        # Drift workload
        wl_name = f"bigann_{tag}_drift"
        log(f"Building {wl_name}: n_init={n_init}, step_ins={step_ins} x {n_win}w -> final={n_init + step_ins * n_win}")
        init_ids = np.arange(n_init, dtype=np.uint64)
        init_src = np.zeros(n_init, dtype=np.uint8)
        init_rows = np.arange(n_init, dtype=np.uint32)

        ev_w, ev_t, ev_i, ev_s, ev_r = [], [], [], [], []
        live_ids = init_ids.copy()
        live_src = init_src.copy()
        live_rows = init_rows.copy()
        q_rows_all = np.arange(n_win * nq_per_win, dtype=np.uint32)
        gt_all = np.empty((n_win * nq_per_win, k), dtype=np.uint64)

        next_id = n_init
        # Use dedicated insert_vectors.bin for <=1M inserts, or base_11m tail + insert_vectors cleanly
        for w in range(n_win):
            ins_ids = np.arange(next_id, next_id + step_ins, dtype=np.uint64)
            ins_src = np.ones(step_ins, dtype=np.uint8)
            ins_rows = np.arange(w * step_ins, (w + 1) * step_ins, dtype=np.uint32)
            next_id += step_ins

            ev_w.append(np.full(step_ins, w, dtype=np.uint32))
            ev_t.append(np.full(step_ins, 0, dtype=np.uint8))
            ev_i.append(ins_ids)
            ev_s.append(ins_src)
            ev_r.append(ins_rows)

            live_ids = np.concatenate([live_ids, ins_ids])
            live_src = np.concatenate([live_src, ins_src])
            live_rows = np.concatenate([live_rows, ins_rows])

            qs = q_rows_all[w * nq_per_win : (w + 1) * nq_per_win]
            gt_w = gpu_exact_topk_l2(
                np.asarray(query_mm[qs], dtype=np.uint8),
                live_ids.astype(np.int64),
                live_src,
                live_rows,
                base_mm,
                ins_mm,
                k=k,
            )
            gt_all[w * nq_per_win : (w + 1) * nq_per_win] = gt_w

        write_workload_files(
            out_root / wl_name,
            dim,
            n_win,
            nq_per_win,
            k,
            init_ids,
            init_src,
            init_rows,
            np.concatenate(ev_w),
            np.concatenate(ev_t),
            np.concatenate(ev_i),
            np.concatenate(ev_s),
            np.concatenate(ev_r),
            q_rows_all,
            gt_all,
        )
        log(f"Saved {wl_name} ({len(live_ids)} live at T={n_win}).")

        # CRUD-20% cumulative workload: 1% erase + 1% fresh insert per window over 10w = 20% churn
        wl_crud = f"bigann_{tag}_crud20"
        step_crud = int(round(0.01 * n_total))  # <= 100K at 10M -> 10*100K = 1M insert_vectors exact!
        log(f"Building {wl_crud}: n_init={n_init}, churn={step_crud} erase + {step_crud} insert x {n_win}w (20% total)")
        live_ids_c = init_ids.copy()
        live_src_c = init_src.copy()
        live_rows_c = init_rows.copy()
        ev_w, ev_t, ev_i, ev_s, ev_r = [], [], [], [], []
        gt_crud = np.empty((n_win * nq_per_win, k), dtype=np.uint64)
        next_id = n_init
        # Use offset 5000..10000 for queries on CRUD so drift & crud stay disjoint too
        q_rows_c = np.arange(5000, 5000 + n_win * nq_per_win, dtype=np.uint32)

        for w in range(n_win):
            n_cur = len(live_ids_c)
            del_pos = rng.choice(n_cur, size=step_crud, replace=False)
            del_ids = live_ids_c[del_pos]
            keep_mask = np.ones(n_cur, dtype=bool)
            keep_mask[del_pos] = False
            live_ids_c = live_ids_c[keep_mask]
            live_src_c = live_src_c[keep_mask]
            live_rows_c = live_rows_c[keep_mask]

            ins_ids = np.arange(next_id, next_id + step_crud, dtype=np.uint64)
            ins_src = np.ones(step_crud, dtype=np.uint8)
            ins_rows = np.arange(w * step_crud, (w + 1) * step_crud, dtype=np.uint32)
            next_id += step_crud

            live_ids_c = np.concatenate([live_ids_c, ins_ids])
            live_src_c = np.concatenate([live_src_c, ins_src])
            live_rows_c = np.concatenate([live_rows_c, ins_rows])

            ev_w.append(np.full(step_crud, w, dtype=np.uint32))
            ev_t.append(np.full(step_crud, 2, dtype=np.uint8))  # EV_ERASE = 2
            ev_i.append(del_ids)
            ev_s.append(np.zeros(step_crud, dtype=np.uint8))
            ev_r.append(np.zeros(step_crud, dtype=np.uint32))

            ev_w.append(np.full(step_crud, w, dtype=np.uint32))
            ev_t.append(np.full(step_crud, 0, dtype=np.uint8))  # EV_INSERT = 0
            ev_i.append(ins_ids)
            ev_s.append(ins_src)
            ev_r.append(ins_rows)

            qs = q_rows_c[w * nq_per_win : (w + 1) * nq_per_win]
            gt_w = gpu_exact_topk_l2(
                np.asarray(query_mm[qs], dtype=np.uint8),
                live_ids_c.astype(np.int64),
                live_src_c,
                live_rows_c,
                base_mm,
                ins_mm,
                k=k,
            )
            gt_crud[w * nq_per_win : (w + 1) * nq_per_win] = gt_w

        write_workload_files(
            out_root / wl_crud,
            dim,
            n_win,
            nq_per_win,
            k,
            init_ids,
            init_src,
            init_rows,
            np.concatenate(ev_w),
            np.concatenate(ev_t),
            np.concatenate(ev_i),
            np.concatenate(ev_s),
            np.concatenate(ev_r),
            q_rows_c,
            gt_crud,
        )
        log(f"Saved {wl_crud} ({len(live_ids_c)} live at T={n_win}).")


@torch.no_grad()
def build_partition_headroom_traces(
    base_mm: np.memmap,
    ins_mm: np.memmap,
    query_mm: np.memmap,
    part_dir: Path,
) -> None:
    """Generate R=16 partition traces at 1M, 2M, 5M, 10M scales for Theorem-1 100x Maintenance Headroom Law."""
    part_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    R = 16
    T = 40
    K = 4

    # Train R=16 k-means centroids on 200K BigANN sample on RTX 4090 D
    rng = np.random.default_rng(77)
    idx_samp = np.sort(rng.choice(10_000_000, size=200_000, replace=False))
    x_samp = torch.from_numpy(np.asarray(base_mm[idx_samp], dtype=np.uint8)).to(device=device, dtype=torch.float32)
    cent = x_samp[:R].clone()
    for _ in range(20):
        c_n2 = (cent * cent).sum(dim=1).unsqueeze(0)
        d = (x_samp * x_samp).sum(dim=1, keepdim=True) + c_n2 - 2.0 * (x_samp @ cent.T)
        lbl = torch.argmin(d, dim=1)
        for r in range(R):
            m = lbl == r
            if m.any():
                cent[r] = x_samp[m].mean(dim=0)

    def assign_shards(u8_arr: np.ndarray, bs: int = 250_000) -> np.ndarray:
        c_n2 = (cent * cent).sum(dim=1).unsqueeze(0)
        out = []
        for s in range(0, len(u8_arr), bs):
            xb = torch.from_numpy(np.ascontiguousarray(u8_arr[s : s + bs])).to(device=device, dtype=torch.float32)
            d = (xb * xb).sum(dim=1, keepdim=True) + c_n2 - 2.0 * (xb @ cent.T)
            out.append(torch.argmin(d, dim=1).cpu().numpy())
        return np.concatenate(out)

    # Pre-assign 1M queries & 1M insert_vectors + init distribution
    ins_shards = assign_shards(np.asarray(ins_mm, dtype=np.uint8))
    q_shards_base = assign_shards(np.asarray(query_mm, dtype=np.uint8))
    base_probs = np.bincount(assign_shards(np.asarray(base_mm[:1_000_000], dtype=np.uint8)), minlength=R).astype(float)
    base_probs /= base_probs.sum()

    order_shards = sorted(range(R), key=lambda r: -int((q_shards_base == r).sum()))
    trace_paths: List[str] = []

    for scale_label, n_base in [("1M", 1_000_000), ("2M", 2_000_000), ("5M", 5_000_000), ("10M", 10_000_000)]:
        # Match sift1m_n12 physical regime: 2% delta growth over T=40 windows, Q=2500 queries/win, shifting across abrupt/hotspot/gradual
        n_ins_win = max(1, int(round(0.02 * n_base / T)))
        init_counts = np.round(base_probs * n_base).astype(int)
        for shape in ("abrupt", "hotspot", "gradual"):
            for seed_i in range(3):
                srng = np.random.default_rng(1000 * len(scale_label) + seed_i * 17 + (hash(shape) & 0xFFFF))
                Q = np.zeros((T, R), dtype=np.float64)
                D = np.zeros((T, R), dtype=np.float64)
                h0 = order_shards[(seed_i * 2) % R]
                h1 = order_shards[(seed_i * 2 + 1) % R]
                h2 = order_shards[(seed_i * 2 + 2) % R]
                ins_p = np.bincount(ins_shards, minlength=R).astype(float)
                ins_p /= ins_p.sum()
                # Inject hotspot bias matching shifting semantic workloads
                ins_biased = 0.35 * ins_p
                ins_biased[h0] += 0.35
                ins_biased[h1] += 0.30
                ins_biased /= ins_biased.sum()

                for t in range(T):
                    # Query weights
                    qw = np.full(R, 0.25 / R)
                    if shape == "abrupt":
                        tgt = h0 if t < 20 else h1
                        qw[tgt] += 0.75
                    elif shape == "hotspot":
                        tgt = (h0, h1)[(t // 8) % 2]
                        qw[tgt] += 0.55
                        qw[h2] += 0.20
                    else:
                        alpha = t / float(max(1, T - 1))
                        qw[h0] += 0.75 * (1.0 - alpha)
                        qw[h1] += 0.75 * alpha
                    qw /= qw.sum()
                    Q[t] = srng.multinomial(2500, qw).astype(np.float64)
                    # Delta arrivals: skewed toward active partitions so lazy delta accumulation creates real scan amplification
                    dw = 0.5 * ins_biased + 0.5 * qw
                    dw /= dw.sum()
                    D[t] = srng.multinomial(n_ins_win, dw).astype(np.float64)

                # Maintenance cost per compaction proportional to partition size (scaled to ops matching QBAM model)
                comp_ops = np.maximum(1.0, init_counts.astype(np.float64))
                obj = {
                    "scale": scale_label,
                    "n_base": n_base,
                    "shape": shape,
                    "seed": seed_i,
                    "R": R,
                    "T": T,
                    "K": K,
                    "compaction_ops_per_shard": comp_ops.tolist(),
                    "Q": Q.tolist(),
                    "D": D.tolist(),
                }
                fp = part_dir / f"bigann_{scale_label}_{shape}_s{seed_i}.json"
                fp.write_text(json.dumps(obj), encoding="utf-8")
                trace_paths.append(fp.name)
    log(f"Generated {len(trace_paths)} R={R} partition traces across 1M/2M/5M/10M at {part_dir}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=Path(os.environ.get("DYNVECAUDIT_BIGANN_SRC", "./data/sift10m")))
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("DYNVECAUDIT_BIGANN_WL", "./data/bigann_workloads")))
    ap.add_argument("--skip-sanity", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for BigANN exact Top-10 L2 GT computation")
    log(f"Using GPU: {torch.cuda.get_device_name(0)}")

    base_mm, nb, db = read_u8_bin(args.src_dir / "base_11m.bin")
    ins_mm, ni, di = read_u8_bin(args.src_dir / "insert_vectors.bin")
    query_mm, nq, dq = read_u8_bin(args.src_dir / "query.bin")
    gt_mm, ng, kg = read_u32_bin(args.src_dir / "gt_10m.bin")
    log(f"Loaded BigANN memmaps: base=({nb},{db}), insert=({ni},{di}), query=({nq},{dq}), gt_10m=({ng},{kg})")
    assert db == di == dq == 128

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_sanity:
        verify_bigann_layout(base_mm, query_mm, gt_mm, args.out_dir)

    build_dynamic_workloads(base_mm, ins_mm, query_mm, db, args.out_dir)
    build_partition_headroom_traces(base_mm, ins_mm, query_mm, args.out_dir / "partition_traces")
    log("ALL Stage 2 BigANN-10M GPU GT & partition traces ready.")


if __name__ == "__main__":
    main()
