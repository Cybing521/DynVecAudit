#!/usr/bin/env python3
"""R7 Xeon Native In-Place Maintenance Expansion (n=6 CRUD-30 traces x 2 Graph Engines = 60 runs).

Directly addresses Reviewer 2's external-validity and sample-size concern on Table 12b:
  - Expands native in-place graph engines from 1 (hnswlib) -> 2 (hnswlib + USearch),
    giving 3 native engines overall (FAISS-IVF, hnswlib, USearch) across 2 CPU architectures.
  - Expands CRUD-30 sample size from n=3 -> n=6 independent traces (abrupt_s05..07 + hotspot_s05..07),
    enabling exact two-sided Wilcoxon p = 0.03125 < 0.05.
  - Contrasts hnswlib (replace_deleted=True) vs. USearch (uncompacted deletion holes) under
    identical 16-shard native in-place compaction (zero external delta buffer, B=5, J=10, K=4).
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

sys.path.insert(0, os.environ.get("DYNVEC_TOOLS_DIR", "./engines"))
import qbam_io as qio  # noqa: E402

CRUD30_ROOT = Path(os.environ.get("DYNVEC_CRUD30_ROOT", "./data/sift100k_u10_q2500_crud30v2"))
OUT_DIR = Path(os.environ.get("DYNVEC_OUT_DIR", "./results/exp12"))
BASE_PROBE_MS = 17.56
K_BLOCK = 4
BUDGET = 5
TRACES = ("abrupt_s05", "abrupt_s06", "abrupt_s07", "hotspot_s05", "hotspot_s06", "hotspot_s07")
POLICIES = ("noop", "fixed_c2", "past_qmass", "past_qmass_paced", "oracle_paced")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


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


def _assign_shards(vecs: np.ndarray, centroids: np.ndarray, c_norm2: np.ndarray) -> np.ndarray:
    return np.argmin(-2.0 * (vecs @ centroids.T) + c_norm2[None, :], axis=1)


def worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import hnswlib
    import usearch.index as ui

    data_root = Path(cfg["data_root"])
    tr_name = cfg["trace"]
    engine = cfg["engine"]
    policy = cfg["policy"]
    paced = policy.endswith("_paced")
    base_pol = policy[: -len("_paced")] if paced else policy

    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, ih = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(data_root / "traces" / tr_name / "trace.bin")
    gt_ids, _, gh = qio.read_gt(data_root / "traces" / tr_name / "gt.bin")
    dim = int(ph.fields["dim"])
    R = int(ih.fields["R"])
    n_win = int(th.fields["n_windows"])
    k = int(gh.fields["k"])
    centroids = qio.read_centroids(data_root / "centroids.f32", R, dim)
    c_norm2 = np.sum(centroids ** 2, axis=1)

    shard_live: List[Dict[int, int]] = [{} for _ in range(R)]
    for row in init:
        shard_live[int(row["shard"])][int(row["id"])] = int(row["vec_ref"])
    id_to_shard: Dict[int, int] = {int(row["id"]): int(row["shard"]) for row in init}

    win_crud = []
    win_queries = []
    Q = np.zeros((n_win, R), dtype=np.float64)
    dirty_cnt = np.zeros(R, dtype=np.float64)
    for w, crud, qe in qio.window_events(ev, n_win):
        win_crud.append(crud)
        win_queries.append(qe)
        if len(qe):
            qv = pool[qe["vec_ref"].astype(np.int64)]
            top1_q = _assign_shards(qv, centroids, c_norm2)
            for rr in top1_q.tolist():
                Q[w, rr] += 1.0

    shard_idx: List[Any] = [None] * R
    shard_cap: List[int] = [0] * R

    def _build_or_rebuild_shard(r: int) -> None:
        items = list(shard_live[r].items())
        ids_arr = np.array([it[0] for it in items], dtype=np.int64)
        vecs_arr = np.ascontiguousarray(pool[[it[1] for it in items]], dtype=np.float32)
        if engine == "native_hnswlib_crud30":
            idx = hnswlib.Index(space="l2", dim=dim)
            cap = max(len(ids_arr) + 6000, 128)
            idx.init_index(max_elements=cap, ef_construction=100, M=16, allow_replace_deleted=True)
            idx.set_num_threads(1)
            idx.add_items(vecs_arr, ids_arr, num_threads=1)
            idx.set_ef(96)
            shard_idx[r] = idx
            shard_cap[r] = cap
        elif engine == "native_usearch_crud30":
            idx = ui.Index(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=100, expansion_search=96)
            idx.add(ids_arr, vecs_arr, threads=1)
            shard_idx[r] = idx
        else:
            raise ValueError(engine)

    tb0 = time.process_time()
    for r in range(R):
        _build_or_rebuild_shard(r)
    build_cpu_s = time.process_time() - tb0

    probes = [run_micro_probe_ms()]
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    J_blk = n_win // K_BLOCK
    spent = 0
    rr_ptr = 0
    actions = 0
    q_cpu = ins_del_cpu = rebuild_cpu = 0.0
    recs: List[float] = []
    lat_us: List[float] = []
    q_off = 0

    for w in range(n_win):
        j_now = w // K_BLOCK
        cap = BUDGET if not paced else int(np.floor(BUDGET * j_now / max(J_blk - 1, 1)))
        if w > 0 and w % K_BLOCK == 0 and spent < min(BUDGET, cap) and policy != "noop":
            cur_d = dirty_cnt.copy()
            sel = -1
            if base_pol == "fixed_c2":
                if (j_now - 1) % 2 == 0:
                    sel = rr_ptr % R
                    rr_ptr += 1
            elif base_pol == "past_qmass":
                sel = int(np.argmax(Q[w - K_BLOCK : w].sum(axis=0) * cur_d))
            elif base_pol == "oracle":
                sel = int(np.argmax(Q[w : min(w + K_BLOCK, n_win)].sum(axis=0) * cur_d))
            if sel >= 0 and cur_d[sel] > 0:
                tm0 = time.process_time()
                _build_or_rebuild_shard(sel)
                rebuild_cpu += time.process_time() - tm0
                dirty_cnt[sel] = 0.0
                spent += 1
                actions += 1

        crud = win_crud[w]
        tc0 = time.process_time()
        del_m = (crud["type"] == qio.EV_UPDATE) | (crud["type"] == qio.EV_ERASE)
        if np.any(del_m):
            del_by_sh: Dict[int, List[int]] = {}
            for eid in crud["id"][del_m].astype(np.int64).tolist():
                sh = id_to_shard.pop(eid, None)
                if sh is not None and eid in shard_live[sh]:
                    del shard_live[sh][eid]
                    del_by_sh.setdefault(sh, []).append(eid)
                    dirty_cnt[sh] += 1.0
            for sh, eids in del_by_sh.items():
                if engine == "native_hnswlib_crud30":
                    for eid in eids:
                        try:
                            shard_idx[sh].mark_deleted(eid)
                        except Exception:
                            pass
                elif engine == "native_usearch_crud30":
                    shard_idx[sh].remove(np.asarray(eids, dtype=np.int64))

        ins_m = (crud["type"] == qio.EV_INSERT) | (crud["type"] == qio.EV_UPDATE)
        if np.any(ins_m):
            iv = np.ascontiguousarray(pool[crud["vec_ref"][ins_m].astype(np.int64)], dtype=np.float32)
            iids = crud["id"][ins_m].astype(np.int64)
            irefs = crud["vec_ref"][ins_m].astype(np.int64)
            top1 = _assign_shards(iv, centroids, c_norm2)
            for rr in range(R):
                mask = top1 == rr
                if not np.any(mask):
                    continue
                sub_v = np.ascontiguousarray(iv[mask], dtype=np.float32)
                sub_ids = np.ascontiguousarray(iids[mask], dtype=np.int64)
                sub_refs = irefs[mask].tolist()
                for eid, vref in zip(sub_ids.tolist(), sub_refs):
                    shard_live[rr][eid] = vref
                    id_to_shard[eid] = rr
                if engine == "native_hnswlib_crud30":
                    cur_n = shard_idx[rr].get_current_count()
                    if cur_n + len(sub_ids) >= shard_cap[rr]:
                        shard_cap[rr] = cur_n + len(sub_ids) + 4096
                        shard_idx[rr].resize_index(shard_cap[rr])
                    shard_idx[rr].add_items(sub_v, sub_ids, num_threads=1, replace_deleted=True)
                elif engine == "native_usearch_crud30":
                    shard_idx[rr].add(sub_ids, sub_v, threads=1)
                dirty_cnt[rr] += float(len(sub_ids))
        ins_del_cpu += time.process_time() - tc0

        qe = win_queries[w]
        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"].astype(np.int64)], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq
        top4 = np.argpartition(-2.0 * (qvecs @ centroids.T) + c_norm2[None, :], 3, axis=1)[:, :4]
        pred = np.full((nq, k), -1, dtype=np.int64)
        tc0 = time.process_time()
        for qi in range(nq):
            tq0 = time.perf_counter_ns()
            qv = qvecs[qi : qi + 1]
            cands: List[Tuple[float, int]] = []
            for rr in top4[qi].tolist():
                n_live = len(shard_live[rr])
                if n_live == 0:
                    continue
                kk = min(k, n_live)
                if engine == "native_hnswlib_crud30":
                    ii, dd = shard_idx[rr].knn_query(qv, k=kk, num_threads=1)
                    for vid, dst in zip(ii[0].tolist(), dd[0].tolist()):
                        cands.append((float(dst), int(vid)))
                elif engine == "native_usearch_crud30":
                    m = shard_idx[rr].search(qvecs[qi], kk, threads=1)
                    for vid, dst in zip(np.asarray(m.keys).ravel().tolist(), np.asarray(m.distances).ravel().tolist()):
                        cands.append((float(dst), int(vid)))
            cands.sort(key=lambda x: x[0])
            seen = set()
            row_out = []
            for _, vid in cands:
                if vid not in seen:
                    seen.add(vid)
                    row_out.append(vid)
                    if len(row_out) == k:
                        break
            if row_out:
                pred[qi, : len(row_out)] = row_out
            lat_us.append((time.perf_counter_ns() - tq0) / 1000.0)
        q_cpu += time.process_time() - tc0
        recs.append(float(qio.mean_recall_at_k(pred, gt_w, k)))
        if w in (n_win // 2, n_win - 1):
            probes.append(run_micro_probe_ms())

    cpu_s = time.process_time() - t_c0
    wall_s = time.perf_counter() - t_w0
    probe_mean = float(np.mean(probes))
    probe_sd = probe_mean / BASE_PROBE_MS
    wc = wall_s / max(cpu_s, 1e-6)
    return {
        "host": "xeon_8352v",
        "engine": engine,
        "trace": tr_name,
        "policy": policy,
        "actions": actions,
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(q_cpu, 4),
        "ins_del_cpu_s": round(ins_del_cpu, 4),
        "rebuild_cpu_s": round(rebuild_cpu, 4),
        "total_cpu_s": round(cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wc, 4),
        "mean_recall": round(float(np.mean(recs)), 5),
        "min_recall": round(float(np.min(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / len(recs), 1),
        "att_0950_pct": round(100.0 * sum(r >= 0.950 for r in recs) / len(recs), 1),
        "p99_us": round(float(np.percentile(lat_us, 99.0)) if lat_us else 0.0, 2),
        "probe_slowdown": round(probe_sd, 4),
        "gate4_flagged": bool(wc > 1.18 or probe_sd > 1.25),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["native_hnswlib_crud30", "native_usearch_crud30"], default="native_hnswlib_crud30")
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--worker-json", default="")
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"r7_xeon_{args.engine}_n6.csv"
    rows: List[Dict[str, Any]] = []
    if out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(r["engine"], r["trace"], r["policy"]) for r in rows}

    jobs = [{"engine": args.engine, "data_root": str(CRUD30_ROOT), "trace": tr, "policy": pol} for tr in TRACES for pol in POLICIES]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    log(f"=== R7 Xeon Native In-Place ({args.engine}, Core-{args.core}): {len(jobs)} runs ===")
    for i, job in enumerate(jobs, 1):
        k = (job["engine"], job["trace"], job["policy"])
        if k in done:
            continue
        for att in range(3):
            cmd = ["taskset", "-c", str(args.core), sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(job)]
            pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            res = next((json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON=")), None)
            if res is None:
                log(f"  [{i}/{len(jobs)}] FAIL {k}: {pr.stderr[-300:]}")
                break
            if float(res["probe_slowdown"]) > 1.25 and att < 2:
                log(f"  [{i}/{len(jobs)}] RETRY probe={res['probe_slowdown']}x {k}")
                continue
            rows.append(res)
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(res.keys()))
                w.writeheader()
                w.writerows(rows)
            log(f"  [{i}/{len(jobs)}] OK {res['engine']} {res['trace']} {res['policy']}: cpu={res['total_cpu_s']}s (q={res['query_cpu_s']} reb={res['rebuild_cpu_s']}) mean={res['mean_recall']} min={res['min_recall']} att965={res['att_0965_pct']}% probe={res['probe_slowdown']}x")
            break

    (OUT_DIR / f"DONE_{args.engine}_n6.flag").write_text("ok\n", encoding="utf-8")
    log(f"ALL DONE {args.engine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
