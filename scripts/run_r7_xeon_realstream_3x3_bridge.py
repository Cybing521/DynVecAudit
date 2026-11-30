#!/usr/bin/env python3
"""R7 Xeon Online 3-Stream x 3-Engine Live 16-Shard Bridge + Cost-Aware MILP Break-Even Audit.

Evaluates online per-query serving across 3 real timestamped streams (CLINC-150, Wikimedia-210d,
Wiki-RAG-384; 3 traces each = 9 streams) x 3 engines (FAISS-IVF, hnswlib, USearch) x 3 policies
(noop, past_qmass, past_qmass_paced) = 81 isolated single-core Xeon runs (Check-P probed).
Logs exact W(pi), sum N_a, delta-scan CPU, rebuild CPU, empirical lambda_emp = c_reb / c_scan,
and exact analytical break-even lambda*(pi) = (W(noop) - W(pi)) / sum N_a to test the
cost-aware Proposition 1 sign criterion across all 9 (stream x engine) pairs.
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

sys.path.insert(0, os.environ.get("DYNVEC_TOOLS_DIR", "./engines"))
import qbam_io as qio  # noqa: E402

SIFT_DATA = Path(os.environ.get("DYNVEC_SIFT_DATA", "./data/sift100k_u10_q2500_v2"))
REAL_QD_DIR = Path(os.environ.get("DYNVEC_REAL_QD_DIR", "./results/exp11/real_stream_qd"))
OUT_DIR = Path(os.environ.get("DYNVEC_OUT_DIR", "./results/exp12"))
BASE_PROBE_MS = 17.56
K_BLOCK = 4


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


def _solve_milp_qd(Q: np.ndarray, D: np.ndarray, K: int = 4, B: int = 9) -> float:
    T, R = Q.shape
    J = T // K
    if B <= 0 or J <= 1:
        return float((Q * D).sum())
    arcs = []
    for r in range(R):
        for j1 in range(J):
            dr = D[j1 * K - 1, r] if j1 > 0 else 0.0
            for j2 in range(j1 + 1, J + 1):
                w = float(sum(Q[t, r] * max(0.0, D[t, r] - dr) for t in range(j1 * K, min(j2 * K, T))))
                arcs.append((r, j1, j2, w, 1 if j2 < J else 0))
    n = len(arcs)
    c = np.array([a[3] for a in arcs])
    A = lil_matrix((R * (J + 1) + 1, n))
    rhs = []
    rid = 0
    for r in range(R):
        for j in range(J + 1):
            for i, (ar, j1, j2, _, _) in enumerate(arcs):
                if ar == r:
                    if j1 == j:
                        A[rid, i] = 1.0
                    if j2 == j:
                        A[rid, i] = -1.0
            rhs.append(1.0 if j == 0 else (-1.0 if j == J else 0.0))
            rid += 1
    for i, (_, _, _, _, act) in enumerate(arcs):
        if act:
            A[rid, i] = 1.0
    res = milp(c=c, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=LinearConstraint(A.tocsc(), np.array(rhs + [0.0]), np.array(rhs + [float(B)])))
    return float(res.fun)


def worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib
    import usearch.index as ui

    faiss.omp_set_num_threads(1)
    z = np.load(REAL_QD_DIR / cfg["npz_name"])
    Q = z["Q"].astype(np.float64)
    D_delta = z["D_delta"].astype(np.float64)
    if D_delta.sum() > 500_000:
        D_delta = np.round(D_delta * (100_000.0 / float(D_delta.sum())))
    if Q.sum() > 200_000:
        Q = np.round(Q * (160_000.0 / float(Q.sum())))
    D_cum = np.cumsum(D_delta, axis=0)
    T, R = Q.shape
    J_blk = T // K_BLOCK
    BUDGET = int(cfg["budget"])

    pool, ph = qio.read_pool(SIFT_DATA / "pool.bin")
    init, _ = qio.read_init(SIFT_DATA / "init.bin")
    ev, _ = qio.read_trace(SIFT_DATA / "traces" / "abrupt_s05" / "trace.bin")
    dim = int(ph.fields["dim"])
    centroids = qio.read_centroids(SIFT_DATA / "centroids.f32", R, dim)
    c_norm2 = np.sum(centroids ** 2, axis=1)

    base_shards = [[] for _ in range(R)]
    base_ids = [[] for _ in range(R)]
    for row in init:
        r = int(row["shard"]) % R
        base_shards[r].append(int(row["vec_ref"]))
        base_ids[r].append(int(row["id"]))

    ins_ev = ev[ev["type"] == qio.EV_INSERT]
    q_ev = ev[ev["type"] == qio.EV_QUERY]
    ins_vecs_all = pool[ins_ev["vec_ref"].astype(np.int64)]
    ins_top1 = np.argmin(-2.0 * (ins_vecs_all @ centroids.T) + c_norm2[None, :], axis=1)
    shard_ins_pool = [ins_vecs_all[ins_top1 == r] for r in range(R)]
    q_vecs_all = pool[q_ev["vec_ref"].astype(np.int64)]
    q_top1 = np.argmin(-2.0 * (q_vecs_all @ centroids.T) + c_norm2[None, :], axis=1)
    shard_q_pool = [q_vecs_all[q_top1 == r] if np.any(q_top1 == r) else q_vecs_all[:200] for r in range(R)]

    engine, policy = cfg["engine"], cfg["policy"]
    paced = policy.endswith("_paced")
    base_pol = policy[: -len("_paced")] if paced else policy

    shard_base = [np.ascontiguousarray(pool[base_shards[r]], np.float32) for r in range(R)]
    shard_ids = [np.asarray(base_ids[r], np.int64) for r in range(R)]
    shard_delta_vecs: List[List[np.ndarray]] = [[] for _ in range(R)]
    shard_delta_n = [0] * R
    shard_idx: List[Any] = [None] * R
    next_id = int(init["id"].max()) + 1000

    def _rebuild(r: int, merge_delta: bool) -> int:
        nonlocal next_id
        if merge_delta and shard_delta_vecs[r]:
            dv = np.vstack(shard_delta_vecs[r]).astype(np.float32)
            di = np.arange(next_id, next_id + len(dv), dtype=np.int64)
            next_id += len(dv)
            shard_base[r] = np.vstack([shard_base[r], dv])
            shard_ids[r] = np.concatenate([shard_ids[r], di])
            shard_delta_vecs[r].clear()
            shard_delta_n[r] = 0
        n_vec = int(len(shard_base[r]))
        if engine == "sharded_faiss_ivf":
            nlist_s = min(16, max(4, n_vec // 64))
            idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, nlist_s, faiss.METRIC_L2)
            idx.train(shard_base[r])
            idx.add_with_ids(shard_base[r], shard_ids[r])
            idx.nprobe = min(8, nlist_s)
            shard_idx[r] = idx
        elif engine == "sharded_hnswlib":
            idx = hnswlib.Index(space="l2", dim=dim)
            idx.init_index(max_elements=n_vec + 1000, ef_construction=100, M=16)
            idx.set_num_threads(1)
            idx.add_items(shard_base[r], shard_ids[r], num_threads=1)
            idx.set_ef(48)
            shard_idx[r] = idx
        elif engine == "sharded_usearch":
            idx = ui.Index(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=100, expansion_search=48)
            idx.add(shard_ids[r], shard_base[r], threads=1)
            shard_idx[r] = idx
        else:
            raise ValueError(engine)
        return n_vec

    probes = [run_micro_probe_ms()]
    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    for r in range(R):
        _rebuild(r, merge_delta=False)
    build_cpu_s = time.process_time() - t_b0

    w_noop = float((Q * D_cum).sum())
    w_star = _solve_milp_qd(Q, D_cum, K=K_BLOCK, B=BUDGET)
    spent = 0
    q_cpu_s = delta_scan_cpu_s = m_cpu_s = rebuild_only_cpu_s = 0.0
    exact_ops = 0.0
    actions = 0
    n_rebuilt_total = 0

    for w in range(T):
        j_now = w // K_BLOCK
        cap = BUDGET if not paced else int(math.floor(BUDGET * j_now / max(J_blk - 1, 1)))
        if w > 0 and w % K_BLOCK == 0 and spent < min(BUDGET, cap) and policy != "noop":
            cur_d = np.array(shard_delta_n, dtype=np.float64)
            sel = -1
            if base_pol == "past_qmass":
                sel = int(np.argmax(Q[w - K_BLOCK : w].sum(axis=0) * cur_d))
            elif base_pol == "oracle":
                sel = int(np.argmax(Q[w : min(w + K_BLOCK, T)].sum(axis=0) * cur_d))
            if sel >= 0 and cur_d[sel] > 0:
                tm0 = time.process_time()
                nv = _rebuild(sel, merge_delta=True)
                dt = time.process_time() - tm0
                m_cpu_s += dt
                rebuild_only_cpu_s += dt
                n_rebuilt_total += nv
                spent += 1
                actions += 1

        tm0 = time.process_time()
        for r in range(R):
            n_ins = int(round(D_delta[w, r]))
            if n_ins > 0:
                src_p = shard_ins_pool[r] if len(shard_ins_pool[r]) > 0 else pool[:500]
                take = np.arange(w * 37, w * 37 + n_ins) % len(src_p)
                shard_delta_vecs[r].append(np.ascontiguousarray(src_p[take], dtype=np.float32))
                shard_delta_n[r] += n_ins
        m_cpu_s += time.process_time() - tm0
        exact_ops += float((Q[w] * np.array(shard_delta_n, dtype=np.float64)).sum())

        d_idxs = [None] * R
        for r in range(R):
            if shard_delta_vecs[r]:
                dmat = np.vstack(shard_delta_vecs[r])
                dfi = faiss.IndexFlatL2(dim)
                dfi.add(dmat)
                d_idxs[r] = (dfi, min(10, len(dmat)))

        tq0 = time.process_time()
        for r in range(R):
            nq = int(round(Q[w, r]))
            if nq <= 0:
                continue
            qp = shard_q_pool[r]
            take = np.arange(w * 53, w * 53 + nq) % len(qp)
            qvecs = np.ascontiguousarray(qp[take], dtype=np.float32)
            idx_r = shard_idx[r]
            df = d_idxs[r]
            if engine == "sharded_faiss_ivf":
                for qi in range(nq):
                    idx_r.search(qvecs[qi : qi + 1], 10)
            elif engine == "sharded_hnswlib":
                for qi in range(nq):
                    idx_r.knn_query(qvecs[qi : qi + 1], k=10, num_threads=1)
            elif engine == "sharded_usearch":
                for qi in range(nq):
                    idx_r.search(qvecs[qi], 10, threads=1)
            if df is not None:
                td0 = time.process_time()
                for qi in range(nq):
                    df[0].search(qvecs[qi : qi + 1], df[1])
                delta_scan_cpu_s += time.process_time() - td0
        q_cpu_s += time.process_time() - tq0
        if w in (T // 2, T - 1):
            probes.append(run_micro_probe_ms())

    wall_s = time.perf_counter() - t_w0
    tot_cpu_s = q_cpu_s + m_cpu_s
    gcr_ops = 100.0 * (w_noop - exact_ops) / max(w_noop - w_star, 1e-9)
    pmean = float(np.mean(probes))
    c_scan = delta_scan_cpu_s / max(exact_ops, 1.0)
    c_reb = rebuild_only_cpu_s / max(n_rebuilt_total, 1) if n_rebuilt_total > 0 else 0.0
    lambda_emp = (c_reb / c_scan) if (c_scan > 0 and n_rebuilt_total > 0) else 0.0
    lambda_star = (w_noop - exact_ops) / max(n_rebuilt_total, 1) if n_rebuilt_total > 0 else 0.0
    return {
        "stream": cfg["stream"],
        "family": cfg["family"],
        "engine": engine,
        "policy": policy,
        "paced": paced,
        "budget": BUDGET,
        "actions": actions,
        "T": T,
        "w_noop": round(w_noop, 1),
        "w_star": round(w_star, 1),
        "w_pi": round(exact_ops, 1),
        "n_rebuilt": int(n_rebuilt_total),
        "build_cpu_s": round(build_cpu_s, 4),
        "query_cpu_s": round(q_cpu_s, 4),
        "delta_scan_cpu_s": round(delta_scan_cpu_s, 4),
        "maint_cpu_s": round(m_cpu_s, 4),
        "rebuild_cpu_s": round(rebuild_only_cpu_s, 4),
        "total_cpu_s": round(tot_cpu_s, 4),
        "gcr_ops_pct": round(gcr_ops, 2),
        "lambda_emp": round(lambda_emp, 1),
        "lambda_star": round(lambda_star, 1),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-6), 4),
        "probe_slowdown": round(pmean / BASE_PROBE_MS, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--core", default="32")
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "r7_xeon_realstream_3x3_bridge.csv"
    rows: List[Dict[str, Any]] = []
    if out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(r["engine"], r["stream"], r["policy"]) for r in rows}

    streams = [
        ("clinc_abrupt_s05", "clinc150", "clinc150__abrupt_s05.npz", 5),
        ("clinc_abrupt_s06", "clinc150", "clinc150__abrupt_s06.npz", 5),
        ("clinc_abrupt_s07", "clinc150", "clinc150__abrupt_s07.npz", 5),
        ("wikimedia_win1", "wikimedia", "wiki_sift128_win1__real.npz", 9),
        ("wikimedia_win2", "wikimedia", "wiki_sift128_win2__real.npz", 9),
        ("wikimedia_win3", "wikimedia", "wiki_sift128_win3__real.npz", 9),
        ("wikirag_win1", "wikirag384", "wiki_rag384_win1__real.npz", 9),
        ("wikirag_win2", "wikirag384", "wiki_rag384_win2__real.npz", 9),
        ("wikirag_win3", "wikirag384", "wiki_rag384_win3__real.npz", 9),
    ]
    pols = ["noop", "past_qmass", "past_qmass_paced"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    log(f"=== R7 Xeon 3x3 Real-Stream Online Bridge (Core-{args.core}): 81 runs ===")
    for eng in ("sharded_faiss_ivf", "sharded_hnswlib", "sharded_usearch"):
        for st, fam, npz, bud in streams:
            for pol in pols:
                if (eng, st, pol) in done:
                    continue
                cfg = {"stream": st, "family": fam, "npz_name": npz, "budget": bud, "engine": eng, "policy": pol}
                for att in range(3):
                    cmd = ["taskset", "-c", args.core, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
                    pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                    res = next((json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON=")), None)
                    if res is None:
                        log(f"FAIL {eng} {st} {pol}: {pr.stderr[-250:]}")
                        break
                    if float(res["probe_slowdown"]) > 1.25 and att < 2:
                        log(f"RETRY (probe={res['probe_slowdown']}x) {eng} {st} {pol}")
                        continue
                    rows.append(res)
                    with out_csv.open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=list(res.keys()))
                        w.writeheader()
                        w.writerows(rows)
                    log(f"OK {eng} {st} {pol}: cpu={res['total_cpu_s']}s (q={res['query_cpu_s']} reb={res['rebuild_cpu_s']}) gcr={res['gcr_ops_pct']}% lam={res['lambda_emp']}/{res['lambda_star']} probe={res['probe_slowdown']}x")
                    break

    (OUT_DIR / "DONE_r7_realstream_3x3.flag").write_text("ok\n", encoding="utf-8")
    log("ALL DONE r7_realstream_3x3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
