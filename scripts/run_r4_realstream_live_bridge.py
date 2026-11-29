#!/usr/bin/env python3
"""Round 4 Track B3 (Ryzen-9950X bare-metal host Core-11):
Real-Timestamp 16-Shard Live Engine Pacing Bridge (Wikimedia-210d & CLINC-150).

Drives real 16-shard FAISS-IVF and hnswlib indexes (plus exact-scan delta buffers) with
real-timestamp (Q[t,r], D_delta[t,r]) arrival schedules from `results/exp11/real_stream_qd/*.npz`
on isolated Core 11 with co-scheduled L2-GEMV probe verification (BASE_PROBE_MS = 5.973).
72 runs total = 2 engines x 6 streams x 6 policies.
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
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

SIFT_DATA = Path(os.environ.get("DYNVECAUDIT_DATA_ROOT", str(ROOT / "data" / "sift100k_u10_q2500_v2")))
REAL_QD_DIR = Path(os.environ.get("DYNVECAUDIT_REAL_QD_DIR", str(ROOT / "results" / "exp11" / "real_stream_qd")))
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp12")))
BASE_PROBE_MS = 5.973
K_BLOCK = 4


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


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

    faiss.omp_set_num_threads(1)
    z = np.load(REAL_QD_DIR / cfg["npz_name"])
    Q = z["Q"].astype(np.float64)
    D_delta = z["D_delta"].astype(np.float64)
    # Match Wikimedia cumulative delta/query scale to SIFT-100K 16-shard corpus while preserving exact (t, r) ratios
    if D_delta.sum() > 500_000:
        d_scale = 100_000.0 / float(D_delta.sum())
        D_delta = np.round(D_delta * d_scale)
    if Q.sum() > 200_000:
        q_scale = 80_000.0 / float(Q.sum())
        Q = np.round(Q * q_scale)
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

    def _rebuild(r: int, merge_delta: bool) -> None:
        nonlocal next_id
        if merge_delta and shard_delta_vecs[r]:
            dv = np.vstack(shard_delta_vecs[r]).astype(np.float32)
            di = np.arange(next_id, next_id + len(dv), dtype=np.int64)
            next_id += len(dv)
            shard_base[r] = np.vstack([shard_base[r], dv])
            shard_ids[r] = np.concatenate([shard_ids[r], di])
            shard_delta_vecs[r].clear()
            shard_delta_n[r] = 0
        if engine == "sharded_faiss_ivf":
            nlist_s = min(16, max(4, len(shard_base[r]) // 64))
            idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, nlist_s, faiss.METRIC_L2)
            idx.train(shard_base[r])
            idx.add_with_ids(shard_base[r], shard_ids[r])
            idx.nprobe = min(8, nlist_s)
            shard_idx[r] = idx
        elif engine == "sharded_hnswlib":
            idx = hnswlib.Index(space="l2", dim=dim)
            idx.init_index(max_elements=len(shard_base[r]) + 1000, ef_construction=100, M=16)
            idx.set_num_threads(1)
            idx.add_items(shard_base[r], shard_ids[r], num_threads=1)
            idx.set_ef(48)
            shard_idx[r] = idx

    probes = [run_micro_probe_ms()]
    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    for r in range(R):
        _rebuild(r, merge_delta=False)
    build_cpu_s = time.process_time() - t_b0

    w_noop = float((Q * D_cum).sum())
    w_star = _solve_milp_qd(Q, D_cum, K=K_BLOCK, B=BUDGET)
    spent = 0
    rr_ptr = 0
    q_cpu_s = m_cpu_s = 0.0
    exact_ops = 0.0
    actions = 0

    for w in range(T):
        j_now = w // K_BLOCK
        cap = BUDGET if not paced else int(math.floor(BUDGET * j_now / max(J_blk - 1, 1)))
        if w > 0 and w % K_BLOCK == 0 and spent < min(BUDGET, cap) and policy != "noop":
            cur_d = np.array(shard_delta_n, dtype=np.float64)
            sel = -1
            if base_pol == "fixed_c2":
                if (j_now - 1) % 2 == 0:
                    sel = rr_ptr % R
                    rr_ptr += 1
            elif base_pol == "past_qmass":
                sel = int(np.argmax(Q[w - K_BLOCK : w].sum(axis=0) * cur_d))
            elif base_pol == "oracle":
                sel = int(np.argmax(Q[w : min(w + K_BLOCK, T)].sum(axis=0) * cur_d))
            if sel >= 0 and cur_d[sel] > 0:
                tm0 = time.process_time()
                _rebuild(sel, merge_delta=True)
                m_cpu_s += time.process_time() - tm0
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

        tq0 = time.process_time()
        for r in range(R):
            nq = int(round(Q[w, r]))
            if nq <= 0:
                continue
            qp = shard_q_pool[r]
            take = np.arange(w * 53, w * 53 + nq) % len(qp)
            qvecs = np.ascontiguousarray(qp[take], dtype=np.float32)
            if engine == "sharded_faiss_ivf":
                shard_idx[r].search(qvecs, 10)
            else:
                shard_idx[r].knn_query(qvecs, k=10, num_threads=1)
            if shard_delta_vecs[r]:
                dmat = np.vstack(shard_delta_vecs[r])
                dfi = faiss.IndexFlatL2(dim)
                dfi.add(dmat)
                dfi.search(qvecs, min(10, len(dmat)))
        q_cpu_s += time.process_time() - tq0
        if w in (T // 2, T - 1):
            probes.append(run_micro_probe_ms())

    wall_s = time.perf_counter() - t_w0
    tot_cpu_s = q_cpu_s + m_cpu_s
    gcr_ops = 100.0 * (w_noop - exact_ops) / max(w_noop - w_star, 1e-9)
    pmean = float(np.mean(probes))
    return {
        "stream": cfg["stream"],
        "family": "wikimedia" if "wiki" in cfg["stream"] else "clinc150",
        "npz": cfg["npz_name"],
        "engine": engine,
        "policy": policy,
        "paced": paced,
        "budget": BUDGET,
        "actions": actions,
        "T": T,
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(q_cpu_s, 3),
        "maint_cpu_s": round(m_cpu_s, 3),
        "total_cpu_s": round(tot_cpu_s, 3),
        "exact_scan_ops": round(exact_ops, 1),
        "gcr_ops_pct": round(gcr_ops, 2),
        "wall_s": round(wall_s, 3),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-6), 4),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / BASE_PROBE_MS, 4),
        "peak_rss_mb": peak_rss_mb(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--core", default="11")
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "r4_realstream_live_bridge.csv"
    rows: List[Dict[str, Any]] = []
    if out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(r["engine"], r["stream"], r["policy"]) for r in rows}

    streams = [
        ("wikimedia_win1", "wiki_sift128_win1__real.npz", 9),
        ("wikimedia_win2", "wiki_sift128_win2__real.npz", 9),
        ("wikimedia_win3", "wiki_sift128_win3__real.npz", 9),
        ("clinc_abrupt_s05", "clinc150__abrupt_s05.npz", 5),
        ("clinc_abrupt_s06", "clinc150__abrupt_s06.npz", 5),
        ("clinc_abrupt_s07", "clinc150__abrupt_s07.npz", 5),
    ]
    pols = ["noop", "fixed_c2", "past_qmass", "past_qmass_paced", "oracle", "oracle_paced"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    for eng in ("sharded_faiss_ivf", "sharded_hnswlib"):
        for st, npz, bud in streams:
            for pol in pols:
                if (eng, st, pol) in done:
                    continue
                cfg = {"stream": st, "npz_name": npz, "budget": bud, "engine": eng, "policy": pol}
                for att in range(3):
                    cmd = ["taskset", "-c", args.core, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
                    pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                    res = next((json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON=")), None)
                    if res is None:
                        log(f"FAIL {eng} {st} {pol}: {pr.stderr[-300:]}")
                        break
                    if float(res["probe_slowdown"]) > 1.25 and att < 2:
                        log(f"RETRY (probe={res['probe_slowdown']}x) {eng} {st} {pol}")
                        continue
                    rows.append(res)
                    with out_csv.open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=list(res.keys()))
                        w.writeheader()
                        w.writerows(rows)
                    log(f"OK {eng} {st} {pol}: cpu={res['total_cpu_s']}s gcr={res['gcr_ops_pct']}% probe={res['probe_slowdown']}x")
                    break

    (OUT_DIR / "R4_B3_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("R4_B3_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
