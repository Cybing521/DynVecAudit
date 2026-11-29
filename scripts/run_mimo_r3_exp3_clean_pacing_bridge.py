#!/usr/bin/env python3
"""R3-Exp 3 on Ryzen-9950X Core-8: Clean, Floor-Calibrated Live 16-Shard Pacing Bridge.

Evaluates sharded_faiss_ivf (nprobe=min(12, nlist_s)), sharded_usearch (expansion_search=96),
and sharded_hnswlib (ef=96) across abrupt/gradual/hotspot/sw24/sw28 traces on isolated Core 8
with co-scheduled L2-GEMV probe logging (BASE_PROBE_MS = 5.973).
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
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

DATA_BASE = Path(os.environ.get("DYNVECAUDIT_DATA_BASE", str(ROOT / "data")))
SIFT_DATA = DATA_BASE / "sift100k_u10_q2500_v2"
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp11")))
PY_EXE = os.environ.get("DYNVECAUDIT_PYTHON", sys.executable)
BASE_PROBE_MS = 5.973
K_BLOCK = 4
BUDGET = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_load1m() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def wait_quiet_host(max_load: float = 2.0, min_checks: int = 2, sleep_s: float = 8.0) -> None:
    ok = 0
    while ok < min_checks:
        if read_load1m() <= max_load:
            ok += 1
            if ok >= min_checks:
                return
        else:
            ok = 0
        time.sleep(sleep_s)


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


def read_schedstat_wait_ns() -> int:
    try:
        parts = Path("/proc/self/schedstat").read_text().split()
        return int(parts[1]) if len(parts) >= 2 else 0
    except Exception:
        return 0


def load_existing_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _solve_milp_qd(Q: np.ndarray, D: np.ndarray, K: int, B: int) -> float:
    n_win, R = Q.shape
    J = n_win // K
    arcs: List[Tuple[int, int, int, float]] = []
    for r in range(R):
        for j1 in range(J):
            d_prev = float(D[K * j1 - 1, r]) if j1 > 0 else 0.0
            for j2 in range(j1 + 1, J + 1):
                t_slice = slice(K * j1, K * j2)
                cost = float(np.sum(Q[t_slice, r] * np.maximum(0.0, D[t_slice, r] - d_prev)))
                arcs.append((r, j1, j2, cost))
    n_arcs = len(arcs)
    c_vec = np.array([a[3] for a in arcs], dtype=np.float64)
    n_flow_init = R
    n_flow_mid = R * (J - 1)
    n_slot = J - 1
    n_cons = n_flow_init + n_flow_mid + n_slot + 1
    A = lil_matrix((n_cons, n_arcs), dtype=np.float64)
    lb = np.zeros(n_cons, dtype=np.float64)
    ub = np.zeros(n_cons, dtype=np.float64)
    row_budget = n_flow_init + n_flow_mid + n_slot
    for idx, (r, j1, j2, _) in enumerate(arcs):
        if j1 == 0:
            A[r, idx] = 1.0
        else:
            A[n_flow_init + r * (J - 1) + (j1 - 1), idx] = -1.0
            A[n_flow_init + n_flow_mid + (j1 - 1), idx] = 1.0
            A[row_budget, idx] = 1.0
        if j2 < J:
            A[n_flow_init + r * (J - 1) + (j2 - 1), idx] = 1.0
    lb[:n_flow_init] = 1.0
    ub[:n_flow_init] = 1.0
    lb[n_flow_init : n_flow_init + n_flow_mid] = 0.0
    ub[n_flow_init : n_flow_init + n_flow_mid] = 0.0
    lb[n_flow_init + n_flow_mid : row_budget] = -np.inf
    ub[n_flow_init + n_flow_mid : row_budget] = 1.0
    lb[row_budget] = -np.inf
    ub[row_budget] = float(B)
    res = milp(
        c=c_vec,
        integrality=np.ones(n_arcs, dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A.tocsc(), lb, ub),
    )
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    return float(res.fun)


def worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib
    from usearch.index import Index as UIndex

    faiss.omp_set_num_threads(1)
    data_root = Path(cfg["data_root"])
    tr_name = cfg["trace"]
    engine = cfg["engine"]
    policy = cfg["policy"]
    paced = policy.endswith("_paced")
    base_pol = policy[: -len("_paced")] if paced else policy
    knob = int(cfg["knob"])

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

    base_shards: List[List[int]] = [[] for _ in range(R)]
    base_ids: List[List[int]] = [[] for _ in range(R)]
    for row in init:
        sh = int(row["shard"])
        base_shards[sh].append(int(row["vec_ref"]))
        base_ids[sh].append(int(row["id"]))

    win_crud = []
    win_queries = []
    Q = np.zeros((n_win, R), dtype=np.float64)
    D = np.zeros((n_win, R), dtype=np.float64)
    cum_d = np.zeros(R, dtype=np.float64)
    for w, crud, qe in qio.window_events(ev, n_win):
        win_crud.append(crud)
        win_queries.append(qe)
        ins_m = crud["type"] == qio.EV_INSERT
        if np.any(ins_m):
            iv = pool[crud["vec_ref"][ins_m].astype(np.int64)]
            top1_i = np.argmin(-2.0 * (iv @ centroids.T) + c_norm2[None, :], axis=1)
            for rr in top1_i.tolist():
                cum_d[rr] += 1.0
        D[w] = cum_d.copy()
        if len(qe):
            qv = pool[qe["vec_ref"].astype(np.int64)]
            top1_q = np.argmin(-2.0 * (qv @ centroids.T) + c_norm2[None, :], axis=1)
            for rr in top1_q.tolist():
                Q[w, rr] += 1.0

    shard_base = [np.ascontiguousarray(pool[base_shards[r]], np.float32) for r in range(R)]
    shard_ids = [np.asarray(base_ids[r], dtype=np.int64) for r in range(R)]
    shard_delta_vecs: List[List[np.ndarray]] = [[] for _ in range(R)]
    shard_delta_ids: List[List[int]] = [[] for _ in range(R)]
    shard_idx: List[Any] = [None] * R

    def _rebuild_shard(r: int, merge_delta: bool) -> None:
        if merge_delta and shard_delta_ids[r]:
            dv = np.vstack(shard_delta_vecs[r]).astype(np.float32)
            di = np.asarray(shard_delta_ids[r], dtype=np.int64)
            shard_base[r] = np.vstack([shard_base[r], dv])
            shard_ids[r] = np.concatenate([shard_ids[r], di])
            shard_delta_vecs[r].clear()
            shard_delta_ids[r].clear()
        if engine == "sharded_usearch":
            idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=100, expansion_search=knob)
            idx.add(shard_ids[r].astype(np.uint64), shard_base[r], threads=1)
            shard_idx[r] = idx
        elif engine == "sharded_hnswlib":
            idx = hnswlib.Index(space="l2", dim=dim)
            idx.init_index(max_elements=len(shard_ids[r]) + 1000, ef_construction=100, M=16)
            idx.set_num_threads(1)
            idx.add_items(shard_base[r], shard_ids[r], num_threads=1)
            idx.set_ef(knob)
            shard_idx[r] = idx
        elif engine == "sharded_faiss_ivf":
            nlist_s = min(16, max(4, len(shard_base[r]) // 64))
            idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, nlist_s, faiss.METRIC_L2)
            idx.train(shard_base[r])
            idx.add_with_ids(shard_base[r], shard_ids[r])
            idx.nprobe = min(knob, nlist_s)
            shard_idx[r] = idx
        else:
            raise ValueError(engine)

    tb0 = time.process_time()
    for r in range(R):
        _rebuild_shard(r, merge_delta=False)
    build_cpu_s = time.process_time() - tb0

    w_noop = float((Q * D).sum())
    w_star = _solve_milp_qd(Q, D, K=K_BLOCK, B=BUDGET)
    J_blk = n_win // K_BLOCK
    spent = 0
    rr_ptr = 0
    q_cpu_s = m_cpu_s = 0.0
    exact_ops = 0.0
    recs: List[float] = []
    lat_us: List[float] = []
    actions = 0
    q_off = 0

    probes = [run_micro_probe_ms()]
    sched0 = read_schedstat_wait_ns()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    for w in range(n_win):
        j_now = w // K_BLOCK
        cap = BUDGET if not paced else int(np.floor(BUDGET * j_now / max(J_blk - 1, 1)))
        if w > 0 and w % K_BLOCK == 0 and spent < min(BUDGET, cap) and policy != "noop":
            cur_d = np.array([len(shard_delta_ids[r]) for r in range(R)], dtype=np.float64)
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
                _rebuild_shard(sel, merge_delta=True)
                m_cpu_s += time.process_time() - tm0
                spent += 1
                actions += 1

        tm0 = time.process_time()
        crud = win_crud[w]
        ins_m = crud["type"] == qio.EV_INSERT
        if np.any(ins_m):
            iv = pool[crud["vec_ref"][ins_m].astype(np.int64)]
            iids = crud["id"][ins_m].astype(np.int64)
            top1 = np.argmin(-2.0 * (iv @ centroids.T) + c_norm2[None, :], axis=1)
            for idx_k, rr in enumerate(top1.tolist()):
                shard_delta_vecs[rr].append(iv[idx_k : idx_k + 1])
                shard_delta_ids[rr].append(int(iids[idx_k]))
        m_cpu_s += time.process_time() - tm0

        exact_ops += float((Q[w] * np.array([len(shard_delta_ids[r]) for r in range(R)], dtype=np.float64)).sum())

        qe = win_queries[w]
        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"].astype(np.int64)], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq

        d_idxs: List[Any] = [None] * R
        d_idarrs: List[Any] = [None] * R
        for r in range(R):
            if shard_delta_ids[r]:
                dv = np.ascontiguousarray(np.vstack(shard_delta_vecs[r]), dtype=np.float32)
                fi = faiss.IndexFlatL2(dim)
                fi.add(dv)
                d_idxs[r] = fi
                d_idarrs[r] = shard_delta_ids[r]

        top4 = np.argpartition(-2.0 * (qvecs @ centroids.T) + c_norm2[None, :], 3, axis=1)[:, :4]
        pred = np.full((nq, k), -1, dtype=np.int64)
        tc0 = time.process_time()
        for qi in range(nq):
            tq0 = time.perf_counter_ns()
            qv = qvecs[qi]
            cands: List[Tuple[float, int]] = []
            for rr in top4[qi].tolist():
                if engine == "sharded_usearch":
                    m = shard_idx[rr].search(qv, min(k, len(shard_ids[rr])), threads=1)
                    for kk_id, kk_d in zip(np.asarray(m.keys, dtype=np.int64).tolist(), np.asarray(m.distances, dtype=np.float32).tolist()):
                        cands.append((float(kk_d), int(kk_id)))
                elif engine == "sharded_hnswlib":
                    ii, dd = shard_idx[rr].knn_query(qv[None, :], k=min(k, len(shard_ids[rr])), num_threads=1)
                    for vid, dst in zip(ii[0].tolist(), dd[0].tolist()):
                        cands.append((float(dst), int(vid)))
                elif engine == "sharded_faiss_ivf":
                    dd, ii = shard_idx[rr].search(qv[None, :], min(k, len(shard_ids[rr])))
                    for dst, vid in zip(dd[0].tolist(), ii[0].tolist()):
                        if vid >= 0:
                            cands.append((float(dst), int(vid)))
                if d_idxs[rr] is not None:
                    dd, ii = d_idxs[rr].search(qv[None, :], min(k, len(d_idarrs[rr])))
                    for dst, idx_pos in zip(dd[0].tolist(), ii[0].tolist()):
                        if idx_pos >= 0:
                            cands.append((float(dst), int(d_idarrs[rr][idx_pos])))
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
        q_cpu_s += time.process_time() - tc0
        recs.append(float(qio.mean_recall_at_k(pred, gt_w, k)))
        if w in (n_win // 2, n_win - 1):
            probes.append(run_micro_probe_ms())

    cpu_s = time.process_time() - t_c0
    wall_s = time.perf_counter() - t_w0
    sched1 = read_schedstat_wait_ns()
    probe_mean = float(np.mean(probes))
    probe_sd = probe_mean / BASE_PROBE_MS
    wc = wall_s / max(cpu_s, 1e-6)
    return {
        "engine": engine,
        "knob": knob,
        "trace": tr_name,
        "tsw": int(cfg["tsw"]),
        "policy": policy,
        "actions": actions,
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(q_cpu_s, 4),
        "maint_cpu_s": round(m_cpu_s, 4),
        "total_cpu_s": round(cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wc, 4),
        "exact_scan_ops": round(exact_ops, 1),
        "gcr_ops_pct": round(100.0 * (w_noop - exact_ops) / max(w_noop - w_star, 1e-9), 2),
        "mean_recall": round(float(np.mean(recs)), 5),
        "min_recall": round(float(np.min(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / len(recs), 1),
        "p99_us": round(float(np.percentile(lat_us, 99.0)) if lat_us else 0.0, 2),
        "sched_wait_ms": round(max(0, sched1 - sched0) / 1e6, 3),
        "probe_ms_mean": round(probe_mean, 3),
        "probe_slowdown": round(probe_sd, 4),
        "gate4_flagged": bool(wc > 1.18 or probe_sd > 1.25),
        "loadavg_end": round(read_load1m(), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=int, default=8)
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--worker-json", default="")
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "r3_exp3_clean_paced_bridge.csv"
    rows = load_existing_csv(out_csv)
    done = {(r["engine"], r["trace"], str(r["tsw"]), r["policy"]) for r in rows}

    traces = [
        (SIFT_DATA, "hotspot_s05", -1),
        (SIFT_DATA, "abrupt_s05", -1),
        (SIFT_DATA, "abrupt_s06", -1),
        (SIFT_DATA, "abrupt_s07", -1),
        (DATA_BASE / "sift100k_u10_q2500_sw24_v2", "abrupt_s07", 24),
        (DATA_BASE / "sift100k_u10_q2500_sw24_v2", "abrupt_s08", 24),
        (DATA_BASE / "sift100k_u10_q2500_sw28_v2", "abrupt_s07", 28),
        (DATA_BASE / "sift100k_u10_q2500_sw28_v2", "abrupt_s08", 28),
        (SIFT_DATA, "gradual_s05", -1),
    ]
    engines = [
        ("sharded_faiss_ivf", 16),
        ("sharded_usearch", 96),
        ("sharded_hnswlib", 96),
    ]
    pols = ["noop", "fixed_c2", "past_qmass", "past_qmass_paced", "oracle", "oracle_paced"]

    jobs = [
        (eng, knob, dr, tr, tsw, pol)
        for (dr, tr, tsw) in traces
        for (eng, knob) in engines
        for pol in pols
        if (dr / "traces" / tr / "trace.bin").exists()
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "engines") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log(f"=== R3-Exp 3 (bare-metal host Core-{args.core}): {len(jobs)} isolated calibrated runs ===")
    for i, (eng, knob, dr, tr, tsw, pol) in enumerate(jobs, 1):
        if (eng, tr, str(tsw), pol) in done:
            continue
        wait_quiet_host(max_load=args.max_load)
        payload = json.dumps({"engine": eng, "knob": knob, "data_root": str(dr), "trace": tr, "tsw": tsw, "policy": pol})
        cmd = ["taskset", "-c", str(args.core), PY_EXE, str(Path(__file__).resolve()), "--worker-json", payload]
        pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        if pr.returncode != 0:
            log(f"  [{i}/{len(jobs)}] FAIL {eng} {tr} tsw={tsw} {pol}: {pr.stderr[-300:]}")
            continue
        for line in pr.stdout.splitlines():
            if line.startswith("WORKER_JSON="):
                res = json.loads(line.split("WORKER_JSON=", 1)[1])
                rows.append(res)
                write_csv(rows, out_csv)
                log(f"  [{i}/{len(jobs)}] OK {eng}(k={knob}) {tr} tsw={tsw} {pol}: cpu={res['total_cpu_s']}s gcr={res['gcr_ops_pct']}% att={res['att_0965_pct']}% probe={res['probe_slowdown']}x")
                break

    (OUT_DIR / "R3_EXP3_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("R3_EXP3_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
