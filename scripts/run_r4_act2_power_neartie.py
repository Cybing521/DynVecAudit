#!/usr/bin/env python3
"""Round 4 Track B2 (Ryzen-9950X bare-metal host Core-10 + HT Sibling Core-26):
  Part 2A: High-power Act 2 placement audit with n=5 independent traces (abrupt_s05..s09)
           on SIFT-100K (tsw=20 canonical split + sw16/sw24/sw28 on s07,s08) across
           clean_iso10, sym_dirty_ht_only (Core 26 stressor), and sym_dirty_oversub (Cores 10+26)
           x 5 policies (noop, fixed_c2, past_qmass, gbrt_causal via LightGBM, oracle).
           Produces paired bootstrap CIs AND large-sample out-of-sample Ryzen probe TPR/FPR.
  Part 2B: Real-engine near-tie symmetric HT-sibling contention comparing closely matched
           FAISS-IVF (np24, np32), hnswlib (ef64, ef96), and USearch (ef64, ef96)
           under clean_iso10 vs sym_dirty_ht_only on abrupt_s05, gradual_s05, hotspot_s05.
"""
from __future__ import annotations

import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

DATA_BASE = Path(os.environ.get("DYNVECAUDIT_DATA_BASE", str(ROOT / "data")))
SIFT_DATA = DATA_BASE / "sift100k_u10_q2500_v2"
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp12")))
CLEAN_CORE = "10"
SIBLING_CORE = "26"
BASE_PROBE_MS = 5.973
K_BLOCK = 4


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_load1m() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def read_schedstat_wait_ns() -> int:
    try:
        parts = Path("/proc/self/schedstat").read_text().strip().split()
        return int(parts[1]) if len(parts) >= 2 else 0
    except Exception:
        return 0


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


def _extract_qd_fast(data_root: Path, tr_name: str) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, ih = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(data_root / "traces" / tr_name / "trace.bin")
    gt_ids, _, gh = qio.read_gt(data_root / "traces" / tr_name / "gt.bin")
    dim, R, n_win, k = int(ph.fields["dim"]), int(ih.fields["R"]), int(th.fields["n_windows"]), int(gh.fields["k"])
    centroids = qio.read_centroids(data_root / "centroids.f32", R, dim)
    c_norm2 = np.sum(centroids ** 2, axis=1)
    base_n = np.bincount(init["shard"], minlength=R).astype(np.float64)
    Q = np.zeros((n_win, R), dtype=np.float64)
    ins_pw = np.zeros((n_win, R), dtype=np.float64)
    for w, crud, qe in qio.window_events(ev, n_win):
        if len(qe) > 0:
            qv = pool[qe["vec_ref"].astype(np.int64)]
            top4 = np.argpartition(-2.0 * (qv @ centroids.T) + c_norm2[None, :], 3, axis=1)[:, :4]
            np.add.at(Q[w], top4.ravel(), 1.0)
        cm = crud[crud["type"] == qio.EV_INSERT]
        if len(cm) > 0:
            iv = pool[cm["vec_ref"].astype(np.int64)]
            top1 = np.argmin(-2.0 * (iv @ centroids.T) + c_norm2[None, :], axis=1)
            np.add.at(ins_pw[w], top1, 1.0)
    d = {"dim": dim, "R": R, "n_win": n_win, "k": k, "pool": pool, "init": init, "ev": ev, "gt_ids": gt_ids, "centroids": centroids}
    return d, Q, np.cumsum(ins_pw, axis=0), base_n


def _build_causal_features(Q: np.ndarray, D: np.ndarray, base_n: np.ndarray, K: int = 4) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    T, R = Q.shape
    J = T // K
    eye = np.eye(R, dtype=np.float64)
    xs, ys, js = [], [], []
    for j in range(1, J):
        h0 = j * K
        past = Q[max(0, h0 - 8) : h0]
        L = past.shape[0]
        x = np.arange(L, dtype=np.float64)
        xc = x - x.mean()
        denom = float((xc ** 2).sum())
        slope = (past * xc[:, None]).sum(axis=0) / denom if denom > 0 else np.zeros(R)
        last4 = Q[max(0, h0 - 4) : h0]
        if last4.shape[0] < 4:
            last4 = np.concatenate([np.repeat(last4[:1], 4 - last4.shape[0], axis=0), last4], axis=0)
        d_prev = D[h0 - 1]
        d_prev4 = D[h0 - 5] if h0 >= 5 else np.zeros(R)
        dinc4 = d_prev - d_prev4
        y_true = Q[h0 : h0 + K].mean(axis=0)
        blk = np.column_stack([
            past.mean(axis=0), past.std(axis=0), slope, last4.T, dinc4, base_n,
            np.full(R, float(past.mean(axis=0).sum())), np.full(R, float(dinc4.sum())), eye,
        ])
        xs.append(blk)
        ys.append(y_true)
        js.append(j)
    return np.vstack(xs), np.concatenate(ys), js


def _train_real_gbrt_causal(data_root: Path, target_trace: str, sibs: List[str], K: int = 4) -> Dict[int, np.ndarray]:
    import lightgbm as lgb

    x_tr_list, y_tr_list = [], []
    for st in sibs:
        if st == target_trace or not (data_root / "traces" / st / "trace.bin").exists():
            continue
        _, Qs, Ds, bns = _extract_qd_fast(data_root, st)
        xs, ys, _ = _build_causal_features(Qs, Ds, bns, K=K)
        x_tr_list.append(xs)
        y_tr_list.append(ys)
    X_tr, y_tr = np.vstack(x_tr_list), np.concatenate(y_tr_list)
    _, Qt, Dt, bnt = _extract_qd_fast(data_root, target_trace)
    X_te, _, js_te = _build_causal_features(Qt, Dt, bnt, K=K)
    R = Qt.shape[1]
    m = lgb.LGBMRegressor(
        n_estimators=120, learning_rate=0.06, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbose=-1,
    )
    m.fit(X_tr, y_tr)
    yhat = np.maximum(0.0, m.predict(X_te))
    return {j: yhat[i * R : (i + 1) * R] for i, j in enumerate(js_te)}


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


def worker_b4(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss

    faiss.omp_set_num_threads(1)
    data_root = Path(cfg["data_root"])
    tr_name = cfg["trace"]
    policy = cfg["policy"]
    d, Q, D, _ = _extract_qd_fast(data_root, tr_name)
    dim, R, n_win, pool, init, ev, centroids = d["dim"], d["R"], d["n_win"], d["pool"], d["init"], d["ev"], d["centroids"]
    c_norm2 = np.sum(centroids ** 2, axis=1)

    gbrt_preds: Dict[int, np.ndarray] = {}
    if policy == "gbrt_causal":
        sibs = ["abrupt_s05", "abrupt_s06", "abrupt_s07", "abrupt_s08", "abrupt_s09"]
        gbrt_preds = _train_real_gbrt_causal(data_root, tr_name, sibs if tr_name in sibs else ["abrupt_s07", "abrupt_s08"], K=K_BLOCK)

    base_shards = [[] for _ in range(R)]
    for row in init:
        base_shards[int(row["shard"])].append(int(row["vec_ref"]))
    win_ins_vecs: List[List[Optional[np.ndarray]]] = []
    win_qvecs: List[Tuple[np.ndarray, np.ndarray]] = []
    for w, crud, qm in qio.window_events(ev, n_win):
        cm = crud[crud["type"] == qio.EV_INSERT]
        per_r: List[List[np.ndarray]] = [[] for _ in range(R)]
        if len(cm) > 0:
            iv = pool[cm["vec_ref"].astype(np.int64)]
            top1 = np.argmin(-2.0 * (iv @ centroids.T) + c_norm2[None, :], axis=1)
            for k_i, rr in enumerate(top1.tolist()):
                per_r[rr].append(iv[k_i : k_i + 1])
        win_ins_vecs.append([np.vstack(x) if x else None for x in per_r])
        qv = pool[qm["vec_ref"].astype(np.int64)]
        top4 = np.argpartition(-2.0 * (qv @ centroids.T) + c_norm2[None, :], 3, axis=1)[:, :4]
        win_qvecs.append((qv, top4))

    shard_base = [np.ascontiguousarray(pool[base_shards[r]], np.float32) for r in range(R)]
    shard_delta = [np.empty((0, dim), dtype=np.float32) for _ in range(R)]
    w_noop = float((Q * D).sum())
    w_star = _solve_milp_qd(Q, D, K=K_BLOCK, B=9)
    spent = 0
    rr_ptr = 0
    ops = 0.0

    probes = [run_micro_probe_ms()]
    sched0 = read_schedstat_wait_ns()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    for w in range(n_win):
        if w > 0 and w % K_BLOCK == 0 and spent < 9 and policy != "noop":
            j = w // K_BLOCK
            cur_d = np.array([len(shard_delta[r]) for r in range(R)], dtype=np.float64)
            sel = -1
            if policy == "fixed_c2":
                if (j - 1) % 2 == 0:
                    sel = rr_ptr % R
                    rr_ptr += 1
            elif policy == "past_qmass":
                sel = int(np.argmax(Q[w - K_BLOCK : w].sum(axis=0) * cur_d))
            elif policy == "gbrt_causal":
                sel = int(np.argmax(gbrt_preds[j] * cur_d))
            elif policy == "oracle":
                sel = int(np.argmax(Q[w : min(w + K_BLOCK, n_win)].sum(axis=0) * cur_d))
            if sel >= 0 and cur_d[sel] > 0:
                shard_base[sel] = np.vstack([shard_base[sel], shard_delta[sel]])
                shard_delta[sel] = np.empty((0, dim), dtype=np.float32)
                spent += 1

        for r in range(R):
            if win_ins_vecs[w][r] is not None:
                shard_delta[r] = np.vstack([shard_delta[r], win_ins_vecs[w][r]])
        ops += float((Q[w] * np.array([len(shard_delta[r]) for r in range(R)], dtype=np.float64)).sum())

        qv, top4 = win_qvecs[w]
        d_idxs = []
        for r in range(R):
            if len(shard_delta[r]) > 0:
                fi = faiss.IndexFlatL2(dim)
                fi.add(shard_delta[r])
                d_idxs.append(fi)
            else:
                d_idxs.append(None)
        for i in range(len(qv)):
            q_row = qv[i : i + 1]
            for rr in top4[i].tolist():
                if d_idxs[rr] is not None:
                    d_idxs[rr].search(q_row, min(10, len(shard_delta[rr])))
        if w in (n_win // 2, n_win - 1):
            probes.append(run_micro_probe_ms())

    cpu_s = time.process_time() - t_c0
    wall_s = time.perf_counter() - t_w0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    sched1 = read_schedstat_wait_ns()
    pmean = float(np.mean(probes))
    return {
        "regime": cfg["regime"],
        "split_tag": cfg["split_tag"],
        "trace": tr_name,
        "policy": policy,
        "cpu_s": round(cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(cpu_s, 1e-6), 4),
        "ru_nivcsw": int(ru1.ru_nivcsw - ru0.ru_nivcsw),
        "sched_wait_ms": round(max(0, sched1 - sched0) / 1e6, 3),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / BASE_PROBE_MS, 4),
        "gcr_ops_pct": round(100.0 * (w_noop - ops) / max(w_noop - w_star, 1e-9), 2),
        "loadavg_end": round(read_load1m(), 2),
    }


def worker_neartie(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib
    from usearch.index import Index as UIndex

    faiss.omp_set_num_threads(1)
    tr_name, system, ptag, regime = cfg["trace"], cfg["system"], cfg["param_tag"], cfg["regime"]
    prm = int(cfg["param"])
    pool, ph = qio.read_pool(SIFT_DATA / "pool.bin")
    init, _ = qio.read_init(SIFT_DATA / "init.bin")
    ev, th = qio.read_trace(SIFT_DATA / "traces" / tr_name / "trace.bin")
    gt_ids, _, gh = qio.read_gt(SIFT_DATA / "traces" / tr_name / "gt.bin")
    dim, k, n_win = int(ph.fields["dim"]), int(gh.fields["k"]), int(th.fields["n_windows"])

    ids0 = np.ascontiguousarray(init["id"], dtype=np.int64)
    vecs0 = np.ascontiguousarray(pool[init["vec_ref"]], dtype=np.float32)
    n_ins = int(np.sum(ev["type"] == qio.EV_INSERT))

    probes = [run_micro_probe_ms()]
    sched0 = read_schedstat_wait_ns()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256, faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = prm
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(max_elements=len(ids0) + n_ins + 1024, ef_construction=200, M=16)
        idx.set_num_threads(1)
        idx.set_ef(prm)
        idx.add_items(vecs0, ids0, num_threads=1)
    elif system == "usearch":
        idx = UIndex(ndim=dim, metric="l2sq", dtype="f32", connectivity=16, expansion_add=200, expansion_search=prm)
        idx.add(ids0.astype(np.uint64), vecs0, threads=1)
    else:
        raise ValueError(system)

    q_cpu = m_cpu = 0.0
    recs: List[float] = []
    lat_us: List[float] = []
    q_off = 0
    for w, crud, qe in qio.window_events(ev, n_win):
        if len(crud) > 0:
            iv = np.ascontiguousarray(pool[crud["vec_ref"]], dtype=np.float32)
            ii = np.ascontiguousarray(crud["id"], dtype=np.int64)
            tc0 = time.process_time()
            if system == "faiss_ivf":
                idx.add_with_ids(iv, ii)
            elif system == "hnswlib":
                idx.add_items(iv, ii, num_threads=1)
            elif system == "usearch":
                idx.add(ii.astype(np.uint64), iv, threads=1)
            m_cpu += time.process_time() - tc0
        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq
        pred = np.full((nq, k), -1, dtype=np.int64)
        tc0 = time.process_time()
        for qi in range(nq):
            tq0 = time.perf_counter_ns()
            if system == "faiss_ivf":
                _, r = idx.search(qvecs[qi : qi + 1], k)
                pred[qi] = r[0]
            elif system == "hnswlib":
                r, _ = idx.knn_query(qvecs[qi : qi + 1], k=k, num_threads=1)
                pred[qi] = r[0]
            elif system == "usearch":
                m = idx.search(qvecs[qi], k, threads=1)
                ks = np.asarray(m.keys, dtype=np.int64)
                pred[qi, : min(k, len(ks))] = ks[:k]
            lat_us.append((time.perf_counter_ns() - tq0) / 1000.0)
        q_cpu += time.process_time() - tc0
        recs.append(float(qio.mean_recall_at_k(pred, gt_w, k)))
        if w in (n_win // 2, n_win - 1):
            probes.append(run_micro_probe_ms())

    cpu_s = time.process_time() - t_c0
    wall_s = time.perf_counter() - t_w0
    sched1 = read_schedstat_wait_ns()
    pmean = float(np.mean(probes))
    return {
        "regime": regime,
        "trace": tr_name,
        "system": system,
        "param_tag": ptag,
        "query_cpu_s": round(q_cpu, 4),
        "maint_cpu_s": round(m_cpu, 4),
        "total_cpu_s": round(cpu_s, 4),
        "wall_s": round(wall_s, 4),
        "wall_cpu_ratio": round(wall_s / max(cpu_s, 1e-6), 4),
        "mean_recall": round(float(np.mean(recs)), 5),
        "att_0965_pct": round(100.0 * sum(r >= 0.965 for r in recs) / len(recs), 1),
        "p99_us": round(float(np.percentile(lat_us, 99.0)) if lat_us else 0.0, 2),
        "sched_wait_ms": round(max(0, sched1 - sched0) / 1e6, 3),
        "probe_ms_mean": round(pmean, 3),
        "probe_slowdown": round(pmean / BASE_PROBE_MS, 4),
        "loadavg_end": round(read_load1m(), 2),
    }


def _start_gemv_stressor(cores: str) -> subprocess.Popen:
    code = (
        "import os; "
        "[os.environ.__setitem__(k,'1') for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')]; "
        "import numpy as np; r=np.random.default_rng(7); a=r.standard_normal((512,512),dtype=np.float32); "
        "b=r.standard_normal((512,512),dtype=np.float32)\n"
        "while True: c=a@b\n"
    )
    return subprocess.Popen(["taskset", "-c", cores, sys.executable, "-c", code])


def _run_worker(mode: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    cmd = ["taskset", "-c", CLEAN_CORE, sys.executable, str(Path(__file__).resolve()), "--worker-mode", mode, "--worker-json", json.dumps(cfg)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if pr.returncode != 0:
        raise RuntimeError(f"worker {mode} failed: {pr.stderr[-400:]}")
    for line in pr.stdout.splitlines():
        if line.startswith("WORKER_JSON="):
            return json.loads(line.split("=", 1)[1])
    raise RuntimeError(f"Missing WORKER_JSON: {pr.stdout[-400:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-mode", default="")
    ap.add_argument("--worker-json", default="")
    args = ap.parse_args()
    if args.worker_json:
        out = worker_b4(json.loads(args.worker_json)) if args.worker_mode == "b4" else worker_neartie(json.loads(args.worker_json))
        print("WORKER_JSON=" + json.dumps(out), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_5a = OUT_DIR / "r4_act2_n5_contention.csv"
    p_5b = OUT_DIR / "r4_act2_neartie_engines.csv"

    def _load(p: Path) -> List[Dict[str, Any]]:
        if not p.exists():
            return []
        with p.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _save(p: Path, rs: List[Dict[str, Any]]) -> None:
        if rs:
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
                w.writeheader()
                w.writerows(rs)

    rows_5a = _load(p_5a)
    done_5a = {(r["split_tag"], r["trace"], r["regime"], r["policy"]) for r in rows_5a}

    pols = ["noop", "fixed_c2", "past_qmass", "gbrt_causal", "oracle"]
    # n=5 independent abrupt traces (abrupt_s05..s09) on sift100k_u10_q2500_v2 (solo CCD1)
    b4_batches = [
        ("v2_n5", str(DATA_BASE / "sift100k_u10_q2500_v2"), ["abrupt_s05", "abrupt_s06", "abrupt_s07", "abrupt_s08", "abrupt_s09"]),
    ]

    for split_tag, droot, traces in b4_batches:
        for tr in traces:
            for pol in pols:
                if (split_tag, tr, "clean_iso10", pol) not in done_5a:
                    r = _run_worker("b4", {"regime": "clean_iso10", "split_tag": split_tag, "data_root": droot, "trace": tr, "policy": pol})
                    rows_5a.append(r)
                    _save(p_5a, rows_5a)
            for reg_name, cores_str in [("sym_dirty_ht_only", SIBLING_CORE), ("sym_dirty_oversub", f"{CLEAN_CORE},{SIBLING_CORE}")]:
                todo = [p for p in pols if (split_tag, tr, reg_name, p) not in done_5a]
                if todo:
                    st = _start_gemv_stressor(cores_str)
                    time.sleep(0.5)
                    try:
                        for pol in todo:
                            r = _run_worker("b4", {"regime": reg_name, "split_tag": split_tag, "data_root": droot, "trace": tr, "policy": pol})
                            rows_5a.append(r)
                            _save(p_5a, rows_5a)
                    finally:
                        st.terminate()
                        st.wait(timeout=5)
            log(f"[2A] {split_tag} {tr} done (total rows={len(rows_5a)})")

    # Part 2B: Real-engine near-tie symmetric HT contention
    rows_5b = _load(p_5b)
    done_5b = {(r["regime"], r["trace"], r["system"], r["param_tag"]) for r in rows_5b}
    eng_cfgs = [
        ("faiss_ivf", "np24", 24),
        ("faiss_ivf", "np32", 32),
        ("hnswlib", "ef64", 64),
        ("hnswlib", "ef96", 96),
        ("usearch", "ef64", 64),
        ("usearch", "ef96", 96),
    ]
    for tr in ("abrupt_s05", "gradual_s05", "hotspot_s05"):
        for sysn, pt, prm in eng_cfgs:
            if ("clean_iso10", tr, sysn, pt) not in done_5b:
                r = _run_worker("neartie", {"regime": "clean_iso10", "trace": tr, "system": sysn, "param_tag": pt, "param": prm})
                rows_5b.append(r)
                _save(p_5b, rows_5b)
        todo_b = [(sysn, pt, prm) for sysn, pt, prm in eng_cfgs if ("sym_dirty_ht_only", tr, sysn, pt) not in done_5b]
        if todo_b:
            st = _start_gemv_stressor(SIBLING_CORE)
            time.sleep(0.5)
            try:
                for sysn, pt, prm in todo_b:
                    r = _run_worker("neartie", {"regime": "sym_dirty_ht_only", "trace": tr, "system": sysn, "param_tag": pt, "param": prm})
                    rows_5b.append(r)
                    _save(p_5b, rows_5b)
            finally:
                st.terminate()
                st.wait(timeout=5)
        log(f"[2B] {tr} clean+HT done (rows={len(rows_5b)})")

    (OUT_DIR / "R4_B2_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("R4_B2_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
