#!/usr/bin/env python3
"""Round 5 Shuffled-Order From-Scratch Final-Window Rebuild Control (P1-2).

Addresses the Round 5 methodological check: on insert-only streams, rebuilding HNSW in
identical order + identical seed produces bit-identical recall by construction. This
script builds hnswlib (M=16, ef_c=200, ef=512) on the exact final live vector set of
GIST-960 and GloVe-100 using a uniformly shuffled insertion order and fresh random seed
(random_seed=999), isolating incremental graph drift from corpus growth / OOD queries.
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
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
import qbam_io as qio  # noqa: E402

DATA_BASE = Path(os.environ.get("DYNVECAUDIT_DATA_BASE", str(ROOT / "data")))
OUT_DIR = Path(os.environ.get("DYNVECAUDIT_OUT_DIR", str(ROOT / "results" / "exp12")))
BASE_PROBE_MS = 5.973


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


def worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import hnswlib

    ds = cfg["dataset"]
    tr = cfg["trace"]
    ef = int(cfg["ef"])
    data_root = DATA_BASE / ds
    tr_dir = data_root / "traces" / tr

    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, _ = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(tr_dir / "trace.bin")
    gt_ids, _, gh = qio.read_gt(tr_dir / "gt.bin")
    dim = int(ph.fields["dim"])
    k = int(gh.fields["k"])
    n_win = int(th.fields["n_windows"])

    live_map: Dict[int, int] = {
        int(iid): int(vr)
        for iid, vr in zip(init["id"].tolist(), init["vec_ref"].tolist())
    }
    final_qvecs = None
    final_gt = None
    q_off = 0
    for w, crud, qe in qio.window_events(ev, n_win):
        for eid in crud[crud["type"] == qio.EV_ERASE]["id"].tolist():
            live_map.pop(int(eid), None)
        for upd in crud[crud["type"] == qio.EV_UPDATE]:
            live_map[int(upd["id"])] = int(upd["vec_ref"])
        for ins in crud[crud["type"] == qio.EV_INSERT]:
            live_map[int(ins["id"])] = int(ins["vec_ref"])
        nq = int(len(qe))
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq
        if w == n_win - 1:
            final_qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
            final_gt = gt_w

    live_ids = np.array(list(live_map.keys()), dtype=np.int64)
    live_vrefs = np.array(list(live_map.values()), dtype=np.int64)
    rng = np.random.default_rng(999)
    perm = rng.permutation(len(live_ids))
    shuf_ids = np.ascontiguousarray(live_ids[perm], dtype=np.int64)
    shuf_vecs = np.ascontiguousarray(pool[live_vrefs[perm]], dtype=np.float32)

    p0 = run_micro_probe_ms()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    idx = hnswlib.Index(space="l2", dim=dim)
    idx.init_index(max_elements=len(shuf_ids), ef_construction=200, M=16, random_seed=999)
    idx.set_num_threads(1)
    idx.add_items(shuf_vecs, shuf_ids, num_threads=1)
    idx.set_ef(ef)
    build_cpu_s = time.process_time() - t_c0

    tq0 = time.process_time()
    pred = np.full((len(final_qvecs), k), -1, dtype=np.int64)
    for i in range(len(final_qvecs)):
        r, _ = idx.knn_query(final_qvecs[i : i + 1], k=k, num_threads=1)
        pred[i] = r[0]
    query_cpu_s = time.process_time() - tq0
    wall_s = time.perf_counter() - t_w0
    p1 = run_micro_probe_ms()
    probe_mean = 0.5 * (p0 + p1)
    shuf_rec = float(qio.mean_recall_at_k(pred, final_gt, k))

    return {
        "dataset": ds,
        "trace": tr,
        "system": "hnswlib",
        "param_tag": f"M16_efc200_ef{ef}_shuf999",
        "n_live": int(len(shuf_ids)),
        "shuffled_final_recall": round(shuf_rec, 5),
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(query_cpu_s, 3),
        "wall_cpu_ratio": round(wall_s / max(build_cpu_s + query_cpu_s, 1e-9), 4),
        "probe_ms_mean": round(probe_mean, 3),
        "probe_slowdown": round(probe_mean / BASE_PROBE_MS, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--core", default="2")
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "r5_shuffled_rebuild.csv"
    jobs = [
        {"dataset": "gist960_u10", "trace": "abrupt_s05", "ef": 512},
        {"dataset": "gist960_u10", "trace": "gradual_s05", "ef": 512},
        {"dataset": "glove100_u10_q2500", "trace": "abrupt_s00", "ef": 512},
        {"dataset": "glove100_u10_q2500", "trace": "gradual_s00", "ef": 512},
    ]
    rows: List[Dict[str, Any]] = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    for cfg in jobs:
        cmd = ["taskset", "-c", args.core, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
        pr = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        res = next(json.loads(l.split("=", 1)[1]) for l in reversed(pr.stdout.splitlines()) if l.startswith("WORKER_JSON="))
        res["core"] = args.core
        rows.append(res)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        log(f"OK core={args.core} {cfg['dataset']} {cfg['trace']}: shuf_rec={res['shuffled_final_recall']} build={res['build_cpu_s']}s probe={res['probe_slowdown']}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
