#!/usr/bin/env python3
"""Round 4 Track B1 (Ryzen-9950X bare-metal host):
  Part 1A: From-Scratch Final-Window Rebuild Control across GIST-960, SIFT-128 CRUD-30%, and GloVe-100.
           Tests whether late-window graph decay disappears when building fresh from scratch on the exact
           final-window live vector set with identical (M, ef_c, ef).
  Part 1B: GIST-960 Construction-Degree M in {16, 32, 48} & ef_construction in {200, 400} Ablation
           against FAISS-IVF (np48) across abrupt_s05 and gradual_s05 (with from-scratch final control too).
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


def worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import faiss
    import hnswlib
    from usearch.index import Index as UIndex

    faiss.omp_set_num_threads(1)
    data_root = DATA_BASE / cfg["dataset"]
    tr_dir = data_root / "traces" / cfg["trace"]
    system = cfg["system"]
    ptag = cfg["param_tag"]
    prm = cfg["params"]

    pool, ph = qio.read_pool(data_root / "pool.bin")
    init, _ = qio.read_init(data_root / "init.bin")
    ev, th = qio.read_trace(tr_dir / "trace.bin")
    gt_ids, _, gh = qio.read_gt(tr_dir / "gt.bin")
    dim = int(ph.fields["dim"])
    k = int(gh.fields["k"])
    n_win = int(th.fields["n_windows"])

    ids0 = np.ascontiguousarray(init["id"], dtype=np.int64)
    vrefs0 = np.ascontiguousarray(init["vec_ref"], dtype=np.int64)
    vecs0 = np.ascontiguousarray(pool[vrefs0], dtype=np.float32)
    n_ins = int(np.sum(ev["type"] == qio.EV_INSERT))

    # Maintain exact live id -> vec_ref map for from-scratch final-window rebuild control
    live_map: Dict[int, int] = {int(iid): int(vr) for iid, vr in zip(ids0.tolist(), vrefs0.tolist())}

    p0 = run_micro_probe_ms()
    t_w0 = time.perf_counter()
    t_b0 = time.process_time()
    if system == "faiss_ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, int(prm["nlist"]), faiss.METRIC_L2)
        idx.train(vecs0[: min(65536, len(vecs0))])
        idx.add_with_ids(vecs0, ids0)
        idx.nprobe = int(prm["nprobe"])
    elif system == "hnswlib":
        idx = hnswlib.Index(space="l2", dim=dim)
        idx.init_index(
            max_elements=len(ids0) + n_ins + 4096,
            ef_construction=int(prm["ef_c"]),
            M=int(prm["M"]),
            allow_replace_deleted=True,
        )
        idx.set_num_threads(1)
        idx.add_items(vecs0, ids0, num_threads=1)
        idx.set_ef(int(prm["ef"]))
    elif system == "usearch":
        idx = UIndex(
            ndim=dim, metric="l2sq", dtype="f32",
            connectivity=int(prm["M"]), expansion_add=int(prm["ef_c"]), expansion_search=int(prm["ef"]),
        )
        idx.add(ids0.astype(np.uint64), vecs0, threads=1)
    else:
        raise ValueError(system)
    build_cpu_s = time.process_time() - t_b0

    q_cpu_s = m_cpu_s = 0.0
    recs: List[float] = []
    p99s: List[float] = []
    q_off = 0
    final_qvecs = None
    final_gt = None

    for w, crud, qe in qio.window_events(ev, n_win):
        ins_ev = crud[crud["type"] == qio.EV_INSERT]
        era_ev = crud[crud["type"] == qio.EV_ERASE]
        upd_ev = crud[crud["type"] == qio.EV_UPDATE]

        for eid in era_ev["id"].tolist():
            live_map.pop(int(eid), None)
        for uid, uvr in zip(upd_ev["id"].tolist(), upd_ev["vec_ref"].tolist()):
            live_map[int(uid)] = int(uvr)
        for iid, ivr in zip(ins_ev["id"].tolist(), ins_ev["vec_ref"].tolist()):
            live_map[int(iid)] = int(ivr)

        tm0 = time.process_time()
        if len(era_ev) > 0:
            eids = np.ascontiguousarray(era_ev["id"], dtype=np.int64)
            if system == "faiss_ivf":
                idx.remove_ids(eids)
            elif system == "hnswlib":
                for eid in eids.tolist():
                    idx.mark_deleted(int(eid))
            elif system == "usearch":
                for eid in eids.tolist():
                    idx.remove(int(eid))
        if len(upd_ev) > 0:
            uv = np.ascontiguousarray(pool[upd_ev["vec_ref"]], dtype=np.float32)
            uids = np.ascontiguousarray(upd_ev["id"], dtype=np.int64)
            if system == "faiss_ivf":
                idx.remove_ids(uids)
                idx.add_with_ids(uv, uids)
            elif system == "hnswlib":
                idx.add_items(uv, uids, num_threads=1)
            elif system == "usearch":
                for uid in uids.tolist():
                    idx.remove(int(uid))
                idx.add(uids.astype(np.uint64), uv, threads=1)
        if len(ins_ev) > 0:
            iv = np.ascontiguousarray(pool[ins_ev["vec_ref"]], dtype=np.float32)
            iids = np.ascontiguousarray(ins_ev["id"], dtype=np.int64)
            if system == "faiss_ivf":
                idx.add_with_ids(iv, iids)
            elif system == "hnswlib":
                idx.add_items(iv, iids, num_threads=1, replace_deleted=(len(era_ev) > 0))
            elif system == "usearch":
                idx.add(iids.astype(np.uint64), iv, threads=1)
        m_cpu_s += time.process_time() - tm0

        nq = int(len(qe))
        qvecs = np.ascontiguousarray(pool[qe["vec_ref"]], dtype=np.float32)
        gt_w = gt_ids[q_off : q_off + nq]
        q_off += nq
        if w == n_win - 1:
            final_qvecs = qvecs
            final_gt = gt_w

        pred = np.full((nq, k), -1, dtype=np.int64)
        lat: List[float] = []
        tq0 = time.process_time()
        for i in range(nq):
            t0 = time.perf_counter_ns()
            if system == "faiss_ivf":
                _, r = idx.search(qvecs[i : i + 1], k)
                pred[i] = r[0]
            elif system == "hnswlib":
                r, _ = idx.knn_query(qvecs[i : i + 1], k=k, num_threads=1)
                pred[i] = r[0]
            elif system == "usearch":
                m = idx.search(qvecs[i], k, threads=1)
                ks = np.asarray(m.keys, dtype=np.int64)
                pred[i, : min(k, len(ks))] = ks[:k]
            lat.append((time.perf_counter_ns() - t0) / 1000.0)
        q_cpu_s += time.process_time() - tq0
        recs.append(float(qio.mean_recall_at_k(pred, gt_w, k)))
        p99s.append(float(np.percentile(lat, 99.0)) if lat else 0.0)

    wall_s = time.perf_counter() - t_w0
    p1 = run_micro_probe_ms()
    probe_mean = 0.5 * (p0 + p1)

    # From-scratch final-window rebuild control using EXACT final live set & identical knobs
    scratch_rec = -1.0
    scratch_build_s = -1.0
    if cfg.get("do_rebuild_control", False) and system != "faiss_ivf" and final_qvecs is not None:
        live_ids = np.array(sorted(live_map.keys()), dtype=np.int64)
        live_vrefs = np.array([live_map[int(lid)] for lid in live_ids], dtype=np.int64)
        live_vecs = np.ascontiguousarray(pool[live_vrefs], dtype=np.float32)
        tb_sc0 = time.process_time()
        if system == "hnswlib":
            sidx = hnswlib.Index(space="l2", dim=dim)
            sidx.init_index(max_elements=len(live_ids) + 1024, ef_construction=int(prm["ef_c"]), M=int(prm["M"]))
            sidx.set_num_threads(1)
            sidx.add_items(live_vecs, live_ids, num_threads=1)
            sidx.set_ef(int(prm["ef"]))
        else:
            sidx = UIndex(
                ndim=dim, metric="l2sq", dtype="f32",
                connectivity=int(prm["M"]), expansion_add=int(prm["ef_c"]), expansion_search=int(prm["ef"]),
            )
            sidx.add(live_ids.astype(np.uint64), live_vecs, threads=1)
        scratch_build_s = time.process_time() - tb_sc0
        spred = np.full((len(final_qvecs), k), -1, dtype=np.int64)
        for i in range(len(final_qvecs)):
            if system == "hnswlib":
                r, _ = sidx.knn_query(final_qvecs[i : i + 1], k=k, num_threads=1)
                spred[i] = r[0]
            else:
                m = sidx.search(final_qvecs[i], k, threads=1)
                ks = np.asarray(m.keys, dtype=np.int64)
                spred[i, : min(k, len(ks))] = ks[:k]
        scratch_rec = float(qio.mean_recall_at_k(spred, final_gt, k))

    tot_cpu_s = q_cpu_s + m_cpu_s
    t1 = max(1, n_win // 3)
    return {
        "suite": cfg["suite"],
        "dataset": cfg["dataset"],
        "trace": cfg["trace"],
        "system": system,
        "param_tag": ptag,
        "M": prm.get("M", -1),
        "ef_c": prm.get("ef_c", -1),
        "ef_or_np": prm.get("ef", prm.get("nprobe", -1)),
        "build_cpu_s": round(build_cpu_s, 3),
        "query_cpu_s": round(q_cpu_s, 3),
        "maint_cpu_s": round(m_cpu_s, 3),
        "total_cpu_s": round(tot_cpu_s, 3),
        "wall_s": round(wall_s, 3),
        "wall_cpu_ratio": round(wall_s / max(tot_cpu_s + build_cpu_s, 1e-6), 4),
        "first_third_recall": round(float(np.mean(recs[:t1])), 5),
        "mid_third_recall": round(float(np.mean(recs[t1 : 2 * t1])), 5),
        "last_third_recall": round(float(np.mean(recs[-t1:])), 5),
        "final_window_recall": round(float(recs[-1]), 5),
        "from_scratch_final_recall": round(scratch_rec, 5) if scratch_rec >= 0 else -1.0,
        "rebuild_delta_recall": round(scratch_rec - float(recs[-1]), 5) if scratch_rec >= 0 else 0.0,
        "from_scratch_build_cpu_s": round(scratch_build_s, 3) if scratch_build_s >= 0 else -1.0,
        "mean_recall": round(float(np.mean(recs)), 5),
        "min_recall": round(float(np.min(recs)), 5),
        "att_0965_pct": round(100.0 * sum(1 for r in recs if r >= 0.965) / n_win, 1),
        "mean_p99_us": round(float(np.mean(p99s)), 2),
        "probe_ms_mean": round(probe_mean, 3),
        "probe_slowdown": round(probe_mean / BASE_PROBE_MS, 4),
        "peak_rss_mb": peak_rss_mb(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--cores", default="12,13,14,15")
    ap.add_argument("--only-suite", default="all")
    args = ap.parse_args()
    if args.worker_json:
        print("WORKER_JSON=" + json.dumps(worker(json.loads(args.worker_json))), flush=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_rb = OUT_DIR / "r4_rebuild_control.csv"
    out_gm = OUT_DIR / "r4_gist960_M_ablation.csv"

    jobs: List[Dict[str, Any]] = []
    if args.only_suite in ("all", "rebuild"):
        # Prioritize delete-churn CRUD-30% & GloVe-100 first, then GIST-960
        for tr in ("abrupt_s05", "abrupt_s06"):
            for sysn, prm, pt in [
                ("hnswlib", {"M": 16, "ef_c": 200, "ef": 64}, "M16_efc200_ef64"),
                ("hnswlib", {"M": 16, "ef_c": 200, "ef": 128}, "M16_efc200_ef128"),
                ("usearch", {"M": 16, "ef_c": 200, "ef": 128}, "M16_efc200_ef128"),
            ]:
                jobs.append({"suite": "rebuild", "dataset": "sift100k_u10_q2500_crud30v2", "trace": tr, "system": sysn, "param_tag": pt, "params": prm, "do_rebuild_control": True})
        for tr in ("abrupt_s00", "gradual_s00"):
            for ef in (256, 512):
                jobs.append({"suite": "rebuild", "dataset": "glove100_u10_q2500", "trace": tr, "system": "hnswlib", "param_tag": f"M16_efc200_ef{ef}", "params": {"M": 16, "ef_c": 200, "ef": ef}, "do_rebuild_control": True})
        for tr in ("abrupt_s05", "gradual_s05", "hotspot_s05"):
            for ef in (256, 512):
                jobs.append({"suite": "rebuild", "dataset": "gist960_u10", "trace": tr, "system": "hnswlib", "param_tag": f"M16_efc200_ef{ef}", "params": {"M": 16, "ef_c": 200, "ef": ef}, "do_rebuild_control": True})

    if args.only_suite in ("all", "gistM"):
        # Skip duplicate M16 (covered in rebuild suite) & skip redundant from-scratch on insert-only GIST
        gm_cfgs = [
            ("faiss_ivf", "np48", {"nlist": 256, "nprobe": 48}),
            ("hnswlib", "M32_efc200_ef256", {"M": 32, "ef_c": 200, "ef": 256}),
            ("hnswlib", "M32_efc400_ef512", {"M": 32, "ef_c": 400, "ef": 512}),
            ("hnswlib", "M48_efc400_ef256", {"M": 48, "ef_c": 400, "ef": 256}),
            ("hnswlib", "M48_efc400_ef512", {"M": 48, "ef_c": 400, "ef": 512}),
        ]
        for tr in ("abrupt_s05", "gradual_s05"):
            for sysn, pt, prm in gm_cfgs:
                jobs.append({"suite": "gistM", "dataset": "gist960_u10", "trace": tr, "system": sysn, "param_tag": pt, "params": prm, "do_rebuild_control": False})

    def _load(p: Path) -> List[Dict[str, Any]]:
        if not p.exists():
            return []
        with p.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _save(p: Path, rs: List[Dict[str, Any]]) -> None:
        if not rs:
            return
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)

    rows_rb = _load(out_rb)
    rows_gm = _load(out_gm)
    done_rb = {(r["dataset"], r["trace"], r["system"], r["param_tag"]) for r in rows_rb}
    done_gm = {(r["dataset"], r["trace"], r["system"], r["param_tag"]) for r in rows_gm}

    todo = []
    for j in jobs:
        key = (j["dataset"], j["trace"], j["system"], j["param_tag"])
        if j["suite"] == "rebuild" and key in done_rb:
            continue
        if j["suite"] == "gistM" and key in done_gm:
            continue
        todo.append(j)

    cores = [c.strip() for c in args.cores.split(",") if c.strip()]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    running: Dict[str, Tuple[subprocess.Popen, Dict[str, Any], int]] = {}

    while todo or running:
        for c in cores:
            if c not in running and todo:
                cfg = todo.pop(0)
                cmd = ["taskset", "-c", c, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
                running[c] = (subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env), cfg, 0)
        time.sleep(2.0)
        for c in list(running):
            p, cfg, retries = running[c]
            if p.poll() is None:
                continue
            so, se = p.communicate()
            del running[c]
            res = next((json.loads(l.split("=", 1)[1]) for l in reversed(so.splitlines()) if l.startswith("WORKER_JSON=")), None)
            if res is None:
                log(f"FAIL core={c} {cfg['suite']} {cfg['dataset']} {cfg['trace']} {cfg['param_tag']}: {se[-300:]}")
                continue
            if float(res["probe_slowdown"]) > 1.25 and retries < 2:
                log(f"RETRY (probe={res['probe_slowdown']}x) core={c} {cfg['trace']} {cfg['param_tag']}")
                cmd = ["taskset", "-c", c, sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
                running[c] = (subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env), cfg, retries + 1)
                continue
            res["core"] = c
            if cfg["suite"] == "rebuild":
                rows_rb.append(res)
                _save(out_rb, rows_rb)
            else:
                rows_gm.append(res)
                _save(out_gm, rows_gm)
            log(f"OK core={c} [{cfg['suite']}] {cfg['dataset']} {cfg['trace']} {cfg['param_tag']}: cpu={res['total_cpu_s']}s att={res['att_0965_pct']}% final={res['final_window_recall']} scratch={res['from_scratch_final_recall']} delta={res['rebuild_delta_recall']} probe={res['probe_slowdown']}x")

    (OUT_DIR / "R4_B1_DONE.flag").write_text("ok\n", encoding="utf-8")
    log("R4_B1_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
