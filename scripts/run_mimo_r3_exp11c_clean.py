#!/usr/bin/env python3
"""Clean isolated Core-8 GIST-960 frontier re-timing on Ryzen-9950X (zero TWC background contention).

Re-runs key frontier configs on abrupt_s05, hotspot_s05, gradual_s05 with co-scheduled GEMV probe
so every timing row in results/exp11c_gist_calibration/exp11c_gist_clean_core8.csv passes Check P.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import run_mimo_exp11e_f_quake_glove as e11  # noqa: E402

WORK_DIR = Path(".")
OUT_DIR = WORK_DIR / "results" / "exp11c_gist_calibration"
RAW_DIR = OUT_DIR / "raw_jsonl_clean"
DATA_ROOT = Path("data/gist960_u10")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=int, default=8)
    ap.add_argument("--max-load", type=float, default=2.0)
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "exp11c_gist_clean_core8.csv"

    traces = ["abrupt_s05", "hotspot_s05", "gradual_s05"]
    engines = [
        ("faiss_ivf", "np32", {"nlist": 256, "nprobe": 32, "retrain_every": 0}),
        ("faiss_ivf", "np48", {"nlist": 256, "nprobe": 48, "retrain_every": 0}),
        ("faiss_ivf", "np64", {"nlist": 256, "nprobe": 64, "retrain_every": 0}),
        ("hnswlib_mut", "ef384", {"ef": 384, "M": 16, "ef_construction": 200}),
        ("hnswlib_mut", "ef512", {"ef": 512, "M": 16, "ef_construction": 200}),
        ("diskann", "L192", {"search_L": 192, "R": 32, "Lbuild": 100}),
        ("diskann", "L256", {"search_L": 256, "R": 32, "Lbuild": 100}),
        ("usearch_mut", "ef384", {"ef": 384, "M": 16, "ef_construction": 200}),
    ]

    wh_script = WORK_DIR / "external_harness" / "window_harness.py"
    ext_src = Path("./external")
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "QBAM_EXTERNAL_ROOT": str(ext_src),
        "PYTHONPATH": f"{WORK_DIR / 'pydeps'}:{ext_src / 'tools'}",
    })
    py_exe = "python3"

    rows: List[Dict[str, Any]] = []
    total = len(traces) * len(engines)
    idx = 0
    for tr in traces:
        if not (DATA_ROOT / "traces" / tr / "gt.bin").exists():
            continue
        for sys_n, ptag, bl in engines:
            idx += 1
            e11.wait_quiet_host(max_load=args.max_load)
            jsonl = RAW_DIR / f"gist960__{tr}__{sys_n}__{ptag}.jsonl"
            cmd = [
                "taskset", "-c", str(args.core), py_exe, str(wh_script),
                "--system", sys_n, "--trace", tr, "--data-root", str(DATA_ROOT),
                "--bl-args", json.dumps(bl), "--pin-cpu", str(args.core),
                "--force", "--out", str(jsonl),
            ]
            if sys_n == "diskann":
                cmd += ["--R", "32", "--Lbuild", "100", "--search-L", str(bl["search_L"]), "--build-threads", "1"]
            p0 = e11.run_micro_probe_ms()
            t0 = time.perf_counter()
            pr = subprocess.run(cmd, env=env, capture_output=True, text=True)
            wall_s = time.perf_counter() - t0
            p1 = e11.run_micro_probe_ms()
            if pr.returncode != 0 or not jsonl.exists():
                e11.log(f"[{idx}/{total}] FAIL {jsonl.name}: {pr.stderr[-240:]}")
                continue
            summ = e11.summarize_jsonl(jsonl, wall_s)
            probe_mean = round(0.5 * (p0 + p1), 3)
            probe_sd = round(probe_mean / e11.BASE_PROBE_MS, 4)
            row = {
                "suite": "exp11c_gist_clean_core8", "workload": "gist960", "trace": tr,
                "system": sys_n, "param_tag": ptag, **summ,
                "probe_ms_mean": probe_mean, "probe_slowdown": probe_sd,
                "gate4_flagged": bool(summ["wall_cpu_ratio"] > 1.18 or probe_sd > 1.25),
            }
            rows.append(row)
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(rows)
            e11.log(f"[{idx}/{total}] OK {jsonl.name}: cpu={row['total_cpu_ms']/1000:.2f}s rec={row['mean_recall']} att={row['att_0965_pct']}% w/C={row['wall_cpu_ratio']} probe={probe_sd}x")

    (OUT_DIR / "EXP11C_CLEAN_DONE.flag").write_text("ok\n", encoding="utf-8")
    e11.log("EXP11C_CLEAN_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
