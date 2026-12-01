#!/usr/bin/env python3
"""Out-of-sample (zero-leakage) prospective validation of the cost-aware break-even criterion.

Evaluates hat{lambda}_cal < lambda*(pi) using strictly held-out calibration workloads
(never touching test-workload CPU timings) across:
  1. Leave-One-Stream-Family-Out (LOSO) on Xeon 3x3 online real-stream bridge (54 active runs).
  2. Zero-maintenance pre-run LOSO using only initial 100K build CPU + No-Op delta-scan CPU.
  3. Bidirectional cross-regime transfer between Synthetic SIFT-128 Xeon (273 active runs,
     where graph engines save CPU under pacing) and Real-Stream Xeon (54 active runs, where
     the same graph engines lose CPU).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
N_INIT = 100_000.0


def main() -> None:
    r7 = pd.read_csv(RES / "exp12" / "r7_xeon_realstream_3x3_bridge.csv")
    r7_noop = r7[r7["policy"] == "noop"][
        ["stream", "engine", "total_cpu_s", "build_cpu_s", "delta_scan_cpu_s", "w_noop"]
    ].rename(columns={"total_cpu_s": "noop_total", "build_cpu_s": "noop_build", "delta_scan_cpu_s": "noop_dscan"})
    r7_act = r7[r7["policy"] != "noop"].merge(r7_noop, on=["stream", "engine"])
    r7_act["net_delta"] = r7_act["total_cpu_s"] - r7_act["noop_total"]
    r7_act["actual_saves"] = r7_act["net_delta"] < 0

    b1 = pd.read_csv(RES / "exp11" / "exp11b_paced_bridge.csv")
    b2 = pd.read_csv(RES / "exp11" / "exp11b_hnsw_paced_bridge.csv")
    syn = pd.concat([b1, b2], ignore_index=True)
    sim = pd.DataFrame(json.loads((RES / "exp12" / "exp11b_exact_lambda_star.json").read_text(encoding="utf-8")))
    m = syn.merge(sim, on=["trace", "tsw", "policy"], how="left")
    max_ops_diff = float((m["exact_scan_ops"] - m["exact_ops_sim"]).abs().max())
    assert max_ops_diff == 0.0, f"Scan-ops mismatch: {max_ops_diff}"

    syn_noop = m[m["policy"] == "noop"][["engine", "trace", "tsw", "total_cpu_s"]].rename(
        columns={"total_cpu_s": "noop_total"}
    )
    syn_act = m[m["policy"] != "noop"].merge(syn_noop, on=["engine", "trace", "tsw"])
    syn_act["net_delta"] = syn_act["total_cpu_s"] - syn_act["noop_total"]
    syn_act["actual_saves"] = syn_act["net_delta"] < 0

    # 1. In-sample model consistency on Xeon 3x3 real streams
    insample_ok = int(((r7_act["lambda_emp"] < r7_act["lambda_star"]) == r7_act["actual_saves"]).sum())

    # 2. LOSO active calibration & LOSO build+No-Op-only calibration on Xeon 3x3 real streams
    loso_act_ok = 0
    loso_noop_ok = 0
    loso_rel_errs = []
    for _, row in r7_act.iterrows():
        cal_a = r7_act[(r7_act["engine"] == row["engine"]) & (r7_act["family"] != row["family"])]
        lam_a = (cal_a["rebuild_cpu_s"].sum() / cal_a["n_rebuilt"].sum()) / (cal_a["delta_scan_cpu_s"].sum() / cal_a["w_pi"].sum())
        loso_act_ok += int((lam_a < row["lambda_star"]) == row["actual_saves"])
        loso_rel_errs.append(abs(lam_a - row["lambda_emp"]) / row["lambda_emp"] * 100.0)

        cal_n = r7[(r7["policy"] == "noop") & (r7["engine"] == row["engine"]) & (r7["family"] != row["family"])]
        lam_n = (cal_n["build_cpu_s"].sum() / (len(cal_n) * N_INIT)) / (cal_n["delta_scan_cpu_s"].sum() / cal_n["w_noop"].sum())
        loso_noop_ok += int((lam_n < row["lambda_star"]) == row["actual_saves"])

    # 3. Cross-regime: Synthetic SIFT-128 -> Real-Stream Xeon (54 runs)
    syn_cal = {}
    for eng, g in syn.groupby("engine"):
        slopes = []
        for _, gg in g.groupby(["trace", "tsw"]):
            x, y = gg["exact_scan_ops"].values, gg["query_cpu_s"].values
            if np.std(x) > 0:
                slopes.append(float(np.polyfit(x, y, 1)[0]))
        c_scan = float(np.median(slopes))
        c_reb = float(g["build_cpu_s"].median()) / N_INIT
        syn_cal[eng] = round(c_reb / c_scan, 1)
    syn_to_real_ok = int(((r7_act["engine"].map(syn_cal) < r7_act["lambda_star"]) == r7_act["actual_saves"]).sum())

    # 4. Cross-regime: Real-Stream Xeon -> Synthetic SIFT-128 Xeon (273 runs)
    r7_cal_act = {}
    r7_cal_noop = {}
    for eng in sorted(r7["engine"].unique()):
        ga = r7_act[r7_act["engine"] == eng]
        r7_cal_act[eng] = round(
            float((ga["rebuild_cpu_s"].sum() / ga["n_rebuilt"].sum()) / (ga["delta_scan_cpu_s"].sum() / ga["w_pi"].sum())),
            1,
        )
        gn = r7[(r7["policy"] == "noop") & (r7["engine"] == eng)]
        r7_cal_noop[eng] = round(
            float((gn["build_cpu_s"].sum() / (len(gn) * N_INIT)) / (gn["delta_scan_cpu_s"].sum() / gn["w_noop"].sum())),
            1,
        )

    ok_r2s_act = (syn_act["engine"].map(r7_cal_act) < syn_act["lambda_star"]) == syn_act["actual_saves"]
    ok_r2s_noop = (syn_act["engine"].map(r7_cal_noop) < syn_act["lambda_star"]) == syn_act["actual_saves"]
    pq_mask = syn_act["policy"].isin(["past_qmass", "past_qmass_paced"])
    gr_c2_mask = syn_act["engine"].isin(["sharded_hnswlib", "sharded_usearch"]) & (syn_act["policy"] == "fixed_c2")

    summary = {
        "max_scan_ops_diff": max_ops_diff,
        "r7_active_n": int(len(r7_act)),
        "r7_insample_ok": insample_ok,
        "r7_loso_active_ok": loso_act_ok,
        "r7_loso_noop_build_ok": loso_noop_ok,
        "r7_loso_median_rel_err_pct": round(float(np.median(loso_rel_errs)), 2),
        "syn_cal_lambda": syn_cal,
        "syn_to_real_ok": syn_to_real_ok,
        "syn_active_n": int(len(syn_act)),
        "r7_cal_active_lambda": r7_cal_act,
        "r7_cal_noop_build_lambda": r7_cal_noop,
        "real_to_syn_active_ok": int(ok_r2s_act.sum()),
        "real_to_syn_active_pct": round(100.0 * float(ok_r2s_act.mean()), 2),
        "real_to_syn_pq_ok": int(ok_r2s_act[pq_mask].sum()),
        "real_to_syn_pq_n": int(pq_mask.sum()),
        "real_to_syn_noop_ok": int(ok_r2s_noop.sum()),
        "real_to_syn_noop_pct": round(100.0 * float(ok_r2s_noop.mean()), 2),
        "real_to_syn_noop_graph_c2_ok": int(ok_r2s_noop[gr_c2_mask].sum()),
        "real_to_syn_noop_graph_c2_n": int(gr_c2_mask.sum()),
        "combined_cross_regime_active_ok": syn_to_real_ok + int(ok_r2s_act.sum()),
        "combined_cross_regime_noop_ok": syn_to_real_ok + int(ok_r2s_noop.sum()),
        "combined_cross_regime_n": int(len(r7_act) + len(syn_act)),
    }
    out_p = RES / "exp12" / "r7_cost_criterion_oos_audit.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
