#!/usr/bin/env python3
"""Round 6 Reviewer-3 Experiment 1 (Analysis): Check Q Granularity, Equal-Tolerance & Sampling-Noise Audit.

Addresses Reviewer 3 Concern #1:
  (1) Equal-tolerance check across T=40 (38/40 = 95%) vs T=10 (10/10 = 95% -> 100%) workloads
      across ALL 17 primary workloads (163 IVF/Graph configs) from `act1_engine_configs.csv`:
      - Baseline: >=95% on all
      - Strict-Equal: 100% on all (40/40 and 10/10 strictly zero-miss)
      - Equal-Or-Looser-10w: >=95% on T=40 (<=2 misses), >=90% on T=10 (<=1 miss)
      - Uniform-90%: >=90% on all
  (2) Query-sampling noise audit on the 21 matched-threshold (tau=0.965) hidden failures:
      quantifies how far min_recall drops below tau in units of per-window sampling SE
      sigma = sqrt(tau*(1-tau)/n_q) (n_q=2500 for 100K -> SE=0.00368; n_q=500 for >=1M/Wiki -> SE=0.00822).
  (3) Post-hoc exact window-count & width re-aggregation (T in {40, 20, 10, 5}) and
      query-count bootstrap fluctuation (n_q in {250, 500, 1000, 2500} x 500 resamples)
      on the per-query Recall@10 matrices collected on Dual Xeon (`perquery_hits_*.npz`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "exp12" / "r6_checkq_granularity_audit.json"


def _workload_meta(wl: str) -> Dict[str, Any]:
    is_10w = any(k in wl for k in ("1M", "5M", "10M", "768-d"))
    return {
        "n_windows": 10 if is_10w else 40,
        "n_queries": 500 if is_10w else 2500,
    }


def analyze_17_workloads() -> Dict[str, Any]:
    df = pd.read_csv(RES / "paper_tables" / "act1_engine_configs.csv")
    df = df[df["family"].isin(["IVF", "Graph"])].copy()
    df["n_win"] = df["workload"].map(lambda w: _workload_meta(w)["n_windows"])
    df["n_q"] = df["workload"].map(lambda w: _workload_meta(w)["n_queries"])
    # Upper-bound per-window Recall@10 SE at tau=0.965 (conservative Bernoulli bound; query recall@10 variance <= p(1-p)/nq)
    df["se_965"] = np.sqrt(0.965 * 0.035 / df["n_q"])
    df["z_drop_965"] = (0.965 - df["min_rec"]) / df["se_965"]

    # 1. Equal-tolerance floor variants
    variants = {
        "baseline_95_all": lambda d: d["min_att"] >= 95.0,
        "strict_equal_100_all": lambda d: d["min_att"] >= 99.99,
        "relaxed_10w_90_vs_40w_95": lambda d: np.where(d["n_win"] == 10, d["min_att"] >= 90.0, d["min_att"] >= 95.0),
        "uniform_90_all": lambda d: d["min_att"] >= 90.0,
    }
    var_summary: Dict[str, Any] = {}
    for name, fn in variants.items():
        passed_mean = df["rec"] >= 0.965
        passed_floor = pd.Series(fn(df), index=df.index, dtype=bool)
        hidden = df[passed_mean & (~passed_floor)]
        top1_flips = 0
        graph_flips = 0
        graph_tot = 0
        ivf_wins = 0
        comp_pairs = 0
        ratios = []
        for wl, sub in df.groupby("workload"):
            m_ok = sub[sub["rec"] >= 0.965]
            f_ok = sub[passed_floor.loc[sub.index]]
            if len(m_ok) and len(f_ok):
                c0 = m_ok.sort_values("cpu_s").iloc[0]
                c1 = f_ok.sort_values("cpu_s").iloc[0]
                if (c0["system"], c0["tag"]) != (c1["system"], c1["tag"]):
                    top1_flips += 1
            mg = m_ok[m_ok["family"] == "Graph"]
            fg = f_ok[f_ok["family"] == "Graph"]
            if len(mg) and len(fg):
                graph_tot += 1
                if (mg.sort_values("cpu_s").iloc[0]["system"], mg.sort_values("cpu_s").iloc[0]["tag"]) != (
                    fg.sort_values("cpu_s").iloc[0]["system"],
                    fg.sort_values("cpu_s").iloc[0]["tag"],
                ):
                    graph_flips += 1
            fi = f_ok[f_ok["family"] == "IVF"]
            if len(fi) and len(fg):
                comp_pairs += 1
                ci = float(fi["cpu_s"].min())
                cg = float(fg["cpu_s"].min())
                if ci < cg:
                    ivf_wins += 1
                ratios.append(cg / ci)
        var_summary[name] = {
            "matched_0965_hidden_cfgs": int(len(hidden)),
            "matched_0965_top1_flips": f"{top1_flips}/{df['workload'].nunique()}",
            "matched_0965_graph_flips": f"{graph_flips}/{graph_tot}",
            "ivf_cpu_wins": f"{ivf_wins}/{comp_pairs}",
            "graph_over_ivf_ratio_range": [round(min(ratios), 2), round(max(ratios), 2)] if ratios else [],
        }

    # 2. Sampling noise audit on the 21 matched tau=0.965 hidden failures
    hid21 = df[(df["rec"] >= 0.965) & (df["min_att"] < 95.0)].copy()
    noise_audit = {
        "n_hidden_matched_0965": int(len(hid21)),
        "exceed_1_645_se_95pct_onesided": int((hid21["z_drop_965"] > 1.645).sum()),
        "exceed_2_0_se": int((hid21["z_drop_965"] > 2.0).sum()),
        "exceed_3_0_se": int((hid21["z_drop_965"] > 3.0).sum()),
        "median_z_drop": round(float(hid21["z_drop_965"].median()), 2),
        "max_z_drop": round(float(hid21["z_drop_965"].max()), 2),
        "min_z_drop": round(float(hid21["z_drop_965"].min()), 2),
        "by_window_count": {
            str(nw): {
                "n_hidden": int(len(g)),
                "exceed_1_645_se": int((g["z_drop_965"] > 1.645).sum()),
                "exceed_3_0_se": int((g["z_drop_965"] > 3.0).sum()),
                "median_z_drop": round(float(g["z_drop_965"].median()), 2),
            }
            for nw, g in hid21.groupby("n_win")
        },
    }
    return {"equal_tolerance_17wl": var_summary, "sampling_noise_21_hidden": noise_audit}


def analyze_perquery_matrices() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for wl in ("sift100k_drift", "sift100k_crud30"):
        npz_p = RES / "exp12" / f"perquery_hits_{wl}.npz"
        meta_p = RES / "exp12" / f"meta_{wl}.json"
        if not (npz_p.exists() and meta_p.exists()):
            continue
        z = np.load(npz_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        # Window width / count re-aggregation: T in {40, 20, 10, 5}
        gran_rows = []
        for T_new in (40, 20, 10, 5):
            block = 40 // T_new
            for rule_name, thr_pct in [("att90", 90.0), ("att95", 95.0), ("att100", 100.0)]:
                qual = []
                qual_graph = []
                hidden_cnt = 0
                for m in meta:
                    key = f"{m['system']}__{m['param_tag']}"
                    hits = z[key]  # (40, 2500)
                    # Aggregate every `block` consecutive windows
                    agg = hits.reshape(T_new, block * hits.shape[1]).mean(axis=1) / 10.0
                    mean_r = float(agg.mean())
                    att = 100.0 * float(np.mean(agg >= 0.965))
                    if mean_r >= 0.965 and att < thr_pct:
                        hidden_cnt += 1
                    if att >= thr_pct:
                        qual.append((m["cpu_s"], key, m["system"]))
                        if m["system"] != "faiss_ivf":
                            qual_graph.append((m["cpu_s"], key, m["system"]))
                qual.sort()
                qual_graph.sort()
                gran_rows.append({
                    "T": T_new,
                    "width_mult": f"{block}x",
                    "rule": rule_name,
                    "hidden_at_0965": hidden_cnt,
                    "top1_overall": qual[0][1] if qual else "none",
                    "top1_graph": qual_graph[0][1] if qual_graph else "none",
                    "ivf_wins_cpu": bool(qual and qual[0][2] == "faiss_ivf"),
                })

        # Bootstrap query-sampling stability across n_q in {250, 500, 1000, 2500}
        rng = np.random.default_rng(42)
        boot_summary = {}
        n_boot = 500
        for nq_sub in (250, 500, 1000, 2500):
            top1_counts: Dict[str, int] = {}
            gtop1_counts: Dict[str, int] = {}
            ivf_win_cnt = 0
            # Pre-sample query indices per window once per bootstrap draw for paired comparison
            for _ in range(n_boot):
                idx_q = rng.integers(0, 2500, size=(40, nq_sub))
                q_all = []
                q_gr = []
                for m in meta:
                    key = f"{m['system']}__{m['param_tag']}"
                    hits = z[key]
                    # gather sampled queries per window
                    sampled = np.take_along_axis(hits, idx_q, axis=1).mean(axis=1) / 10.0
                    att = 100.0 * float(np.mean(sampled >= 0.965))
                    if att >= 95.0:
                        q_all.append((m["cpu_s"], key, m["system"]))
                        if m["system"] != "faiss_ivf":
                            q_gr.append((m["cpu_s"], key, m["system"]))
                q_all.sort()
                q_gr.sort()
                if q_all:
                    top1_counts[q_all[0][1]] = top1_counts.get(q_all[0][1], 0) + 1
                    if q_all[0][2] == "faiss_ivf":
                        ivf_win_cnt += 1
                if q_gr:
                    gtop1_counts[q_gr[0][1]] = gtop1_counts.get(q_gr[0][1], 0) + 1
            boot_summary[str(nq_sub)] = {
                "n_boot": n_boot,
                "ivf_top1_pct": round(100.0 * ivf_win_cnt / n_boot, 1),
                "overall_top1_dist": top1_counts,
                "graph_top1_dist": gtop1_counts,
            }
        out[wl] = {"granularity_matrix": gran_rows, "query_bootstrap": boot_summary}
    return out


def main() -> int:
    res = analyze_17_workloads()
    pq = analyze_perquery_matrices()
    if pq:
        res["perquery_granularity_and_bootstrap"] = pq
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
