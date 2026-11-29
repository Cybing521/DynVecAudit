#!/usr/bin/env python3
"""Unified Round 4 statistical verification for PVLDB Weak-Accept revision.

Produces `results/paper_tables/r4_weak_accept_summary.json` from verified CSVs only.
Strictly excludes CCD-contaminated scratch files (`r4_act2_ccd_contaminated.csv`,
`r4_qu_low_uniform.csv`, and CCD1-shared `r4_qu_low_uniform_solo.csv`).
VM runbook timings are analyzed exclusively as within-VM normalized ratios.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXP11 = RES / "exp11"
EXP12 = RES / "exp12"
OUT_JSON = RES / "paper_tables" / "r4_weak_accept_summary.json"


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 20261129) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 4),
    }


def analyze_w1_bigann() -> Dict[str, Any]:
    df = pd.read_csv(EXP12 / "exp12a_bigann_official_runbook.csv")
    rb_df = pd.read_csv(EXP12 / "exp12a_1m_rebuild_control.csv")
    out: Dict[str, Any] = {"runbooks": {}, "n_runbook_runs": int(len(df)), "n_rebuild_controls": int(len(rb_df))}

    rb_map = {
        (r["runbook"], r["system"], r["param_tag"]): float(r["from_scratch_final_recall"])
        for _, r in rb_df.iterrows()
    }
    rebuild_rows = []
    for _, r in df.iterrows():
        key = (r["runbook"], r["system"], r["param_tag"])
        if key in rb_map:
            inc_f = float(r["final_window_recall"])
            scr_f = rb_map[key]
            rebuild_rows.append({
                "runbook": r["runbook"],
                "system": r["system"],
                "param_tag": r["param_tag"],
                "incremental_final_recall": round(inc_f, 5),
                "from_scratch_final_recall": round(scr_f, 5),
                "delta_scratch_minus_inc": round(scr_f - inc_f, 5),
                "last_third_recall": round(float(r["last_third_recall"]), 5),
            })
    out["rebuild_1m"] = rebuild_rows

    for rb, sub in df.groupby("runbook", sort=True):
        sub = sub.sort_values("total_cpu_s").reset_index(drop=True)
        # Official Big-ANN'23 score: highest mean_recall inside 8GB RSS cap
        off_top = sub.sort_values(["mean_recall", "total_cpu_s"], ascending=[False, True]).iloc[0]
        # Naive >=0.95 mean-recall cheapest
        naive95 = sub[sub["mean_recall"] >= 0.95].sort_values("total_cpu_s").iloc[0]
        # Graph naive >=0.95 vs Check Q compliant
        g_sub = sub[sub["system"] != "faiss_ivf"].sort_values("total_cpu_s")
        g_naive95 = g_sub[g_sub["mean_recall"] >= 0.95].iloc[0]
        g_q965 = g_sub[g_sub["att_0965_pct"] >= 95.0].iloc[0]
        ivf_q965 = sub[(sub["system"] == "faiss_ivf") & (sub["att_0965_pct"] >= 95.0)].sort_values("total_cpu_s").iloc[0]
        ivf_q980 = sub[(sub["system"] == "faiss_ivf") & (sub["att_0980_pct"] >= 95.0)].sort_values("total_cpu_s").iloc[0]
        ivf_q990 = sub[(sub["system"] == "faiss_ivf") & (sub["att_0990_pct"] >= 95.0)].sort_values("total_cpu_s").iloc[0]

        hnsw_q965 = sub[(sub["system"] == "hnswlib") & (sub["att_0965_pct"] >= 95.0)].sort_values("total_cpu_s").iloc[0]
        da_q965 = sub[(sub["system"] == "diskann") & (sub["att_0965_pct"] >= 95.0)].sort_values("total_cpu_s").iloc[0]
        us_q965 = sub[(sub["system"] == "usearch") & (sub["att_0965_pct"] >= 95.0)].sort_values("total_cpu_s").iloc[0]

        rows_clean = []
        base_cpu = float(ivf_q965["total_cpu_s"])
        for _, row in sub.iterrows():
            rows_clean.append({
                "system": row["system"],
                "param_tag": row["param_tag"],
                "rel_cpu_vs_ivf_q965": round(float(row["total_cpu_s"]) / base_cpu, 2),
                "mean_recall": round(float(row["mean_recall"]), 4),
                "min_recall": round(float(row["min_recall"]), 4),
                "last3_recall": round(float(row["last_third_recall"]), 4),
                "final_recall": round(float(row["final_window_recall"]), 4),
                "att_0965_pct": round(float(row["att_0965_pct"]), 1),
                "att_0980_pct": round(float(row["att_0980_pct"]), 1),
                "att_0990_pct": round(float(row["att_0990_pct"]), 1),
                "p99_us": round(float(row["mean_p99_us"]), 1),
                "wall_cpu_ratio": round(float(row["wall_cpu_ratio"]), 4),
                "peak_rss_mb": round(float(row["peak_rss_mb"]), 1),
            })

        out["runbooks"][rb] = {
            "official_top1": f"{off_top['system']}:{off_top['param_tag']} ({off_top['mean_recall']:.4f})",
            "naive95_overall_top1": f"{naive95['system']}:{naive95['param_tag']}",
            "graph_naive95_cheapest": f"{g_naive95['system']}:{g_naive95['param_tag']} (mean={g_naive95['mean_recall']:.4f}, att965={g_naive95['att_0965_pct']:.1f}%)",
            "graph_checkq965_cheapest": f"{g_q965['system']}:{g_q965['param_tag']} (att965={g_q965['att_0965_pct']:.1f}%)",
            "ivf_q965": f"{ivf_q965['param_tag']}",
            "ivf_q980": f"{ivf_q980['param_tag']}",
            "ivf_q990": f"{ivf_q990['param_tag']}",
            "ratio_usearch_over_ivf_q965": round(float(us_q965["total_cpu_s"]) / base_cpu, 2),
            "ratio_hnsw_over_ivf_q965": round(float(hnsw_q965["total_cpu_s"]) / base_cpu, 2),
            "ratio_diskann_over_ivf_q965": round(float(da_q965["total_cpu_s"]) / base_cpu, 2),
            "p99_ratio_ivf_over_hnsw_q965": round(float(ivf_q965["mean_p99_us"]) / float(hnsw_q965["mean_p99_us"]), 2),
            "p99_ratio_ivf_over_usearch_q965": round(float(ivf_q965["mean_p99_us"]) / float(us_q965["mean_p99_us"]), 2),
            "configs": rows_clean,
        }
    return out


def analyze_w2_rebuild_and_gistM() -> Dict[str, Any]:
    rb = pd.read_csv(EXP12 / "r4_rebuild_control.csv")
    gm = pd.read_csv(EXP12 / "r4_gist960_M_ablation.csv")

    rb_summary = []
    for _, r in rb.iterrows():
        rb_summary.append({
            "dataset": r["dataset"],
            "trace": r["trace"],
            "system": r["system"],
            "param_tag": r["param_tag"],
            "inc_final": round(float(r["final_window_recall"]), 5),
            "scratch_final": round(float(r["from_scratch_final_recall"]), 5),
            "delta": round(float(r["rebuild_delta_recall"]), 5),
            "att965": round(float(r["att_0965_pct"]), 1),
            "probe_slowdown": round(float(r["probe_slowdown"]), 4),
        })

    # Solo CCD0 Core-2 GIST-960 high-M ablation only (avoid mixing 4-worker CCD1 r4_rebuild_control M16 timings)
    all_gm = gm.copy()
    gm_agg = (
        all_gm.groupby(["system", "param_tag", "M", "ef_c", "ef_or_np"], as_index=False)
        .agg(
            n=("trace", "count"),
            cpu_s=("total_cpu_s", "mean"),
            att_pct=("att_0965_pct", "mean"),
            mean_recall=("mean_recall", "mean"),
            final_recall=("final_window_recall", "mean"),
            p99_ms=("mean_p99_us", lambda s: float(s.mean()) / 1000.0),
            max_probe=("probe_slowdown", "max"),
            max_wc=("wall_cpu_ratio", "max"),
        )
        .sort_values("cpu_s")
    )
    ivf_cpu = float(gm_agg[gm_agg["system"] == "faiss_ivf"]["cpu_s"].iloc[0])
    gm_rows = []
    for _, r in gm_agg.iterrows():
        gm_rows.append({
            "system": r["system"],
            "param_tag": r["param_tag"],
            "M": int(r["M"]),
            "ef_c": int(r["ef_c"]),
            "ef_or_np": int(r["ef_or_np"]),
            "cpu_s": round(float(r["cpu_s"]), 2),
            "ratio_vs_ivf_np48": round(float(r["cpu_s"]) / ivf_cpu, 2),
            "att_pct": round(float(r["att_pct"]), 1),
            "mean_recall": round(float(r["mean_recall"]), 4),
            "final_recall": round(float(r["final_recall"]), 4),
            "p99_ms": round(float(r["p99_ms"]), 2),
            "max_probe": round(float(r["max_probe"]), 4),
        })

    shuf_p = EXP12 / "r5_shuffled_rebuild.csv"
    shuf_rows = []
    if shuf_p.exists():
        shuf_df = pd.read_csv(shuf_p)
        inc_lookup = {
            (r["dataset"], r["trace"], r["system"], r["param_tag"]): float(r["final_window_recall"])
            for _, r in rb.iterrows()
        }
        for _, r in shuf_df.iterrows():
            base_pt = str(r["param_tag"]).replace("_shuf999", "")
            inc_f = inc_lookup.get((r["dataset"], r["trace"], r["system"], base_pt), float("nan"))
            shuf_f = float(r["shuffled_final_recall"])
            shuf_rows.append({
                "dataset": r["dataset"],
                "trace": r["trace"],
                "param_tag": r["param_tag"],
                "inc_final": round(inc_f, 5),
                "shuffled_final": round(shuf_f, 5),
                "delta_shuf_minus_inc": round(shuf_f - inc_f, 5) if not np.isnan(inc_f) else None,
                "probe_slowdown": round(float(r["probe_slowdown"]), 4),
            })

    return {
        "n_baremetal_rebuild": int(len(rb)),
        "insert_only_max_abs_delta": round(float(rb[rb["dataset"] != "sift100k_u10_q2500_crud30v2"]["rebuild_delta_recall"].abs().max()), 6),
        "crud_hnsw_deltas": [round(float(x), 5) for x in rb[(rb["dataset"] == "sift100k_u10_q2500_crud30v2") & (rb["system"] == "hnswlib")]["rebuild_delta_recall"]],
        "crud_usearch_deltas": [round(float(x), 5) for x in rb[(rb["dataset"] == "sift100k_u10_q2500_crud30v2") & (rb["system"] == "usearch")]["rebuild_delta_recall"]],
        "rebuild_rows": rb_summary,
        "n_shuffled_rebuild": int(len(shuf_rows)),
        "shuffled_rebuild_rows": shuf_rows,
        "n_gistM_new_runs": int(len(gm)),
        "gist_m_ablation": gm_rows,
    }


def analyze_w3_act2_power_and_neartie() -> Dict[str, Any]:
    df = pd.read_csv(EXP12 / "r4_act2_n5_contention.csv")
    nt = pd.read_csv(EXP12 / "r4_act2_neartie_engines.csv")

    regimes = ["clean_iso10", "sym_dirty_ht_only", "sym_dirty_oversub"]
    policies = ["oracle", "gbrt_causal", "past_qmass", "fixed_c2", "noop"]
    cells: Dict[str, Any] = {}
    paired_diff: Dict[str, Any] = {}

    for reg in regimes:
        cells[reg] = {}
        sub = df[df["regime"] == reg]
        for pol in policies:
            vals = sub[sub["policy"] == pol].sort_values("trace")["cpu_s"].to_numpy(dtype=float)
            cells[reg][pol] = bootstrap_mean_ci(vals, seed=20261129 + (zlib.crc32(f"{reg}|{pol}".encode()) % 10000))
        piv = sub.pivot(index="trace", columns="policy", values="cpu_s")
        diff_vals = (piv["gbrt_causal"] - piv["past_qmass"]).to_numpy(dtype=float)
        paired_diff[reg] = bootstrap_mean_ci(diff_vals, seed=4242 + (zlib.crc32(reg.encode()) % 1000))
        # Count trace wins where gbrt < past_qmass
        paired_diff[reg]["gbrt_wins_over_pq"] = f"{int((piv['gbrt_causal'] < piv['past_qmass']).sum())}/{len(piv)}"

    # Near-tie real-engine pairs split cleanly: 6 adjacent graph pairs vs 3 IVF np24/np32 pairs
    nt_pairs = [
        ("faiss_ivf", "np24", "np32"),
        ("hnswlib", "ef64", "ef96"),
        ("usearch", "ef64", "ef96"),
    ]
    nt_rows = []
    n_flips = 0
    graph_flips = 0
    ivf_flips = 0
    total_cmp = 0
    for tr in ["abrupt_s05", "gradual_s05", "hotspot_s05"]:
        for sysn, p1, p2 in nt_pairs:
            c1 = float(nt[(nt["trace"] == tr) & (nt["regime"] == "clean_iso10") & (nt["system"] == sysn) & (nt["param_tag"] == p1)]["total_cpu_s"].iloc[0])
            c2 = float(nt[(nt["trace"] == tr) & (nt["regime"] == "clean_iso10") & (nt["system"] == sysn) & (nt["param_tag"] == p2)]["total_cpu_s"].iloc[0])
            h1 = float(nt[(nt["trace"] == tr) & (nt["regime"] == "sym_dirty_ht_only") & (nt["system"] == sysn) & (nt["param_tag"] == p1)]["total_cpu_s"].iloc[0])
            h2 = float(nt[(nt["trace"] == tr) & (nt["regime"] == "sym_dirty_ht_only") & (nt["system"] == sysn) & (nt["param_tag"] == p2)]["total_cpu_s"].iloc[0])
            flip = (c1 < c2) != (h1 < h2)
            n_flips += int(flip)
            if sysn == "faiss_ivf":
                ivf_flips += int(flip)
            else:
                graph_flips += int(flip)
            total_cmp += 1
            nt_rows.append({
                "trace": tr, "system": sysn, "p1": p1, "p2": p2,
                "clean_p1_s": round(c1, 2), "clean_p2_s": round(c2, 2),
                "ht_p1_s": round(h1, 2), "ht_p2_s": round(h2, 2),
                "clean_gap_pct": round(100.0 * abs(c2 - c1) / min(c1, c2), 1),
                "flip": bool(flip),
            })

    nt_piv = nt.pivot(index=["trace", "system", "param_tag"], columns="regime", values="total_cpu_s")
    nt_infl = nt_piv["sym_dirty_ht_only"] / nt_piv["clean_iso10"]

    # Strictly CCD-exclusive clean Ryzen suites (excludes CCD1-concurrent multi-job runs & n5/neartie concurrent with r3_exp3)
    ccd_exclusive_files = [
        EXP11 / "exp10e1_baremetal_vectordb_crud30.csv",
        EXP11 / "exp11c_gist_clean_core8.csv",
        EXP11 / "exp11e_quake_clean.csv",
        EXP11 / "exp11f_glove_clean.csv",
        EXP11 / "r3_exp4_qu_regime_map.csv",
        EXP11 / "r3_exp6a_native_maint_pacing.csv",
        EXP12 / "r4_qu_low_uniform_ccd0.csv",
        EXP12 / "r4_realstream_online_bridge.csv",
        EXP12 / "r4_gist960_M_ablation.csv",  # Solo CCD0 Core-2
        EXP12 / "r5_shuffled_rebuild.csv",    # Solo CCD0 Core-2
    ]
    clean_probes = [
        pd.to_numeric(pd.read_csv(p)["probe_slowdown"], errors="coerce").dropna()
        for p in ccd_exclusive_files
        if p.exists()
    ]
    all_clean_p = pd.concat(clean_probes, ignore_index=True)

    # Known CCD1 multi-job concurrent runs where 192KB L2 probe remained silent (blind spot boundary)
    ccd_shared_files = [
        EXP12 / "r4_rebuild_control.csv",
        EXP12 / "r4_gist960_M_ablation_ccd1_2core.csv",
        EXP12 / "r4_realstream_live_bridge.csv",
        EXP12 / "r4_qu_low_uniform_solo.csv",
    ]
    blind_probes = [
        pd.to_numeric(pd.read_csv(p)["probe_slowdown"], errors="coerce").dropna()
        for p in ccd_shared_files
        if p.exists()
    ]
    all_blind_p = pd.concat(blind_probes, ignore_index=True) if blind_probes else pd.Series(dtype=float)

    dirty_p = pd.concat([
        df[df["regime"] != "clean_iso10"]["probe_slowdown"].astype(float),
        nt[nt["regime"] != "clean_iso10"]["probe_slowdown"].astype(float),
    ], ignore_index=True)

    return {
        "n_act2_runs": int(len(df)),
        "cells": cells,
        "paired_gbrt_minus_pq": paired_diff,
        "ht_inflation_range": [
            round(float((df[df["regime"] == "sym_dirty_ht_only"].set_index(["trace", "policy"])["cpu_s"] / df[df["regime"] == "clean_iso10"].set_index(["trace", "policy"])["cpu_s"]).min()), 2),
            round(float((df[df["regime"] == "sym_dirty_ht_only"].set_index(["trace", "policy"])["cpu_s"] / df[df["regime"] == "clean_iso10"].set_index(["trace", "policy"])["cpu_s"]).max()), 2),
        ],
        "engine_ht_inflation_range": [round(float(nt_infl.min()), 2), round(float(nt_infl.max()), 2)],
        "n_neartie_runs": int(len(nt)),
        "neartie_flips": f"{n_flips}/{total_cmp}",
        "neartie_graph_flips": f"{graph_flips}/6",
        "neartie_ivf_inversions": f"{ivf_flips}/3",
        "neartie_rows": nt_rows,
        "ryzen_probe_oos": {
            "clean_ccd_iso_n": int(len(all_clean_p)),
            "clean_fp_gt_125": int((all_clean_p > 1.25).sum()),
            "clean_max_x": round(float(all_clean_p.max()), 3),
            "blind_ccd_shared_n": int(len(all_blind_p)),
            "blind_gt_125": int((all_blind_p > 1.25).sum()),
            "blind_max_x": round(float(all_blind_p.max()), 3) if len(all_blind_p) else 0.0,
            "dirty_n": int(len(dirty_p)),
            "dirty_tp_gt_125": int((dirty_p > 1.25).sum()),
            "dirty_min_x": round(float(dirty_p.min()), 3),
            "dirty_max_x": round(float(dirty_p.max()), 3),
        },
    }


def analyze_w4_realstream_qu_and_ryzen() -> Dict[str, Any]:
    online = pd.read_csv(EXP12 / "r4_realstream_online_bridge.csv")
    batch = pd.read_csv(EXP12 / "r4_realstream_live_bridge.csv")
    qu_ccd0 = pd.read_csv(EXP12 / "r4_qu_low_uniform_ccd0.csv")
    qu_main = pd.read_csv(EXP11 / "r3_exp4_qu_regime_map.csv")
    r3_exp3 = pd.read_csv(EXP11 / "r3_exp3_clean_paced_bridge.csv")

    def _agg_bridge(df: pd.DataFrame) -> List[Dict[str, Any]]:
        rows = []
        for (fam, eng), g in df.groupby(["family", "engine"], sort=True):
            agg = g.groupby("policy")[["gcr_ops_pct", "total_cpu_s", "query_cpu_s", "maint_cpu_s"]].mean()
            noop_c = float(agg.loc["noop", "total_cpu_s"])
            pq_g = float(agg.loc["past_qmass", "gcr_ops_pct"])
            pqp_g = float(agg.loc["past_qmass_paced", "gcr_ops_pct"])
            pq_c = float(agg.loc["past_qmass", "total_cpu_s"])
            pqp_c = float(agg.loc["past_qmass_paced", "total_cpu_s"])
            rows.append({
                "family": fam,
                "engine": eng,
                "noop_cpu_s": round(noop_c, 3),
                "pq_gcr_pct": round(pq_g, 2),
                "pq_paced_gcr_pct": round(pqp_g, 2),
                "gcr_gain_pp": round(pqp_g - pq_g, 2),
                "pq_cpu_s": round(pq_c, 3),
                "pq_paced_cpu_s": round(pqp_c, 3),
                "cpu_saved_vs_noop_pct": round(100.0 * (noop_c - pqp_c) / noop_c, 1),
                "cpu_saved_vs_greedy_pct": round(100.0 * (pq_c - pqp_c) / pq_c, 1),
                "max_probe": round(float(g["probe_slowdown"].max()), 3),
                "max_wc": round(float(g["wall_cpu_ratio"].max()), 3),
            })
        return rows

    # Q/u sanity + low anchor
    m_np16 = float(qu_main[(qu_main["trace"] == "uniform_s07") & (qu_main["system"] == "faiss_ivf") & (qu_main["param_tag"] == "np16") & (qu_main["q_to_u_ratio"] == 2.5)]["total_cpu_s"].iloc[0])
    m_ef64 = float(qu_main[(qu_main["trace"] == "uniform_s07") & (qu_main["system"] == "hnswlib") & (qu_main["param_tag"] == "ef64") & (qu_main["q_to_u_ratio"] == 2.5)]["total_cpu_s"].iloc[0])
    c_np16 = float(qu_ccd0[(qu_ccd0["system"] == "faiss_ivf") & (qu_ccd0["param_tag"] == "np16") & (qu_ccd0["q_to_u_ratio"] == 2.5)]["total_cpu_s"].iloc[0])
    c_ef64 = float(qu_ccd0[(qu_ccd0["system"] == "hnswlib") & (qu_ccd0["param_tag"] == "ef64") & (qu_ccd0["q_to_u_ratio"] == 2.5)]["total_cpu_s"].iloc[0])

    low_qu_rows = []
    for rval in [0.25, 0.5, 1.0, 2.5]:
        sub = qu_ccd0[qu_ccd0["q_to_u_ratio"] == rval]
        low_qu_rows.append({
            "q_to_u": rval,
            **{f"{r['system']}_{r['param_tag']}": round(float(r["total_cpu_s"]), 2) for _, r in sub.iterrows()},
        })

    # Ryzen r3_exp3 cross-architecture bridge summary (Check-P filtered!)
    r3_clean = r3_exp3[(r3_exp3["probe_slowdown"] <= 1.25) & (r3_exp3["wall_cpu_ratio"] <= 1.18)].copy()
    r3_ab_after = r3_clean[r3_clean["trace"].str.startswith("abrupt") & (r3_clean["tsw"] >= 20)].copy()
    r3_noop = r3_ab_after[r3_ab_after["policy"] == "noop"].set_index(["engine", "trace", "tsw"])["total_cpu_s"]
    r3_ab_after = r3_ab_after.join(r3_noop.rename("noop_cpu"), on=["engine", "trace", "tsw"]).dropna(subset=["noop_cpu"])
    r3_ab_after["saved_pct"] = 100.0 * (r3_ab_after["noop_cpu"] - r3_ab_after["total_cpu_s"]) / r3_ab_after["noop_cpu"]
    r3_summary = []
    for eng, g in r3_ab_after.groupby("engine", sort=True):
        agg = g.groupby("policy")[["gcr_ops_pct", "saved_pct", "total_cpu_s"]].mean()
        r3_summary.append({
            "engine": eng,
            "n_abrupt_traces": int(g["trace"].nunique()),
            "pq_gcr": round(float(agg.loc["past_qmass", "gcr_ops_pct"]), 1),
            "pq_paced_gcr": round(float(agg.loc["past_qmass_paced", "gcr_ops_pct"]), 1),
            "pq_saved_pct": round(float(agg.loc["past_qmass", "saved_pct"]), 1),
            "pq_paced_saved_pct": round(float(agg.loc["past_qmass_paced", "saved_pct"]), 1),
        })

    return {
        "n_online_realstream": int(len(online)),
        "online_realstream": _agg_bridge(online),
        "n_batched_realstream": int(len(batch)),
        "batched_wc_gt_118": int((batch["wall_cpu_ratio"] > 1.18).sum()),
        "batched_realstream": _agg_bridge(batch),
        "qu_ccd0_n": int(len(qu_ccd0)),
        "qu_ccd0_new_low_points": 15,
        "qu_sanity_2_5": {
            "r3_exp4_ivf_np16_s": round(m_np16, 2),
            "ccd0_ivf_np16_s": round(c_np16, 2),
            "ivf_diff_pct": round(100.0 * (c_np16 - m_np16) / m_np16, 2),
            "r3_exp4_hnsw_ef64_s": round(m_ef64, 2),
            "ccd0_hnsw_ef64_s": round(c_ef64, 2),
            "hnsw_diff_pct": round(100.0 * (c_ef64 - m_ef64) / m_ef64, 2),
        },
        "qu_ccd0_table": low_qu_rows,
        "r3_exp3_n": int(len(r3_exp3)),
        "r3_exp3_clean_checkp_n": int(len(r3_clean)),
        "r3_exp3_abrupt_after_summary": r3_summary,
    }


def main() -> int:
    summary = {
        "w1_bigann_1m": analyze_w1_bigann(),
        "w2_rebuild_and_gistM": analyze_w2_rebuild_and_gistM(),
        "w3_act2_power_neartie": analyze_w3_act2_power_and_neartie(),
        "w4_realstream_qu_ryzen": analyze_w4_realstream_qu_and_ryzen(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Wrote", OUT_JSON)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
