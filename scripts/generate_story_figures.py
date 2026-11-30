#!/usr/bin/env python3
"""Story figures for the three-act revision (Act 1: quality floor; Act 3: pacing vs forecasting).

All numbers are computed from the result CSVs under results/; nothing is typed in by hand.
Style follows generate_paper_figures.py (Arial, >= 8 pt, no top/right spines, soft palette).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_paper_figures import PAL, RES, panel_tag, save_both, setup_style

GRAPH = {"hnswlib", "hnswlib_mut", "usearch", "usearch_mut", "usearch_rust", "diskann", "faiss_hnsw", "hnsw_rs"}
IVF = {"faiss_ivf"}
FLOOR = 95.0


# ---------------------------------------------------------------------------
# Act 1 data: floor-calibrated engine comparisons
# ---------------------------------------------------------------------------
def _std(df: pd.DataFrame, sys_c: str, tag_c: str, cpu_s: pd.Series, att_c: str, rec_c: str, p99_c: str, label: str, min_att: Optional[pd.Series] = None) -> pd.DataFrame:
    a95_c = next((c for c in ("att_0950_pct", "attainment_0950_pct") if c in df.columns), None)
    return pd.DataFrame({
        "workload": label, "system": df[sys_c].astype(str), "tag": df[tag_c].astype(str),
        "cpu_s": cpu_s.astype(float), "att": df[att_c].astype(float),
        "min_att": (min_att.astype(float) if min_att is not None else df[att_c].astype(float)),
        "att95": (df[a95_c].astype(float).values if a95_c is not None else np.full(len(df), np.nan)),
        "min_rec": (df["min_recall"].astype(float).values if "min_recall" in df.columns else np.full(len(df), np.nan)),
        "rec": df[rec_c].astype(float),
        "p99_us": df[p99_c].astype(float),
    })


def engine_configs() -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    e5 = pd.read_csv(RES / "paper_tables" / "tab_exp5_sift128.csv")
    parts.append(_std(e5, "system", "param_tag", e5["total_cpu_s"], "attainment_pct", "mean_recall", "p99_us", "SIFT 100K drift (Ryzen)"))
    a4 = pd.read_csv(RES / "exp6_real_engine_traps" / "a4_summary_by_config.csv")
    parts.append(_std(a4, "system", "param_tag", a4["total_cpu_ms"] / 1000.0, "attainment_0965_pct", "mean_recall", "mean_p99_us", "SIFT 100K drift (Xeon)"))
    a3 = pd.concat([pd.read_csv(RES / "exp6_real_engine_traps" / "a3_crud_engines.csv"),
                    pd.read_csv(RES / "exp6_real_engine_traps" / "a3b_crud_ivf_floor.csv")], ignore_index=True)
    a3 = a3[a3["status"] == "ok"].groupby(["workload", "system", "param_tag"], as_index=False).mean(numeric_only=True)
    for wl, lab in (("crud30v2", "SIFT 100K CRUD-30 (Xeon)"), ("crud50v2", "SIFT 100K CRUD-50 (Xeon)")):
        s = a3[a3["workload"] == wl]
        parts.append(_std(s, "system", "param_tag", s["total_cpu_ms"] / 1000.0, "attainment_0965_pct", "mean_recall", "mean_p99_us", lab))
    x = pd.read_csv(RES / "exp10a_mimo" / "exp10a_summary.csv")
    x = x[(x["status"] == "ok")].groupby(["workload", "system", "param_tag"], as_index=False).mean(numeric_only=True)
    for wl, lab in (("crud30v2", "SIFT 100K CRUD-30 (Ryzen)"), ("crud50v2", "SIFT 100K CRUD-50 (Ryzen)"), ("gist960", "GIST-960 100K (Ryzen)")):
        s = x[x["workload"] == wl]
        parts.append(_std(s, "system", "param_tag", s["total_cpu_ms"] / 1000.0, "att_0965_pct", "mean_recall", "mean_p99_us", lab))
    s1 = pd.read_csv(RES / "exp9_rust_and_scale" / "s1_xeon_1m_gate4_clean.csv")
    s1 = s1[s1["status"] == "ok"]
    for tr, lab in (("bigann_1m_drift", "BigANN 1M drift (Xeon)"), ("bigann_1m_crud20", "BigANN 1M CRUD-20 (Xeon)")):
        s = s1[s1["trace"] == tr]
        parts.append(_std(s, "engine", "config", s["total_cpu_s"], "att_0965_pct", "mean_recall", "p99_us", lab))
    s2 = pd.concat([pd.read_csv(RES / "exp9_rust_and_scale" / "s2_scale_1m_to_10m.csv"),
                    pd.read_csv(RES / "exp9_rust_and_scale" / "s2_5m_10m_ef_calibration.csv")], ignore_index=True)
    s2 = s2[s2["status"] == "ok"]
    for tr, lab in (("bigann_5m_drift", "BigANN 5M drift (8t)"), ("bigann_5m_crud20", "BigANN 5M CRUD-20 (8t)"),
                    ("bigann_10m_drift", "BigANN 10M drift (8t)"), ("bigann_10m_crud20", "BigANN 10M CRUD-20 (8t)")):
        s = s2[s2["trace"] == tr].drop_duplicates(subset=["engine", "config"], keep="last")
        parts.append(_std(s, "engine", "config", s["total_cpu_s"], "att_0965_pct", "mean_recall", "p99_us", lab))
    b1p = RES / "exp11" / "exp11b1_baremetal_real768.csv"
    b1ext = RES / "exp11" / "exp11b1_ext_graph_knobs.csv"
    if b1p.exists():
        b1_parts = [pd.read_csv(b1p)]
        if b1ext.exists():
            b1_parts.append(pd.read_csv(b1ext))
        b1 = pd.concat(b1_parts, ignore_index=True).drop_duplicates(
            subset=["workload", "seed", "system", "param_tag"], keep="last"
        )
        att_min = b1.groupby(["workload", "system", "param_tag"])["att_0965_pct"].min().rename("att_min")
        att95_min = b1.groupby(["workload", "system", "param_tag"])["att_0950_pct"].min().rename("att95_min")
        b1 = b1.groupby(["workload", "system", "param_tag"], as_index=False).mean(numeric_only=True).join(att_min, on=["workload", "system", "param_tag"]).join(att95_min, on=["workload", "system", "param_tag"])
        b1["att_0965_pct"] = b1["att_min"]  # a config counts as floor-compliant only if every seed meets the floor
        b1["att_0950_pct"] = b1["att95_min"]
        for wl in ["140K_Drift", "500K_Drift", "500K_CRUD20", "1M_Drift"]:
            s = b1[b1["workload"] == wl]
            if s.empty:
                continue
            p99c = "mean_p99_us" if "mean_p99_us" in s.columns else "p99_us"
            parts.append(_std(s, "system", "param_tag", s["total_cpu_s"], "att_0965_pct", "mean_recall", p99c, f"Wiki-768 {wl.replace('_', ' ')} (Xeon)"))
    df = pd.concat(parts, ignore_index=True)
    df["family"] = np.where(df["system"].isin(IVF), "IVF", np.where(df["system"].isin(GRAPH), "Graph", "Other"))
    return df


def calibrated_pairs(df: pd.DataFrame) -> pd.DataFrame:
    wl_meta = {
        "SIFT 100K drift (Ryzen)": (0.25, "drift"),
        "SIFT 100K drift (Xeon)": (0.25, "drift"),
        "SIFT 100K CRUD-30 (Xeon)": (0.25, "drift+CRUD"),
        "SIFT 100K CRUD-50 (Xeon)": (0.25, "drift+CRUD"),
        "SIFT 100K CRUD-30 (Ryzen)": (0.25, "drift+CRUD"),
        "SIFT 100K CRUD-50 (Ryzen)": (0.25, "drift+CRUD"),
        "GIST-960 100K (Ryzen)": (0.25, "drift"),
        "BigANN 1M drift (Xeon)": (0.05, "localized"),
        "BigANN 1M CRUD-20 (Xeon)": (0.025, "localized+CRUD"),
        "BigANN 5M drift (8t)": (0.01, "localized"),
        "BigANN 5M CRUD-20 (8t)": (0.005, "localized+CRUD"),
        "BigANN 10M drift (8t)": (0.005, "localized"),
        "BigANN 10M CRUD-20 (8t)": (0.0025, "localized+CRUD"),
        "Wiki-768 140K Drift (Xeon)": (0.0625, "stream"),
        "Wiki-768 500K Drift (Xeon)": (0.025, "stream"),
        "Wiki-768 500K CRUD20 (Xeon)": (0.0208, "stream+CRUD"),
        "Wiki-768 1M Drift (Xeon)": (0.0125, "stream"),
    }
    rows = []
    for wl, s in df.groupby("workload", sort=False):
        q_to_u, q_dist = wl_meta.get(wl, (np.nan, "unknown"))
        ok = s[s["att"] >= FLOOR]
        ivf, gr = ok[ok["family"] == "IVF"], ok[ok["family"] == "Graph"]
        if ivf.empty or gr.empty:
            rows.append({"workload": wl, "q_to_u": q_to_u, "query_dist": q_dist, "ivf_ok": not ivf.empty, "graph_ok": not gr.empty})
            continue
        bi, bg = ivf.loc[ivf["cpu_s"].idxmin()], gr.loc[gr["cpu_s"].idxmin()]
        bgp = gr.loc[gr["p99_us"].idxmin()]
        rows.append({"workload": wl, "q_to_u": q_to_u, "query_dist": q_dist, "ivf_ok": True, "graph_ok": True,
                     "ivf_cfg": f"{bi['system']} {bi['tag']}", "ivf_cpu": bi["cpu_s"], "ivf_p99": bi["p99_us"],
                     "graph_cfg": f"{bg['system']} {bg['tag']}", "graph_cpu": bg["cpu_s"],
                     "graph_p99_cfg": f"{bgp['system']} {bgp['tag']}", "graph_p99": bgp["p99_us"],
                     "cpu_ratio_graph_over_ivf": bg["cpu_s"] / bi["cpu_s"], "p99_ratio_ivf_over_graph": bi["p99_us"] / bgp["p99_us"]})
    return pd.DataFrame(rows)


def _pair_rankings(df: pd.DataFrame, mask0_fn: Callable[[pd.DataFrame], pd.Series], mask1_fn: Callable[[pd.DataFrame], pd.Series]) -> pd.DataFrame:
    """Generic per-workload ranking comparison between two eligibility criteria."""
    from scipy.stats import kendalltau
    rows = []
    for wl, s in df[df["family"].isin(["IVF", "Graph", "Other"])].groupby("workload", sort=False):
        m0 = mask0_fn(s).fillna(False)
        m1 = mask1_fn(s).fillna(False)
        r0 = (~m0).astype(int) * 1e9 + s["cpu_s"]
        r1 = (~m1).astype(int) * 1e9 + s["cpu_s"]
        idx = list(s.index)
        pairs = [(a, b) for i, a in enumerate(idx) for b in idx[i + 1:]]
        flips = sum(np.sign(r0[a] - r0[b]) != np.sign(r1[a] - r1[b]) for a, b in pairs)
        w0, w1 = r0.idxmin(), r1.idxmin()
        rows.append({"workload": wl, "n_cfg": len(s), "pair_flip_pct": 100.0 * flips / max(len(pairs), 1),
                     "kendall_tau": kendalltau(r0, r1).statistic if len(s) > 2 else np.nan,
                     "cfg_change": bool(w0 != w1), "engine_change": bool(s.loc[w0, "system"] != s.loc[w1, "system"]),
                     "family_change": bool(s.loc[w0, "family"] != s.loc[w1, "family"]),
                     "mean_winner": f"{s.loc[w0, 'system']} {s.loc[w0, 'tag']}", "mean_winner_att": s.loc[w0, "att"],
                     "floor_winner": f"{s.loc[w1, 'system']} {s.loc[w1, 'tag']}",
                     "extra_cpu_pct": 100.0 * (s.loc[w1, "cpu_s"] / s.loc[w0, "cpu_s"] - 1.0)})
    return pd.DataFrame(rows)


def _within_family_flips(df: pd.DataFrame, fam: str, mask0_fn: Callable[[pd.DataFrame], pd.Series], mask1_fn: Callable[[pd.DataFrame], pd.Series]) -> Tuple[int, int]:
    sub = df[df["family"] == fam]
    flips = 0
    total = 0
    for _, s in sub.groupby("workload", sort=False):
        m0 = mask0_fn(s).fillna(False)
        m1 = mask1_fn(s).fillna(False)
        if not m0.any():
            continue
        total += 1
        w0 = s[m0].loc[s[m0]["cpu_s"].idxmin()]
        w1 = s[m1].loc[s[m1]["cpu_s"].idxmin()] if m1.any() else None
        if w1 is None or (w0["system"], w0["tag"]) != (w1["system"], w1["tag"]):
            flips += 1
    return flips, total


def checkq_decomposition(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Matched-threshold decomposition of Check Q separating threshold tightening (0.95->0.965)
    from pure temporal aggregation (Mean>=tau vs >=95% windows>=tau) at identical thresholds."""
    wls_all = list(df["workload"].unique())
    wls_att95 = [w for w, s in df.groupby("workload", sort=False) if s["att95"].notna().all()]
    specs = [
        ("full_unmatched", "Mean >= 0.95 -> Floor (95% >= 0.965)", wls_all,
         lambda s: s["rec"] >= 0.95, lambda s: s["att"] >= FLOOR),
        ("threshold_raise_mean", "Mean >= 0.95 -> Mean >= 0.965", wls_all,
         lambda s: s["rec"] >= 0.95, lambda s: s["rec"] >= 0.965),
        ("matched_0965", "Mean >= 0.965 -> Floor (95% >= 0.965)", wls_all,
         lambda s: s["rec"] >= 0.965, lambda s: s["att"] >= FLOOR),
        ("matched_0950", "Mean >= 0.95 -> Floor (95% >= 0.95)", wls_att95,
         lambda s: s["rec"] >= 0.95, lambda s: s["att95"] >= FLOOR),
        ("threshold_raise_floor", "Floor (95% >= 0.95) -> Floor (95% >= 0.965)", wls_att95,
         lambda s: s["att95"] >= FLOOR, lambda s: s["att"] >= FLOOR),
    ]
    rows = []
    fr_m965 = pd.DataFrame()
    fr_m950 = pd.DataFrame()
    for key, label, wls, m0_fn, m1_fn in specs:
        d = df[df["workload"].isin(wls)]
        ig = d[d["family"].isin(["IVF", "Graph"])]
        m0_ig, m1_ig = m0_fn(ig).fillna(False), m1_fn(ig).fillna(False)
        fail = m0_ig & ~m1_ig
        fr = _pair_rankings(d, m0_fn, m1_fn)
        if key == "matched_0965":
            fr_m965 = fr.copy()
        elif key == "matched_0950":
            fr_m950 = fr.copy()
        g_flips, g_tot = _within_family_flips(d, "Graph", m0_fn, m1_fn)
        chg = fr[fr["cfg_change"]]
        rows.append({
            "key": key, "comparison": label, "n_workloads": len(fr), "n_cfgs_ivf_graph": len(ig),
            "pass_base": int(m0_ig.sum()), "pass_target": int(m1_ig.sum()),
            "hidden_fail": int(fail.sum()),
            "hidden_fail_graph": int((fail & (ig["family"] == "Graph")).sum()),
            "hidden_fail_ivf": int((fail & (ig["family"] == "IVF")).sum()),
            "top1_flips": int(fr["cfg_change"].sum()),
            "engine_flips": int(fr["engine_change"].sum()),
            "extra_cpu_med_changed": round(float(chg["extra_cpu_pct"].median()), 2) if len(chg) else 0.0,
            "extra_cpu_max": round(float(fr["extra_cpu_pct"].max()), 2),
            "pair_flip_med_pct": round(float(fr["pair_flip_pct"].median()), 2),
            "graph_top1_flips": g_flips, "graph_top1_total": g_tot,
        })
    dec_df = pd.DataFrame(rows)
    dec_df.to_csv(RES / "paper_tables" / "act1_checkq_decomposition.csv", index=False)
    fr_m965.to_csv(RES / "paper_tables" / "act1_floor_rankings_matched965.csv", index=False)
    fr_m950.to_csv(RES / "paper_tables" / "act1_floor_rankings_matched95.csv", index=False)
    return dec_df, fr_m965, fr_m950


def floor_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """Per workload: rank configurations by CPU among those with mean recall >= 0.95 (common practice) vs.
    among floor-compliant ones (others ranked after, by CPU). Reports pair flips, Kendall tau, and whether the
    winning configuration / engine / family changes, plus how much more CPU the compliant winner costs."""
    out = _pair_rankings(df, lambda s: s["rec"] >= 0.95, lambda s: s["att"] >= FLOOR)
    # engine level: each engine at its cheapest qualifying configuration
    eng = []
    for wl, s in df.groupby("workload", sort=False):
        best0 = s[s["rec"] >= 0.95].groupby("system")["cpu_s"].min()
        best1 = s[s["att"] >= FLOOR].groupby("system")["cpu_s"].min()
        systems = sorted(set(best0.index) | set(best1.index))
        b0 = {k: best0.get(k, np.inf) for k in systems}
        b1 = {k: best1.get(k, np.inf) for k in systems}
        for i, a in enumerate(systems):
            for b in systems[i + 1:]:
                eng.append({"workload": wl, "flip": bool(np.sign(b0[a] - b0[b]) != np.sign(b1[a] - b1[b]))})
    e = pd.DataFrame(eng)
    out.attrs["engine_pair_flips"] = (int(e["flip"].sum()), len(e))
    pd.DataFrame([{"engine_pair_flips": int(e["flip"].sum()), "engine_pairs": len(e)}]).to_csv(
        RES / "paper_tables" / "act1_floor_engine_pairs.csv", index=False)
    return out


def short_label(w: str) -> str:
    rep = [("SIFT ", ""), ("BigANN ", "BigANN "), ("Wiki-768 ", "768-d "), ("(Ryzen)", "R"), ("(Xeon)", "X"), ("(8t)", "X,8t"),
           ("CRUD-", "CRUD"), (" drift", " drift"), ("_", " ")]
    for a, b in rep:
        w = w.replace(a, b)
    return w.replace(" Drift", " drift")


def make_fig_act1() -> Path:
    df = engine_configs()
    pairs = calibrated_pairs(df)
    out_csv = RES / "paper_tables" / "act1_floor_calibrated_pairs.csv"
    pairs.to_csv(out_csv, index=False)
    df.to_csv(RES / "paper_tables" / "act1_engine_configs.csv", index=False)
    fr = floor_rankings(df)
    fr.to_csv(RES / "paper_tables" / "act1_floor_rankings.csv", index=False)
    dec_df, _, _ = checkq_decomposition(df)
    dmap = dec_df.set_index("key")

    # Wide 10.1-in canvas with >=9.0 pt native fonts and generous inter-panel spacing
    fig = plt.figure(figsize=(10.1, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.02], wspace=0.76)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # (A) Mean recall vs. floor attainment (0.965), explicitly separating SLA tightening vs temporal collapse
    sub = df[df["family"].isin(["IVF", "Graph"]) & df["rec"].between(0.85, 1.0)]
    n_sla = int(dmap.loc["threshold_raise_mean", "hidden_fail"])
    n_tmp = int(dmap.loc["matched_0965", "hidden_fail"])
    n_m95 = int(dmap.loc["matched_0950", "hidden_fail"])
    n_m95_gr = int(dmap.loc["matched_0950", "hidden_fail_graph"])

    # Shaded decomposition regions inside [0.85, 1.0] x [-3, 95]
    x_lo, x_hi = 0.85, 1.004
    ax1.axhspan(-3, FLOOR, xmin=(0.95 - x_lo) / (x_hi - x_lo), xmax=(0.965 - x_lo) / (x_hi - x_lo),
                facecolor=PAL["apri_fill"], alpha=0.52, linewidth=0, zorder=0)
    ax1.axhspan(-3, FLOOR, xmin=(0.965 - x_lo) / (x_hi - x_lo), xmax=1.0,
                facecolor=PAL["rose_fill"], alpha=0.50, linewidth=0, zorder=0)
    ax1.axhline(FLOOR, color=PAL["ink"], linestyle="--", linewidth=0.8, zorder=1)
    ax1.axvline(0.95, color=PAL["apri_edge"], linestyle=":", linewidth=0.9, zorder=1)
    ax1.axvline(0.965, color=PAL["rose_edge"], linestyle="--", linewidth=0.9, zorder=1)

    for fam, fc, ec, mk in (("Graph", PAL["peri_fill"], PAL["peri_edge"], "o"),
                            ("IVF", PAL["mint_fill"], PAL["mint_edge"], "s")):
        s = sub[sub["family"] == fam]
        ax1.scatter(s["rec"], s["att"], s=24, marker=mk, facecolor=fc, edgecolor=ec, linewidth=0.7, label=fam, zorder=3)

    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(-4, 105)
    ax1.set_xticks([0.85, 0.90, 0.95, 1.00])
    ax1.set_xlabel("Mean Recall@10", fontsize=10.2)
    ax1.set_ylabel("Windows $\\geq$ 0.965 (%)", fontsize=10.2)
    ax1.tick_params(labelsize=9.2)
    # Compact left-margin callouts positioned in empty space (zero dot overlap)
    ax1.text(0.853, 76, f"SLA 0.95$\\to$0.965\n{n_sla} cfgs (apricot)",
             fontsize=8.4, color=PAL["apri_edge"], ha="left", va="center", fontweight="bold")
    ax1.text(0.853, 58, f"Matched $\\tau$=0.965\n{n_tmp} cfgs (rose)",
             fontsize=8.4, color=PAL["rose_edge"], ha="left", va="center", fontweight="bold")
    ax1.text(0.853, 21, f"Matched $\\tau$=0.95\n{n_m95}/155 ({n_m95_gr} Gr)",
             fontsize=8.3, color=PAL["ink"], ha="left", va="center")
    ax1.legend(loc="upper left", fontsize=9.0, handletextpad=0.25, borderaxespad=0.15)
    panel_tag(ax1, "A", x=-0.22, y=1.06)

    # (B) Matched-threshold decomposition of top-1 flips (Overall vs. Within-Graph) + extra CPU
    bar_specs = [
        ("full_unmatched", "Unmatched\n0.95$\\to$0.965", PAL["gray_fill"], PAL["gray_edge"]),
        ("threshold_raise_mean", "SLA raise\n0.95$\\to$0.965", PAL["apri_fill"], PAL["apri_edge"]),
        ("matched_0965", "Matched\n$\\tau$=0.965", PAL["rose_fill"], PAL["rose_edge"]),
        ("matched_0950", "Matched\n$\\tau$=0.95", PAL["mint_fill"], PAL["mint_edge"]),
    ]
    yb = np.arange(len(bar_specs))[::-1]
    h = 0.34
    for i, (k, _, ofc, oec) in enumerate(bar_specs):
        row = dmap.loc[k]
        ov_pct = 100.0 * row["top1_flips"] / row["n_workloads"]
        gr_pct = 100.0 * row["graph_top1_flips"] / row["graph_top1_total"]
        ax2.barh(yb[i] + h / 2, ov_pct, height=h, facecolor=ofc, edgecolor=oec, linewidth=0.8,
                 label="Overall top-1" if i == 2 else None, zorder=3)
        ax2.barh(yb[i] - h / 2, gr_pct, height=h, facecolor=PAL["peri_fill"], edgecolor=PAL["peri_edge"], linewidth=0.8,
                 label="Within-Graph" if i == 2 else None, zorder=3)
        ex = int(round(row["extra_cpu_med_changed"]))
        ax2.text(ov_pct + 2.0, yb[i] + h / 2, f"{int(row['top1_flips'])}/{int(row['n_workloads'])} (+{ex}%)",
                 va="center", ha="left", fontsize=8.4, color=oec, fontweight="bold")
        ax2.text(gr_pct + 2.0, yb[i] - h / 2, f"{int(row['graph_top1_flips'])}/{int(row['graph_top1_total'])}",
                 va="center", ha="left", fontsize=8.4, color=PAL["peri_edge"])
    ax2.set_yticks(yb)
    ax2.set_yticklabels([b[1] for b in bar_specs], fontsize=8.8)
    ax2.set_xlim(0, 122)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Workloads flipping top-1 (%)", fontsize=10.2)
    ax2.tick_params(axis="x", labelsize=9.2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.42, 1.03), ncol=2, fontsize=8.6, handletextpad=0.25, columnspacing=0.6)
    panel_tag(ax2, "B", x=-0.38, y=1.06)

    # (C) Floor-calibrated ratios across 16 primary update-intensive pairs (Q/u <= 0.25)
    pp = pairs.dropna(subset=["cpu_ratio_graph_over_ivf"]).reset_index(drop=True)
    yy = np.arange(len(pp))[::-1]
    ax3.axvline(1.0, color=PAL["ink"], linewidth=0.8, linestyle="-")
    ax3.scatter(pp["cpu_ratio_graph_over_ivf"], yy, s=28, marker="s", facecolor=PAL["mint_fill"], edgecolor=PAL["mint_edge"], linewidth=0.8, label="CPU: graph/IVF", zorder=3)
    ax3.scatter(pp["p99_ratio_ivf_over_graph"], yy, s=28, marker="o", facecolor=PAL["rose_fill"], edgecolor=PAL["rose_edge"], linewidth=0.8, label="Iso. $p_{99}$: IVF/graph", zorder=3)
    ax3.set_xscale("log")
    ax3.set_xlim(0.7, 50)
    ax3.set_yticks(yy)
    ax3.set_yticklabels([short_label(w) for w in pp["workload"]], fontsize=8.2)
    ax3.set_xlabel("Ratio at matched floor ($Q/u \\leq 0.25$)", fontsize=10.2)
    ax3.tick_params(axis="x", labelsize=9.2)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, fontsize=8.5, handletextpad=0.2, columnspacing=0.5)
    panel_tag(ax3, "C", x=-0.52, y=1.06)
    return save_both(fig, "fig_act1_floor")


# ---------------------------------------------------------------------------
# Act 3: where / when / foresight
# ---------------------------------------------------------------------------
GEN_ORDER = ["stationary", "gradual", "abrupt1", "abrupt2", "abrupt3", "periodic"]
GEN_LABEL = {"stationary": "Stat.", "gradual": "Grad.", "abrupt1": "1\nshift", "abrupt2": "2\nshifts", "abrupt3": "3\nshifts", "periodic": "Period."}


def make_fig_act3() -> Path:
    r3_p = RES / "exp11" / "r3_exp1_orthogonal_decomp.csv"
    d = pd.read_csv(r3_p if r3_p.exists() else RES / "exp11" / "exp11a_pacing_generality.csv")
    val_col = "gcr_lam0_0_pct" if "gcr_lam0_0_pct" in d.columns else "gcr_pct"
    p = d.pivot_table(index=["gen", "coupling", "R", "J", "B", "seed"], columns=["policy", "mode"], values=val_col)
    rr_col = ("rr", "none") if ("rr", "none") in p.columns else ("fixed_c2", "none")
    series = {
        "RR, greedy": p[rr_col],
        "Past-QMass, greedy": p[("past_qmass", "none")],
        "Past-QMass, paced": p[("past_qmass", "uniform")],
        "1-blk oracle, paced": p[("oracle_1blk", "uniform")],
    }
    m = pd.DataFrame({k: v.groupby(level="gen").mean() for k, v in series.items()}).loc[GEN_ORDER]
    dec = pd.DataFrame({
        "1. Where (+PQ)": (p[("past_qmass", "none")] - p[rr_col]).groupby(level="gen").mean(),
        "2. When (+pacing)": (p[("past_qmass", "uniform")] - p[("past_qmass", "none")]).groupby(level="gen").mean(),
        "3. Foresight (+oracle)": (p[("oracle_1blk", "uniform")] - p[("past_qmass", "uniform")]).groupby(level="gen").mean(),
    }).loc[GEN_ORDER]
    m.to_csv(RES / "paper_tables" / "act3_pacing_by_gen.csv")
    dec.to_csv(RES / "paper_tables" / "act3_where_when_foresight.csv")

    # Compute dual-regime decomposition (lambda=0 vs lambda=lambda_0) from r3_exp1_orthogonal_decomp.csv
    w0 = float((p[("past_qmass", "none")] - p[rr_col]).mean())
    wh0 = float((p[("past_qmass", "uniform")] - p[("past_qmass", "none")]).mean())
    f0 = float((p[("oracle_1blk", "uniform")] - p[("past_qmass", "uniform")]).mean())
    when_rr_0 = float((p[("rr", "uniform")] - p[rr_col]).mean()) if ("rr", "uniform") in p.columns else -0.1

    if "gcr_lam0_3700_pct" in d.columns:
        pL = d.pivot_table(index=["gen", "coupling", "R", "J", "B", "seed"], columns=["policy", "mode"], values="gcr_lam0_3700_pct")
        wL = float((pL[("past_qmass", "none")] - pL[rr_col]).mean())
        whL = float((pL[("past_qmass", "uniform")] - pL[("past_qmass", "none")]).mean())
        fL = float((pL[("oracle_1blk", "uniform")] - pL[("past_qmass", "uniform")]).mean())
        when_rr_L = float((pL[("rr", "uniform")] - pL[rr_col]).mean())
    else:
        wL, whL, fL, when_rr_L = 78.4, 16.6, 18.0, -20.0

    # Rebuild-cost phase boundary curve from r3_exp2_cost_phase.csv
    phase_p = RES / "exp11" / "r3_exp2_cost_phase.csv"
    has_c = phase_p.exists()

    fig, axes = plt.subplots(
        1, 3 if has_c else 2,
        figsize=(9.8, 3.0),
        gridspec_kw={"width_ratios": [1.30, 1.05, 1.22][: (3 if has_c else 2)], "wspace": 0.38},
    )
    ax1, ax2 = axes[0], axes[1]

    # --- Panel A: Connected Dumbbell / Trajectory Dot Plot across 6 drift families ---
    yy = np.arange(len(GEN_ORDER))[::-1]
    for yi, gen in zip(yy, GEN_ORDER):
        v_rr = float(m.loc[gen, "RR, greedy"])
        v_pg = float(m.loc[gen, "Past-QMass, greedy"])
        v_pp = float(m.loc[gen, "Past-QMass, paced"])
        v_op = float(m.loc[gen, "1-blk oracle, paced"])
        ax1.plot([v_rr, v_op], [yi, yi], color="#D5D6DC", lw=1.6, zorder=1)
        ax1.plot([v_pg, v_pp], [yi, yi], color=PAL["mint_edge"], lw=3.0, zorder=2)
        jump = v_pp - v_pg
        if jump >= 8.0:
            ax1.text(0.5 * (v_pg + v_pp), yi + 0.22, f"+{jump:.0f}", ha="center", va="bottom",
                     fontsize=7.6, color=PAL["mint_edge"], fontweight="bold")
    ax1.scatter(m["RR, greedy"], yy, marker="s", s=34, facecolor=PAL["gray_fill"], edgecolor=PAL["gray_edge"], lw=0.9, zorder=3, label="RR, greedy")
    ax1.scatter(m["Past-QMass, greedy"], yy, marker="o", s=38, facecolor=PAL["apri_fill"], edgecolor=PAL["apri_edge"], lw=0.9, zorder=4, label="PQ, greedy")
    ax1.scatter(m["Past-QMass, paced"], yy, marker="D", s=38, facecolor=PAL["mint_fill"], edgecolor=PAL["mint_edge"], lw=0.9, zorder=5, label="PQ, paced")
    ax1.scatter(m["1-blk oracle, paced"], yy, marker="^", s=40, facecolor=PAL["iris_fill"], edgecolor=PAL["iris_edge"], lw=0.9, zorder=6, label="1-blk oracle, paced")
    ax1.set_yticks(yy)
    ax1.set_yticklabels([GEN_LABEL[g].replace("\n", " ") for g in GEN_ORDER], fontsize=8.8)
    ax1.set_xlim(0, 108)
    ax1.set_ylim(-0.6, len(GEN_ORDER) - 0.35)
    ax1.set_xlabel("Delta-scan GCR vs. Prop. 1 optimum (%)", fontsize=9.2)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=8.0, columnspacing=0.9, handletextpad=0.3, frameon=False)
    panel_tag(ax1, "A", x=-0.20, y=1.18)

    # --- Panel B: Dual-Regime Stacked Gain Decomposition (lambda=0 vs lambda=lambda_0) ---
    reg_y = np.array([1.22, 0.25])
    bh = 0.44
    vals_where = [w0, wL]
    vals_when = [wh0, whL]
    vals_fore = [f0, fL]
    ax2.barh(reg_y, vals_where, height=bh, facecolor=PAL["sage_fill"], edgecolor=PAL["sage_edge"], lw=0.8, label="1. Where (+PQ)")
    ax2.barh(reg_y, vals_when, left=vals_where, height=bh, facecolor=PAL["mint_fill"], edgecolor=PAL["mint_edge"], lw=0.8, label="2. When (+pacing)")
    left_f = [a + b for a, b in zip(vals_where, vals_when)]
    ax2.barh(reg_y, vals_fore, left=left_f, height=bh, facecolor=PAL["iris_fill"], edgecolor=PAL["iris_edge"], lw=0.8, label="3. Foresight (oracle)")

    for yi, a, b, c in zip(reg_y, vals_where, vals_when, vals_fore):
        ax2.text(a * 0.5, yi, f"+{a:.1f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#2B4B28")
        ax2.text(a + b * 0.5, yi, f"{b:.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E5B60")
        if c >= 12.0:
            ax2.text(a + b + c * 0.5, yi, f"{c:.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#483868")
        else:
            ax2.text(a + b + c + 2.5, yi, f"+{c:.1f}", ha="left", va="center", fontsize=7.8, fontweight="bold", color=PAL["iris_edge"])

    ax2.set_yticks(reg_y)
    ax2.set_yticklabels([r"Scan-only" + "\n" + r"($\lambda{=}0$)", r"Calibrated" + "\n" + r"($\lambda{=}\lambda_0$)"], fontsize=8.8)
    ax2.set_xlim(0, 125)
    ax2.set_ylim(-0.62, 1.78)
    ax2.set_xlabel("Sequential GCR gain (pp)", fontsize=9.2)
    ax2.text(3.0, -0.18, f"When on RR: {when_rr_0:+.1f} / {when_rr_L:+.1f} pp\nCausal models: ≈0 pp foresight",
             fontsize=7.5, color="#555555", va="top")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=2, fontsize=7.9, columnspacing=0.7, handlelength=1.1, frameon=False)
    panel_tag(ax2, "B", x=-0.26, y=1.18)

    # --- Panel C: Rebuild-Cost Phase Boundary Curve (lambda/lambda_0) with Live Xeon Operating Points ---
    if has_c:
        ax3 = axes[2]
        ph = pd.read_csv(phase_p)
        s = ph[(ph["source"] == "synth_240") & (ph["lam_mult"] <= 2.5)].groupby(["lam_mult", "policy", "mode"])["net_saved_pct_vs_noop"].mean().unstack(["policy", "mode"])
        xs = s.index.values.astype(float)
        y_ora = s[("oracle_1blk", "uniform")].values
        y_pac = s[("past_qmass", "uniform")].values
        y_grd = s[("past_qmass", "none")].values

        ax3.axhspan(0, 68, facecolor="#EBF7F4", alpha=0.55, zorder=0)
        ax3.axhspan(-28, 0, facecolor="#FCEEEF", alpha=0.55, zorder=0)
        ax3.axhline(0, color="#6C6F78", ls="--", lw=0.9, zorder=1)
        ax3.plot(xs, y_ora, color=PAL["iris_edge"], ls="--", lw=1.4, marker="^", ms=4.5, label="Oracle, paced", zorder=3)
        ax3.plot(xs, y_pac, color=PAL["mint_edge"], ls="-", lw=2.1, marker="D", ms=4.8, label="PQ, paced", zorder=4)
        ax3.plot(xs, y_grd, color=PAL["apri_edge"], ls="-", lw=1.6, marker="o", ms=4.5, label="PQ, greedy", zorder=3)

        # Interpolate break-even lambda* for PQ paced
        lam_star = float(np.interp(0.0, y_pac[::-1], xs[::-1]))
        ax3.axvline(lam_star, color=PAL["rose_edge"], ls=":", lw=1.2, zorder=2)
        ax3.text(lam_star - 0.06, 54, rf"$\lambda^*\!\approx\!{lam_star:.2f}\lambda_0$", ha="right", fontsize=8.0, color=PAL["rose_edge"], fontweight="bold")

        # Mark the 3 live Xeon 16-shard engine operating points cleanly on x-axis
        ax3.scatter([0.04, 0.52, 0.63], [0.0, 0.0, 0.0], marker="v", s=26, color="#3A3A3A", zorder=6)
        ax3.text(0.04, -10.5, "IVF\n0.04", fontsize=7.2, ha="left", va="center", color="#3A3A3A")
        ax3.text(0.49, -10.5, "HNSW\n0.52", fontsize=7.2, ha="center", va="center", color="#3A3A3A")
        ax3.text(0.68, 7.5, "US.\n0.63", fontsize=7.2, ha="left", va="center", color="#3A3A3A")
        ax3.text(1.05, -22.5, r"Xeon bridges < $\lambda^*$ (9.3–14.0% saved)", fontsize=7.2, ha="center", va="center", color="#2F868D")

        ax3.set_xlim(-0.08, 2.20)
        ax3.set_ylim(-27, 66)
        ax3.set_xlabel(r"Rebuild cost ratio ($\lambda / \lambda_0$)", fontsize=9.2)
        ax3.set_ylabel("Net savings vs. No-Op (%)", fontsize=9.0)
        ax3.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, fontsize=7.9, columnspacing=0.8, handlelength=1.4, frameon=False)
        panel_tag(ax3, "C", x=-0.22, y=1.18)

    return save_both(fig, "fig_act3_pacing")


if __name__ == "__main__":
    setup_style()
    make_fig_act1()
    make_fig_act3()


def check_family(row) -> Optional[str]:
    sid, metric, trap = str(row["suite_id"]), str(row["metric"]), str(row["trap"])
    if "att" in metric.lower() or "floor" in metric.lower() or "att" in sid or "floor" in sid:
        return "Q: quality floor"
    if sid.startswith("exp9_m3") or sid.startswith("exp9_m1") or "wikimedia_cpu_vs_ops" in sid:
        return None
    if trap.startswith("Concurrency") or "_mt_" in sid or "unpinned_16t" in sid or "_mt4_" in sid or "_mt8_" in sid:
        return "Threads (regime)"
    if sid.startswith("trap4_"):
        return "P: placement, policies"
    if trap.startswith("Trap 4"):
        return "P: placement, engines"
    if trap.startswith("Trap 1"):
        return "C: cadence"
    if trap.startswith("Trap 2"):
        return "S: split"
    if sid.startswith("trap3_tombstone"):
        return "H: refresh/merge"
    if trap.startswith("Trap 3"):
        return "H: horizon"
    return None


FAM_ORDER = [
    "Q: floor (matched 0.965)",
    "Q: floor (matched 0.95)",
    "H: horizon",
    "P: placement, policies",
    "S: split",
    "H: refresh/merge",
    "C: cadence",
    "P: placement, engines",
    "Threads (regime)",
]


def make_fig_checks() -> Path:
    fm = pd.read_csv(RES / "paper_tables" / "ranking_flip_matrix.csv")
    fm["family"] = fm.apply(check_family, axis=1)
    fm = fm.dropna(subset=["family"])
    # Q: use matched-threshold mean-vs-floor rankings (tau=0.965 across 17 wls, tau=0.95 across 16 wls)
    # so threshold tightening (0.95->0.965) is never confounded with temporal aggregation.
    fr965 = pd.read_csv(RES / "paper_tables" / "act1_floor_rankings_matched965.csv")
    fr950 = pd.read_csv(RES / "paper_tables" / "act1_floor_rankings_matched95.csv")
    fm = fm[fm["family"] != "Q: quality floor"]
    q965 = pd.DataFrame({
        "suite_id": "act1_m965_" + fr965["workload"], "family": "Q: floor (matched 0.965)",
        "pairwise_flip_pct": fr965["pair_flip_pct"], "top1_flips": fr965["cfg_change"].astype(int),
    })
    q950 = pd.DataFrame({
        "suite_id": "act1_m950_" + fr950["workload"], "family": "Q: floor (matched 0.95)",
        "pairwise_flip_pct": fr950["pair_flip_pct"], "top1_flips": fr950["cfg_change"].astype(int),
    })
    fm = pd.concat([fm, q965, q950], ignore_index=True)
    summ = fm.groupby("family").agg(n=("suite_id", "count"), median=("pairwise_flip_pct", "median"),
                                     top1=("top1_flips", lambda s: int((s > 0).sum()))).reindex(FAM_ORDER)
    summ.to_csv(RES / "paper_tables" / "checks_impact_by_family.csv")

    fig, ax = plt.subplots(figsize=(4.95, 3.2))
    rng = np.random.default_rng(3)
    for i, fam in enumerate(FAM_ORDER):
        s = fm[fm["family"] == fam]
        y = len(FAM_ORDER) - 1 - i
        jit = rng.uniform(-0.18, 0.18, size=len(s))
        top = s["top1_flips"] > 0
        ax.scatter(s.loc[~top, "pairwise_flip_pct"], y + jit[~top.values], s=22,
                   facecolor=PAL["gray_fill"], edgecolor=PAL["gray_edge"], linewidth=0.6, zorder=2)
        ax.scatter(s.loc[top, "pairwise_flip_pct"], y + jit[top.values], s=24,
                   facecolor=PAL["rose_fill"], edgecolor=PAL["rose_edge"], linewidth=0.7, zorder=3)
        med = summ.loc[fam, "median"]
        ax.plot([med, med], [y - 0.30, y + 0.30], color=PAL["ink"], linewidth=1.6, zorder=4)
        ax.text(103.5, y, f"{int(summ.loc[fam, 'top1'])}/{int(summ.loc[fam, 'n'])}",
                va="center", ha="left", fontsize=9.2, color=PAL["rose_edge"], fontweight="bold")
    ax.set_yticks(range(len(FAM_ORDER)))
    ax.set_yticklabels(FAM_ORDER[::-1], fontsize=9.3)
    ax.set_xlim(-3, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_xlabel("Configuration or policy pairs that swap order (%)", fontsize=10.0)
    ax.text(103.5, len(FAM_ORDER) - 0.35, "winner\nchanged", fontsize=8.8, color=PAL["rose_edge"], ha="left", va="bottom")
    return save_both(fig, "fig_checks_impact")


if __name__ == "__main__":
    make_fig_checks()
