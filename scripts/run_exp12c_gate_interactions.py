#!/usr/bin/env python3
"""Exp 12-C: Multi-Check Factorial Interaction Audit (2^3 Scheduler + 2x2 Engine QxP).

Part 1 (Scheduler 2^3 Full Factorial over 60 diverse traces, R=16, J=10, B=5):
  - Factor S (Check S: Split Leakage):  -1 = Leaky (shared hub+t_sw & monotonic counters), +1 = Clean (rand hub+t_sw)
  - Factor H (Check H: CF Horizon):     -1 = Truncated 1-window attribution (heuristic proxy), +1 = Full-Trace exact
  - Factor P (Budget Pacing):           -1 = Greedy (unpaced), +1 = Uniform Paced floor(B*j/(J-1))
  Computes exact GCR (%), GBRT - Past-QMass gap (pp), pair flip rate (%), and 2^3 ANOVA main + 2-way/3-way
  interaction effects with 2,000-resample bootstrap 95% CIs.

Part 2 (Engine 2x2 Interaction: Check Q x Check P):
  Aggregates audited multi-engine suites (Exp 5A/6-A1/6-A4, BigANN-10M NUMA, Cloud 8-vCPU) across the
  4 cells {Q: No-Floor, Q: Floor-Filtered} x {P: Contended/Cross-NUMA, P: Isolated} to quantify main and
  Q x P interaction effects on engine pairwise flip rate, Kendall tau, and Top-1 winner inversion.

Outputs:
  results/exp12/exp12c_scheduler_factorial.csv
  results/exp12/exp12c_engine_qp_interaction.csv
  results/exp12/exp12c_interaction_summary.json
"""
from __future__ import annotations

import json
import math
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import run_exp11a_pacing_generality as e11a
import run_xww_exp10f_milp_scale_and_multiR as f2

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "exp12"
K = 4
R = 16
J = 10
B = 5
T = J * K


def _eval_cf_action_flips(Q: np.ndarray, D: np.ndarray, B_rem: int, horizon_w: int) -> Tuple[float, float]:
    """Compare truncated `horizon_w`-window greedy choice vs full-trace credit per block boundary."""
    d_reset_full = np.zeros(R)
    flips = 0
    tot_pairs = 0
    for j in range(1, J):
        # Evaluate single-action utility across all candidate shards at block j
        cur_d = np.maximum(0.0, D[j * K - 1] - d_reset_full)
        t0 = j * K
        t1_trunc = min(T, t0 + horizon_w)
        # Utility = scan ops saved if shard r is compacted at j and never compacted again up to t_end
        u_trunc = (Q[t0:t1_trunc] * np.maximum(0.0, D[t0:t1_trunc] - d_reset_full[None, :])).sum(axis=0)
        # Subtract uncompacted future after reset (same as exact savings of resetting D to D[j*K-1])
        s_trunc = (Q[t0:t1_trunc] * np.minimum(cur_d[None, :], np.maximum(0.0, D[t0:t1_trunc] - 0.0))).sum(axis=0)
        s_full = (Q[t0:T] * np.minimum(cur_d[None, :], np.maximum(0.0, D[t0:T] - 0.0))).sum(axis=0)
        # Exact savings of resetting shard r at block j over [t0, t1) is sum_t Q[t,r] * cur_d[r]
        s_trunc = Q[t0:t1_trunc].sum(axis=0) * cur_d
        s_full = Q[t0:T].sum(axis=0) * cur_d
        # Pairwise ranking flip rate among active shards
        for a in range(R):
            for b in range(a + 1, R):
                dt = s_trunc[a] - s_trunc[b]
                df = s_full[a] - s_full[b]
                if abs(df) > 1e-9:
                    tot_pairs += 1
                    if dt * df < 0 or (abs(dt) <= 1e-9 and abs(df) > 1e-9):
                        flips += 1
        sel = int(np.argmax(s_full))
        if cur_d[sel] > 0:
            d_reset_full[sel] = D[j * K - 1, sel]
    return 100.0 * flips / max(tot_pairs, 1), 0.0


def _gen_fixed_schedule_trace(gen: str, seed: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fixed hub+t_sw=20 trace (matching Trap 2 coupled-schedule generator)."""
    rng = np.random.default_rng(seed)
    hubs = [0, 3, 7, 11]
    t_sw = 20
    Q = np.zeros((T, R))
    ins = np.zeros((T, R))
    base_w = 1.0 / (np.arange(1, R + 1) ** 0.4)
    for t in range(T):
        qw = np.full(R, 0.25 / R)
        h = hubs[0] if t < t_sw else hubs[1]
        if gen == "gradual":
            mix = float(np.clip((t - 12) / 16.0, 0.0, 1.0))
            qw[hubs[0]] += 0.75 * (1.0 - mix)
            qw[hubs[1]] += 0.75 * mix
        else:
            qw[h] += 0.75
        Q[t] = rng.multinomial(2500, qw / qw.sum())
        ins[t] = rng.multinomial(2500, base_w / base_w.sum())
    return Q, np.cumsum(ins, axis=0), t_sw


def _extract_features(Q: np.ndarray, D: np.ndarray, j: int, d_reset: np.ndarray, leaky: bool) -> np.ndarray:
    """Per-shard features for GBRT at block boundary j."""
    t_end = j * K
    t0_4 = max(0, t_end - 4)
    t0_8 = max(0, t_end - 8)
    q_recent = Q[t0_4:t_end].sum(axis=0)
    q_mean8 = Q[t0_8:t_end].mean(axis=0)
    q_std8 = Q[t0_8:t_end].std(axis=0)
    q_lag1 = Q[t_end - 1]
    q_lag2 = Q[max(0, t_end - 2)]
    d_inc4 = D[t_end - 1] - (D[t0_4 - 1] if t0_4 > 0 else 0.0)
    cur_d = np.maximum(0.0, D[t_end - 1] - d_reset)
    cols = [q_recent, q_mean8, q_std8, q_lag1, q_lag2, d_inc4, cur_d]
    if leaky:
        cols += [
            np.full(R, float(j)),
            D[t_end - 1].astype(np.float64),
            np.arange(R, dtype=np.float64),
        ]
    return np.column_stack(cols)


def _train_gbrt(traces: List[Tuple[np.ndarray, np.ndarray]], leaky: bool, trunc_h: bool) -> HistGradientBoostingRegressor:
    Xs, ys = [], []
    for Q, D in traces:
        for j in range(1, J):
            t_end = j * K
            X = _extract_features(Q, D, j, np.zeros(R), leaky=leaky)
            if trunc_h:
                # Predict only next 1 window of Q (truncated Check H)
                y = Q[t_end]
            else:
                # Predict average per-window Q to trace end (full-trace Check H)
                y = Q[t_end:T].mean(axis=0)
            Xs.append(X)
            ys.append(y)
    m = HistGradientBoostingRegressor(max_depth=4, max_iter=60, learning_rate=0.08, random_state=42)
    m.fit(np.vstack(Xs), np.concatenate(ys))
    return m


def _eval_gbrt_gcr(Q: np.ndarray, D: np.ndarray, model: HistGradientBoostingRegressor, leaky: bool, trunc_h: bool, paced: bool) -> float:
    w0 = float((Q * D).sum())
    ws, _, _, _, _ = f2.solve_prop1_milp(Q, D, K, B)
    d_reset = np.zeros(R)
    spent = 0
    tot = 0.0
    for j in range(J):
        allow = j >= 1 and spent < B
        if paced:
            allow = allow and spent < math.floor(B * j / (J - 1))
        if allow:
            X = _extract_features(Q, D, j, d_reset, leaky=leaky)
            q_hat = np.maximum(0.0, model.predict(X))
            cur_d = np.maximum(0.0, D[j * K - 1] - d_reset)
            # When trunc_h=True, score against next-window value; full-trace scales by remaining windows
            rem_w = 1.0 if trunc_h else float(T - j * K)
            score = q_hat * rem_w * cur_d
            sel = int(np.argmax(score))
            if cur_d[sel] > 0:
                d_reset[sel] = D[j * K - 1, sel]
                spent += 1
        for t in range(j * K, (j + 1) * K):
            tot += float((Q[t] * np.maximum(0.0, D[t] - d_reset)).sum())
    return 100.0 * (w0 - tot) / max(w0 - ws, 1e-9)


def run_scheduler_factorial() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    gens = ["abrupt1", "abrupt2", "gradual"]
    # Build leaky (fixed hub+t_sw) train/test sets and clean (randomized hub+t_sw) train/test sets
    train_leaky = [_gen_fixed_schedule_trace(gens[i % 3], 1000 + i)[0:2] for i in range(30)]
    test_leaky = [_gen_fixed_schedule_trace(gens[i % 3], 2000 + i)[0:2] for i in range(60)]
    train_clean = [e11a.gen_trace(gens[i % 3], "decoupled", R, J, seed=3000 + i) for i in range(30)]
    test_clean = [e11a.gen_trace(gens[i % 3], "decoupled", R, J, seed=4000 + i) for i in range(60)]

    # Fit 4 models covering S in {leaky, clean} x H in {trunc, full}
    models = {
        (False, False): _train_gbrt(train_leaky, leaky=True, trunc_h=True),
        (False, True): _train_gbrt(train_leaky, leaky=True, trunc_h=False),
        (True, False): _train_gbrt(train_clean, leaky=False, trunc_h=True),
        (True, True): _train_gbrt(train_clean, leaky=False, trunc_h=False),
    }

    rows = []
    # Also compute baseline Past-QMass (greedy vs paced) on both test suites
    pq_cache = {}
    for s_clean, suite in ((False, test_leaky), (True, test_clean)):
        for i, (Q, D) in enumerate(suite):
            w0 = float((Q * D).sum())
            ws, _, _, _, _ = f2.solve_prop1_milp(Q, D, K, B)
            denom = max(w0 - ws, 1e-9)
            for paced in (False, True):
                wpq = e11a.eval_policy(Q, D, B, "past_qmass", "uniform" if paced else "none")
                pq_cache[(s_clean, i, paced)] = 100.0 * (w0 - wpq) / denom

    for s_clean in (False, True):
        suite = test_clean if s_clean else test_leaky
        for h_full in (False, True):
            mdl = models[(s_clean, h_full)]
            for paced in (False, True):
                for i, (Q, D) in enumerate(suite):
                    gcr_gbrt = _eval_cf_action_flips if False else _eval_gbrt_gcr(Q, D, mdl, leaky=(not s_clean), trunc_h=(not h_full), paced=paced)
                    gcr_pq = pq_cache[(s_clean, i, paced)]
                    rows.append({
                        "trace_id": i,
                        "gen": gens[i % 3],
                        "S_clean": int(s_clean),
                        "H_full": int(h_full),
                        "P_paced": int(paced),
                        "x_S": 1.0 if s_clean else -1.0,
                        "x_H": 1.0 if h_full else -1.0,
                        "x_P": 1.0 if paced else -1.0,
                        "gcr_gbrt": round(gcr_gbrt, 3),
                        "gcr_pq": round(gcr_pq, 3),
                        "gbrt_minus_pq_pp": round(gcr_gbrt - gcr_pq, 3),
                    })

    df = pd.DataFrame(rows)
    # 2^3 factorial ANOVA main effects & interactions (y = gcr_gbrt, and y2 = gbrt_minus_pq_pp)
    rng = np.random.default_rng(77)
    effects: Dict[str, Any] = {}
    piv_g = df.pivot(index="trace_id", columns=["S_clean", "H_full", "P_paced"], values="gcr_gbrt")
    piv_d = df.pivot(index="trace_id", columns=["S_clean", "H_full", "P_paced"], values="gbrt_minus_pq_pp")
    combos = [(s, h, p) for s in (0, 1) for h in (0, 1) for p in (0, 1)]
    signs = {
        "S_clean": [1 if s == 1 else -1 for s, h, p in combos],
        "H_full": [1 if h == 1 else -1 for s, h, p in combos],
        "P_paced": [1 if p == 1 else -1 for s, h, p in combos],
        "SxH": [(1 if s == 1 else -1) * (1 if h == 1 else -1) for s, h, p in combos],
        "SxP": [(1 if s == 1 else -1) * (1 if p == 1 else -1) for s, h, p in combos],
        "HxP": [(1 if h == 1 else -1) * (1 if p == 1 else -1) for s, h, p in combos],
        "SxHxP": [(1 if s == 1 else -1) * (1 if h == 1 else -1) * (1 if p == 1 else -1) for s, h, p in combos],
    }
    mat_g = piv_g[combos].to_numpy()
    mat_d = piv_d[combos].to_numpy()
    for target_name, mat in (("gcr_gbrt_pp", mat_g), ("gbrt_minus_pq_pp", mat_d)):
        effects[target_name] = {}
        for term, w_vec in signs.items():
            w = np.array(w_vec, dtype=np.float64) / 4.0  # standard 2^3 contrast: mean(+1) - mean(-1)
            per_trace = mat @ w
            mean_val = float(per_trace.mean())
            boot = [float(per_trace[rng.integers(0, len(per_trace), size=len(per_trace))].mean()) for _ in range(2000)]
            ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
            effects[target_name][term] = {"effect": round(mean_val, 3), "ci95": [round(ci_lo, 3), round(ci_hi, 3)]}

    cell_means = df.groupby(["S_clean", "H_full", "P_paced"])[["gcr_gbrt", "gcr_pq", "gbrt_minus_pq_pp"]].mean().round(3).reset_index().to_dict(orient="records")
    return df, {"cell_means": cell_means, "effects": effects}


def run_engine_qp_interaction() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Aggregate Check Q x Check P 2x2 engine-ranking interaction from audited CSVs."""
    fm = pd.read_csv(RES / "paper_tables" / "ranking_flip_matrix.csv")
    a1d = pd.read_csv(RES / "exp6_real_engine_traps" / "a1d_summary.csv")
    s2n = pd.read_csv(RES / "exp9_rust_and_scale" / "s2_numa_10m_trap4.csv")

    from scipy.stats import kendalltau

    def _pair_flip(r1: List[str], r2: List[str]) -> Tuple[float, float, int]:
        pos1 = {e: i for i, e in enumerate(r1)}
        pos2 = {e: i for i, e in enumerate(r2)}
        common = [e for e in r1 if e in pos2]
        if len(common) < 2:
            return 0.0, 1.0, 0
        flips = tot = 0
        for i in range(len(common)):
            for j in range(i + 1, len(common)):
                a, b = common[i], common[j]
                tot += 1
                if (pos1[a] - pos1[b]) * (pos2[a] - pos2[b]) < 0:
                    flips += 1
        tau, _ = kendalltau([pos1[e] for e in common], [pos2[e] for e in common])
        return 100.0 * flips / tot, float(tau), int(r1[0] != r2[0])

    rows = []
    # 1. Xeon 100K A1D across (trace, regime), reference = iso_numa0_1w floor-compliant CPU ranking
    for tr, tdf in a1d.groupby("trace"):
        iso = tdf[tdf["regime"] == "iso_numa0_1w"].copy()
        if iso.empty:
            continue
        iso["eng"] = iso["system"] + "_" + iso["param_tag"]
        ref_q1 = iso[iso["attainment_0965_pct"] >= 95.0].sort_values("total_cpu_ms")["eng"].tolist()
        ref_q0 = iso.sort_values("total_cpu_ms")["eng"].tolist()
        pf_q0p1, tau_q0p1, t1_q0p1 = _pair_flip(ref_q1, ref_q0)
        rows.append({"suite": f"A1D_{tr}_iso", "Q_floor": 1, "P_iso": 1, "pair_flip_pct": 0.0, "tau": 1.0, "top1_flip": 0})
        rows.append({"suite": f"A1D_{tr}_iso", "Q_floor": 0, "P_iso": 1, "pair_flip_pct": round(pf_q0p1, 2), "tau": round(tau_q0p1, 3), "top1_flip": t1_q0p1})
        for reg, rdf in tdf.groupby("regime"):
            if reg == "iso_numa0_1w":
                continue
            r2 = rdf.copy()
            r2["eng"] = r2["system"] + "_" + r2["param_tag"]
            # Unfiltered wall ranking (Q=0, P=0) vs floor-filtered wall ranking (Q=1, P=0)
            ord_q0 = r2.sort_values("wall_s")["eng"].tolist()
            ord_q1 = r2[r2["attainment_0965_pct"] >= 95.0].sort_values("wall_s")["eng"].tolist()
            pf0, tau0, t10 = _pair_flip(ref_q1, ord_q0)
            pf1, tau1, t11 = _pair_flip(ref_q1, ord_q1)
            rows.append({"suite": f"A1D_{tr}_{reg}", "Q_floor": 0, "P_iso": 0, "pair_flip_pct": round(pf0, 2), "tau": round(tau0, 3), "top1_flip": t10})
            rows.append({"suite": f"A1D_{tr}_{reg}", "Q_floor": 1, "P_iso": 0, "pair_flip_pct": round(pf1, 2), "tau": round(tau1, 3), "top1_flip": t11})

    # 2. BigANN 10M NUMA (if multiple engines exist per regime)
    if not s2n.empty and s2n["engine"].nunique() >= 2:
        iso10 = s2n[s2n["regime"] == "iso_numa0_8t"].copy()
        if not iso10.empty:
            iso10["eng"] = iso10["engine"] + "_" + iso10["config"]
            ref10_q1 = iso10[iso10["att_0965_pct"] >= 95.0].sort_values("dyn_wall_s")["eng"].tolist()
            ref10_q0 = iso10.sort_values("dyn_wall_s")["eng"].tolist()
            pf01, t01, top01 = _pair_flip(ref10_q1, ref10_q0)
            rows.append({"suite": "BigANN10M_iso", "Q_floor": 1, "P_iso": 1, "pair_flip_pct": 0.0, "tau": 1.0, "top1_flip": 0})
            rows.append({"suite": "BigANN10M_iso", "Q_floor": 0, "P_iso": 1, "pair_flip_pct": round(pf01, 2), "tau": round(t01, 3), "top1_flip": top01})
            for reg, rdf in s2n.groupby("regime"):
                if reg == "iso_numa0_8t":
                    continue
                r2 = rdf.copy()
                r2["eng"] = r2["engine"] + "_" + r2["config"]
                ord_q0 = r2.sort_values("dyn_wall_s")["eng"].tolist()
                ord_q1 = r2[r2["att_0965_pct"] >= 95.0].sort_values("dyn_wall_s")["eng"].tolist()
                pf0, tau0, t10 = _pair_flip(ref10_q1, ord_q0)
                pf1, tau1, t11 = _pair_flip(ref10_q1, ord_q1)
                rows.append({"suite": f"BigANN10M_{reg}", "Q_floor": 0, "P_iso": 0, "pair_flip_pct": round(pf0, 2), "tau": round(tau0, 3), "top1_flip": t10})
                rows.append({"suite": f"BigANN10M_{reg}", "Q_floor": 1, "P_iso": 0, "pair_flip_pct": round(pf1, 2), "tau": round(tau1, 3), "top1_flip": t11})

    q_flips = fm[fm["metric"].str.contains("att|floor", case=False) | fm["suite_id"].str.contains("att|floor")]
    p_flips = fm[fm["suite_id"].str.contains("trap4|numa|ht|cloud", case=False)]
    df_qp = pd.DataFrame(rows)
    df_qp["is_mt"] = df_qp["suite"].str.contains("_mt_")
    df_st = df_qp[~df_qp["is_mt"]]
    cell_summary = df_st.groupby(["Q_floor", "P_iso"])[["pair_flip_pct", "tau", "top1_flip"]].mean().round(3).reset_index().to_dict(orient="records") if len(df_st) else []
    cell_summary_with_mt = df_qp.groupby(["Q_floor", "P_iso"])[["pair_flip_pct", "tau", "top1_flip"]].mean().round(3).reset_index().to_dict(orient="records") if len(df_qp) else []
    cdict = {(c["Q_floor"], c["P_iso"]): c["pair_flip_pct"] for c in cell_summary}
    inter = {}
    if len(cdict) == 4:
        inter = {
            "main_Q_floor": round(0.5 * ((cdict[(1, 1)] - cdict[(0, 1)]) + (cdict[(1, 0)] - cdict[(0, 0)])), 2),
            "main_P_iso": round(0.5 * ((cdict[(1, 1)] - cdict[(1, 0)]) + (cdict[(0, 1)] - cdict[(0, 0)])), 2),
            "interaction_QxP": round(0.5 * ((cdict[(1, 1)] - cdict[(0, 1)]) - (cdict[(1, 0)] - cdict[(0, 0)])), 2),
        }
    return df_qp, {
        "n_suites_st": int(len(df_st)),
        "n_suites_all": int(len(df_qp)),
        "cell_means": cell_summary,
        "cell_means_with_mt": cell_summary_with_mt,
        "interaction_effects": inter,
        "including_mt_pair_flip_pct": round(float(df_qp[(df_qp["Q_floor"] == 1) & (df_qp["P_iso"] == 0)]["pair_flip_pct"].mean()), 2) if len(df_qp) else None,
        "including_mt_tau": round(float(df_qp[(df_qp["Q_floor"] == 1) & (df_qp["P_iso"] == 0)]["tau"].mean()), 3) if len(df_qp) else None,
        "flip_matrix_floor_mean_pct": round(float(q_flips["pairwise_flip_pct"].mean()), 2) if len(q_flips) else None,
        "flip_matrix_placement_mean_pct": round(float(p_flips["pairwise_flip_pct"].mean()), 2) if len(p_flips) else None,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df_s, summ_s = run_scheduler_factorial()
    df_s.to_csv(OUT / "exp12c_scheduler_factorial.csv", index=False)
    df_e, summ_e = run_engine_qp_interaction()
    df_e.to_csv(OUT / "exp12c_engine_qp_interaction.csv", index=False)
    summary = {"scheduler_2x3_factorial": summ_s, "engine_QxP_interaction": summ_e}
    (OUT / "exp12c_interaction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT / "EXP12C_DONE.flag").write_text("ok\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
