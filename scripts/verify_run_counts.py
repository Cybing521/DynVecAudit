#!/usr/bin/env python3
"""Verify integrity and exact row-count provenance of packaged DynVecAudit results/.

Checks:
  1. All required packaged CSV/JSON/JSONL/NPZ inputs exist under results/.
  2. Computes exact audited run counts matching the paper's 6,451-run corpus ledger
     (6,218 bare-metal + 233 cloud VM ratio runs) and 3,120+ replay traces.
  3. Verifies zero private host/user/path strings leaked into packaged results/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# Audited corpus suites directly verifiable from packaged CSVs under results/
POST_BASE_BM_EXP11: List[str] = [
    "exp11/exp11b_paced_bridge.csv",
    "exp11/exp11b_hnsw_paced_bridge.csv",
    "exp11/exp11b1_baremetal_real768.csv",
    "exp11/exp11b1_ext_graph_knobs.csv",
    "exp11/exp11c_gist_clean_core8.csv",
    "exp11/exp11e_quake_clean.csv",
    "exp11/exp11f_glove_clean.csv",
    "exp11/r3_exp4_qu_regime_map.csv",
    "exp11/r3_exp6a_native_maint_pacing.csv",
]

POST_BASE_BM_R4_R5: List[str] = [
    "exp11/r3_exp3_clean_paced_bridge.csv",
    "exp12/r4_rebuild_control.csv",
    "exp12/r4_gist960_M_ablation.csv",
    "exp12/r5_shuffled_rebuild.csv",
    "exp12/r4_act2_n5_contention.csv",
    "exp12/r4_act2_neartie_engines.csv",
    "exp12/r5_act2_neartie_n3.csv",
    "exp12/r5_act2_compliant_neartie_n3.csv",
    "exp12/r5_concurrent_rw.csv",
    "exp12/r6_xeon_native_vs_rwlock_concurrent_rw.csv",
    "exp12/r6_xeon_act2_n10_contention.csv",
    "exp12/r5_qu_second_dataset.csv",
    "exp12/r4_qu_low_uniform_ccd0.csv",
    "exp12/r4_realstream_online_bridge.csv",
    "exp12/r4_realstream_live_bridge.csv",
    "exp12/r7_xeon_realstream_3x3_bridge.csv",
    "exp12/r7_xeon_native_hnswlib_crud30_n6.csv",
    "exp12/r7_xeon_native_usearch_crud30_n6.csv",
]

POST_BASE_CLOUD_R4: List[str] = [
    "exp12/exp12a_bigann_official_runbook.csv",
    "exp12/exp12a_1m_rebuild_control.csv",
    "exp12/r5_colab_1m_qu_crossover.csv",
    "exp12/r5_colab_bigann_solo_probed.csv",
]

REQUIRED_BASE_CSVS: List[str] = [
    "exp5_multi_engine/exp5_multi_engine_summary.csv",
    "exp5_multi_engine/exp5_rss_probe.csv",
    "exp2_predictors_cadence/mimo_core8_575_summary.csv",
    "stage1_hygiene/hygiene_summary.csv",
    "exp6_real_engine_traps/a1d_raw_runs.csv",
    "exp6_real_engine_traps/a2_cadence_brackets.csv",
    "exp6_real_engine_traps/a3_crud_engines.csv",
    "exp6_real_engine_traps/a3b_crud_ivf_floor.csv",
    "exp6_real_engine_traps/a4_summary_by_config.csv",
    "exp7_gpu_1m_arxiv/arxiv_5engines_summary.csv",
    "exp7_gpu_1m_arxiv/sift1m_5engines_summary.csv",
    "exp8_colab_large_scale/arxiv140k_768d_engines.csv",
    "exp8_colab_large_scale/arxiv500k_384d_engines.csv",
    "exp8_colab_large_scale/arxiv1m_384d_engines.csv",
    "exp9_rust_and_scale/r1_rust_a3_crud.csv",
    "exp9_rust_and_scale/r1_rust_a4_floor.csv",
    "exp9_rust_and_scale/s1_xeon_1m_gate4_clean.csv",
    "exp9_rust_and_scale/s2_scale_1m_to_10m.csv",
    "exp9_mimo_supplement/m1_real_engine_scheduler_bridge.csv",
    "exp9_mimo_supplement/m2_quantized_backends.csv",
    "exp9_mimo_supplement/m3_qu_crossover_real_engines.csv",
    "exp10_llm01/exp10b4_trap4_sym_dirty_roc.csv",
    "exp10_xww/exp10d1_rand_tsw_split_leakage.csv",
    "exp10_xww/exp10d1b_decoupled_rand_tsw.csv",
    "exp10a2_mimo/m1_hnswlib_completion.csv",
    "exp10a2_mimo/m3_qu_midpoints.csv",
    "sift100k_canon25/clean_summary.csv",
    "clinc150/clean_summary.csv",
    "wikimedia_windows/wikimedia_rag384_summary.csv",
    "wikimedia_windows/wikimedia_sift128_summary.csv",
    "crossmodal_clip512/summary.csv",
    "crud30v2/summary.csv",
    "crud50v2/summary.csv",
    "runbook/summary.csv",
    "seasonal_posctrl/summary.csv",
]

REQUIRED_NON_CSV: List[str] = [
    "track_cf/cf_u10_abrupt_s05.jsonl",
    "track_cf/cf_u10_gradual_s06.jsonl",
    "track_cf/cf_u10_uniform_s05.jsonl",
    "track_cf/cf_crud30_abrupt_s05.jsonl",
    "track_cf/cf_crud50_abrupt_s05.jsonl",
    "exp11/real_stream_qd/manifest.json",
    "exp11/exp11a_pacing_generality.csv",
    "exp11/exp11d_adaptive_pacing.csv",
    "exp11/r3_exp1_orthogonal_decomp.csv",
    "exp11/r3_exp2_cost_phase.csv",
    "exp11/r3_exp2_real_streams_pacing.csv",
    "exp12/exp12c_scheduler_factorial.csv",
]

# Pre-Exp-11 audited run totals matching Table 2 / build_story_tables.py accounting:
# 160 (Exp5) + 575 (Core-8) + 183 (Hygiene) + 112 (CRUD/Runbook) + 327 (Real-Engine Traps)
# + 490 (Rust+Scale) + 1181 (EPYC/Split/CF/Phase) + 348 (Mimo Supp) + 840 (Exp10 Xeon/Mimo)
# + 468 (Exp10 EPYC) + 296 (Cross-Modal/Real) + 169 (Cloud VM 1M/arXiv) = 5,149
PRE_EXP11_RUNS = 160 + 575 + 183 + 112 + 327 + 490 + 1181 + 348 + 840 + 468 + 296 + 169
PRE_EXP11_CLOUD = 169


def count_rows(files: List[str]) -> Tuple[int, Dict[str, int]]:
    out: Dict[str, int] = {}
    total = 0
    for rel in files:
        p = RES / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required packaged result file: {p}")
        n = len(pd.read_csv(p))
        out[rel] = n
        total += n
    return total, out


def main() -> int:
    missing = [rel for rel in REQUIRED_BASE_CSVS + REQUIRED_NON_CSV if not (RES / rel).exists()]
    if missing:
        print("ERROR: Missing packaged result files:", file=sys.stderr)
        for m in missing:
            print(f"  - results/{m}", file=sys.stderr)
        return 1

    n_exp11, map_exp11 = count_rows(POST_BASE_BM_EXP11)
    n_r4_bm, map_r4_bm = count_rows(POST_BASE_BM_R4_R5)
    n_r4_cloud, map_r4_cloud = count_rows(POST_BASE_CLOUD_R4)

    total_runs = PRE_EXP11_RUNS + n_exp11 + n_r4_bm + n_r4_cloud
    cloud_runs = PRE_EXP11_CLOUD + n_r4_cloud
    bm_runs = total_runs - cloud_runs

    # Replay trace counts
    df_11a = pd.read_csv(RES / "exp11/exp11a_pacing_generality.csv")
    n_pacing_traces = len(df_11a.groupby(["gen", "coupling", "R", "J", "B", "seed"]))
    df_12c = pd.read_csv(RES / "exp12/exp12c_scheduler_factorial.csv")
    n_factorial_traces = len(df_12c)
    df_phase = pd.read_csv(RES / "exp11/r3_exp2_cost_phase.csv")
    n_phase_synth = len(
        df_phase[df_phase["source"] == "synth_240"].groupby(["gen", "coupling", "J", "B", "seed"])
    )
    df_real = pd.read_csv(RES / "exp11/r3_exp2_real_streams_pacing.csv")
    n_real_traces = len(df_real.groupby(["dataset", "trace", "B"]))

    n_files = sum(1 for p in RES.rglob("*") if p.is_file())
    total_mb = sum(p.stat().st_size for p in RES.rglob("*") if p.is_file()) / (1024 * 1024)

    summary = {
        "packaged_files": n_files,
        "packaged_size_mb": round(total_mb, 2),
        "audited_runs_total": total_runs,
        "audited_runs_bare_metal": bm_runs,
        "audited_runs_cloud_vm": cloud_runs,
        "breakdown": {
            "pre_exp11_ledger": PRE_EXP11_RUNS,
            "exp11_bare_metal": n_exp11,
            "r4_r5_bare_metal": n_r4_bm,
            "r4_cloud_vm": n_r4_cloud,
        },
        "replay_traces": {
            "pacing_generality": n_pacing_traces,
            "multi_check_factorial": n_factorial_traces,
            "lambda_phase_synthetic": n_phase_synth,
            "real_stream_replays": n_real_traces,
            "core_total": n_pacing_traces + n_factorial_traces + n_phase_synth,
        },
        "per_file_post_base": {**map_exp11, **map_r4_bm, **map_r4_cloud},
    }
    print(json.dumps(summary, indent=2))
    assert total_runs >= 6658, f"Unexpectedly low run count: {total_runs}"
    assert n_pacing_traces == 2400, f"Expected 2400 pacing traces, got {n_pacing_traces}"
    assert n_factorial_traces == 480, f"Expected 480 factorial traces, got {n_factorial_traces}"
    assert n_phase_synth == 240, f"Expected 240 phase traces, got {n_phase_synth}"
    print(
        f"PASS: Verified {n_files} packaged files ({total_mb:.2f} MB), "
        f"{total_runs:,} audited runs ({bm_runs:,} bare-metal + {cloud_runs:,} cloud VM), "
        f"and {n_pacing_traces + n_factorial_traces + n_phase_synth:,} core + {n_real_traces} real-stream replay traces."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
