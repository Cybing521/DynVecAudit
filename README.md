# DynVecAudit

Official reproducibility artifact for the **PVLDB Volume 20 (VLDB 2027)** Experiment, Analysis & Benchmark (EA&B) submission:

> **When Dynamic Vector Index Benchmarks Mislead: Measurement Hygiene, Predictability Limits, and Cross-Engine Maintenance Auditing [Experiment, Analysis \& Benchmark]**

---

## Overview

**DynVecAudit** is an open-source measurement-hygiene suite, 8-backend dynamic lifecycle harness (`7` codebases), and deterministic counterfactual replay simulator for dynamic approximate nearest neighbor (ANN) vector indexes under shifting workloads, mixed CRUD/runbook churn, and real-timestamp streams (`6,658` audited runs = `6,425` bare-metal runs + `233` cloud VM ratio runs, plus `3,120` counterfactual replay traces = `2,400` pacing generality + `480` multi-check factorial + `240` phase-boundary traces across `100K–10M` vectors and `128–960` dimensions).

### Five Audit Checks (`hygiene/audit_hygiene.py`)

1. **Check Q — Quality Floor (`Recall@10 >= 0.965` in `>= 95%` of windows per run)**: Filters sub-floor configurations (`†`) before comparing engine cost, preventing mean-recall masking of late-window collapses (verified across `10` floor definitions up to strict `0.98` and `0.99` floors, matched-threshold decompositions at $\tau \in \{0.95, 0.965\}$, equal-tolerance window-granularity and 500-draw query-sampling bootstraps, `Big-ANN'23`-style 1M streaming runbooks regenerated on a 2M `Big-ANN-10M` slice plus `10` solo-VM probed controls, `16` 1M $Q/u$ crossover runs covering finer `IVF-4096` and `IVF-SQ8`, solo CCD0 `GIST-960` $M \in \{16, 32, 48\}$ ablations + shuffled-order rebuild controls, isolated 100K $Q/u$ crossover validation, and `50` concurrent 4t/8t R/W serving boundary runs).
2. **Check P — Placement & Symmetric Contention (`check_contamination`)**: Enforces single-thread execution (`OMP_NUM_THREADS=1`), physical core/CCD isolation within one NUMA node, zero cross-batch pooling, $\text{wall}/\text{CPU} \le 1.18$, and a co-scheduled 192 KB L2-GEMV probe slowdown $\le 1.25\times$ (catching silent hyper-thread contention where $\text{wall}/\text{CPU} \approx 1.00$; `45/45` calibration separation, `0/394` isolated out-of-sample false positives [`374` Ryzen + `20` Xeon], `155/155` HT true positives [`135` Ryzen + `20` Xeon], `0/133` shared-L3 CCD blind spot, `137`-run strictly CCD1-isolated $n{=}3$ & compliant near-tie audits, and `n=5` paired-bootstrap contention flips), with paired-bootstrap confidence intervals (`paired_bootstrap_ci`).
3. **Check C — Executed Cadence Bracket (`check_cadence_bracket`)**: Requires every budgeted policy spend $M(\pi)$ to be bracketed between two *executed* adjacent integer cadences ($M(c{+}1) \le M(\pi) \le M(c)$), preventing linear-interpolation distortion across concave cost frontiers.
4. **Check S — Split & Clock Leakage (`check_clock_leak`)**: Requires causal $\mathcal{F}_{j-1}$ features and train/test splits that randomize both hotspot shards and switch times ($t_{\text{sw}}$), alongside Spearman rank correlation filtering ($|\rho_{\text{Spearman}}(f, j)| < 0.70$), quarantining leaky counters from causal comparisons.
5. **Check H — End-of-Trace Counterfactual Horizon & Tombstone Semantics**: Accumulates counterfactual credit to the end of the trace ($H = \infty$) and separates tombstone-reclaiming `refresh` from append-compacting `merge` under deletions. In addition, the exact cost-aware delta-scan MILP yields a break-even criterion ($\hat{\lambda}_{\text{cal}} \lessgtr \lambda^*(\pi)$) validated out-of-sample across `54/54` leave-one-stream-out online runs and `317/327` (`96.9%`) bidirectional cross-workload runs (`scripts/audit_cost_criterion_oos.py`).

---

## Repository Layout

- `results/` — Complete sanitized experimental corpus (`355` files, `21.1 MB`), including all bare-metal/cloud CSV/JSON run logs, `track_cf/*.jsonl` full-trace logs, `exp12/r7_cost_criterion_oos_audit.json`, and `exp11/real_stream_qd/*.npz` real-timestamp arrival matrices. Verified by `scripts/verify_run_counts.py`.
- `DATA_MANIFEST.md` — Dataset download URLs, GPU ground-truth preparation scripts, random seeds, sanitized hardware specs, and exact Table/Figure-to-script traceability map.
- `hygiene/` — Standalone, dependency-free measurement-hygiene verifier (`audit_hygiene.py --self-test`).
- `engines/` — Unified multi-engine lifecycle harness (`window_harness.py`, `qbam_io.py`, `diskann_driver.cpp`, `backends/{faiss_ivf,hnswlib_mut,annoy_rebuild,usearch_mut}.py`, plus `quake` and `diskann`).
- `replay/` — Deterministic C++17 counterfactual replay simulator (`qbam_replay` + 8 core unit tests, CMake + `build.sh`).
- `rust/` — Zero-FFI Rust harness (`dynvec-bench`, `dynvec-audit`) covering `usearch_rust` and `hnsw_rs`, with locked `Cargo.lock`.
- `scripts/` — Orchestration, dataset/GT preparation (`prep_bigann_10m_gpu_gt.py`, `prep_real768_gt_gpu.py`, `prep_real768_vdb_and_n5_gt.py`), corpus verification (`verify_run_counts.py`), pacing & orthogonal decomposition, out-of-sample break-even validation (`audit_cost_criterion_oos.py`), live 16-shard/real-stream/native-maintenance bridges, Big-ANN-10M 1M runbook & final-window rebuild controls, floor/crossover/placement analyses, and paper table/figure builders (`build_paper_tables.py`, `build_story_tables.py`, `generate_paper_figures.py`, `generate_story_figures.py`, `build_fig1_editorial_pptx.py`).
- `requirements-repro.txt` — Pinned lightweight Python dependencies for regenerating all paper tables, LaTeX macros, figures, and replay analyses without compiling C++ ANN engines.
- `requirements.txt` / `requirements-engines.txt` — Full CPU ANN engine & optional VectorDB/GPU-prep dependency pins.
- `reproduce.sh` — Executable 3-mode reproduction entrypoint (`--tables-figures` [default], `--smoke`, `--full-replay`).

---

## Quick Start (One-Command Paper Reproduction)

### 1. Reproduce All Paper Tables, Macros, Figures & Tests (`< 2 min`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-repro.txt

# Default: hygiene self-test + packaged JSONL audit + C++ CTest + corpus check +
# regenerate ALL latex/tables/*.tex and latex/figures/*.pdf in topological order
./reproduce.sh

# Smoke mode: default + fast deterministic 2-seed replay check in a scratch directory
./reproduce.sh --smoke

# Full replay mode: re-run all 20-seed counterfactual replay suites (3,120+ traces) first
./reproduce.sh --full-replay
```

See [DATA_MANIFEST.md](DATA_MANIFEST.md) for external dataset download URLs, exact random seeds, hardware environments, and the complete Table/Figure traceability map.

### 2. Build & Test the Counterfactual Replay Simulator (`qbam_replay`)

```bash
chmod +x replay/build.sh reproduce.sh
./replay/build.sh
# Runs CMake Release build (-O3) and executes all 8 deterministic CTest suites
```

To build a portable binary across x86-64 hosts:

```bash
QBAM_MARCH=x86-64-v3 ./replay/build.sh
```

---

## Core & NUMA Pinning Protocol (Check P Compliance)

Dynamic ANN timings and tail latencies ($p_{95}, p_{99}$) are sensitive to hyper-thread sibling sharing, cross-socket NUMA traffic, and multi-thread runtime oversubscription. All citable CPU timing runs **must** obey:

1. **Disable multi-threaded BLAS/OpenMP pools** (except explicit multi-threaded concurrency arms):
   ```bash
   export OMP_NUM_THREADS=1
   export OPENBLAS_NUM_THREADS=1
   export MKL_NUM_THREADS=1
   export NUMEXPR_NUM_THREADS=1
   ```
2. **Pin each worker to an isolated physical core on a single NUMA node** (avoiding hyper-thread siblings; inspect topology via `lscpu -e` or `numactl --hardware`):
   ```bash
   numactl --cpunodebind=0 --membind=0 \
     taskset -c 0 nice -n 19 \
     python3 engines/window_harness.py \
       --system faiss_ivf \
       --trace abrupt_s05 \
       --data-root data/sift100k_u10_q2500_v2 \
       --pin-cpu 0 \
       --bl-args '{"nlist":256,"nprobe":16,"retrain_every":0}' \
       --out results/faiss_np16_abrupt_s05.jsonl
   ```
3. **Audit every completed JSONL log immediately**:
   ```bash
   python3 hygiene/audit_hygiene.py \
     --audit-jsonl results/faiss_np16_abrupt_s05.jsonl \
     --max-ratio 1.18 \
     --max-load 2.0
   ```

---

## Reproduction Commands

### Paper Tables, Figures, and Decomposition Analyses

```bash
# Sequential decomposition (Where / When / Foresight), multi-check factorial, & real-stream/phase-boundary replay
python3 scripts/run_r3_exp1_orthogonal_decomp.py
python3 scripts/run_r3_exp2_real_streams_cost_phase.py
python3 scripts/run_exp12c_gate_interactions.py
python3 scripts/analyze_floor_sensitivity.py
```

### Paper-to-Script Mapping

| Paper Section / Table | Descriptive Suite | Script |
| :--- | :--- | :--- |
| Sec. 2.3 / Table 4 | Multi-check interaction audit ($S \times H \times \Pi$, $Q \times P$) | `scripts/run_exp12c_gate_interactions.py` |
| Sec. 3.1–3.2 / Table 5 | Late-window phase recall & `Big-ANN'23`-style 1M runbooks | `scripts/run_r4_bigann_style_runbook.py`, `scripts/run_mimo_r3_exp11c_clean.py` |
| Sec. 3.1–3.2 / Table 6 | Six-engine lifecycle & CRUD (`100K -> 500K`, $Q/u{=}0.25$) | `scripts/run_exp5_multi_engine_audit.py` |
| Sec. 3.2 | Ten-definition quality-floor sensitivity & Check-Q granularity (`0.90`–`0.99`) | `scripts/analyze_floor_sensitivity.py`, `scripts/run_r6_checkq_granularity.py` |
| Sec. 3.3 / Table 7 | Xeon Core-0, Rust, BigANN 1M–10M, & Wikipedia 768-d | `scripts/run_llm01_real_engine_traps.py`, `scripts/run_llm01_exp11_b1_parallel.py` |
| Sec. 3.3 / Table 8 | High-dim floor, GIST $M{\in}\{16,32,48\}$, & $Q/u \in [0.25, 10.0]$ crossover | `scripts/run_mimo_r3_exp11c_clean.py`, `scripts/run_mimo_exp11e_f_quake_glove.py`, `scripts/run_mimo_r3_exp4_qu_regime_map.py`, `scripts/run_r4_qu_low_uniform.py` |
| Sec. 4 / Table 9 | Placement, $n{=}5$ contention, Xeon $n{=}10$, & near-tie engines + probe | `scripts/run_llm01_real_engine_traps.py`, `scripts/run_r4_act2_power_neartie.py`, `scripts/run_r6_act2_n10_xeon.py` |
| Sec. 5.1–5.2 / Table 10 | Core-8 predictors, executed cadences, & $2\times 2$ split de-leakage | `scripts/run_exp2_predictors_and_cadence.py` |
| Sec. 5.3 / Fig. 7, Table 12 | Sequential decomposition (`2,400` traces), phase boundary, & native maint. | `scripts/run_exp11a_pacing_generality.py`, `scripts/run_r3_exp1_orthogonal_decomp.py`, `scripts/run_r3_exp2_real_streams_cost_phase.py`, `scripts/run_mimo_r3_exp6a_native_maint_pacing.py`, `scripts/run_r7_xeon_native_inplace_n6.py` |
| Sec. 5.3 / Table 11 | Live 16-shard bridges (Xeon, Ryzen, `CLINC`/`Wiki`, $3{\times}3$ online) & OOS break-even | `scripts/run_llm01_exp11b_paced_bridge.py`, `scripts/run_mimo_r3_exp3_clean_pacing_bridge.py`, `scripts/run_r4_realstream_online_bridge.py`, `scripts/run_r7_xeon_realstream_3x3_bridge.py`, `scripts/audit_cost_criterion_oos.py` |

# Regenerate unified flip matrix, OOS cost audit, LaTeX macros/tables, and figures
python3 scripts/compute_flip_matrix.py
python3 scripts/compute_protocol_reaudit_and_pareto.py
python3 scripts/audit_cost_criterion_oos.py
python3 scripts/build_paper_tables.py
python3 scripts/build_story_tables.py
python3 scripts/generate_paper_figures.py
python3 scripts/generate_story_figures.py
python3 scripts/build_fig1_editorial_pptx.py
```

### Multi-Engine Lifecycle & Live Pacing Bridges

```bash
# Six-engine lifecycle benchmark (FAISS-IVF, hnswlib, FreshDiskANN, Quake, Annoy, USearch)
OMP_NUM_THREADS=1 python3 scripts/run_exp5_multi_engine_audit.py --pin-cpu 8 --max-load 2.0

# Dual-socket Xeon real-engine placement, cadence, CRUD, and floor suites
OMP_NUM_THREADS=1 python3 scripts/run_llm01_real_engine_traps.py --suite ALL

# Live 16-shard paced scheduling bridge (FAISS-IVF, USearch, hnswlib)
OMP_NUM_THREADS=1 python3 scripts/run_llm01_exp11b_paced_bridge.py

# Bare-metal 768-d Wikipedia (140K-1M), high-dim GIST-960/GloVe-100, Q/u crossover, and native maintenance (R3-Exp 6A)
OMP_NUM_THREADS=1 python3 scripts/run_llm01_exp11_b1_parallel.py
OMP_NUM_THREADS=1 python3 scripts/run_mimo_r3_exp11c_clean.py
OMP_NUM_THREADS=1 python3 scripts/run_mimo_exp11e_f_quake_glove.py --mode exp11e_quake
OMP_NUM_THREADS=1 python3 scripts/run_mimo_r3_exp4_qu_regime_map.py
OMP_NUM_THREADS=1 python3 scripts/run_mimo_r3_exp6a_native_maint_pacing.py
```

### Counterfactual Replay & Pacing Generality (2,400 Traces)

```bash
# Pacing generality & adaptive pacing rules across 6 drift families x 2 couplings x R in {16, 64}
python3 scripts/run_exp11a_pacing_generality.py
python3 scripts/run_exp11d_adaptive_pacing.py

# Predictability spectrum, clock-leak audit, and executed cadence brackets
OMP_NUM_THREADS=1 python3 scripts/run_exp2_predictors_and_cadence.py \
  --data-root data/sift100k_u10_q2500_v2 \
  --binary ./replay/build/qbam_replay \
  --cores 0,2,4,6,8,10,12,14

# Sprint v2 suites (canon25, long seasonal, 1M scale) & review audits (A/B/C)
OMP_NUM_THREADS=1 python3 scripts/run_mimo_sprint_v2.py --suite all --binary ./replay/build/qbam_replay
python3 scripts/run_heldout_schedule_audit.py
python3 scripts/run_milp_and_horizon_sensitivity.py
```

---

## License

Released under the [MIT License](LICENSE).
