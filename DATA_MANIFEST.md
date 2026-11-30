# DynVecAudit Dataset, Seed, Hardware, and Artifact Manifest

This manifest documents every dataset, preprocessing/ground-truth builder, random seed rule, hardware environment, and exact Table/Figure traceability path for the PVLDB Volume 20 EA&B submission **DynVecAudit**.

---

## 1. Packaged Experimental Results (`results/`)

To guarantee zero-failure reproducibility during review, the complete sanitized experimental corpus (`342` files) is packaged directly under `results/` inside this repository:

- **Audited dynamic runs**: `6,517` runs (`6,284` bare-metal CPU runs + `233` same-VM cloud ratio runs) across `8` backends (`7` codebases: `FAISS-IVF`, `hnswlib`, `USearch` Python/Rust, `FreshDiskANN`, `Quake`, `Annoy`, `hnsw_rs`, plus `LanceDB`/`Milvus` bare-metal diagnostics, including 50 concurrent 4t/8t R+W runs comparing coarse RWLock vs. native graph concurrency and 40 cross-architecture Xeon $n{=}10$ Act 2 contention runs).
- **Counterfactual replay traces**: `3,120` core synthetic/factorial/phase traces (`2,400` pacing generality + `480` multi-check $2^3$ factorial + `240` $\lambda/\lambda_0$ cost-phase traces) plus `54` real-timestamp replay streams (`18` `Wikimedia-210d` + `36` `CLINC-150`) and `5` full-trace counterfactual JSONL logs (`results/track_cf/*.jsonl`).
- **Real-stream $(Q, D^\Delta)$ arrival matrices**: `18` compact `.npz` archives under `results/exp11/real_stream_qd/` (zero external download needed to reproduce all real-stream pacing analyses).
- **Automated provenance verification**: run `python3 scripts/verify_run_counts.py`.

---

## 2. External Datasets, Sources, Preprocessing & Seeds

Raw multi-gigabyte vector embeddings are NOT stored in Git. All analyses, LaTeX tables, macros, figures, and counterfactual replays run directly from packaged `results/`. To re-run raw bare-metal vector engine benchmarks from scratch, download the public datasets below into `./data/` (or point `DYNVECAUDIT_DATA_BASE` / `DYNVECAUDIT_DATA_ROOT` to your local storage):

| Dataset | Scale / Dim | Metric | Public Source / Download URL | Preprocessing / GT Script | Random Seeds / Trace IDs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SIFT-1M / SIFT-100K** | `100K -> 500K` (`u=10%`), `100K -> 180K` (`u=2%`), `1M`, `128-d` | L2 | ANN-Benchmarks (`https://ann-benchmarks.com/sift-128-euclidean.hdf5`) / TEXMEX (`http://corpus-texmex.irisa.fr/`) | `scripts/run_gpu_1m_and_arxiv.py` (`download_sift1m`), `engines/qbam_io.py` | Canon25: 5 drift families × seeds `s05..s09`; CRUD-30/50 & `Q/u`: `s05..s07`; Switch-time: `t_sw in {16, 20, 24, 28}` |
| **BigANN-10M (SIFT-1B slice)** | `1M`, `2M`, `5M`, `10M`, `128-d` (`uint8`) | L2 | Big-ANN Benchmarks (`https://big-ann-benchmarks.com/neurips21.html` / `bigann_base.bvecs`, `bigann_query.bvecs`) | `scripts/prep_bigann_10m_gpu_gt.py`, `scripts/run_r4_bigann_style_runbook.py` | Drift/CRUD seeds `s0..s2`; Big-ANN'23-style 1M runbooks regenerated on a 2M slice via 64-cluster k-means (`seed=42`, 40/20 steps) |
| **GIST-960** | `100K -> 500K` (`u=10%`), `960-d` | L2 | TEXMEX (`http://corpus-texmex.irisa.fr/`) / ANN-Benchmarks (`gist-960-euclidean.hdf5`) | `scripts/run_mimo_r3_exp11c_clean.py`, `scripts/run_r4_rebuild_control_and_gistM.py`, `scripts/run_r5_shuffled_rebuild.py` | `abrupt_s05`, `gradual_s05`, `hotspot_s05`; shuffled rebuild control `random_seed=999` |
| **GloVe-100** | `100K -> 500K` (`u=10%`), `100-d` | L2 / Angular | ANN-Benchmarks (`https://ann-benchmarks.com/glove-100-angular.hdf5`) / Stanford GloVe | `scripts/run_mimo_exp11e_f_quake_glove.py`, `scripts/run_r5_shuffled_rebuild.py` | `abrupt_s00`, `gradual_s00`, `hotspot_s00`; shuffled rebuild control `random_seed=999` |
| **Wikipedia-768d (`all-mpnet-base-v2`)** | `140K`, `500K`, `1M` (disjoint slices of `10M`), `768-d` | L2 (unit-norm) | Hugging Face `sentence-transformers/all-mpnet-base-v2` over English Wikipedia (`Cohere/wikipedia-22-12-en-embeddings` / Wikimedia dump) | `scripts/prep_real768_gt_gpu.py`, `scripts/prep_real768_vdb_and_n5_gt.py` | 3 disjoint seeds at offsets `0`, `3M`, `6M` (`seed = 10000 + seed_id*101 + n_init`); `n=5` VectorDB slices (`seeds 800..804`, CRUD-30 `seed=777`) |
| **arXiv-CS Semantic** | `140K` (`768-d`), `500K` & `1M` (`384-d`) | L2 (unit-norm) | Hugging Face `all-MiniLM-L6-v2` / `all-mpnet-base-v2` on Cornell arXiv CS metadata (`arxiv.org`) | `scripts/run_gpu_1m_and_arxiv.py` | Deterministic chronological windowing by publication timestamp |
| **CLINC-150 (Real Intent Stream)** | `150` intents, `12` real-drift traces, `128-d`/`384-d` | L2 | CLINC-150 OOS Intent Dataset (`https://github.com/clinc/oos-eval`) | Packaged arrival matrices in `results/exp11/real_stream_qd/clinc150__*.npz`; `scripts/run_r3_exp2_real_streams_cost_phase.py` | `abrupt`, `gradual`, `periodic`, `uniform` × seeds `s05..s07` |
| **Wikimedia-210d (Real Timestamp Stream)** | 210 days of real pageview timestamps (`3` windows × `2` spaces) | L2 | Wikimedia Pageviews API (`https://dumps.wikimedia.org/other/pageviews/`) | Packaged arrival matrices in `results/exp11/real_stream_qd/wiki_*__real.npz`; `scripts/run_r3_exp2_real_streams_cost_phase.py` | `win1`, `win2`, `win3` (chronological real-timestamp splits) |
| **Cross-Modal CLIP-512 & RAG-384** | `100K+` vectors, `512-d` / `384-d` | L2 (unit-norm) | OpenAI CLIP ViT-B/32 & MiniLM-L6-v2 embeddings | `results/crossmodal_clip512/`, `results/crossmodal_rag384/` | `abrupt`, `gradual`, `hotspot`, `uniform` × seeds `s05..s07` |
| **Synthetic Replay Generality (2,400+ traces)** | `6` drift families × `2` couplings × `R in {16,64}` × `5 (J,B)` × `20` seeds | Exact Scan Model | Self-contained NumPy generator (`scripts/run_exp11a_pacing_generality.py`) | `scripts/run_exp11a_pacing_generality.py`, `scripts/run_r3_exp1_orthogonal_decomp.py` | Deterministic seed: `zlib.crc32(f"{gen}|{coupling}|{R}|{J}|{B}|{seed}".encode())`, `seed in 0..19` |

### Environment Variables for Custom Data Paths

All live-engine scripts default to `./data/...` and accept environment overrides:
- `DYNVECAUDIT_DATA_BASE` (default: `./data`)
- `DYNVECAUDIT_DATA_ROOT` (default: `./data/sift100k_u10_q2500_v2`)
- `DYNVECAUDIT_BIGANN_SRC` / `DYNVECAUDIT_BIGANN_WL` (default: `./data/sift10m`, `./data/bigann_workloads`)
- `DYNVECAUDIT_REAL768_DIR` / `DYNVECAUDIT_REAL768_SRC` (default: `./data/real10m_768`, `./data/real10m_768/base.f32`)
- `DYNVECAUDIT_REAL_QD_DIR` (default: `./results/exp11/real_stream_qd`)
- `DYNVECAUDIT_OUT_DIR` (default: `./results/exp11` or `./results/exp12`)

---

## 3. Sanitized Hardware & Software Environments

All bare-metal CPU timing runs enforced single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) and explicit NUMA/physical-core pinning via `numactl` / `taskset`:

| Host Role | CPU / Memory / Accelerator | OS & Compilers | Verified Python / Rust Stack |
| :--- | :--- | :--- | :--- |
| **Bare-Metal Host A (Ryzen)** | AMD Ryzen 9 9950X (16C/32T, 2 CCDs, 32 MB L3/CCD), isolated physical cores (CCD0/CCD1) | Ubuntu 22.04 LTS, `g++ 11.4.0`, CMake | Python `3.10.12`, `numpy==1.26.4`, `scipy==1.15.3`, `pandas==2.3.3`, `scikit-learn==1.7.2`, `lightgbm==4.6.0`, `matplotlib==3.10.8`, `hnswlib==0.8.0`, `annoy==1.17.3` |
| **Bare-Metal Host B (Xeon)** | Dual Intel Xeon Gold 8352V (NUMA-0 pinned Core-0 / 8-thread 5M–10M), RTX 4090 D (GT prep only) | Ubuntu 22.04 LTS, `g++ 11`, `rustc` (`rust/Cargo.lock`) | Python `3.10`, `faiss-cpu`, `hnswlib`, `usearch`, `diskannpy`, `lancedb`, `pymilvus`, Rust `usearch` & `hnsw_rs` |
| **Bare-Metal Host C (EPYC)** | Dual AMD EPYC 7343 (32C), hardware-invariant counterfactual replay & de-leakage suites | Ubuntu 22.04 LTS, `g++ 11` | C++17 `qbam_replay` (`-O3`), Python `3.10` |
| **Cloud VM Ratio Host** | Google Colab L4 VM (12 vCPU, NVIDIA L4 GPU; ratio-only runs, explicitly flagged) | Ubuntu 22.04 LTS | Python `3.10`, `faiss-cpu`, `hnswlib`, `usearch`, `torch` |
| **Artifact Repro Verification Host** | Apple Silicon macOS (table/figure/replay reproduction verification) | macOS, Apple Clang 21, CMake `4.3.1`, `rustc 1.99.1` | Python `3.14.6`, `requirements-repro.txt` |

---

## 4. Complete Table & Figure Traceability Map

Every LaTeX table, macro file, and figure in the paper is deterministically regenerated by `./reproduce.sh` in topological order from packaged `results/`:

| Paper Output | Primary Packaged Inputs (`results/`) | Generator Script (`scripts/`) |
| :--- | :--- | :--- |
| `latex/tables/verified_macros.tex` | `exp5_multi_engine/`, `exp6_real_engine_traps/`, `exp7_gpu_1m_arxiv/`, `exp9_rust_and_scale/`, `exp10_llm01/`, `track_cf/*.jsonl` | `build_paper_tables.py` |
| `latex/tables/story_macros.tex` | `paper_tables/act1_*.csv`, `paper_tables/r4_weak_accept_summary.json`, `exp11/*.csv`, `exp12/*.csv` | `build_story_tables.py` |
| `latex/tables/tab_audit_checks.tex` | `paper_tables/act1_engine_configs.csv`, `paper_tables/checks_impact_by_family.csv`, `exp12/exp12c_scheduler_factorial.csv` | `build_story_tables.py` |
| `latex/tables/tab_exp12c_interactions.tex` | `exp12/exp12c_scheduler_factorial.csv`, `exp12/exp12c_engine_qp_interaction.csv` | `build_story_tables.py` |
| `latex/tables/tab_phase_recall.tex` | `exp5_multi_engine/exp5_multi_engine_summary.csv`, `exp11/exp11c_gist_clean_core8.csv`, `exp11/exp11b1_baremetal_real768.csv` | `build_story_tables.py` |
| `latex/tables/tab_exp5_unified.tex` | `exp5_multi_engine/exp5_multi_engine_summary.csv`, `exp5_multi_engine/exp5_rss_probe.csv` | `build_paper_tables.py` |
| `latex/tables/tab_bigann_runbook.tex` | `exp12/exp12a_bigann_official_runbook.csv`, `exp12/exp12a_1m_rebuild_control.csv`, `exp12/r5_colab_bigann_solo_probed.csv`, `exp12/exp12a_protocol_audit_summary.json` | `build_story_tables.py` |
| `latex/tables/tab_real_engines_1m_arxiv.tex` | `exp6_real_engine_traps/*`, `exp7_gpu_1m_arxiv/*`, `exp8_colab_large_scale/*`, `exp9_rust_and_scale/*`, `exp11/exp11b1_*.csv` | `build_paper_tables.py` |
| `latex/tables/tab_highdim_floor.tex` | `exp11/exp11c_gist_clean_core8.csv`, `exp11/exp11e_quake_clean.csv`, `exp11/exp11f_glove_clean.csv`, `exp12/r4_gist960_M_ablation.csv`, `exp12/r4_rebuild_control.csv`, `exp12/r5_shuffled_rebuild.csv` | `build_story_tables.py` |
| `latex/tables/tab_qu_regime.tex` | `exp11/r3_exp4_qu_regime_map.csv`, `exp12/r4_qu_low_uniform_ccd0.csv`, `exp12/r5_qu_second_dataset.csv`, `exp12/r5_colab_1m_qu_crossover.csv`, `exp9_mimo_supplement/m3_qu_crossover_real_engines.csv` | `build_story_tables.py` |
| `latex/tables/tab_trap4_contention.tex` | `stage1_hygiene/hygiene_summary.csv`, `exp10_llm01/exp10b4_trap4_sym_dirty_roc.csv`, `exp12/r4_act2_n5_contention.csv`, `exp12/r5_act2_neartie_n3.csv`, `exp12/r5_act2_compliant_neartie_n3.csv` | `build_paper_tables.py` → `build_story_tables.py` |
| `latex/tables/tab_exp2_traps12.tex` | `exp2_predictors_cadence/mimo_core8_575_summary.csv`, `exp2_predictors_cadence/*.json`, `leakage_2x2/` | `build_paper_tables.py` |
| `latex/tables/tab_sched_live.tex` | `paper_tables/tab_m1_bridge.csv`, `exp11/exp11b*_paced_bridge.csv`, `exp11/r3_exp3_clean_paced_bridge.csv`, `exp12/r4_realstream_online_bridge.csv` | `build_story_tables.py` |
| `latex/tables/tab_native_maint.tex` | `exp11/r3_exp6a_native_maint_pacing.csv` | `build_story_tables.py` |
| `latex/tables/tab_pacing_sensitivity.tex` | `exp11/exp11a_pacing_generality.csv`, `exp11/exp11d_adaptive_pacing.csv`, `exp11/r3_exp1_orthogonal_decomp.csv`, `exp11/r3_exp2_*.csv` | `build_story_tables.py` |
| `latex/figures/fig1_framework.pdf` | Programmatic vector PPTX diagram (`soffice` headless export; `.pptx` always written) | `build_fig1_framework.py` |
| `latex/figures/fig_checks_impact.pdf` | `paper_tables/act1_engine_configs.csv`, `exp12/exp12c_scheduler_factorial.csv`, `stage1_hygiene/` | `generate_story_figures.py` |
| `latex/figures/fig_act1_floor.pdf` | `exp5_multi_engine/`, `exp6_real_engine_traps/`, `exp9_rust_and_scale/`, `exp11/exp11b1_*`, `exp11/exp11c_*`, `exp11/exp11f_*` | `generate_story_figures.py` |
| `latex/figures/fig_act3_pacing.pdf` | `exp11/r3_exp1_orthogonal_decomp.csv`, `exp11/exp11a_pacing_generality.csv`, `exp11/r3_exp2_cost_phase.csv` | `generate_story_figures.py` |
| `latex/figures/fig2`–`fig7`, `fig_flip_matrix.pdf` | `paper_tables/ranking_flip_matrix.json`, `paper_tables/verified_numbers.json`, `exp5`–`exp10`, `track_cf/*.jsonl` | `generate_paper_figures.py` |
