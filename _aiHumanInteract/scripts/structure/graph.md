# Scripts Graph (Codebase Structure & Coverage)

Generated from repository source AST & static analysis by `scripts/ptm.py`.

```mermaid
flowchart LR
    S_0["paper/scripts/make_figures.py<br/>entrypoint · 477 LOC"]
    S_1["posttrain/run_a100_suite.sh<br/>entrypoint · 93 LOC"]
    S_2["posttrain/run_pipeline.py<br/>entrypoint · 190 LOC"]
    S_3["posttrain/setup_env.sh<br/>entrypoint · 25 LOC"]
    S_4["posttrain/sl_posttrain/__init__.py<br/>module · 15 LOC"]
    S_5["posttrain/sl_posttrain/augment.py<br/>module · 118 LOC"]
    S_6["posttrain/sl_posttrain/config.py<br/>module · 159 LOC"]
    S_7["posttrain/sl_posttrain/dataset_loader.py<br/>module · 138 LOC"]
    S_8["posttrain/sl_posttrain/evaluate.py<br/>module · 208 LOC"]
    S_9["posttrain/sl_posttrain/modeling.py<br/>module · 166 LOC"]
    S_10["posttrain/sl_posttrain/prompts.py<br/>module · 366 LOC"]
    S_11["posttrain/sl_posttrain/rewards.py<br/>module · 231 LOC"]
    S_12["posttrain/sl_posttrain/tools_p3m.py<br/>module · 87 LOC"]
    S_13["posttrain/sl_posttrain/train_grpo.py<br/>module · 402 LOC"]
    S_14["posttrain/sl_posttrain/train_sft.py<br/>module · 278 LOC"]
    S_15["scripts/benchmark_4class_graders.py<br/>entrypoint · 365 LOC"]
    S_16["scripts/benchmark_mge_modes.py<br/>entrypoint · 153 LOC"]
    S_17["scripts/benchmark_physics_rules.py<br/>entrypoint · 199 LOC"]
    S_18["scripts/benchmark_v5_ml_graders.py<br/>entrypoint · 412 LOC"]
    S_19["scripts/build_zenodo_posttrain_dataset.py<br/>entrypoint · 651 LOC"]
    S_20["scripts/extract_extended_features.py<br/>entrypoint · 92 LOC"]
    S_21["scripts/prepare_4class_dataset.py<br/>entrypoint · 159 LOC"]
    S_22["scripts/prepare_full_dataset.py<br/>entrypoint · 69 LOC"]
    S_23["scripts/run_exp_a_physics.py<br/>entrypoint · 235 LOC"]
    S_24["scripts/run_exp_bc_fusion.py<br/>entrypoint · 231 LOC"]
    S_25["scripts/run_experiment.py<br/>entrypoint · 495 LOC"]
    S_26["scripts/run_grading.py<br/>entrypoint · 179 LOC"]
    S_27["scripts/run_twostage_sl_abc.py<br/>entrypoint · 180 LOC"]
    S_28["scripts/run_vlm_veto_full.py<br/>entrypoint · 135 LOC"]
    S_29["scripts/run_wp012_iter1.py<br/>entrypoint · 196 LOC"]
    S_30["scripts/run_wp012_multiscale_cascade.py<br/>entrypoint · 245 LOC"]
    S_31["scripts/run_zenodo_dual_supervision.py<br/>entrypoint · 350 LOC"]
    S_32["scripts/run_zenodo_official_benchmark.py<br/>entrypoint · 296 LOC"]
    S_33["scripts/test_zoomed_vlm_dev.py<br/>entrypoint · 193 LOC"]
    S_34["scripts/topo_3d_diff_demo.py<br/>entrypoint · 182 LOC"]
    S_35["scripts/topo_3d_slice_demo.py<br/>entrypoint · 274 LOC"]
    S_36["scripts/tune_vlm_veto.py<br/>entrypoint · 117 LOC"]
    S_37["src/sl_vision/__init__.py<br/>module · 3 LOC"]
    S_38["src/sl_vision/agent.py<br/>module · 1295 LOC"]
    S_39["src/sl_vision/arc_geometry.py<br/>module · 326 LOC"]
    S_40["src/sl_vision/branch_tree.py<br/>module · 571 LOC"]
    S_41["src/sl_vision/color_photometry.py<br/>module · 548 LOC"]
    S_42["src/sl_vision/dataset.py<br/>module · 163 LOC"]
    S_43["src/sl_vision/evaluator.py<br/>module · 85 LOC"]
    S_44["src/sl_vision/grader.py<br/>module · 569 LOC"]
    S_45["src/sl_vision/io_utils.py<br/>module · 137 LOC"]
    S_46["src/sl_vision/lens_hypothesis.py<br/>module · 283 LOC"]
    S_47["src/sl_vision/llm_client.py<br/>module · 132 LOC"]
    S_48["src/sl_vision/mge.py<br/>module · 919 LOC"]
    S_49["src/sl_vision/morphology_features.py<br/>module · 419 LOC"]
    S_50["src/sl_vision/nn_preselector.py<br/>module · 244 LOC"]
    S_51["src/sl_vision/paths.py<br/>module · 57 LOC"]
    S_52["src/sl_vision/render.py<br/>module · 292 LOC"]
    S_53["src/sl_vision/reporter.py<br/>module · 344 LOC"]
    S_54["src/sl_vision/tools.py<br/>module · 1595 LOC"]
    S_55["src/sl_vision/topo_peaks.py<br/>module · 158 LOC"]
    S_56["src/sl_vision/vlm_veto.py<br/>module · 357 LOC"]
    S_57["tests/test_agent_loop.py<br/>test · 128 LOC"]
    S_58["tests/test_branch_tree.py<br/>test · 199 LOC"]
    S_59["tests/test_dataset.py<br/>test · 20 LOC"]
    S_60["tests/test_mge.py<br/>test · 455 LOC"]
    S_61["tests/test_morphology_and_vlm_veto.py<br/>test · 149 LOC"]
    S_62["tests/test_paths.py<br/>test · 29 LOC"]
    S_63["tests/test_posttrain.py<br/>test · 162 LOC"]
    S_64["tests/test_tools.py<br/>test · 326 LOC"]
    S_2 -->|imports| S_6
    S_2 -->|imports| S_7
    S_2 -->|imports| S_8
    S_2 -->|imports| S_11
    S_2 -->|imports| S_13
    S_2 -->|imports| S_14
    S_7 -->|imports| S_5
    S_7 -->|imports| S_10
    S_8 -->|imports| S_6
    S_8 -->|imports| S_7
    S_8 -->|imports| S_9
    S_8 -->|imports| S_10
    S_8 -->|imports| S_11
    S_9 -->|imports| S_6
    S_10 -->|imports| S_12
    S_11 -->|imports| S_6
    S_11 -->|imports| S_10
    S_13 -->|imports| S_6
    S_13 -->|imports| S_7
    S_13 -->|imports| S_8
    S_13 -->|imports| S_9
    S_13 -->|imports| S_11
    S_14 -->|imports| S_6
    S_14 -->|imports| S_7
    S_14 -->|imports| S_8
    S_14 -->|imports| S_9
    S_23 -->|imports| S_15
    S_24 -->|imports| S_15
    S_24 -->|imports| S_23
    S_27 -->|imports| S_15
    S_27 -->|imports| S_24
    S_27 -->|imports| S_29
    S_29 -->|imports| S_15
    S_29 -->|imports| S_23
    S_29 -->|imports| S_24
    S_30 -->|imports| S_15
    S_30 -->|imports| S_23
    S_30 -->|imports| S_24
    S_30 -->|imports| S_29
    S_30 -->|imports| S_33
    S_31 -->|imports| S_15
    S_31 -->|imports| S_24
    S_31 -->|imports| S_29
    S_31 -->|imports| S_32
    S_32 -->|imports| S_15
    S_32 -->|imports| S_24
    S_32 -->|imports| S_29
    S_33 -->|imports| S_36
    S_34 -->|imports| S_35
    S_38 -->|imports| S_40
    S_38 -->|imports| S_43
    S_38 -->|imports| S_44
    S_38 -->|imports| S_45
    S_38 -->|imports| S_48
    S_38 -->|imports| S_49
    S_38 -->|imports| S_52
    S_38 -->|imports| S_53
    S_38 -->|imports| S_54
    S_38 -->|imports| S_56
    S_41 -->|imports| S_48
    S_44 -->|imports| S_54
    S_49 -->|imports| S_45
    S_52 -->|imports| S_45
    S_52 -->|imports| S_54
    S_54 -->|imports| S_39
    S_54 -->|imports| S_41
    S_54 -->|imports| S_45
    S_54 -->|imports| S_46
    S_54 -->|imports| S_48
    S_54 -->|imports| S_50
    S_54 -->|imports| S_55
    S_1 -.->|invokes| S_2
    S_2 -.->|invokes| S_6
    S_2 -.->|invokes| S_7
    S_2 -.->|invokes| S_8
    S_2 -.->|invokes| S_11
    S_2 -.->|invokes| S_13
    S_2 -.->|invokes| S_14
    S_3 -.->|invokes| S_2
    S_7 -.->|invokes| S_5
    S_7 -.->|invokes| S_10
    S_8 -.->|invokes| S_7
    S_8 -.->|invokes| S_9
    S_8 -.->|invokes| S_11
    S_10 -.->|invokes| S_12
    S_13 -.->|invokes| S_7
    S_13 -.->|invokes| S_8
    S_13 -.->|invokes| S_9
    S_13 -.->|invokes| S_11
    S_14 -.->|invokes| S_7
    S_14 -.->|invokes| S_8
    S_14 -.->|invokes| S_9
    S_23 -.->|invokes| S_15
    S_24 -.->|invokes| S_15
    S_24 -.->|invokes| S_23
    S_27 -.->|invokes| S_15
    S_27 -.->|invokes| S_24
    S_27 -.->|invokes| S_29
    S_29 -.->|invokes| S_15
    S_29 -.->|invokes| S_23
    S_29 -.->|invokes| S_24
    S_30 -.->|invokes| S_15
    S_30 -.->|invokes| S_23
    S_30 -.->|invokes| S_24
    S_30 -.->|invokes| S_29
    S_30 -.->|invokes| S_33
    S_31 -.->|invokes| S_15
    S_31 -.->|invokes| S_24
    S_31 -.->|invokes| S_32
    S_32 -.->|invokes| S_15
    S_32 -.->|invokes| S_24
    S_33 -.->|invokes| S_36
    S_34 -.->|invokes| S_35
    S_38 -.->|invokes| S_40
    S_38 -.->|invokes| S_43
    S_38 -.->|invokes| S_44
    S_38 -.->|invokes| S_45
    S_38 -.->|invokes| S_48
    S_38 -.->|invokes| S_49
    S_38 -.->|invokes| S_52
    S_38 -.->|invokes| S_53
    S_38 -.->|invokes| S_54
    S_38 -.->|invokes| S_56
    S_41 -.->|invokes| S_48
    S_52 -.->|invokes| S_45
    S_54 -.->|invokes| S_39
    S_54 -.->|invokes| S_41
    S_54 -.->|invokes| S_45
    S_54 -.->|invokes| S_46
    S_54 -.->|invokes| S_48
    S_54 -.->|invokes| S_50
    S_54 -.->|invokes| S_55
```

## Module Inventory (Ranked by Structural Centrality)

| Path | Language | Role | Status | LOC | Centrality | Plans | Summary |
|---|---|---|---|---:|---:|---|---|
| `scripts/benchmark_4class_graders.py` | `python` | `entrypoint` | `clean` | 365 | 1.000 | ST-006, WP-011 | Benchmark 3 modern non-neural ML models on 4-class (A/B/C/unsuccess) strong-lens grading: |
| `posttrain/sl_posttrain/config.py` | `python` | `module` | `modified` | 159 | 0.733 | — | Typed YAML configuration loader for Colab H100/L4 and Linux A100 servers. |
| `posttrain/sl_posttrain/tools_p3m.py` | `python` | `module` | `clean` | 87 | 0.596 | — | Extensible Form 2 (`SL-p3m`) deterministic parallel inspection tools. |
| `posttrain/sl_posttrain/prompts.py` | `python` | `module` | `clean` | 366 | 0.508 | — | Canonical English astronomy-standard prompts & grounded SFT target synthesis. |
| `src/sl_vision/io_utils.py` | `python` | `module` | `clean` | 137 | 0.475 | WP-002, WP-009, WP-010 | FITS and RGB loading utilities for Euclid strong-lens cutouts. |
| `scripts/run_exp_a_physics.py` | `python` | `entrypoint` | `clean` | 235 | 0.457 | ST-006, WP-011 | Exp A (Path 1): Upgraded Physics Features + Fixed Head-K Monotone Signs on 4-class (A/B/C/unsuccess). |
| `posttrain/run_pipeline.py` | `python` | `entrypoint` | `clean` | 190 | 0.442 | — | Unified CLI entrypoint for SOTA Qwen3.5-4B post-training (Colab H100 & Linux A100). |
| `scripts/run_exp_bc_fusion.py` | `python` | `entrypoint` | `clean` | 231 | 0.429 | ST-006, WP-011 | Exp B & Exp C Benchmark Suite: Pure VLM Gate (Exp B), Feature Fusion (Exp C1), and Gray-Zone Cascade (Exp C2). |
| `src/sl_vision/mge.py` | `python` | `module` | `clean` | 919 | 0.402 | — | PSF-convolved Multi-Gaussian Expansion (MGE) foreground subtraction, |
| `posttrain/sl_posttrain/dataset_loader.py` | `python` | `module` | `clean` | 138 | 0.393 | — | Zero-leakage loader for the Zenodo `euclid_q1_sl_vi_v1` dataset package. |
| `src/sl_vision/tools.py` | `python` | `module` | `clean` | 1595 | 0.379 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 | Deterministic astronomical tools for foreground subtraction, arc/multi-image extraction, and photometry. |
| `posttrain/sl_posttrain/rewards.py` | `python` | `module` | `clean` | 231 | 0.338 | — | SOTA Verifiable Rewards & 4-Layer Output Distribution / Readability Guardrails. |
| `posttrain/sl_posttrain/augment.py` | `python` | `module` | `clean` | 118 | 0.330 | — | Physically exact D4 dihedral symmetry transforms & extensible image preprocessing. |
| `posttrain/sl_posttrain/modeling.py` | `python` | `module` | `modified` | 166 | 0.330 | — | Model & differential-LR rsLoRA loader for Qwen3.5-4B / Qwen-VL on H100/A100/L4. |
| `scripts/tune_vlm_veto.py` | `python` | `entrypoint` | `clean` | 117 | 0.326 | WP-011 | Iterative Train-dev tuning harness for the VLM Red-Flag Scorer (strictly Train-only, SPEC-001). |
| `posttrain/sl_posttrain/evaluate.py` | `python` | `module` | `clean` | 208 | 0.324 | — | Unified deterministic evaluator for val iteration and blind Frozen Test (SPEC-001). |
| `scripts/topo_3d_slice_demo.py` | `python` | `entrypoint` | `clean` | 274 | 0.303 | — | 3D contour-slicing (0D persistent homology + watershed) across all 4 Euclid FITS bands vs PSD ground truth. |
| `scripts/run_wp012_iter1.py` | `python` | `entrypoint` | `clean` | 196 | 0.292 | WP-012 | WP-012 Path 1 & Path 2: |
| `posttrain/sl_posttrain/train_grpo.py` | `python` | `module` | `modified` | 402 | 0.226 | — | Stage 2: Online Verifiable-Reward Dr.GRPO + DAPO Trainer (Dual-Adapter Zero-Overhead KL). |
| `posttrain/sl_posttrain/train_sft.py` | `python` | `module` | `modified` | 278 | 0.226 | — | Stage 1: Grounded Multimodal SFT Trainer (bf16 + Differential-LR rsLoRA). |
| `src/sl_vision/arc_geometry.py` | `python` | `module` | `clean` | 326 | 0.210 | WP-005, WP-008 | Arc curvature and arc-center-on-foreground geometric analysis. |
| `src/sl_vision/color_photometry.py` | `python` | `module` | `clean` | 548 | 0.210 | — | RingFinder-style PSF cross-convolution color photometry and YattaLens multi-image color consistency. |
| `src/sl_vision/lens_hypothesis.py` | `python` | `module` | `clean` | 283 | 0.210 | — | Analytical SIE source-plane convergence, Liouville surface-brightness conservation, |
| `src/sl_vision/nn_preselector.py` | `python` | `module` | `clean` | 244 | 0.210 | WP-006, WP-007 | Bundled MLP16 pixel-level neural network pre-selector ported from SL-agent hybrid-b. |
| `src/sl_vision/topo_peaks.py` | `python` | `module` | `clean` | 158 | 0.210 | WP-009 | 3D contour-slicing (0D superlevel-set persistent homology + watershed) for VIS peak/valley extraction. |
| `scripts/run_zenodo_official_benchmark.py` | `python` | `entrypoint` | `clean` | 296 | 0.203 | WP-013 | Corrected Official Benchmark using Zenodo 15025832 (q1_discovery_engine_lens_catalog.csv) TRUE labels. |
| `scripts/test_zoomed_vlm_dev.py` | `python` | `entrypoint` | `clean` | 193 | 0.191 | WP-012 | WP-012 Path 3: Render 6"x6" zoomed core-crop 4-panel images and evaluate v6_zoom on 24 Train-dev samples. |
| `src/sl_vision/branch_tree.py` | `python` | `module` | `clean` | 571 | 0.177 | — | SL-Graph Lite: Backtrackable hypothesis branch tree and cross-branch VLM adjudicator. |
| `src/sl_vision/evaluator.py` | `python` | `module` | `clean` | 85 | 0.177 | WP-003, WP-005 | Independent stateless deepseek-flash visual evaluator for every outlining iteration. |
| `src/sl_vision/grader.py` | `python` | `module` | `clean` | 569 | 0.177 | ST-007, WP-013 | Post-outlining A/B/C strong-lens grading: 5-dimension physical+image scorecard + deepseek-flash visual grader. |
| `src/sl_vision/morphology_features.py` | `python` | `module` | `clean` | 419 | 0.177 | ST-006, WP-011, WP-012 | Upgraded foreground-morphology, NIR-band structure, and arc-detachment physics features. |
| `src/sl_vision/render.py` | `python` | `module` | `clean` | 292 | 0.177 | WP-002, WP-005, WP-008, WP-010 | Diagnostic and final outline visualization rendering for LLM vision and human presentation. |
| `src/sl_vision/reporter.py` | `python` | `module` | `clean` | 344 | 0.177 | ST-007, WP-013 | LLM-powered Markdown report generator summarizing outlining quality and deterministic A/B/C grading results. |
| `src/sl_vision/vlm_veto.py` | `python` | `module` | `clean` | 357 | 0.177 | ST-006, WP-011, WP-012 | Structured VLM Physical Red-Flag Scorer for Euclid Q1 Strong-Lens Authenticity (Lens vs Unsuccess). |
| `paper/scripts/make_figures.py` | `python` | `entrypoint` | `clean` | 477 | 0.164 | — | Generate publication-grade AAS (ApJ/ApJS) figures for the SL-Agent paper (final system only). |
| `posttrain/run_a100_suite.sh` | `shell` | `entrypoint` | `untracked` | 93 | 0.164 | — | Turnkey experiment suite runner for rented Linux A100 servers (40GB or 80GB). |
| `posttrain/setup_env.sh` | `shell` | `entrypoint` | `modified` | 25 | 0.164 | — | Portable environment bootstrapper for Google Colab (H100/A100/L4) and Linux A100 servers. |
| `posttrain/sl_posttrain/__init__.py` | `python` | `module` | `clean` | 15 | 0.164 | — | Modular SOTA VLM post-training package for Euclid Q1 strong-lens VI. |
| `scripts/benchmark_mge_modes.py` | `python` | `entrypoint` | `clean` | 153 | 0.164 | — | Live comparative benchmark of Mode A (integrated MGE) vs Mode B (post-audit MGE) |
| `scripts/benchmark_physics_rules.py` | `python` | `entrypoint` | `clean` | 199 | 0.164 | — | Zero-training evaluation of the 4-Gate Auditable Physics Rule Grader (with multi-band PSF-MGE) |
| `scripts/benchmark_v5_ml_graders.py` | `python` | `entrypoint` | `clean` | 412 | 0.164 | — | Zero-leakage benchmark comparing v5 Zero-Training 4-Gate Rules vs. ML Graders trained on v5 physical features. |
| `scripts/build_zenodo_posttrain_dataset.py` | `python` | `entrypoint` | `clean` | 651 | 0.164 | — | Build the Zenodo-ready unified Euclid Q1 Strong-Lens Visual Inspection (VI) |
| `scripts/extract_extended_features.py` | `python` | `entrypoint` | `clean` | 92 | 0.164 | — | Extract & cache extended foreground/morphology/detachment features for all 4-class Train & Test samples. |
| `scripts/prepare_4class_dataset.py` | `python` | `entrypoint` | `clean` | 159 | 0.164 | WP-011 | Organize 4-class (A/B/C/unsuccess) full and small train/val-test splits with strict zero leakage. |
| `scripts/prepare_full_dataset.py` | `python` | `entrypoint` | `clean` | 69 | 0.164 | — | Extract the full 262-train / 65-test dataset from newdata.tar.gz matching train.csv and test.csv. |
| `scripts/run_experiment.py` | `python` | `entrypoint` | `clean` | 495 | 0.164 | WP-003, WP-004, WP-006, WP-008, WP-009, WP-010 | Batch runner for training-set tuning and frozen test-set evaluation using deepseek-flash. |
| `scripts/run_grading.py` | `python` | `entrypoint` | `clean` | 179 | 0.164 | — | Run post-outlining A/B/C grading (deterministic 5-dim scorecard + deepseek-flash visual review) on a split. |
| `scripts/run_twostage_sl_abc.py` | `python` | `entrypoint` | `clean` | 180 | 0.164 | — | Hierarchical Two-Stage Architecture (User Proposal): |
| `scripts/run_vlm_veto_full.py` | `python` | `entrypoint` | `clean` | 135 | 0.164 | WP-011 | Run frozen VLM Red-Flag Scorer (v1, max_tokens=8192) on all 368 Train + 92 Test samples. |
| `scripts/run_wp012_multiscale_cascade.py` | `python` | `entrypoint` | `clean` | 245 | 0.164 | WP-012 | WP-012 Final: Multi-Scale Gray-Zone VLM Cascade (Exp A+ 38-feat + v1 14" Full-View + v6_zoom 6" Core-Zoom). |
| `scripts/run_zenodo_dual_supervision.py` | `python` | `entrypoint` | `clean` | 350 | 0.164 | ST-007, WP-013 | Benchmark Regime 1 (Discrete A/B/C Supervision) vs Regime 2 (Continuous expert_score Soft-Label Supervision) |
| `scripts/topo_3d_diff_demo.py` | `python` | `entrypoint` | `clean` | 182 | 0.164 | — | Compare 3D contour-slicing (0D persistence + watershed) on: |
| `src/sl_vision/__init__.py` | `python` | `module` | `clean` | 3 | 0.164 | — | SL Vision Iterative: LLM-vision + deterministic astronomical tools for strong lens outlining. |
| `src/sl_vision/agent.py` | `python` | `module` | `clean` | 1295 | 0.164 | WP-003, WP-005, WP-006, WP-009 | Iterative LLM-vision + deterministic astronomical tools outlining agent. |
| `src/sl_vision/dataset.py` | `python` | `module` | `clean` | 163 | 0.164 | WP-001 | Stratified train/test dataset split and on-demand extraction from newdata.tar.gz. |
| `src/sl_vision/llm_client.py` | `python` | `module` | `clean` | 132 | 0.164 | WP-003 | OpenAI-compatible multimodal client for deepseek-flash loaded from .env. |
| `src/sl_vision/paths.py` | `python` | `module` | `clean` | 57 | 0.164 | — | Portable repository and external data path resolution. |
| `tests/test_agent_loop.py` | `python` | `test` | `clean` | 128 | 0.164 | WP-003 |  |
| `tests/test_branch_tree.py` | `python` | `test` | `clean` | 199 | 0.164 | — | Unit tests for SL-Graph Lite: HypothesisBranchTree, ambiguity gates, and Cross-Branch Adjudicator. |
| `tests/test_dataset.py` | `python` | `test` | `clean` | 20 | 0.164 | WP-001 |  |
| `tests/test_mge.py` | `python` | `test` | `clean` | 455 | 0.164 | — | Unit tests for PSF-convolved MGE foreground subtraction, centroid refinement, and dipole veto. |
| `tests/test_morphology_and_vlm_veto.py` | `python` | `test` | `clean` | 149 | 0.164 | ST-006, ST-007, WP-011, WP-012, WP-013 | Unit tests for upgraded foreground/morphology features and VLM red-flag scorer utilities. |
| `tests/test_paths.py` | `python` | `test` | `clean` | 29 | 0.164 | — | Unit tests for portable path resolution (`sl_vision.paths`). |
| `tests/test_posttrain.py` | `python` | `test` | `clean` | 162 | 0.164 | — | Deterministic unit tests for the SOTA Qwen3.5-4B post-training suite. |
| `tests/test_tools.py` | `python` | `test` | `clean` | 326 | 0.164 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 |  |
