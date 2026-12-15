# Scripts Graph (Codebase Structure & Coverage)

Generated from repository source AST & static analysis by `scripts/ptm.py`.

```mermaid
flowchart LR
    S_0["paper/scripts/make_figures.py<br/>entrypoint · 477 LOC"]
    S_1["scripts/benchmark_4class_graders.py<br/>entrypoint · 365 LOC"]
    S_2["scripts/benchmark_mge_modes.py<br/>entrypoint · 153 LOC"]
    S_3["scripts/benchmark_physics_rules.py<br/>entrypoint · 199 LOC"]
    S_4["scripts/benchmark_v5_ml_graders.py<br/>entrypoint · 412 LOC"]
    S_5["scripts/build_zenodo_posttrain_dataset.py<br/>entrypoint · 651 LOC"]
    S_6["scripts/extract_extended_features.py<br/>entrypoint · 92 LOC"]
    S_7["scripts/prepare_4class_dataset.py<br/>entrypoint · 159 LOC"]
    S_8["scripts/prepare_full_dataset.py<br/>entrypoint · 69 LOC"]
    S_9["scripts/run_exp_a_physics.py<br/>entrypoint · 235 LOC"]
    S_10["scripts/run_exp_bc_fusion.py<br/>entrypoint · 231 LOC"]
    S_11["scripts/run_experiment.py<br/>entrypoint · 495 LOC"]
    S_12["scripts/run_grading.py<br/>entrypoint · 179 LOC"]
    S_13["scripts/run_twostage_sl_abc.py<br/>entrypoint · 180 LOC"]
    S_14["scripts/run_vlm_veto_full.py<br/>entrypoint · 135 LOC"]
    S_15["scripts/run_wp012_iter1.py<br/>entrypoint · 196 LOC"]
    S_16["scripts/run_wp012_multiscale_cascade.py<br/>entrypoint · 245 LOC"]
    S_17["scripts/run_zenodo_dual_supervision.py<br/>entrypoint · 350 LOC"]
    S_18["scripts/run_zenodo_official_benchmark.py<br/>entrypoint · 296 LOC"]
    S_19["scripts/test_zoomed_vlm_dev.py<br/>entrypoint · 193 LOC"]
    S_20["scripts/topo_3d_diff_demo.py<br/>entrypoint · 182 LOC"]
    S_21["scripts/topo_3d_slice_demo.py<br/>entrypoint · 274 LOC"]
    S_22["scripts/tune_vlm_veto.py<br/>entrypoint · 117 LOC"]
    S_23["src/sl_vision/__init__.py<br/>module · 3 LOC"]
    S_24["src/sl_vision/agent.py<br/>module · 1295 LOC"]
    S_25["src/sl_vision/arc_geometry.py<br/>module · 326 LOC"]
    S_26["src/sl_vision/branch_tree.py<br/>module · 571 LOC"]
    S_27["src/sl_vision/color_photometry.py<br/>module · 548 LOC"]
    S_28["src/sl_vision/dataset.py<br/>module · 163 LOC"]
    S_29["src/sl_vision/evaluator.py<br/>module · 85 LOC"]
    S_30["src/sl_vision/grader.py<br/>module · 569 LOC"]
    S_31["src/sl_vision/io_utils.py<br/>module · 137 LOC"]
    S_32["src/sl_vision/lens_hypothesis.py<br/>module · 283 LOC"]
    S_33["src/sl_vision/llm_client.py<br/>module · 132 LOC"]
    S_34["src/sl_vision/mge.py<br/>module · 919 LOC"]
    S_35["src/sl_vision/morphology_features.py<br/>module · 419 LOC"]
    S_36["src/sl_vision/nn_preselector.py<br/>module · 244 LOC"]
    S_37["src/sl_vision/paths.py<br/>module · 57 LOC"]
    S_38["src/sl_vision/render.py<br/>module · 292 LOC"]
    S_39["src/sl_vision/reporter.py<br/>module · 344 LOC"]
    S_40["src/sl_vision/tools.py<br/>module · 1595 LOC"]
    S_41["src/sl_vision/topo_peaks.py<br/>module · 158 LOC"]
    S_42["src/sl_vision/vlm_veto.py<br/>module · 357 LOC"]
    S_43["tests/test_agent_loop.py<br/>test · 128 LOC"]
    S_44["tests/test_branch_tree.py<br/>test · 199 LOC"]
    S_45["tests/test_dataset.py<br/>test · 20 LOC"]
    S_46["tests/test_mge.py<br/>test · 455 LOC"]
    S_47["tests/test_morphology_and_vlm_veto.py<br/>test · 149 LOC"]
    S_48["tests/test_tools.py<br/>test · 326 LOC"]
    S_9 -->|imports| S_1
    S_10 -->|imports| S_1
    S_10 -->|imports| S_9
    S_13 -->|imports| S_1
    S_13 -->|imports| S_10
    S_13 -->|imports| S_15
    S_15 -->|imports| S_1
    S_15 -->|imports| S_9
    S_15 -->|imports| S_10
    S_16 -->|imports| S_1
    S_16 -->|imports| S_9
    S_16 -->|imports| S_10
    S_16 -->|imports| S_15
    S_16 -->|imports| S_19
    S_17 -->|imports| S_1
    S_17 -->|imports| S_10
    S_17 -->|imports| S_15
    S_17 -->|imports| S_18
    S_18 -->|imports| S_1
    S_18 -->|imports| S_10
    S_18 -->|imports| S_15
    S_19 -->|imports| S_22
    S_20 -->|imports| S_21
    S_24 -->|imports| S_26
    S_24 -->|imports| S_29
    S_24 -->|imports| S_30
    S_24 -->|imports| S_31
    S_24 -->|imports| S_34
    S_24 -->|imports| S_35
    S_24 -->|imports| S_38
    S_24 -->|imports| S_39
    S_24 -->|imports| S_40
    S_24 -->|imports| S_42
    S_27 -->|imports| S_34
    S_30 -->|imports| S_40
    S_35 -->|imports| S_31
    S_38 -->|imports| S_31
    S_38 -->|imports| S_40
    S_40 -->|imports| S_25
    S_40 -->|imports| S_27
    S_40 -->|imports| S_31
    S_40 -->|imports| S_32
    S_40 -->|imports| S_34
    S_40 -->|imports| S_36
    S_40 -->|imports| S_41
    S_9 -.->|invokes| S_1
    S_10 -.->|invokes| S_1
    S_10 -.->|invokes| S_9
    S_13 -.->|invokes| S_1
    S_13 -.->|invokes| S_10
    S_13 -.->|invokes| S_15
    S_15 -.->|invokes| S_1
    S_15 -.->|invokes| S_9
    S_15 -.->|invokes| S_10
    S_16 -.->|invokes| S_1
    S_16 -.->|invokes| S_9
    S_16 -.->|invokes| S_10
    S_16 -.->|invokes| S_15
    S_16 -.->|invokes| S_19
    S_17 -.->|invokes| S_1
    S_17 -.->|invokes| S_10
    S_17 -.->|invokes| S_18
    S_18 -.->|invokes| S_1
    S_18 -.->|invokes| S_10
    S_19 -.->|invokes| S_22
    S_20 -.->|invokes| S_21
    S_24 -.->|invokes| S_26
    S_24 -.->|invokes| S_29
    S_24 -.->|invokes| S_30
    S_24 -.->|invokes| S_31
    S_24 -.->|invokes| S_34
    S_24 -.->|invokes| S_35
    S_24 -.->|invokes| S_38
    S_24 -.->|invokes| S_39
    S_24 -.->|invokes| S_40
    S_24 -.->|invokes| S_42
    S_27 -.->|invokes| S_34
    S_38 -.->|invokes| S_31
    S_40 -.->|invokes| S_25
    S_40 -.->|invokes| S_27
    S_40 -.->|invokes| S_31
    S_40 -.->|invokes| S_32
    S_40 -.->|invokes| S_34
    S_40 -.->|invokes| S_36
    S_40 -.->|invokes| S_41
```

## Module Inventory (Ranked by Structural Centrality)

| Path | Language | Role | Status | LOC | Centrality | Plans | Summary |
|---|---|---|---|---:|---:|---|---|
| `scripts/benchmark_4class_graders.py` | `python` | `entrypoint` | `clean` | 365 | 1.000 | ST-006, WP-011 | Benchmark 3 modern non-neural ML models on 4-class (A/B/C/unsuccess) strong-lens grading: |
| `src/sl_vision/io_utils.py` | `python` | `module` | `clean` | 137 | 0.475 | WP-002, WP-009, WP-010 | FITS and RGB loading utilities for Euclid strong-lens cutouts. |
| `scripts/run_exp_a_physics.py` | `python` | `entrypoint` | `clean` | 235 | 0.457 | ST-006, WP-011 | Exp A (Path 1): Upgraded Physics Features + Fixed Head-K Monotone Signs on 4-class (A/B/C/unsuccess). |
| `scripts/run_exp_bc_fusion.py` | `python` | `entrypoint` | `clean` | 231 | 0.429 | ST-006, WP-011 | Exp B & Exp C Benchmark Suite: Pure VLM Gate (Exp B), Feature Fusion (Exp C1), and Gray-Zone Cascade (Exp C2). |
| `src/sl_vision/mge.py` | `python` | `module` | `clean` | 919 | 0.402 | — | PSF-convolved Multi-Gaussian Expansion (MGE) foreground subtraction, |
| `src/sl_vision/tools.py` | `python` | `module` | `clean` | 1595 | 0.379 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 | Deterministic astronomical tools for foreground subtraction, arc/multi-image extraction, and photometry. |
| `scripts/tune_vlm_veto.py` | `python` | `entrypoint` | `clean` | 117 | 0.326 | WP-011 | Iterative Train-dev tuning harness for the VLM Red-Flag Scorer (strictly Train-only, SPEC-001). |
| `scripts/topo_3d_slice_demo.py` | `python` | `entrypoint` | `modified` | 274 | 0.303 | — | 3D contour-slicing (0D persistent homology + watershed) across all 4 Euclid FITS bands vs PSD ground truth. |
| `scripts/run_wp012_iter1.py` | `python` | `entrypoint` | `clean` | 196 | 0.292 | WP-012 | WP-012 Path 1 & Path 2: |
| `src/sl_vision/arc_geometry.py` | `python` | `module` | `clean` | 326 | 0.210 | WP-005, WP-008 | Arc curvature and arc-center-on-foreground geometric analysis. |
| `src/sl_vision/color_photometry.py` | `python` | `module` | `clean` | 548 | 0.210 | — | RingFinder-style PSF cross-convolution color photometry and YattaLens multi-image color consistency. |
| `src/sl_vision/lens_hypothesis.py` | `python` | `module` | `clean` | 283 | 0.210 | — | Analytical SIE source-plane convergence, Liouville surface-brightness conservation, |
| `src/sl_vision/nn_preselector.py` | `python` | `module` | `clean` | 244 | 0.210 | WP-006, WP-007 | Bundled MLP16 pixel-level neural network pre-selector ported from SL-agent hybrid-b. |
| `src/sl_vision/topo_peaks.py` | `python` | `module` | `clean` | 158 | 0.210 | WP-009 | 3D contour-slicing (0D superlevel-set persistent homology + watershed) for VIS peak/valley extraction. |
| `scripts/run_zenodo_official_benchmark.py` | `python` | `entrypoint` | `modified` | 296 | 0.203 | WP-013 | Corrected Official Benchmark using Zenodo 15025832 (q1_discovery_engine_lens_catalog.csv) TRUE labels. |
| `scripts/test_zoomed_vlm_dev.py` | `python` | `entrypoint` | `modified` | 193 | 0.191 | WP-012 | WP-012 Path 3: Render 6"x6" zoomed core-crop 4-panel images and evaluate v6_zoom on 24 Train-dev samples. |
| `src/sl_vision/branch_tree.py` | `python` | `module` | `clean` | 571 | 0.177 | — | SL-Graph Lite: Backtrackable hypothesis branch tree and cross-branch VLM adjudicator. |
| `src/sl_vision/evaluator.py` | `python` | `module` | `clean` | 85 | 0.177 | WP-003, WP-005 | Independent stateless deepseek-flash visual evaluator for every outlining iteration. |
| `src/sl_vision/grader.py` | `python` | `module` | `clean` | 569 | 0.177 | ST-007, WP-013 | Post-outlining A/B/C strong-lens grading: 5-dimension physical+image scorecard + deepseek-flash visual grader. |
| `src/sl_vision/morphology_features.py` | `python` | `module` | `clean` | 419 | 0.177 | ST-006, WP-011, WP-012 | Upgraded foreground-morphology, NIR-band structure, and arc-detachment physics features. |
| `src/sl_vision/render.py` | `python` | `module` | `clean` | 292 | 0.177 | WP-002, WP-005, WP-008, WP-010 | Diagnostic and final outline visualization rendering for LLM vision and human presentation. |
| `src/sl_vision/reporter.py` | `python` | `module` | `clean` | 344 | 0.177 | ST-007, WP-013 | LLM-powered Markdown report generator summarizing outlining quality and deterministic A/B/C grading results. |
| `src/sl_vision/vlm_veto.py` | `python` | `module` | `clean` | 357 | 0.177 | ST-006, WP-011, WP-012 | Structured VLM Physical Red-Flag Scorer for Euclid Q1 Strong-Lens Authenticity (Lens vs Unsuccess). |
| `paper/scripts/make_figures.py` | `python` | `entrypoint` | `modified` | 477 | 0.164 | — | Generate publication-grade AAS (ApJ/ApJS) figures for the SL-Agent paper (final system only). |
| `scripts/benchmark_mge_modes.py` | `python` | `entrypoint` | `modified` | 153 | 0.164 | — | Live comparative benchmark of Mode A (integrated MGE) vs Mode B (post-audit MGE) |
| `scripts/benchmark_physics_rules.py` | `python` | `entrypoint` | `modified` | 199 | 0.164 | — | Zero-training evaluation of the 4-Gate Auditable Physics Rule Grader (with multi-band PSF-MGE) |
| `scripts/benchmark_v5_ml_graders.py` | `python` | `entrypoint` | `modified` | 412 | 0.164 | — | Zero-leakage benchmark comparing v5 Zero-Training 4-Gate Rules vs. ML Graders trained on v5 physical features. |
| `scripts/build_zenodo_posttrain_dataset.py` | `python` | `entrypoint` | `untracked` | 651 | 0.164 | — | Build the Zenodo-ready unified Euclid Q1 Strong-Lens Visual Inspection (VI) |
| `scripts/extract_extended_features.py` | `python` | `entrypoint` | `modified` | 92 | 0.164 | — | Extract & cache extended foreground/morphology/detachment features for all 4-class Train & Test samples. |
| `scripts/prepare_4class_dataset.py` | `python` | `entrypoint` | `modified` | 159 | 0.164 | WP-011 | Organize 4-class (A/B/C/unsuccess) full and small train/val-test splits with strict zero leakage. |
| `scripts/prepare_full_dataset.py` | `python` | `entrypoint` | `modified` | 69 | 0.164 | — | Extract the full 262-train / 65-test dataset from newdata.tar.gz matching train.csv and test.csv. |
| `scripts/run_experiment.py` | `python` | `entrypoint` | `modified` | 495 | 0.164 | WP-003, WP-004, WP-006, WP-008, WP-009, WP-010 | Batch runner for training-set tuning and frozen test-set evaluation using deepseek-flash. |
| `scripts/run_grading.py` | `python` | `entrypoint` | `clean` | 179 | 0.164 | — | Run post-outlining A/B/C grading (deterministic 5-dim scorecard + deepseek-flash visual review) on a split. |
| `scripts/run_twostage_sl_abc.py` | `python` | `entrypoint` | `clean` | 180 | 0.164 | — | Hierarchical Two-Stage Architecture (User Proposal): |
| `scripts/run_vlm_veto_full.py` | `python` | `entrypoint` | `clean` | 135 | 0.164 | WP-011 | Run frozen VLM Red-Flag Scorer (v1, max_tokens=8192) on all 368 Train + 92 Test samples. |
| `scripts/run_wp012_multiscale_cascade.py` | `python` | `entrypoint` | `modified` | 245 | 0.164 | WP-012 | WP-012 Final: Multi-Scale Gray-Zone VLM Cascade (Exp A+ 38-feat + v1 14" Full-View + v6_zoom 6" Core-Zoom). |
| `scripts/run_zenodo_dual_supervision.py` | `python` | `entrypoint` | `modified` | 350 | 0.164 | ST-007, WP-013 | Benchmark Regime 1 (Discrete A/B/C Supervision) vs Regime 2 (Continuous expert_score Soft-Label Supervision) |
| `scripts/topo_3d_diff_demo.py` | `python` | `entrypoint` | `modified` | 182 | 0.164 | — | Compare 3D contour-slicing (0D persistence + watershed) on: |
| `src/sl_vision/__init__.py` | `python` | `module` | `clean` | 3 | 0.164 | — | SL Vision Iterative: LLM-vision + deterministic astronomical tools for strong lens outlining. |
| `src/sl_vision/agent.py` | `python` | `module` | `clean` | 1295 | 0.164 | WP-003, WP-005, WP-006, WP-009 | Iterative LLM-vision + deterministic astronomical tools outlining agent. |
| `src/sl_vision/dataset.py` | `python` | `module` | `modified` | 163 | 0.164 | WP-001 | Stratified train/test dataset split and on-demand extraction from newdata.tar.gz. |
| `src/sl_vision/llm_client.py` | `python` | `module` | `modified` | 132 | 0.164 | WP-003 | OpenAI-compatible multimodal client for deepseek-flash loaded from .env. |
| `src/sl_vision/paths.py` | `python` | `module` | `untracked` | 57 | 0.164 | — | Portable repository and external data path resolution. |
| `tests/test_agent_loop.py` | `python` | `test` | `clean` | 128 | 0.164 | WP-003 |  |
| `tests/test_branch_tree.py` | `python` | `test` | `clean` | 199 | 0.164 | — | Unit tests for SL-Graph Lite: HypothesisBranchTree, ambiguity gates, and Cross-Branch Adjudicator. |
| `tests/test_dataset.py` | `python` | `test` | `clean` | 20 | 0.164 | WP-001 |  |
| `tests/test_mge.py` | `python` | `test` | `clean` | 455 | 0.164 | — | Unit tests for PSF-convolved MGE foreground subtraction, centroid refinement, and dipole veto. |
| `tests/test_morphology_and_vlm_veto.py` | `python` | `test` | `clean` | 149 | 0.164 | ST-006, ST-007, WP-011, WP-012, WP-013 | Unit tests for upgraded foreground/morphology features and VLM red-flag scorer utilities. |
| `tests/test_tools.py` | `python` | `test` | `clean` | 326 | 0.164 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 |  |
