# Scripts Graph (Codebase Structure & Coverage)

Generated from repository source AST & static analysis by `scripts/ptm.py`.

```mermaid
flowchart LR
    S_0["scripts/benchmark_4class_graders.py<br/>entrypoint · 365 LOC"]
    S_1["scripts/extract_extended_features.py<br/>entrypoint · 91 LOC"]
    S_2["scripts/prepare_4class_dataset.py<br/>entrypoint · 157 LOC"]
    S_3["scripts/prepare_full_dataset.py<br/>entrypoint · 66 LOC"]
    S_4["scripts/run_exp_a_physics.py<br/>entrypoint · 235 LOC"]
    S_5["scripts/run_exp_bc_fusion.py<br/>entrypoint · 231 LOC"]
    S_6["scripts/run_experiment.py<br/>entrypoint · 432 LOC"]
    S_7["scripts/run_grading.py<br/>entrypoint · 179 LOC"]
    S_8["scripts/run_vlm_veto_full.py<br/>entrypoint · 135 LOC"]
    S_9["scripts/topo_3d_diff_demo.py<br/>entrypoint · 181 LOC"]
    S_10["scripts/topo_3d_slice_demo.py<br/>entrypoint · 273 LOC"]
    S_11["scripts/tune_vlm_veto.py<br/>entrypoint · 117 LOC"]
    S_12["src/sl_vision/__init__.py<br/>module · 3 LOC"]
    S_13["src/sl_vision/agent.py<br/>module · 286 LOC"]
    S_14["src/sl_vision/arc_geometry.py<br/>module · 322 LOC"]
    S_15["src/sl_vision/color_photometry.py<br/>module · 486 LOC"]
    S_16["src/sl_vision/dataset.py<br/>module · 162 LOC"]
    S_17["src/sl_vision/evaluator.py<br/>module · 74 LOC"]
    S_18["src/sl_vision/grader.py<br/>module · 353 LOC"]
    S_19["src/sl_vision/io_utils.py<br/>module · 137 LOC"]
    S_20["src/sl_vision/llm_client.py<br/>module · 96 LOC"]
    S_21["src/sl_vision/morphology_features.py<br/>module · 268 LOC"]
    S_22["src/sl_vision/nn_preselector.py<br/>module · 244 LOC"]
    S_23["src/sl_vision/render.py<br/>module · 226 LOC"]
    S_24["src/sl_vision/reporter.py<br/>module · 115 LOC"]
    S_25["src/sl_vision/tools.py<br/>module · 1142 LOC"]
    S_26["src/sl_vision/topo_peaks.py<br/>module · 158 LOC"]
    S_27["src/sl_vision/vlm_veto.py<br/>module · 307 LOC"]
    S_28["tests/test_agent_loop.py<br/>test · 128 LOC"]
    S_29["tests/test_dataset.py<br/>test · 20 LOC"]
    S_30["tests/test_morphology_and_vlm_veto.py<br/>test · 98 LOC"]
    S_31["tests/test_tools.py<br/>test · 326 LOC"]
    S_4 -->|imports| S_0
    S_5 -->|imports| S_0
    S_5 -->|imports| S_4
    S_9 -->|imports| S_10
    S_13 -->|imports| S_17
    S_13 -->|imports| S_18
    S_13 -->|imports| S_19
    S_13 -->|imports| S_23
    S_13 -->|imports| S_25
    S_18 -->|imports| S_25
    S_21 -->|imports| S_19
    S_23 -->|imports| S_19
    S_23 -->|imports| S_25
    S_25 -->|imports| S_14
    S_25 -->|imports| S_15
    S_25 -->|imports| S_19
    S_25 -->|imports| S_22
    S_25 -->|imports| S_26
    S_4 -.->|invokes| S_0
    S_5 -.->|invokes| S_0
    S_5 -.->|invokes| S_4
    S_9 -.->|invokes| S_10
    S_13 -.->|invokes| S_17
    S_13 -.->|invokes| S_18
    S_13 -.->|invokes| S_19
    S_13 -.->|invokes| S_23
    S_13 -.->|invokes| S_25
    S_23 -.->|invokes| S_19
    S_25 -.->|invokes| S_14
    S_25 -.->|invokes| S_15
    S_25 -.->|invokes| S_19
    S_25 -.->|invokes| S_22
    S_25 -.->|invokes| S_26
```

## Module Inventory (Ranked by Structural Centrality)

| Path | Language | Role | Status | LOC | Centrality | Plans | Summary |
|---|---|---|---|---:|---:|---|---|
| `src/sl_vision/io_utils.py` | `python` | `module` | `clean` | 137 | 1.000 | WP-002, WP-009, WP-010 | FITS and RGB loading utilities for Euclid strong-lens cutouts. |
| `scripts/benchmark_4class_graders.py` | `python` | `entrypoint` | `untracked` | 365 | 0.848 | ST-006, WP-011 | Benchmark 3 modern non-neural ML models on 4-class (A/B/C/unsuccess) strong-lens grading: |
| `src/sl_vision/tools.py` | `python` | `module` | `clean` | 1142 | 0.803 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 | Deterministic astronomical tools for foreground subtraction, arc/multi-image extraction, and photometry. |
| `scripts/topo_3d_slice_demo.py` | `python` | `entrypoint` | `clean` | 273 | 0.595 | — | 3D contour-slicing (0D persistent homology + watershed) across all 4 Euclid FITS bands vs PSD ground truth. |
| `scripts/run_exp_a_physics.py` | `python` | `entrypoint` | `untracked` | 235 | 0.459 | ST-006, WP-011 | Exp A (Path 1): Upgraded Physics Features + Fixed Head-K Monotone Signs on 4-class (A/B/C/unsuccess). |
| `src/sl_vision/arc_geometry.py` | `python` | `module` | `clean` | 322 | 0.458 | WP-005, WP-008 | Arc curvature and arc-center-on-foreground geometric analysis. |
| `src/sl_vision/color_photometry.py` | `python` | `module` | `clean` | 486 | 0.458 | — | RingFinder-style PSF cross-convolution color photometry and YattaLens multi-image color consistency. |
| `src/sl_vision/nn_preselector.py` | `python` | `module` | `clean` | 244 | 0.458 | WP-006, WP-007 | Bundled MLP16 pixel-level neural network pre-selector ported from SL-agent hybrid-b. |
| `src/sl_vision/topo_peaks.py` | `python` | `module` | `clean` | 158 | 0.458 | WP-009 | 3D contour-slicing (0D superlevel-set persistent homology + watershed) for VIS peak/valley extraction. |
| `src/sl_vision/evaluator.py` | `python` | `module` | `clean` | 74 | 0.377 | WP-003, WP-005 | Independent stateless deepseek-flash visual evaluator for every outlining iteration. |
| `src/sl_vision/grader.py` | `python` | `module` | `clean` | 353 | 0.377 | — | Post-outlining A/B/C strong-lens grading: 5-dimension physical+image scorecard + deepseek-flash visual grader. |
| `src/sl_vision/render.py` | `python` | `module` | `clean` | 226 | 0.377 | WP-002, WP-005, WP-008, WP-010 | Diagnostic and final outline visualization rendering for LLM vision and human presentation. |
| `scripts/extract_extended_features.py` | `python` | `entrypoint` | `untracked` | 91 | 0.322 | — | Extract & cache extended foreground/morphology/detachment features for all 4-class Train & Test samples. |
| `scripts/prepare_4class_dataset.py` | `python` | `entrypoint` | `untracked` | 157 | 0.322 | WP-011 | Organize 4-class (A/B/C/unsuccess) full and small train/val-test splits with strict zero leakage. |
| `scripts/prepare_full_dataset.py` | `python` | `entrypoint` | `clean` | 66 | 0.322 | — | Extract the full 262-train / 65-test dataset from newdata.tar.gz matching train.csv and test.csv. |
| `scripts/run_exp_bc_fusion.py` | `python` | `entrypoint` | `untracked` | 231 | 0.322 | ST-006, WP-011, WP-012 | Exp B & Exp C Benchmark Suite: Pure VLM Gate (Exp B), Feature Fusion (Exp C1), and Gray-Zone Cascade (Exp C2). |
| `scripts/run_experiment.py` | `python` | `entrypoint` | `modified` | 432 | 0.322 | WP-003, WP-004, WP-006, WP-008, WP-009, WP-010 | Batch runner for training-set tuning and frozen test-set evaluation using deepseek-flash. |
| `scripts/run_grading.py` | `python` | `entrypoint` | `clean` | 179 | 0.322 | — | Run post-outlining A/B/C grading (deterministic 5-dim scorecard + deepseek-flash visual review) on a split. |
| `scripts/run_vlm_veto_full.py` | `python` | `entrypoint` | `untracked` | 135 | 0.322 | WP-011 | Run frozen VLM Red-Flag Scorer (v1, max_tokens=8192) on all 368 Train + 92 Test samples. |
| `scripts/topo_3d_diff_demo.py` | `python` | `entrypoint` | `clean` | 181 | 0.322 | — | Compare 3D contour-slicing (0D persistence + watershed) on: |
| `scripts/tune_vlm_veto.py` | `python` | `entrypoint` | `untracked` | 117 | 0.322 | WP-011 | Iterative Train-dev tuning harness for the VLM Red-Flag Scorer (strictly Train-only, SPEC-001). |
| `src/sl_vision/__init__.py` | `python` | `module` | `clean` | 3 | 0.322 | — | SL Vision Iterative: LLM-vision + deterministic astronomical tools for strong lens outlining. |
| `src/sl_vision/agent.py` | `python` | `module` | `clean` | 286 | 0.322 | WP-003, WP-005, WP-006, WP-009 | Iterative LLM-vision + deterministic astronomical tools outlining agent. |
| `src/sl_vision/dataset.py` | `python` | `module` | `clean` | 162 | 0.322 | WP-001 | Stratified train/test dataset split and on-demand extraction from newdata.tar.gz. |
| `src/sl_vision/llm_client.py` | `python` | `module` | `clean` | 96 | 0.322 | WP-003 | OpenAI-compatible multimodal client for deepseek-flash loaded from .env. |
| `src/sl_vision/morphology_features.py` | `python` | `module` | `untracked` | 268 | 0.322 | ST-006, WP-011, WP-012 | Upgraded foreground-morphology, NIR-band structure, and arc-detachment physics features. |
| `src/sl_vision/reporter.py` | `python` | `module` | `clean` | 115 | 0.322 | — | LLM-powered Markdown report generator summarizing outlining quality and deterministic A/B/C grading results. |
| `src/sl_vision/vlm_veto.py` | `python` | `module` | `untracked` | 307 | 0.322 | ST-006, WP-011, WP-012 | Structured VLM Physical Red-Flag Scorer for Euclid Q1 Strong-Lens Authenticity (Lens vs Unsuccess). |
| `tests/test_agent_loop.py` | `python` | `test` | `clean` | 128 | 0.322 | WP-003 |  |
| `tests/test_dataset.py` | `python` | `test` | `clean` | 20 | 0.322 | WP-001 |  |
| `tests/test_morphology_and_vlm_veto.py` | `python` | `test` | `untracked` | 98 | 0.322 | ST-006, WP-011 | Unit tests for upgraded foreground/morphology features and VLM red-flag scorer utilities. |
| `tests/test_tools.py` | `python` | `test` | `clean` | 326 | 0.322 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 |  |
