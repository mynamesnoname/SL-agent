# Scripts Graph (Codebase Structure & Coverage)

Generated from repository source AST & static analysis by `scripts/ptm.py`.

```mermaid
flowchart LR
    S_0["scripts/run_experiment.py<br/>entrypoint · 360 LOC"]
    S_1["scripts/run_grading.py<br/>entrypoint · 179 LOC"]
    S_2["scripts/topo_3d_diff_demo.py<br/>entrypoint · 181 LOC"]
    S_3["scripts/topo_3d_slice_demo.py<br/>entrypoint · 273 LOC"]
    S_4["src/sl_vision/__init__.py<br/>module · 3 LOC"]
    S_5["src/sl_vision/agent.py<br/>module · 274 LOC"]
    S_6["src/sl_vision/arc_geometry.py<br/>module · 322 LOC"]
    S_7["src/sl_vision/color_photometry.py<br/>module · 486 LOC"]
    S_8["src/sl_vision/dataset.py<br/>module · 162 LOC"]
    S_9["src/sl_vision/evaluator.py<br/>module · 74 LOC"]
    S_10["src/sl_vision/grader.py<br/>module · 367 LOC"]
    S_11["src/sl_vision/io_utils.py<br/>module · 137 LOC"]
    S_12["src/sl_vision/llm_client.py<br/>module · 96 LOC"]
    S_13["src/sl_vision/nn_preselector.py<br/>module · 244 LOC"]
    S_14["src/sl_vision/render.py<br/>module · 226 LOC"]
    S_15["src/sl_vision/tools.py<br/>module · 1142 LOC"]
    S_16["src/sl_vision/topo_peaks.py<br/>module · 158 LOC"]
    S_17["tests/test_agent_loop.py<br/>test · 94 LOC"]
    S_18["tests/test_dataset.py<br/>test · 20 LOC"]
    S_19["tests/test_tools.py<br/>test · 326 LOC"]
    S_2 -->|imports| S_3
    S_5 -->|imports| S_9
    S_5 -->|imports| S_11
    S_5 -->|imports| S_14
    S_5 -->|imports| S_15
    S_10 -->|imports| S_15
    S_14 -->|imports| S_11
    S_14 -->|imports| S_15
    S_15 -->|imports| S_6
    S_15 -->|imports| S_7
    S_15 -->|imports| S_11
    S_15 -->|imports| S_13
    S_15 -->|imports| S_16
    S_2 -.->|invokes| S_3
    S_5 -.->|invokes| S_9
    S_5 -.->|invokes| S_11
    S_5 -.->|invokes| S_14
    S_5 -.->|invokes| S_15
    S_14 -.->|invokes| S_11
    S_15 -.->|invokes| S_6
    S_15 -.->|invokes| S_7
    S_15 -.->|invokes| S_11
    S_15 -.->|invokes| S_13
    S_15 -.->|invokes| S_16
```

## Module Inventory (Ranked by Structural Centrality)

| Path | Language | Role | Status | LOC | Centrality | Plans | Summary |
|---|---|---|---|---:|---:|---|---|
| `src/sl_vision/tools.py` | `python` | `module` | `clean` | 1142 | 1.000 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 | Deterministic astronomical tools for foreground subtraction, arc/multi-image extraction, and photometry. |
| `src/sl_vision/io_utils.py` | `python` | `module` | `clean` | 137 | 0.960 | WP-002, WP-009, WP-010 | FITS and RGB loading utilities for Euclid strong-lens cutouts. |
| `scripts/topo_3d_slice_demo.py` | `python` | `entrypoint` | `clean` | 273 | 0.769 | — | 3D contour-slicing (0D persistent homology + watershed) across all 4 Euclid FITS bands vs PSD ground truth. |
| `src/sl_vision/arc_geometry.py` | `python` | `module` | `clean` | 322 | 0.586 | WP-005, WP-008 | Arc curvature and arc-center-on-foreground geometric analysis. |
| `src/sl_vision/color_photometry.py` | `python` | `module` | `clean` | 486 | 0.586 | — | RingFinder-style PSF cross-convolution color photometry and YattaLens multi-image color consistency. |
| `src/sl_vision/nn_preselector.py` | `python` | `module` | `clean` | 244 | 0.586 | WP-006, WP-007 | Bundled MLP16 pixel-level neural network pre-selector ported from SL-agent hybrid-b. |
| `src/sl_vision/topo_peaks.py` | `python` | `module` | `clean` | 158 | 0.586 | WP-009 | 3D contour-slicing (0D superlevel-set persistent homology + watershed) for VIS peak/valley extraction. |
| `src/sl_vision/evaluator.py` | `python` | `module` | `clean` | 74 | 0.504 | WP-003, WP-005 | Independent stateless deepseek-flash visual evaluator for every outlining iteration. |
| `src/sl_vision/render.py` | `python` | `module` | `clean` | 226 | 0.504 | WP-002, WP-005, WP-008, WP-010 | Diagnostic and final outline visualization rendering for LLM vision and human presentation. |
| `scripts/run_experiment.py` | `python` | `entrypoint` | `clean` | 360 | 0.416 | WP-003, WP-004, WP-006, WP-008, WP-009, WP-010 | Batch runner for training-set tuning and frozen test-set evaluation using deepseek-flash. |
| `scripts/run_grading.py` | `python` | `entrypoint` | `clean` | 179 | 0.416 | — | Run post-outlining A/B/C grading (deterministic 5-dim scorecard + deepseek-flash visual review) on a split. |
| `scripts/topo_3d_diff_demo.py` | `python` | `entrypoint` | `clean` | 181 | 0.416 | — | Compare 3D contour-slicing (0D persistence + watershed) on: |
| `src/sl_vision/__init__.py` | `python` | `module` | `clean` | 3 | 0.416 | — | SL Vision Iterative: LLM-vision + deterministic astronomical tools for strong lens outlining. |
| `src/sl_vision/agent.py` | `python` | `module` | `clean` | 274 | 0.416 | WP-003, WP-005, WP-006, WP-009 | Iterative LLM-vision + deterministic astronomical tools outlining agent. |
| `src/sl_vision/dataset.py` | `python` | `module` | `clean` | 162 | 0.416 | WP-001 | Stratified train/test dataset split and on-demand extraction from newdata.tar.gz. |
| `src/sl_vision/grader.py` | `python` | `module` | `clean` | 367 | 0.416 | — | Post-outlining A/B/C strong-lens grading: 5-dimension physical+image scorecard + deepseek-flash visual grader. |
| `src/sl_vision/llm_client.py` | `python` | `module` | `clean` | 96 | 0.416 | WP-003 | OpenAI-compatible multimodal client for deepseek-flash loaded from .env. |
| `tests/test_agent_loop.py` | `python` | `test` | `clean` | 94 | 0.416 | WP-003 |  |
| `tests/test_dataset.py` | `python` | `test` | `clean` | 20 | 0.416 | WP-001 |  |
| `tests/test_tools.py` | `python` | `test` | `clean` | 326 | 0.416 | WP-002, WP-005, WP-006, WP-008, WP-009, WP-010 |  |
