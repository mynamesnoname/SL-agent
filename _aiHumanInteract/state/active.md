# Active Session Checkpoint

- **Branch**: `llm-vision-iterative` (orphan blank branch, synced with `origin`)
- **Conda Environment**: `sl-agent` (Python 3.12, incl. `catboost`, `interpret` EBM, `scikit-learn`, `psd-tools`)
- **Active Intents**: `INT-001` (outlining), `INT-002` (multi-band color), `INT-003` (post-outlining A/B/C/unsuccess grading) — all `crystallized`
- **Standing Spec**: `SPEC-001` (`enforced`, strict Train/Test isolation)
- **Plan Status**: `WP-001..WP-011` (`done`); `ST-006` (`in_progress`); `WP-012` (`proposed` — next 3 fine-grained iteration paths); `ST-002`/`WP-007` (future DL training) `proposed`
- **4-Class Dataset (`data_splits/full_splits_4class.json`)**:
  - Train: **368 / 372** succeeded (`A:150, B:106, C:6, unsuccess:106`)
  - Frozen Test: **92 / 92** succeeded (`A:37, B:26, C:2, unsuccess:27`)
- **WP-011 Paper Benchmark Highlights (92 Frozen Test Samples)**:
  - **Baseline (20f, Direct CatBoost)**: `4-Acc 0.435`, `Macro-F1 0.309`, `ROC-AUC 0.627`, `U-F1 0.407`, `A-F1 0.557`, `A↔U 19`
  - **Exp A (32f Upgraded Physics, Direct CatBoost)**: **`4-Acc 0.489`**, **`Macro-F1 0.357`**, `BinAcc 0.663`, **`U-F1 0.492`**, `A-F1 0.603`, `A↔U 15`
  - **Exp B (Pure VLM v1 Calibrated 6-Rubric Gate)**: `4-Acc 0.467`, **`BinAcc 0.707`**, `A-F1 0.609`, `A↔U 7`
  - **Exp C1 (38f Fusion, Dual-Head Monotone CatBoost)**: `4-Acc 0.413`, `BinAcc 0.663`, **`A↔U 5` (lowest catastrophic flips, -74%)**
  - **Exp C2b (Gray-Zone Cascade, 46% VLM calls)**: `4-Acc 0.467`, `BinAcc 0.685`, **`ROC-AUC 0.642` (highest)**, **`A-F1 0.611` (highest)**, `A↔U 10`
- **Next Actions (`WP-012`)**:
  1. Path 1: Upgrade `C2b` Gray-Zone Cascade base to `Exp A 4-Class CatBoost` + tune balanced & high-purity operating points on Train OOF
  2. Path 2: Add deterministic SIE modeling-viability proxy features (multi-band Sérsic $\chi^2_\nu$ + predicted 180° counter-image blue-excess SNR)
  3. Path 3: Test `6"×6"` zoomed core-crop VLM visual input on 24 Train-dev samples before scaling
- **Reports**: `_aiHumanInteract/plan/evaluations/EXP-001-train-test-report.md`, `outputs/exp_all_comparison/comparison_report.md`
