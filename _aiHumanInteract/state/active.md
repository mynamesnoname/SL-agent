# Active Session Checkpoint

- **Branch**: `llm-vision-iterative` (orphan blank branch, synced with `origin`)
- **Conda Environment**: `sl-agent` (Python 3.12, incl. `catboost`, `interpret` EBM, `scikit-learn`, `psd-tools`)
- **Active Intents**: `INT-001` (outlining), `INT-002` (multi-band color), `INT-003` (post-outlining A/B/C/unsuccess grading) — all `crystallized`
- **Standing Spec**: `SPEC-001` (`enforced`, strict Train/Test isolation)
- **Plan Status**: `ST-001..ST-006`, `WP-001..WP-012` all `done`; `ST-002`/`WP-007` (future DL training) `proposed`
- **4-Class Dataset (`data_splits/full_splits_4class.json`)**:
  - Train: **368 / 372** succeeded (`A:150, B:106, C:6, unsuccess:106`)
  - Frozen Test: **92 / 92** succeeded (`A:37, B:26, C:2, unsuccess:27`)
- **Complete Paper Benchmark Pareto Frontier (92 Frozen Test Samples, WP-011 + WP-012)**:
  - **Best Overall 4-Class Macro-F1 & Balanced Cascade**: `C2v2_GrayZone_30_70__balanced` (38f Phys+SIE + 45% VLM `v1`) — `CV 4-Acc 0.481`, **`Test 4-Acc 0.489`**, **`Macro-F1 0.363`**, **`A-F1 0.611`**, `U-F1 0.441`
  - **Best Zero-API 4-Class & Unsuccess F1**: `Exp A 4_Direct_4Class_CatBoost` (32f Phys, 0% VLM) — **`Test 4-Acc 0.489`**, `Macro-F1 0.357`, **`U-F1 0.492`**, `A-F1 0.603`
  - **Best Binary `Lens vs Unsuccess` Accuracy**: `C2v2_FullBlend_on_CatBoost38__balanced` — **`BinAcc 0.717`**, `A↔U 10` (runner-up: `B2 Calibrated VLM` `BinAcc 0.707`, `A↔U 7`)
  - **Best Binary `Lens vs Unsuccess` ROC-AUC**: `Exp C2b GrayZone Cascade` (46% VLM) — **`ROC-AUC 0.642`**, **`A-F1 0.611`**, `BinAcc 0.685`, `A↔U 10`
  - **Lowest Catastrophic `A↔U` Flips**: `Exp C1 3_DualHead_Monotone_CatBoost` (**`5/92`**, -74% vs Baseline 19); zero-API best: `Exp A+ 3_DualHead_Monotone_CatBoost` (**`7/92`**, `U-F1 0.392`)
  - **Best Hard Gray-Zone Discrimination (Train OOF `n=152`)**: `C3c MultiScale 12f Joint (14" v1 + 6" v6_zoom)` — GZ AUC **`0.584`** vs Physics-only `0.504` (+8.0%); `C3a` Train CV 4-Acc **`0.497`**
- **Collaborator Review Archive**: `outputs/collaborator_review_v10_vs_b/` (archived & verified: 4/5 `unsuccess` cases were spiral/ring/companion structures caught by VLM `v1`, 1/5 was a satellite streak addressed by `linear_streak_score` + `v6_zoom`)
