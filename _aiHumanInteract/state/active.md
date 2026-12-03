# Active Session Checkpoint

- **Branch**: `llm-vision-iterative` (orphan blank branch)
- **Conda Environment**: `sl-agent` (Python 3.12, incl. `catboost`, `interpret` EBM, `scikit-learn`, `psd-tools`)
- **Active Intents**: `INT-001` (outlining), `INT-002` (multi-band color), `INT-003` (post-outlining grading) — all `crystallized`
- **Standing Spec**: `SPEC-001` (`enforced`, strict Train/Test isolation)
- **Plan & Synthesis Status**: `ST-001..ST-007`, `WP-001..WP-013` all `done` (`ST-002`/`WP-007` future DL `proposed`); `SYN-002` (`endorsed`, superseded `SYN-001`).
- **Official Zenodo `15025832` Dual-Supervision Benchmark (Train=367 `A:178, B:172, C:17` -> Frozen Test=92 `A:47, B:42, C:3`)**:
  - Official Euclid Q1 formula verified: `C: score < 1.5`, `B: 1.5 <= score < 2.0`, `A: score >= 2.0`.
  - **Regime 1 (Discrete `A/B/C` Supervision Best)**:
    - `Ordinal_Monotone_GAM_38Phys` (0% VLM): `CV 59.9%`, **`Test 59.8%`**, `A-F1 0.653`, `B-F1 0.550`, `Acc(Succ) 63.1%`, `Acc(Unsucc) 51.9%`
    - `Direct_3Class_CatBoost_44Fusion` (38f+6VLM): **`Test 59.8%`**, `A-F1 0.653`, `B-F1 0.554`, `Acc(Succ) 63.1%`, `Acc(Unsucc) 51.9%`
  - **Regime 2 (Continuous `expert_score` Soft-Label Supervision Best)**:
    - **`Monotone_EBM_Reg_44Fusion` (38f+6VLM)**: `CV 59.7%`, **`Test 3-Acc 63.0%` (58/92)**, **`A` Recall `72.3%` / Prec `65.4%` / `A-F1 0.687`**, **`B` Recall `57.1%` / Prec `60.0%` / `B-F1 0.585`**, **`A-AUC 0.624`**, **Spearman `+0.383`**, **`Acc(Succ) 69.2%`**, `Acc(Unsucc) 48.1%`, `0` A↔C flips!
    - `Monotone_EBM_Reg_38Phys` (0% VLM): `CV 60.8%`, **`Test 3-Acc 59.8%`**, `B-F1 0.602`, `Acc(Succ) 67.7%`.
- **Unified Production Pipeline (`WP-013`)**:
  - Exported exact glass-box lookup tables (`ebm_44Fusion` & `ebm_38Phys`) to `src/sl_vision/models/zenodo_gam_v1.json`.
  - Integrated `score_unified_zenodo_grade()` in `src/sl_vision/grader.py` and VLM Morphological Audit (`spiral_arm` / `ring_galaxy` / `companion_or_field` / `satellite_streak` warnings) in `src/sl_vision/reporter.py`.
