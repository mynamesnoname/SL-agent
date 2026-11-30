# Active Session Checkpoint

- **Branch**: `llm-vision-iterative` (orphan blank branch)
- **Conda Environment**: `sl-agent` (Python 3.12, incl. `psd-tools`)
- **Active Intent**: `INT-001` (`crystallized`)
- **Standing Spec**: `SPEC-001` (`enforced`)
- **Plan Status**: `WP-001..WP-006`, `WP-008..WP-010` all `done`; `ST-002`/`WP-007` (future DL training with PSD/simulated data) `proposed`
- **Key Results (`deepseek-flash` auto-eval)**:
  - Train (24): `v1 6.225` → `v2 6.258` → `v3 6.258` → `v4 6.625` → `v5 6.492` → `v6 6.442` → **`v7 (NO NN, 3D topo + 3.5" WCS circle) 6.925`**
  - Test (12): `v2 6.542` → `v3 6.908` → `v4 6.983` → `v5 6.992` → `v6 6.942` → **`v7 (NO NN) 7.217`** (Iter0 `6.425`, FG `8.275`, Arc Recall `7.108`, FP `7.167`, Boundary `6.725`; A `7.017`, B `7.075`, C `8.100`)
- **Full PNG Dataset**: `/Users/auhuf/code/sl-agent/data/train` (262 samples, 524 PNGs) & `/Users/auhuf/code/sl-agent/data/test` (65 samples, 130 PNGs)
- **Report**: `_aiHumanInteract/plan/evaluations/EXP-001-train-test-report.md`
