"""Exp B & Exp C Benchmark Suite: Pure VLM Gate (Exp B), Feature Fusion (Exp C1), and Gray-Zone Cascade (Exp C2).

Strict zero-leakage protocol (SPEC-001):
  - All models, calibrations, blend weights, and thresholds are fit ONLY on 368 Train (5-fold CV).
  - Frozen models & thresholds are evaluated ONCE on the 92 frozen Test samples.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark_4class_graders import (
    CLS_TO_INT,
    INT_TO_CLS,
    _dual_head_predict,
    _tune_dual_thresholds,
    evaluate_predictions,
)
from run_exp_a_physics import FEAT_NAMES, SIGNS_K, SIGNS_Q, load_extended_matrices, run_suite
from sl_vision.vlm_veto import VLM_FEATURE_KEYS

warnings.filterwarnings("ignore")

VLM_MONO_K = [
    +1,  # fg_is_red_elliptical
    -1,  # is_spiral_or_tidal_arm
    +1,  # arc_detached_from_fg
    -1,  # is_ring_or_companion_impostor
    +1,  # lensing_geometry_plausibility
    +1,  # lens_authenticity_score
]
VLM_MONO_Q = [
    +1,  # fg_is_red_elliptical
    -1,  # is_spiral_or_tidal_arm
    +1,  # arc_detached_from_fg
    -1,  # is_ring_or_companion_impostor
    +1,  # lensing_geometry_plausibility
    +1,  # lens_authenticity_score
]


def load_vlm_matrix(vlm_split: dict[str, dict], keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_vlm [N, 6], has_vlm_mask [N]). Missing samples default to neutral midpoints."""
    defaults = [1.0, 1.0, 1.0, 1.0, 1.0, 5.0]
    rows = []
    present = []
    for k in keys:
        rec = vlm_split.get(k)
        if rec is None:
            rows.append(defaults)
            present.append(False)
        else:
            rows.append([float(rec.get(fk, d)) for fk, d in zip(VLM_FEATURE_KEYS, defaults)])
            present.append(True)
    return np.asarray(rows, dtype=np.float64), np.asarray(present, dtype=bool)


def main() -> None:
    ext_path = Path("outputs/extended_features_4class.json")
    vlm_path = Path("outputs/vlm_veto_full/v1_all.json")
    exp_a_path = Path("outputs/exp_a_physics/exp_a_results.json")
    base_path = Path("outputs/benchmark_4class_graders/benchmark_results.json")

    X_tr_phys, y_tr, k_tr, X_te_phys, y_te, k_te = load_extended_matrices(ext_path)
    vlm_raw = json.loads(vlm_path.read_text(encoding="utf-8"))
    X_tr_vlm, m_tr = load_vlm_matrix(vlm_raw["train"], k_tr)
    X_te_vlm, m_te = load_vlm_matrix(vlm_raw["test"], k_te)
    print(f"Loaded VLM v1 features: train present={m_tr.sum()}/{len(m_tr)}, test present={m_te.sum()}/{len(m_te)}")

    exp_a = json.loads(exp_a_path.read_text(encoding="utf-8"))
    base_res = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}

    # === Train-only VLM diagnostic ===
    print("\n=== TRAIN-ONLY VLM v1 DIAGNOSTIC (n=368) ===")
    y_tr_lens = (y_tr > 0).astype(int)
    for j, fk in enumerate(VLM_FEATURE_KEYS):
        auc_j = float(roc_auc_score(y_tr_lens, X_tr_vlm[:, j]))
        print(f"  {fk:<32} Train AUC={auc_j:.3f}")

    # === EXP B1: Pure VLM Gate (calibrated 6-rubric logistic on Train) + Exp A Head Q (EBM) ===
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261203)
    oof_pvlm = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr_vlm, y_tr):
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        lr.fit(X_tr_vlm[tr_i], y_tr_lens[tr_i])
        oof_pvlm[va_i] = lr.predict_proba(X_tr_vlm[va_i])[:, 1]
    lr_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_vlm, y_tr_lens)
    te_pvlm = lr_full.predict_proba(X_te_vlm)[:, 1]

    # Raw lens_authenticity_score / 10.0 as pure VLM gate
    oof_vlm_raw = X_tr_vlm[:, -1] / 10.0
    te_vlm_raw = X_te_vlm[:, -1] / 10.0

    # Use Exp A EBM Head Q for A/B/C split among VLM-accepted samples
    oof_pq_a = np.array(exp_a["probs"]["2_DualHead_Monotone_EBM"]["oof_pq"])
    te_pq_a = np.array(exp_a["probs"]["2_DualHead_Monotone_EBM"]["te_pq"])

    kt_b1, qt_b1 = _tune_dual_thresholds(oof_vlm_raw, oof_pq_a, y_tr)
    exp_b1_raw = {
        "thresholds": {"k": kt_b1, "q": qt_b1},
        "train_cv": evaluate_predictions(y_tr, _dual_head_predict(oof_vlm_raw, oof_pq_a, kt_b1, qt_b1), oof_vlm_raw),
        "test": evaluate_predictions(y_te, _dual_head_predict(te_vlm_raw, te_pq_a, kt_b1, qt_b1), te_vlm_raw),
    }

    kt_b2, qt_b2 = _tune_dual_thresholds(oof_pvlm, oof_pq_a, y_tr)
    exp_b2_cal = {
        "thresholds": {"k": kt_b2, "q": qt_b2},
        "train_cv": evaluate_predictions(y_tr, _dual_head_predict(oof_pvlm, oof_pq_a, kt_b2, qt_b2), oof_pvlm),
        "test": evaluate_predictions(y_te, _dual_head_predict(te_pvlm, te_pq_a, kt_b2, qt_b2), te_pvlm),
    }

    # === EXP C1: Feature-Level Fusion (32 Physics + 6 VLM = 38 features) ===
    X_tr_fus = np.hstack([X_tr_phys, X_tr_vlm])
    X_te_fus = np.hstack([X_te_phys, X_te_vlm])
    fus_names = list(FEAT_NAMES) + list(VLM_FEATURE_KEYS)
    fus_signs_k = list(SIGNS_K) + list(VLM_MONO_K)
    fus_signs_q = list(SIGNS_Q) + list(VLM_MONO_Q)
    exp_c1_res, exp_c1_probs = run_suite(X_tr_fus, y_tr, X_te_fus, y_te, fus_names, fus_signs_k, fus_signs_q)

    # === EXP C2: Probability Blending & Gray-Zone Cascade (Exp A CatBoost + VLM Calibrated) ===
    oof_p_phys = np.array(exp_a["probs"]["4_Direct_4Class_CatBoost"]["oof_pk"])
    te_p_phys = np.array(exp_a["probs"]["4_Direct_4Class_CatBoost"]["te_pk"])
    oof_p4_phys = np.array(exp_a["probs"]["4_Direct_4Class_CatBoost"]["oof_p4"])
    te_p4_phys = np.array(exp_a["probs"]["4_Direct_4Class_CatBoost"]["te_p4"])

    # Tune blend weight alpha strictly on Train OOF ROC-AUC
    best_alpha, best_auc = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        p_b = alpha * oof_p_phys + (1.0 - alpha) * oof_pvlm
        a = float(roc_auc_score(y_tr_lens, p_b))
        if a > best_auc:
            best_auc, best_alpha = a, float(alpha)

    oof_p_blend = best_alpha * oof_p_phys + (1.0 - best_alpha) * oof_pvlm
    te_p_blend = best_alpha * te_p_phys + (1.0 - best_alpha) * te_pvlm
    kt_bl, qt_bl = _tune_dual_thresholds(oof_p_blend, oof_pq_a, y_tr)
    exp_c2_blend = {
        "alpha_phys": round(best_alpha, 2),
        "thresholds": {"k": kt_bl, "q": qt_bl},
        "train_cv": evaluate_predictions(y_tr, _dual_head_predict(oof_p_blend, oof_pq_a, kt_bl, qt_bl), oof_p_blend),
        "test": evaluate_predictions(y_te, _dual_head_predict(te_p_blend, te_pq_a, kt_bl, qt_bl), te_p_blend),
    }

    # Gray-Zone Cascade: only invoke VLM when P_phys in [0.30, 0.70]
    lo, hi = 0.30, 0.70
    gz_tr = (oof_p_phys >= lo) & (oof_p_phys <= hi)
    gz_te = (te_p_phys >= lo) & (te_p_phys <= hi)
    oof_p_cas = np.where(gz_tr, best_alpha * oof_p_phys + (1.0 - best_alpha) * oof_pvlm, oof_p_phys)
    te_p_cas = np.where(gz_te, best_alpha * te_p_phys + (1.0 - best_alpha) * te_pvlm, te_p_phys)
    kt_ca, qt_ca = _tune_dual_thresholds(oof_p_cas, oof_pq_a, y_tr)
    exp_c2_cascade = {
        "gray_zone": [lo, hi],
        "vlm_call_rate_train": round(float(gz_tr.mean()), 3),
        "vlm_call_rate_test": round(float(gz_te.mean()), 3),
        "alpha_phys": round(best_alpha, 2),
        "thresholds": {"k": kt_ca, "q": qt_ca},
        "train_cv": evaluate_predictions(y_tr, _dual_head_predict(oof_p_cas, oof_pq_a, kt_ca, qt_ca), oof_p_cas),
        "test": evaluate_predictions(y_te, _dual_head_predict(te_p_cas, te_pq_a, kt_ca, qt_ca), te_p_cas),
    }

    # Assemble full summary
    all_out = {
        "baseline_20feat": base_res,
        "exp_a_32phys": exp_a["results"],
        "exp_b_vlm_gate": {
            "B1_Pure_VLM_Score_Gate": exp_b1_raw,
            "B2_Calibrated_VLM_6Rubric_Gate": exp_b2_cal,
        },
        "exp_c1_feature_fusion_38feat": exp_c1_res,
        "exp_c2_blend_and_cascade": {
            "C2a_Prob_Blend_Phys_plus_VLM": exp_c2_blend,
            "C2b_GrayZone_Cascade_30_70": exp_c2_cascade,
        },
    }

    out_dir = Path("outputs/exp_all_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "all_results.json").write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown comparison report
    rows_md = []
    def _add(group: str, name: str, entry: dict) -> None:
        cv = entry.get("train_cv") or entry.get("train_5fold_cv") or entry.get("cv")
        te = entry.get("test") or entry.get("frozen_test")
        if not cv or not te:
            return
        rows_md.append(
            f"| {group} | {name} | {cv['acc_4class']:.3f} | **{te['acc_4class']:.3f}** | "
            f"{te['macro_f1_4class']:.3f} | {te['binary_lens_vs_unsuccess_acc']:.3f} | "
            f"**{te['roc_auc_lens_vs_unsuccess']:.3f}** | {te['unsuccess_f1']:.3f} | "
            f"{te['per_class_f1']['A']:.3f} | {te['catastrophic_A_vs_unsuccess_flips']} |"
        )

    base_models = base_res.get("models", base_res)
    for k, v in base_models.items():
        if k in ("1_DualHead_Monotone_GAM", "4_Direct_4Class_CatBoost"):
            _add("Baseline (20f)", k, v)
    for k, v in exp_a["results"].items():
        _add("Exp A (32f Phys)", k, v)
    _add("Exp B (Pure VLM)", "B1_Pure_VLM_Score_Gate", exp_b1_raw)
    _add("Exp B (Pure VLM)", "B2_Calibrated_VLM_6Rubric_Gate", exp_b2_cal)
    for k, v in exp_c1_res.items():
        _add("Exp C1 (38f Fusion)", k, v)
    _add("Exp C2 (Blend)", f"C2a_Prob_Blend (α={best_alpha:.2f})", exp_c2_blend)
    _add("Exp C2 (Cascade)", f"C2b_GrayZone_Cascade (VLM {exp_c2_cascade['vlm_call_rate_test']*100:.0f}%)", exp_c2_cascade)

    md = [
        "# 4-Class Strong-Lens Grading: Full Controlled Ablation (Baseline vs Exp A vs Exp B vs Exp C)",
        "",
        f"- **Dataset**: Train = `{len(y_tr)}` (5-fold CV only), Frozen Test = `{len(y_te)}` (evaluated once)",
        f"- **VLM Scorer**: Frozen `v1` (`deepseek-flash`, `max_tokens=8192`), Train coverage `{m_tr.sum()}/{len(m_tr)}`, Test coverage `{m_te.sum()}/{len(m_te)}`",
        "",
        "| Experiment | Model / Strategy | Train CV 4-Acc | Test 4-Acc | Test Macro-F1 | Lens vs U Acc | Lens vs U ROC-AUC | U F1 | A F1 | A↔U Flips |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *rows_md,
    ]
    report_path = out_dir / "comparison_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
