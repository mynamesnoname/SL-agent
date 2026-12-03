"""Exp A (Path 1): Upgraded Physics Features + Fixed Head-K Monotone Signs on 4-class (A/B/C/unsuccess).

Strict zero-leakage protocol:
  - Fit & 5-fold CV ONLY on 368 Train samples
  - Freeze models & thresholds, evaluate ONCE on 92 frozen Test samples
  - Save OOF & Test probabilities for downstream Exp C (fusion & gray-zone cascade)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_4class_graders import (
    CLS_TO_INT,
    INT_TO_CLS,
    MonotoneBinaryGAM,
    _dual_head_predict,
    _tune_dual_thresholds,
    evaluate_predictions,
)

warnings.filterwarnings("ignore")

# (feature_name, sign_Head_K [Lens vs Unsuccess], sign_Head_Q [A vs B/C])
UPGRADED_FEATURE_SPEC: list[tuple[str, int, int]] = [
    # Original 20 features (with Head-K signs fixed for raw brightness/SNR)
    ("max_angular_span_deg", +1, +1),
    ("total_angular_span_deg", +1, +1),
    ("has_arc_center_on_fg", +1, +1),
    ("max_curvature_vs_line_ratio", +1, +1),
    ("max_axis_ratio", 0, +1),
    ("max_tangential_alignment", +1, +1),
    ("has_counter_image_180", +1, +1),
    ("n_quadrants", +1, +1),
    ("max_color_dist_to_fg", +1, 0),
    ("bluest_dmag_vis_h", -1, -1),
    ("max_blue_excess_snr", +1, +1),
    ("n_matched_blue_images", +1, +1),
    ("max_peak_snr", 0, +1),                  # FIXED: unconstrained in K (spirals are bright!)
    ("max_diag_snr", 0, +1),                  # FIXED: unconstrained in K
    ("radial_sharpness_grad_p90", +1, +1),
    ("annulus_res_p98_p50", 0, +1),           # FIXED: unconstrained in K
    ("annulus_bex_p98_p50", +1, 0),
    ("annulus_bex_skewness", +1, 0),
    ("fg_companion_frac", -1, -1),
    ("min_fg_overlap", -1, -1),
    # 12 New foreground SED, morphology, NIR structure, detachment & geometry features
    ("fg_vis_minus_h", +1, +1),               # Redder ETG foreground
    ("fg_vis_minus_j", +1, +1),
    ("fg_y_minus_h", +1, +1),
    ("fg_conc_h", +1, 0),                     # Higher NIR_H concentration = ETG vs flat disk
    ("ann_vis_over_h_asym", +1, +1),          # High VIS/NIR_H asymmetry ratio = blue arc on smooth red FG
    ("ann_m2_h", -1, 0),                      # Lower NIR_H m=2 quadrupole = less spiral/bar
    ("best_arc_offset_ratio", -1, -1),        # Smaller arc-center offset from FG
    ("frac_interloper", -1, -1),
    ("max_ellipse_iou", -1, 0),               # Lower ellipse IoU = curved arc vs round blob
    ("primary_arc_radius_arcsec", 0, +1),
    ("arc_fg_valley_depth", +1, +1),          # Deeper dark valley = detached arc vs spiral arm
    ("outlining_eval_score", +1, +1),         # Independent outlining visual quality score
]

FEAT_NAMES = [k for k, _, _ in UPGRADED_FEATURE_SPEC]
SIGNS_K = [sk for _, sk, _ in UPGRADED_FEATURE_SPEC]
SIGNS_Q = [sq for _, _, sq in UPGRADED_FEATURE_SPEC]


def load_extended_matrices(ext_path: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, list[str]]:
    raw = json.loads(ext_path.read_text(encoding="utf-8"))

    def _build(d: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
        X, y, keys = [], [], []
        for k in sorted(d.keys()):
            rec = d[k]
            f = rec["features"]
            X.append([float(f.get(name, 0.0) or 0.0) for name in FEAT_NAMES])
            y.append(CLS_TO_INT[rec["category"]])
            keys.append(k)
        return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int32), keys

    X_tr, y_tr, k_tr = _build(raw["train"])
    X_te, y_te, k_te = _build(raw["test"])
    return X_tr, y_tr, k_tr, X_te, y_te, k_te


def run_suite(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    feat_names: list[str],
    signs_k: list[int],
    signs_q: list[int],
    seed: int = 20261203,
) -> tuple[dict, dict]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results: dict = {}
    probs: dict = {}

    # 1. Dual-Head Monotone GAM
    oof_pk, oof_pq = np.zeros(len(y_tr)), np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        gk = MonotoneBinaryGAM(signs_k, n_knots=3, l2=4.0).fit(X_tr[tr_i], (y_tr[tr_i] > 0).astype(int))
        am = y_tr[tr_i] > 0
        gq = MonotoneBinaryGAM(signs_q, n_knots=3, l2=4.0).fit(X_tr[tr_i][am], (y_tr[tr_i][am] == 3).astype(int))
        oof_pk[va_i] = gk.predict_proba_pos(X_tr[va_i])
        oof_pq[va_i] = gq.predict_proba_pos(X_tr[va_i])
    kt, qt = _tune_dual_thresholds(oof_pk, oof_pq, y_tr)
    cv_m = evaluate_predictions(y_tr, _dual_head_predict(oof_pk, oof_pq, kt, qt), oof_pk)
    gk_f = MonotoneBinaryGAM(signs_k, n_knots=3, l2=4.0).fit(X_tr, (y_tr > 0).astype(int))
    am_f = y_tr > 0
    gq_f = MonotoneBinaryGAM(signs_q, n_knots=3, l2=4.0).fit(X_tr[am_f], (y_tr[am_f] == 3).astype(int))
    te_pk, te_pq = gk_f.predict_proba_pos(X_te), gq_f.predict_proba_pos(X_te)
    te_m = evaluate_predictions(y_te, _dual_head_predict(te_pk, te_pq, kt, qt), te_pk)
    results["1_DualHead_Monotone_GAM"] = {"thresholds": {"k": kt, "q": qt}, "train_cv": cv_m, "test": te_m}
    probs["1_DualHead_Monotone_GAM"] = {"oof_pk": oof_pk.tolist(), "oof_pq": oof_pq.tolist(), "te_pk": te_pk.tolist(), "te_pq": te_pq.tolist()}

    # 2. Dual-Head Monotone EBM
    oof_pk, oof_pq = np.zeros(len(y_tr)), np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        ek = ExplainableBoostingClassifier(
            feature_names=feat_names, monotone_constraints=signs_k,
            interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
            min_samples_leaf=6, random_state=seed,
        ).fit(X_tr[tr_i], (y_tr[tr_i] > 0).astype(int))
        am = y_tr[tr_i] > 0
        eq = ExplainableBoostingClassifier(
            feature_names=feat_names, monotone_constraints=signs_q,
            interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
            min_samples_leaf=6, random_state=seed,
        ).fit(X_tr[tr_i][am], (y_tr[tr_i][am] == 3).astype(int))
        oof_pk[va_i] = ek.predict_proba(X_tr[va_i])[:, 1]
        oof_pq[va_i] = eq.predict_proba(X_tr[va_i])[:, 1]
    kt, qt = _tune_dual_thresholds(oof_pk, oof_pq, y_tr)
    cv_m = evaluate_predictions(y_tr, _dual_head_predict(oof_pk, oof_pq, kt, qt), oof_pk)
    ek_f = ExplainableBoostingClassifier(
        feature_names=feat_names, monotone_constraints=signs_k,
        interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
        min_samples_leaf=6, random_state=seed,
    ).fit(X_tr, (y_tr > 0).astype(int))
    eq_f = ExplainableBoostingClassifier(
        feature_names=feat_names, monotone_constraints=signs_q,
        interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
        min_samples_leaf=6, random_state=seed,
    ).fit(X_tr[am_f], (y_tr[am_f] == 3).astype(int))
    te_pk, te_pq = ek_f.predict_proba(X_te)[:, 1], eq_f.predict_proba(X_te)[:, 1]
    te_m = evaluate_predictions(y_te, _dual_head_predict(te_pk, te_pq, kt, qt), te_pk)
    results["2_DualHead_Monotone_EBM"] = {"thresholds": {"k": kt, "q": qt}, "train_cv": cv_m, "test": te_m}
    probs["2_DualHead_Monotone_EBM"] = {"oof_pk": oof_pk.tolist(), "oof_pq": oof_pq.tolist(), "te_pk": te_pk.tolist(), "te_pq": te_pq.tolist()}

    # 3. Dual-Head Monotone CatBoost
    oof_pk, oof_pq = np.zeros(len(y_tr)), np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        ck = CatBoostClassifier(
            iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="Balanced", monotone_constraints=signs_k,
            random_seed=seed, verbose=0,
        ).fit(X_tr[tr_i], (y_tr[tr_i] > 0).astype(int))
        am = y_tr[tr_i] > 0
        cq = CatBoostClassifier(
            iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="Balanced", monotone_constraints=signs_q,
            random_seed=seed, verbose=0,
        ).fit(X_tr[tr_i][am], (y_tr[tr_i][am] == 3).astype(int))
        oof_pk[va_i] = ck.predict_proba(X_tr[va_i])[:, 1]
        oof_pq[va_i] = cq.predict_proba(X_tr[va_i])[:, 1]
    kt, qt = _tune_dual_thresholds(oof_pk, oof_pq, y_tr)
    cv_m = evaluate_predictions(y_tr, _dual_head_predict(oof_pk, oof_pq, kt, qt), oof_pk)
    ck_f = CatBoostClassifier(
        iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", monotone_constraints=signs_k,
        random_seed=seed, verbose=0,
    ).fit(X_tr, (y_tr > 0).astype(int))
    cq_f = CatBoostClassifier(
        iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", monotone_constraints=signs_q,
        random_seed=seed, verbose=0,
    ).fit(X_tr[am_f], (y_tr[am_f] == 3).astype(int))
    te_pk, te_pq = ck_f.predict_proba(X_te)[:, 1], cq_f.predict_proba(X_te)[:, 1]
    te_m = evaluate_predictions(y_te, _dual_head_predict(te_pk, te_pq, kt, qt), te_pk)
    results["3_DualHead_Monotone_CatBoost"] = {"thresholds": {"k": kt, "q": qt}, "train_cv": cv_m, "test": te_m}
    probs["3_DualHead_Monotone_CatBoost"] = {"oof_pk": oof_pk.tolist(), "oof_pq": oof_pq.tolist(), "te_pk": te_pk.tolist(), "te_pq": te_pq.tolist()}

    # 4. Direct 4-Class CatBoost (unconstrained)
    oof_p4 = np.zeros((len(y_tr), 4))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        c4 = CatBoostClassifier(
            iterations=320, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="Balanced", random_seed=seed, verbose=0,
        ).fit(X_tr[tr_i], y_tr[tr_i])
        oof_p4[va_i] = c4.predict_proba(X_tr[va_i])
    cv_m = evaluate_predictions(y_tr, np.argmax(oof_p4, axis=1), 1.0 - oof_p4[:, 0])
    c4_f = CatBoostClassifier(
        iterations=320, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", random_seed=seed, verbose=0,
    ).fit(X_tr, y_tr)
    te_p4 = c4_f.predict_proba(X_te)
    te_m = evaluate_predictions(y_te, np.argmax(te_p4, axis=1), 1.0 - te_p4[:, 0])
    results["4_Direct_4Class_CatBoost"] = {"train_cv": cv_m, "test": te_m}
    probs["4_Direct_4Class_CatBoost"] = {"oof_pk": (1.0 - oof_p4[:, 0]).tolist(), "te_pk": (1.0 - te_p4[:, 0]).tolist(), "oof_p4": oof_p4.tolist(), "te_p4": te_p4.tolist()}

    return results, probs


def main() -> None:
    X_tr, y_tr, k_tr, X_te, y_te, k_te = load_extended_matrices(Path("outputs/extended_features_4class.json"))
    print(f"Exp A (32 upgraded physics features): Train={len(y_tr)}, Test={len(y_te)}")
    results, probs = run_suite(X_tr, y_tr, X_te, y_te, FEAT_NAMES, SIGNS_K, SIGNS_Q)

    out_dir = Path("outputs/exp_a_physics")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp_a_results.json").write_text(
        json.dumps({"results": results, "probs": probs, "train_keys": k_tr, "test_keys": k_te}, indent=2),
        encoding="utf-8",
    )

    print("\n=== EXP A (PATH 1: UPGRADED PHYSICS FEATURES) ===")
    print(f"{'Model':<30} | {'CV 4-Acc':>8} | {'Test 4-Acc':>10} | {'Macro-F1':>8} | {'Bin Acc':>7} | {'ROC-AUC':>7} | {'U-F1':>6} | {'A-F1':>6} | {'A<->U':>5}")
    print("-" * 108)
    for name, r in results.items():
        cv, te = r["train_cv"], r["test"]
        print(f"{name:<30} | {cv['acc_4class']:8.3f} | {te['acc_4class']:10.3f} | {te['macro_f1_4class']:8.3f} | "
              f"{te['binary_lens_vs_unsuccess_acc']:7.3f} | {te['roc_auc_lens_vs_unsuccess']:7.3f} | "
              f"{te['unsuccess_f1']:6.3f} | {te['per_class_f1']['A']:6.3f} | {te['catastrophic_A_vs_unsuccess_flips']:5d}")


if __name__ == "__main__":
    main()
