"""WP-012 Path 1 & Path 2:
  - Exp A+ (38 Physics + SIE Modeling-Viability + Streak Features)
  - Exp C2-v2 (Upgraded Gray-Zone Cascade directly on 4-Class CatBoost base + Dual Operating Points)

Strict zero-leakage protocol (SPEC-001):
  - All models, calibrations, blend weights, and operating-point thresholds are fit ONLY on 368 Train (5-fold CV).
  - Evaluated ONCE on 92 frozen Test samples.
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
from benchmark_4class_graders import CLS_TO_INT, evaluate_predictions
from run_exp_a_physics import UPGRADED_FEATURE_SPEC, run_suite
from run_exp_bc_fusion import load_vlm_matrix

warnings.filterwarnings("ignore")

# 32 Exp A features + 6 new SIE modeling-viability & streak features = 38 physics features
SIE_EXTRA_SPEC: list[tuple[str, int, int]] = [
    ("sie_radius_mismatch", -1, 0),
    ("linear_streak_score", -1, 0),
    ("predicted_counter_bex_snr", +1, +1),
    ("predicted_counter_vis_snr", +1, 0),
    ("fg_chi2_vis", -1, 0),
    ("fg_chi2_h", -1, 0),
]

FULL_PHYS_SPEC = UPGRADED_FEATURE_SPEC + SIE_EXTRA_SPEC
PHYS_NAMES = [k for k, _, _ in FULL_PHYS_SPEC]
PHYS_SIGNS_K = [sk for _, sk, _ in FULL_PHYS_SPEC]
PHYS_SIGNS_Q = [sq for _, _, sq in FULL_PHYS_SPEC]


def load_phys_matrices(ext_path: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, list[str]]:
    raw = json.loads(ext_path.read_text(encoding="utf-8"))

    def _build(d: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
        X, y, keys = [], [], []
        for k in sorted(d.keys()):
            rec = d[k]
            f = rec["features"]
            X.append([float(f.get(name, 0.0) or 0.0) for name in PHYS_NAMES])
            y.append(CLS_TO_INT[rec["category"]])
            keys.append(k)
        return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int32), keys

    return (*_build(raw["train"]), *_build(raw["test"]))


def _cascade_4class_probs(
    p4_phys: np.ndarray,
    p_vlm_lens: np.ndarray,
    lo: float,
    hi: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Update 4-class CatBoost probabilities [P(U), P(C), P(B), P(A)] in the gray zone [lo, hi]."""
    p_lens_phys = 1.0 - p4_phys[:, 0]
    in_gz = (p_lens_phys >= lo) & (p_lens_phys <= hi)
    p_lens_new = np.where(in_gz, alpha * p_lens_phys + (1.0 - alpha) * p_vlm_lens, p_lens_phys)
    p_lens_new = np.clip(p_lens_new, 1e-6, 1.0 - 1e-6)
    p4_new = p4_phys.copy()
    p4_new[:, 0] = 1.0 - p_lens_new
    # Rescale [C, B, A] proportionally to sum to p_lens_new
    abc_sum = np.maximum(np.sum(p4_phys[:, 1:], axis=1, keepdims=True), 1e-8)
    p4_new[:, 1:] = p4_phys[:, 1:] * (p_lens_new[:, None] / abc_sum)
    return p4_new, in_gz


def _predict_with_u_threshold(p4: np.ndarray, u_thr: float, a_boost: float = 1.0) -> np.ndarray:
    """If P(U) >= u_thr -> unsuccess (0); else argmax among {C(1), B(2), A(3)} with optional a_boost."""
    yp = np.zeros(len(p4), dtype=np.int32)
    is_lens = p4[:, 0] < u_thr
    abc = p4[:, 1:].copy()
    abc[:, 2] *= a_boost  # A is index 2 inside [C, B, A]
    yp[is_lens] = 1 + np.argmax(abc[is_lens], axis=1)
    return yp


def _tune_operating_points(p4_oof: np.ndarray, y_tr: np.ndarray) -> dict[str, dict]:
    """Strictly on Train OOF, tune OP1 (Balanced 4-Class) and OP2 (High-Purity Low-Flip)."""
    best_bal = (-1e9, 0.35, 1.0)
    best_pur = (-1e9, 0.45, 0.85)
    for u_thr in np.linspace(0.22, 0.65, 44):
        for a_boost in (0.75, 0.85, 0.95, 1.0, 1.05, 1.15):
            yp = _predict_with_u_threshold(p4_oof, float(u_thr), float(a_boost))
            m = evaluate_predictions(y_tr, yp, 1.0 - p4_oof[:, 0])
            # OP1: Balanced 4-class accuracy + Macro-F1 + Unsuccess F1
            score_bal = m["acc_4class"] + 0.45 * m["unsuccess_f1"] + 0.35 * m["macro_f1_4class"] - 0.002 * m["catastrophic_A_vs_unsuccess_flips"]
            if score_bal > best_bal[0]:
                best_bal = (score_bal, float(u_thr), float(a_boost))
            # OP2: High-purity survey (high binary acc + high A-F1 + minimal A<->U flips)
            score_pur = m["binary_lens_vs_unsuccess_acc"] + 0.50 * m["per_class_f1"]["A"] + 0.25 * m["acc_4class"] - 0.012 * m["catastrophic_A_vs_unsuccess_flips"]
            if score_pur > best_pur[0]:
                best_pur = (score_pur, float(u_thr), float(a_boost))
    return {
        "balanced": {"u_thr": round(best_bal[1], 3), "a_boost": round(best_bal[2], 3)},
        "high_purity": {"u_thr": round(best_pur[1], 3), "a_boost": round(best_pur[2], 3)},
    }


def main() -> None:
    X_tr, y_tr, k_tr, X_te, y_te, k_te = load_phys_matrices(Path("outputs/extended_features_4class.json"))
    vlm_raw = json.loads(Path("outputs/vlm_veto_full/v1_all.json").read_text(encoding="utf-8"))
    X_tr_vlm, _ = load_vlm_matrix(vlm_raw["train"], k_tr)
    X_te_vlm, _ = load_vlm_matrix(vlm_raw["test"], k_te)

    print(f"WP-012 Exp A+ (38 physics+SIE features): Train={len(y_tr)}, Test={len(y_te)}")
    res_ap, probs_ap = run_suite(X_tr, y_tr, X_te, y_te, PHYS_NAMES, PHYS_SIGNS_K, PHYS_SIGNS_Q)

    # Calibrated VLM 6-rubric probability (strictly OOF on Train -> full on Test)
    y_tr_lens = (y_tr > 0).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261203)
    oof_pvlm = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr_vlm, y_tr):
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_vlm[tr_i], y_tr_lens[tr_i])
        oof_pvlm[va_i] = lr.predict_proba(X_tr_vlm[va_i])[:, 1]
    lr_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_vlm, y_tr_lens)
    te_pvlm = lr_full.predict_proba(X_te_vlm)[:, 1]

    # Upgraded Gray-Zone Cascade directly on Exp A+ 4-Class CatBoost base
    oof_p4 = np.array(probs_ap["4_Direct_4Class_CatBoost"]["oof_p4"])
    te_p4 = np.array(probs_ap["4_Direct_4Class_CatBoost"]["te_p4"])
    oof_p_lens = 1.0 - oof_p4[:, 0]

    # Tune (alpha, gray-zone [lo, hi]) strictly on Train OOF ROC-AUC
    best_cfg = (-1.0, 0.55, 0.25, 0.75)
    for lo, hi in [(0.0, 1.0), (0.20, 0.80), (0.25, 0.75), (0.30, 0.70), (0.35, 0.70)]:
        for alpha in np.linspace(0.35, 0.85, 11):
            p4_c, _ = _cascade_4class_probs(oof_p4, oof_pvlm, lo, hi, float(alpha))
            auc = float(roc_auc_score(y_tr_lens, 1.0 - p4_c[:, 0]))
            if auc > best_cfg[0]:
                best_cfg = (auc, float(alpha), lo, hi)

    _, best_alpha, best_lo, best_hi = best_cfg
    # Evaluate both full blend [0,1] and cost-saving gray-zone [0.30, 0.70] + Train-best gray-zone
    cascade_variants = {}
    for label, (lo, hi) in [
        ("C2v2_FullBlend_on_CatBoost38", (0.0, 1.0)),
        (f"C2v2_GrayZone_{int(best_lo*100)}_{int(best_hi*100)}", (best_lo, best_hi)),
        ("C2v2_GrayZone_30_70", (0.30, 0.70)),
    ]:
        if label in cascade_variants:
            continue
        p4_tr_c, gz_tr = _cascade_4class_probs(oof_p4, oof_pvlm, lo, hi, best_alpha)
        p4_te_c, gz_te = _cascade_4class_probs(te_p4, te_pvlm, lo, hi, best_alpha)
        ops = _tune_operating_points(p4_tr_c, y_tr)
        for op_name, op_cfg in ops.items():
            yp_tr = _predict_with_u_threshold(p4_tr_c, op_cfg["u_thr"], op_cfg["a_boost"])
            yp_te = _predict_with_u_threshold(p4_te_c, op_cfg["u_thr"], op_cfg["a_boost"])
            cascade_variants[f"{label}__{op_name}"] = {
                "gray_zone": [lo, hi],
                "alpha_phys": round(best_alpha, 2),
                "vlm_call_rate_test": round(float(gz_te.mean()), 3),
                "operating_point": op_cfg,
                "train_cv": evaluate_predictions(y_tr, yp_tr, 1.0 - p4_tr_c[:, 0]),
                "test": evaluate_predictions(y_te, yp_te, 1.0 - p4_te_c[:, 0]),
            }

    out_dir = Path("outputs/wp012_iter1")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wp012_iter1_results.json").write_text(
        json.dumps({"exp_a_plus_38phys": res_ap, "cascade_v2": cascade_variants}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nTrain-selected best blend alpha={best_alpha:.2f}, best_gz=[{best_lo}, {best_hi}] (Train OOF AUC={best_cfg[0]:.3f})")
    print(f"\n{'Strategy':<46} | {'VLM%':>4} | {'CV 4Acc':>7} | {'Te 4Acc':>7} | {'MacF1':>5} | {'BinAcc':>6} | {'AUC':>5} | {'U-F1':>5} | {'A-F1':>5} | {'A<>U':>4}")
    print("-" * 120)
    for name, r in res_ap.items():
        cv, te = r["train_cv"], r["test"]
        print(f"ExpA+ {name:<40} | {'0%':>4} | {cv['acc_4class']:7.3f} | {te['acc_4class']:7.3f} | "
              f"{te['macro_f1_4class']:5.3f} | {te['binary_lens_vs_unsuccess_acc']:6.3f} | "
              f"{te['roc_auc_lens_vs_unsuccess']:5.3f} | {te['unsuccess_f1']:5.3f} | "
              f"{te['per_class_f1']['A']:5.3f} | {te['catastrophic_A_vs_unsuccess_flips']:4d}")
    for name, r in cascade_variants.items():
        cv, te = r["train_cv"], r["test"]
        vr = f"{r['vlm_call_rate_test']*100:.0f}%"
        print(f"{name:<46} | {vr:>4} | {cv['acc_4class']:7.3f} | {te['acc_4class']:7.3f} | "
              f"{te['macro_f1_4class']:5.3f} | {te['binary_lens_vs_unsuccess_acc']:6.3f} | "
              f"{te['roc_auc_lens_vs_unsuccess']:5.3f} | {te['unsuccess_f1']:5.3f} | "
              f"{te['per_class_f1']['A']:5.3f} | {te['catastrophic_A_vs_unsuccess_flips']:4d}")


if __name__ == "__main__":
    main()
