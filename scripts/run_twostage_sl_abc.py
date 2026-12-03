"""Hierarchical Two-Stage Architecture (User Proposal):
  Stage 1: Dedicated Binary Classifier (SL vs Unsuccess) on all 368 Train (no C-class weight distortion!)
           -> Blend / Gray-Zone Cascade with Calibrated VLM P_vlm(SL) -> Decide U vs SL
  Stage 2: Dedicated 3-Class Classifier (A / B / C) trained ONLY on the 262 true SL samples
           (completely uncontaminated by 106 unsuccess impostors!)

Strict zero-leakage protocol (SPEC-001):
  - All Stage 1 & Stage 2 models, blend weights, and thresholds fit ONLY on 368 Train (5-Fold CV).
  - Evaluated ONCE on 92 frozen Test samples.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings
import numpy as np
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark_4class_graders import evaluate_predictions
from run_exp_bc_fusion import load_vlm_matrix
from run_wp012_iter1 import PHYS_NAMES, load_phys_matrices

warnings.filterwarnings("ignore")


def _predict_two_stage(p_sl: np.ndarray, p_abc: np.ndarray, sl_thr: float, a_boost: float = 1.0) -> np.ndarray:
    """Stage 1: p_sl < sl_thr -> unsuccess (0). Stage 2: argmax among [C(1), B(2), A(3)] with optional a_boost."""
    yp = np.zeros(len(p_sl), dtype=np.int32)
    is_sl = p_sl >= sl_thr
    abc = p_abc.copy()
    abc[:, 2] *= a_boost
    yp[is_sl] = 1 + np.argmax(abc[is_sl], axis=1)
    return yp


def _tune_two_stage_ops(p_sl_oof: np.ndarray, p_abc_oof: np.ndarray, y_tr: np.ndarray) -> dict[str, dict]:
    best_bal = (-1e9, 0.50, 1.0)
    best_pur = (-1e9, 0.55, 0.90)
    for sl_thr in np.linspace(0.30, 0.72, 43):
        for a_boost in (0.80, 0.90, 0.95, 1.0, 1.05, 1.15):
            yp = _predict_two_stage(p_sl_oof, p_abc_oof, float(sl_thr), float(a_boost))
            m = evaluate_predictions(y_tr, yp, p_sl_oof)
            score_bal = m["acc_4class"] + 0.45 * m["unsuccess_f1"] + 0.35 * m["macro_f1_4class"] - 0.002 * m["catastrophic_A_vs_unsuccess_flips"]
            if score_bal > best_bal[0]:
                best_bal = (score_bal, float(sl_thr), float(a_boost))
            score_pur = m["binary_lens_vs_unsuccess_acc"] + 0.50 * m["per_class_f1"]["A"] + 0.25 * m["acc_4class"] - 0.012 * m["catastrophic_A_vs_unsuccess_flips"]
            if score_pur > best_pur[0]:
                best_pur = (score_pur, float(sl_thr), float(a_boost))
    return {
        "balanced": {"sl_thr": round(best_bal[1], 3), "a_boost": round(best_bal[2], 3)},
        "high_purity": {"sl_thr": round(best_pur[1], 3), "a_boost": round(best_pur[2], 3)},
    }


def main() -> None:
    seed = 20261203
    X_tr, y_tr, k_tr, X_te, y_te, k_te = load_phys_matrices(Path("outputs/extended_features_4class.json"))
    vlm_raw = json.loads(Path("outputs/vlm_veto_full/v1_all.json").read_text(encoding="utf-8"))
    X_tr_vlm, _ = load_vlm_matrix(vlm_raw["train"], k_tr)
    X_te_vlm, _ = load_vlm_matrix(vlm_raw["test"], k_te)

    y_tr_sl = (y_tr > 0).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # === STAGE 1: Dedicated Binary SL vs Unsuccess (CatBoost on 38 physics+SIE features) ===
    oof_p_sl_phys = np.zeros(len(y_tr))
    oof_p_vlm = np.zeros(len(y_tr))
    # === STAGE 2: Dedicated 3-Class A/B/C (trained ONLY on y_tr > 0 -> labels 0=C, 1=B, 2=A) ===
    oof_p_abc = np.zeros((len(y_tr), 3))

    for tr_i, va_i in skf.split(X_tr, y_tr):
        # Stage 1: Binary SL vs U
        cb_bin = CatBoostClassifier(
            iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="Balanced", random_seed=seed, verbose=0,
        ).fit(X_tr[tr_i], y_tr_sl[tr_i])
        oof_p_sl_phys[va_i] = cb_bin.predict_proba(X_tr[va_i])[:, 1]

        # VLM 6-rubric calibrator
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_vlm[tr_i], y_tr_sl[tr_i])
        oof_p_vlm[va_i] = lr.predict_proba(X_tr_vlm[va_i])[:, 1]

        # Stage 2: Dedicated 3-Class A/B/C ONLY on SL samples (use SqrtBalanced to avoid 6-sample C distortion!)
        sl_m = y_tr[tr_i] > 0
        cb_abc = CatBoostClassifier(
            iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0,
        ).fit(X_tr[tr_i][sl_m], y_tr[tr_i][sl_m] - 1)
        oof_p_abc[va_i] = cb_abc.predict_proba(X_tr[va_i])

    # Full-train fits for frozen Test evaluation
    cb_bin_full = CatBoostClassifier(
        iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", random_seed=seed, verbose=0,
    ).fit(X_tr, y_tr_sl)
    te_p_sl_phys = cb_bin_full.predict_proba(X_te)[:, 1]

    lr_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_vlm, y_tr_sl)
    te_p_vlm = lr_full.predict_proba(X_te_vlm)[:, 1]

    sl_all = y_tr > 0
    cb_abc_full = CatBoostClassifier(
        iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0,
    ).fit(X_tr[sl_all], y_tr[sl_all] - 1)
    te_p_abc = cb_abc_full.predict_proba(X_te)

    # Also check Stage 2 standalone 3-class A/B/C accuracy on true SL samples (Train OOF & Test)
    sl_te = y_te > 0
    abc_tr_acc = float(np.mean((1 + np.argmax(oof_p_abc[sl_all], axis=1)) == y_tr[sl_all]))
    abc_te_acc = float(np.mean((1 + np.argmax(te_p_abc[sl_te], axis=1)) == y_te[sl_te]))
    print(f"Stage 1 Binary SL vs U Train OOF ROC-AUC: Phys={roc_auc_score(y_tr_sl, oof_p_sl_phys):.3f} | VLM={roc_auc_score(y_tr_sl, oof_p_vlm):.3f}")
    print(f"Stage 2 Dedicated 3-Class (A/B/C on true SL): Train OOF Acc={abc_tr_acc:.3f} | Test Acc={abc_te_acc:.3f}")

    # Tune blend alpha strictly on Train OOF ROC-AUC
    best_a, best_auc = 0.5, -1.0
    for a in np.linspace(0.0, 1.0, 21):
        p = a * oof_p_sl_phys + (1.0 - a) * oof_p_vlm
        auc = float(roc_auc_score(y_tr_sl, p))
        if auc > best_auc:
            best_auc, best_a = auc, float(a)
    print(f"Best Train OOF Stage-1 Blend alpha={best_a:.2f} -> Train OOF ROC-AUC={best_auc:.3f}")

    # Evaluate 3 Stage-1 modes: (1) Pure Phys Binary, (2) FullBlend (100% VLM), (3) Gray-Zone Cascade [0.30, 0.70]
    variants = [
        ("TS1_PhysOnly_BinSL_then_ABC", oof_p_sl_phys, te_p_sl_phys, 0.0),
        ("TS2_FullBlend_BinSL_then_ABC", best_a * oof_p_sl_phys + (1.0 - best_a) * oof_p_vlm, best_a * te_p_sl_phys + (1.0 - best_a) * te_p_vlm, 1.0),
    ]
    lo, hi = 0.30, 0.70
    gz_tr = (oof_p_sl_phys >= lo) & (oof_p_sl_phys <= hi)
    gz_te = (te_p_sl_phys >= lo) & (te_p_sl_phys <= hi)
    variants.append((
        "TS3_GrayZone_30_70_BinSL_then_ABC",
        np.where(gz_tr, best_a * oof_p_sl_phys + (1.0 - best_a) * oof_p_vlm, oof_p_sl_phys),
        np.where(gz_te, best_a * te_p_sl_phys + (1.0 - best_a) * te_p_vlm, te_p_sl_phys),
        float(gz_te.mean()),
    ))

    out = {}
    print(f"\n{'Two-Stage Strategy':<46} | {'VLM%':>4} | {'CV 4Acc':>7} | {'Te 4Acc':>7} | {'MacF1':>5} | {'BinAcc':>6} | {'AUC':>5} | {'U-F1':>5} | {'A-F1':>5} | {'A<>U':>4}")
    print("-" * 120)
    for tag, p_tr, p_te, vrate in variants:
        ops = _tune_two_stage_ops(p_tr, oof_p_abc, y_tr)
        for op_name, cfg in ops.items():
            yp_tr = _predict_two_stage(p_tr, oof_p_abc, cfg["sl_thr"], cfg["a_boost"])
            yp_te = _predict_two_stage(p_te, te_p_abc, cfg["sl_thr"], cfg["a_boost"])
            m_tr = evaluate_predictions(y_tr, yp_tr, p_tr)
            m_te = evaluate_predictions(y_te, yp_te, p_te)
            key = f"{tag}__{op_name}"
            out[key] = {"alpha_phys": round(best_a, 2), "vlm_call_rate_test": round(vrate, 3), "op": cfg, "train_cv": m_tr, "test": m_te}
            vr = f"{vrate*100:.0f}%"
            print(f"{key:<46} | {vr:>4} | {m_tr['acc_4class']:7.3f} | {m_te['acc_4class']:7.3f} | "
                  f"{m_te['macro_f1_4class']:5.3f} | {m_te['binary_lens_vs_unsuccess_acc']:6.3f} | "
                  f"{m_te['roc_auc_lens_vs_unsuccess']:5.3f} | {m_te['unsuccess_f1']:5.3f} | "
                  f"{m_te['per_class_f1']['A']:5.3f} | {m_te['catastrophic_A_vs_unsuccess_flips']:4d}")

    out_path = Path("outputs/wp012_final/twostage_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print per-class breakdown for the best Two-Stage Balanced model
    print("\n=== PER-CLASS TEST BREAKDOWN (Two-Stage Balanced Models) ===")
    for k in ("TS1_PhysOnly_BinSL_then_ABC__balanced", "TS2_FullBlend_BinSL_then_ABC__balanced", "TS3_GrayZone_30_70_BinSL_then_ABC__balanced"):
        te = out[k]["test"]
        cm = te["confusion_matrix"]
        print(f"  {k}: 4-Acc={te['acc_4class']:.3f}, BinAcc={te['binary_lens_vs_unsuccess_acc']:.3f}, AUC={te['roc_auc_lens_vs_unsuccess']:.3f}")
        for cls in ("A", "B", "C", "unsuccess"):
            row = cm[cls]
            tot = sum(row.values())
            print(f"    {cls:<10}: {row[cls]:2d}/{tot:<2d} ({row[cls]/max(tot,1)*100:5.1f}%) | F1={te['per_class_f1'][cls]:.3f} | pred={row}")


if __name__ == "__main__":
    main()
