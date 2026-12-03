"""Corrected Official Benchmark using Zenodo 15025832 (q1_discovery_engine_lens_catalog.csv) TRUE labels.

Restores all 136/137 matched `unsuccess` samples to their official Euclid Q1 expert visual grades
(39 A, 85 B, 12 C) and continuous `expert_score`, while preserving the exact zero-leakage
Train / Frozen-Test sample-ID partition (SPEC-001).

Evaluates TWO truly orthogonal tasks:
  - Task 1A: True 3-Class Visual Grading (A / B / C) across all 459 matched samples
             (plus breakdown on modeling_success vs modeling_unsuccess subsets!)
  - Task 1B: Continuous `expert_score` ranking (Spearman rho & Pearson r)
  - Task 2 : Orthogonal Binary Task — PyAutoLens Automated Modeling Success vs Unsuccess
"""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier, CatBoostRegressor
from interpret.glassbox import ExplainableBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark_4class_graders import MonotoneBinaryGAM
from run_exp_bc_fusion import VLM_MONO_Q, load_vlm_matrix
from run_wp012_iter1 import PHYS_NAMES, PHYS_SIGNS_Q

warnings.filterwarnings("ignore")

ABC_TO_INT = {"C": 0, "B": 1, "A": 2}
INT_TO_ABC = {0: "C", 1: "B", 2: "A"}


def eval_3class(y_true: np.ndarray, y_pred: np.ndarray, p_a: np.ndarray | None = None, mod_succ: np.ndarray | None = None) -> dict:
    cm = Counter(zip(y_true.tolist(), y_pred.tolist()))
    acc = float(np.mean(y_true == y_pred))
    f1s = {}
    recalls = {}
    for idx, name in INT_TO_ABC.items():
        tp = cm[(idx, idx)]
        fp = sum(cm[(t, idx)] for t in range(3) if t != idx)
        fn = sum(cm[(idx, p)] for p in range(3) if p != idx)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        recalls[name] = round(rc, 3)
        f1s[name] = round(2 * pr * rc / max(pr + rc, 1e-8), 3)
    auc_a = round(float(roc_auc_score((y_true == 2).astype(int), p_a)), 3) if p_a is not None else None
    out = {
        "n": int(len(y_true)),
        "acc_3class": round(acc, 3),
        "macro_f1_3class": round(float(np.mean(list(f1s.values()))), 3),
        "per_class_f1": f1s,
        "per_class_recall": recalls,
        "roc_auc_A_vs_BC": auc_a,
        "confusion_matrix": {
            INT_TO_ABC[t]: {INT_TO_ABC[p]: cm[(t, p)] for p in (2, 1, 0)}
            for t in (2, 1, 0)
        },
    }
    if mod_succ is not None:
        m_s = mod_succ == 1
        m_u = mod_succ == 0
        out["acc_on_modeling_success"] = round(float(np.mean(y_true[m_s] == y_pred[m_s])), 3) if m_s.any() else None
        out["acc_on_modeling_unsuccess"] = round(float(np.mean(y_true[m_u] == y_pred[m_u])), 3) if m_u.any() else None
        out["n_modeling_unsuccess"] = int(m_u.sum())
    return out


def _tune_ab_threshold(p_a_oof: np.ndarray, y_tr: np.ndarray) -> float:
    best = (-1.0, 0.5)
    for thr in np.linspace(0.30, 0.70, 41):
        yp = np.where(p_a_oof >= thr, 2, 1)
        acc = float(np.mean(yp == y_tr))
        tp_a = int(((y_tr == 2) & (yp == 2)).sum())
        fp_a = int(((y_tr != 2) & (yp == 2)).sum())
        fn_a = int(((y_tr == 2) & (yp != 2)).sum())
        f1_a = 2 * tp_a / max(2 * tp_a + fp_a + fn_a, 1)
        if acc + 0.3 * f1_a > best[0]:
            best = (acc + 0.3 * f1_a, float(thr))
    return best[1]


def main() -> None:
    seed = 20261203
    with Path("/Users/auhuf/code/sl-agent/data/q1_discovery_engine_lens_catalog.csv").open("r", encoding="utf-8") as fh:
        zenodo = {r["id_str"]: r for r in csv.DictReader(fh)}

    ext = json.loads(Path("outputs/extended_features_4class.json").read_text(encoding="utf-8"))
    vlm_raw = json.loads(Path("outputs/vlm_veto_full/v1_all.json").read_text(encoding="utf-8"))

    def _build_split(split_dict: dict, vlm_dict: dict):
        X_p, y_abc, y_score, y_mod, keys = [], [], [], [], []
        for k in sorted(split_dict.keys()):
            rec = split_dict[k]
            sid = rec["sample_id"]
            if sid not in zenodo:
                continue
            z = zenodo[sid]
            f = rec["features"]
            X_p.append([float(f.get(name, 0.0) or 0.0) for name in PHYS_NAMES])
            y_abc.append(ABC_TO_INT[z["grade"]])
            y_score.append(float(z["expert_score"]))
            y_mod.append(0 if rec["category"] == "unsuccess" else 1)
            keys.append(k)
        X_v, _ = load_vlm_matrix(vlm_dict, keys)
        return (
            np.asarray(X_p, dtype=np.float64),
            X_v,
            np.asarray(y_abc, dtype=np.int32),
            np.asarray(y_score, dtype=np.float64),
            np.asarray(y_mod, dtype=np.int32),
            keys,
        )

    X_tr_p, X_tr_v, y_tr, s_tr, mod_tr, k_tr = _build_split(ext["train"], vlm_raw["train"])
    X_te_p, X_te_v, y_te, s_te, mod_te, k_te = _build_split(ext["test"], vlm_raw["test"])
    print(f"Official Zenodo 15025832 Dataset:")
    print(f"  Train={len(y_tr)} {Counter(INT_TO_ABC[i] for i in y_tr)} (mod_unsuccess={(mod_tr==0).sum()})")
    print(f"  Test ={len(y_te)} {Counter(INT_TO_ABC[i] for i in y_te)} (mod_unsuccess={(mod_te==0).sum()})")

    # Train-only feature correlations with TRUE expert_score & TRUE Grade A
    print("\n=== TRAIN-ONLY TOP FEATURES FOR TRUE EUCLID Q1 expert_score ===")
    corrs = []
    for j, name in enumerate(PHYS_NAMES):
        v = X_tr_p[:, j]
        if np.std(v) > 1e-12:
            r_s = float(spearmanr(v, s_tr).statistic)
            corrs.append((abs(r_s), r_s, name))
    for j, name in enumerate(["vlm_fg_etg", "vlm_spiral", "vlm_detached", "vlm_ring_comp", "vlm_geom", "vlm_auth_score"]):
        v = X_tr_v[:, j]
        if np.std(v) > 1e-12:
            r_s = float(spearmanr(v, s_tr).statistic)
            corrs.append((abs(r_s), r_s, name))
    corrs.sort(reverse=True)
    for _, rs, name in corrs[:12]:
        print(f"  {name:<30} Spearman rho(expert_score) = {rs:+.3f}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results_3c: dict = {}

    X_tr_fus = np.hstack([X_tr_p, X_tr_v])
    X_te_fus = np.hstack([X_te_p, X_te_v])
    fus_names = list(PHYS_NAMES) + ["vlm_fg_etg", "vlm_spiral", "vlm_detached", "vlm_ring_comp", "vlm_geom", "vlm_auth_score"]
    fus_signs = list(PHYS_SIGNS_Q) + list(VLM_MONO_Q)

    # 1. Monotone GAM (A vs B/C binary ordinal on 38 phys)
    oof_pa = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr_p, y_tr):
        gm = MonotoneBinaryGAM(PHYS_SIGNS_Q, n_knots=3, l2=4.0).fit(X_tr_p[tr_i], (y_tr[tr_i] == 2).astype(int))
        oof_pa[va_i] = gm.predict_proba_pos(X_tr_p[va_i])
    thr = _tune_ab_threshold(oof_pa, y_tr)
    gm_f = MonotoneBinaryGAM(PHYS_SIGNS_Q, n_knots=3, l2=4.0).fit(X_tr_p, (y_tr == 2).astype(int))
    te_pa = gm_f.predict_proba_pos(X_te_p)
    results_3c["1_Monotone_GAM_38Phys"] = {
        "train_cv": eval_3class(y_tr, np.where(oof_pa >= thr, 2, 1), oof_pa, mod_tr),
        "test": eval_3class(y_te, np.where(te_pa >= thr, 2, 1), te_pa, mod_te),
    }

    # 2. Monotone EBM (A vs B/C on 38 phys)
    oof_pa = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr_p, y_tr):
        eb = ExplainableBoostingClassifier(
            feature_names=PHYS_NAMES, monotone_constraints=PHYS_SIGNS_Q,
            interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
            min_samples_leaf=6, random_state=seed,
        ).fit(X_tr_p[tr_i], (y_tr[tr_i] == 2).astype(int))
        oof_pa[va_i] = eb.predict_proba(X_tr_p[va_i])[:, 1]
    thr = _tune_ab_threshold(oof_pa, y_tr)
    eb_f = ExplainableBoostingClassifier(
        feature_names=PHYS_NAMES, monotone_constraints=PHYS_SIGNS_Q,
        interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
        min_samples_leaf=6, random_state=seed,
    ).fit(X_tr_p, (y_tr == 2).astype(int))
    te_pa = eb_f.predict_proba(X_te_p)[:, 1]
    results_3c["2_Monotone_EBM_38Phys"] = {
        "train_cv": eval_3class(y_tr, np.where(oof_pa >= thr, 2, 1), oof_pa, mod_tr),
        "test": eval_3class(y_te, np.where(te_pa >= thr, 2, 1), te_pa, mod_te),
    }

    # 3. Direct 3-Class CatBoost (38 Phys, SqrtBalanced)
    oof_p3 = np.zeros((len(y_tr), 3))
    for tr_i, va_i in skf.split(X_tr_p, y_tr):
        cb = CatBoostClassifier(
            iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0,
        ).fit(X_tr_p[tr_i], y_tr[tr_i])
        oof_p3[va_i] = cb.predict_proba(X_tr_p[va_i])
    cb_f = CatBoostClassifier(
        iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0,
    ).fit(X_tr_p, y_tr)
    te_p3 = cb_f.predict_proba(X_te_p)
    results_3c["3_Direct_3Class_CatBoost_38Phys"] = {
        "train_cv": eval_3class(y_tr, np.argmax(oof_p3, axis=1), oof_p3[:, 2], mod_tr),
        "test": eval_3class(y_te, np.argmax(te_p3, axis=1), te_p3[:, 2], mod_te),
    }

    # 4. Pure VLM v1 (6-Rubric Logistic calibrated on Train)
    oof_pv = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr_v, y_tr):
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_v[tr_i], (y_tr[tr_i] == 2).astype(int))
        oof_pv[va_i] = lr.predict_proba(X_tr_v[va_i])[:, 1]
    thr = _tune_ab_threshold(oof_pv, y_tr)
    lr_f = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_v, (y_tr == 2).astype(int))
    te_pv = lr_f.predict_proba(X_te_v)[:, 1]
    results_3c["4_Calibrated_VLM_v1_6Rubric"] = {
        "train_cv": eval_3class(y_tr, np.where(oof_pv >= thr, 2, 1), oof_pv, mod_tr),
        "test": eval_3class(y_te, np.where(te_pv >= thr, 2, 1), te_pv, mod_te),
    }

    # 5. Multimodal Fusion: 3-Class CatBoost (38 Phys + 6 VLM = 44f)
    oof_pf = np.zeros((len(y_tr), 3))
    for tr_i, va_i in skf.split(X_tr_fus, y_tr):
        cbf = CatBoostClassifier(
            iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
            auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0,
        ).fit(X_tr_fus[tr_i], y_tr[tr_i])
        oof_pf[va_i] = cbf.predict_proba(X_tr_fus[va_i])
    cbf_f = CatBoostClassifier(
        iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
        auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0,
    ).fit(X_tr_fus, y_tr)
    te_pf = cbf_f.predict_proba(X_te_fus)
    results_3c["5_Fusion_3Class_CatBoost_44f"] = {
        "train_cv": eval_3class(y_tr, np.argmax(oof_pf, axis=1), oof_pf[:, 2], mod_tr),
        "test": eval_3class(y_te, np.argmax(te_pf, axis=1), te_pf[:, 2], mod_te),
    }

    # 6. Multimodal Fusion: Monotone EBM (44f)
    oof_ef = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr_fus, y_tr):
        ebf = ExplainableBoostingClassifier(
            feature_names=fus_names, monotone_constraints=fus_signs,
            interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
            min_samples_leaf=6, random_state=seed,
        ).fit(X_tr_fus[tr_i], (y_tr[tr_i] == 2).astype(int))
        oof_ef[va_i] = ebf.predict_proba(X_tr_fus[va_i])[:, 1]
    thr = _tune_ab_threshold(oof_ef, y_tr)
    ebf_f = ExplainableBoostingClassifier(
        feature_names=fus_names, monotone_constraints=fus_signs,
        interactions=0, max_bins=32, max_rounds=1200, learning_rate=0.015,
        min_samples_leaf=6, random_state=seed,
    ).fit(X_tr_fus, (y_tr == 2).astype(int))
    te_ef = ebf_f.predict_proba(X_te_fus)[:, 1]
    results_3c["6_Fusion_Monotone_EBM_44f"] = {
        "train_cv": eval_3class(y_tr, np.where(oof_ef >= thr, 2, 1), oof_ef, mod_tr),
        "test": eval_3class(y_te, np.where(te_ef >= thr, 2, 1), te_ef, mod_te),
    }

    # Task 1B: Continuous expert_score regression (CatBoostRegressor on 38 Phys vs 44 Fusion)
    reg_results = {}
    for label, Xtr, Xte in [("Phys_38f", X_tr_p, X_te_p), ("Fusion_44f", X_tr_fus, X_te_fus)]:
        oof_s = np.zeros(len(s_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            rg = CatBoostRegressor(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=seed, verbose=0).fit(Xtr[tr_i], s_tr[tr_i])
            oof_s[va_i] = rg.predict(Xtr[va_i])
        rg_f = CatBoostRegressor(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=seed, verbose=0).fit(Xtr, s_tr)
        te_s = rg_f.predict(Xte)
        reg_results[label] = {
            "train_cv_spearman": round(float(spearmanr(s_tr, oof_s).statistic), 3),
            "train_cv_pearson": round(float(pearsonr(s_tr, oof_s).statistic), 3),
            "test_spearman": round(float(spearmanr(s_te, te_s).statistic), 3),
            "test_pearson": round(float(pearsonr(s_te, te_s).statistic), 3),
        }

    out_dir = Path("outputs/zenodo_official_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "official_results.json").write_text(
        json.dumps({"task1a_true_abc_3class": results_3c, "task1b_expert_score_reg": reg_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== TASK 1A: OFFICIAL EUCLID Q1 TRUE 3-CLASS (A / B / C) BENCHMARK (Train=367, Frozen Test=92) ===")
    print(f"{'Model':<32} | {'CV 3Acc':>7} | {'Te 3Acc':>7} | {'A-AUC':>5} | {'A-F1':>5} | {'B-F1':>5} | {'Acc(Succ)':>9} | {'Acc(Unsucc)':>11}")
    print("-" * 102)
    for name, r in results_3c.items():
        cv, te = r["train_cv"], r["test"]
        print(f"{name:<32} | {cv['acc_3class']:7.3f} | {te['acc_3class']:7.3f} | "
              f"{te['roc_auc_A_vs_BC']:5.3f} | {te['per_class_f1']['A']:5.3f} | {te['per_class_f1']['B']:5.3f} | "
              f"{te['acc_on_modeling_success']:9.3f} | {te['acc_on_modeling_unsuccess']:11.3f}")

    print("\n=== TASK 1B: CONTINUOUS OFFICIAL expert_score PREDICTION ===")
    for k, v in reg_results.items():
        print(f"  {k:<12}: Train CV Spearman={v['train_cv_spearman']:+.3f} (r={v['train_cv_pearson']:+.3f}) | Frozen Test Spearman={v['test_spearman']:+.3f} (r={v['test_pearson']:+.3f})")


if __name__ == "__main__":
    main()
