"""Benchmark Regime 1 (Discrete A/B/C Supervision) vs Regime 2 (Continuous expert_score Soft-Label Supervision)
on the Official Zenodo 15025832 Euclid Q1 Strong-Lens Dataset (Train=367, Frozen Test=92).

Strict zero-leakage protocol (SPEC-001):
  - `expert_score` is ONLY used as training target `y` in Regime 2 (never an input feature `X`!).
  - All models and (tau_C_B, tau_B_A) thresholds are fit/tuned strictly on 367 Train (5-Fold CV).
  - Frozen models & thresholds are evaluated ONCE on the 92 Frozen Test samples.
  - Exports the lightweight production Monotone GAM (38f & 44f) parameters to `src/sl_vision/models/zenodo_gam_v1.json`.
"""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier, CatBoostRegressor
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark_4class_graders import MonotoneBinaryGAM
from run_exp_bc_fusion import VLM_MONO_Q, load_vlm_matrix
from run_wp012_iter1 import PHYS_NAMES, PHYS_SIGNS_Q
from run_zenodo_official_benchmark import ABC_TO_INT, INT_TO_ABC, eval_3class

warnings.filterwarnings("ignore")


class MonotoneContinuousGAM:
    """Sign-constrained piecewise-linear continuous regressor GAM (Huber/MSE + L2) for expert_score supervision."""

    def __init__(self, signs: list[int], n_knots: int = 3, l2: float = 4.0):
        self.signs = signs
        self.n_knots = n_knots
        self.l2 = l2
        self.knots_: list[np.ndarray] = []
        self.col_signs_: list[int] = []
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def _build_basis(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        cols = []
        if fit:
            self.knots_ = []
            self.col_signs_ = []
        for j in range(X.shape[1]):
            xj = X[:, j]
            if fit:
                qs = np.linspace(0.15, 0.85, self.n_knots)
                ks = np.unique(np.quantile(xj, qs))
                lo, hi = float(np.quantile(xj, 0.02)), float(np.quantile(xj, 0.98))
                if hi <= lo:
                    hi = lo + 1.0
                edges = np.unique(np.r_[lo, ks, hi])
                self.knots_.append(edges)
            edges = self.knots_[j]
            for left, right in zip(edges[:-1], edges[1:]):
                span = max(float(right - left), 1e-6)
                cols.append(np.clip((xj - left) / span, 0.0, 1.0))
                if fit:
                    self.col_signs_.append(self.signs[j])
        return np.column_stack(cols)

    def fit(self, X: np.ndarray, y_cont: np.ndarray) -> "MonotoneContinuousGAM":
        B = self._build_basis(X, fit=True)
        n, m = B.shape
        y0 = float(np.mean(y_cont))

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            pred = B @ w + b
            err = pred - y_cont
            mse = 0.5 * float(np.mean(err ** 2))
            reg = 0.5 * self.l2 * float(np.sum(w ** 2)) / n
            gw = (B.T @ err) / n + (self.l2 / n) * w
            gb = float(np.mean(err))
            return mse + reg, np.r_[gw, gb]

        bounds = []
        for s in self.col_signs_:
            if s > 0:
                bounds.append((0.0, None))
            elif s < 0:
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))
        bounds.append((None, None))
        init = np.zeros(m + 1)
        init[-1] = y0
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
        self.w_ = res.x[:-1]
        self.b_ = float(res.x[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        B = self._build_basis(X, fit=False)
        return B @ self.w_ + self.b_

    def to_dict(self, feat_names: list[str], thr_cb: float, thr_ba: float) -> dict:
        return {
            "feature_names": feat_names,
            "signs": self.signs,
            "knots": [k.tolist() for k in self.knots_],
            "weights": self.w_.tolist(),
            "intercept": self.b_,
            "thresholds": {"c_to_b": thr_cb, "b_to_a": thr_ba},
        }


def _tune_continuous_thresholds(s_oof: np.ndarray, y_tr: np.ndarray) -> tuple[float, float]:
    """Tune (thr_cb, thr_ba) strictly on Train OOF continuous predictions to maximize 3-class acc + A/B F1."""
    q_low = np.quantile(s_oof, np.linspace(0.01, 0.14, 14))
    q_high = np.quantile(s_oof, np.linspace(0.35, 0.72, 38))
    best = (-1.0, float(q_low[2]), float(np.median(s_oof)))
    for t_cb in np.r_[-1e9, q_low]:
        for t_ba in q_high:
            if t_ba <= t_cb:
                continue
            yp = np.ones(len(s_oof), dtype=np.int32)
            yp[s_oof < t_cb] = 0
            yp[s_oof >= t_ba] = 2
            acc = float(np.mean(yp == y_tr))
            m = eval_3class(y_tr, yp)
            flips_ac = int(((y_tr == 2) & (yp == 0)).sum() + ((y_tr == 0) & (yp == 2)).sum())
            obj = acc + 0.25 * m["per_class_f1"]["A"] + 0.20 * m["per_class_f1"]["B"] + 0.08 * m["per_class_f1"]["C"] - 0.005 * flips_ac
            if obj > best[0]:
                best = (obj, float(t_cb), float(t_ba))
    return best[1], best[2]


def _apply_thresholds(s: np.ndarray, t_cb: float, t_ba: float) -> np.ndarray:
    yp = np.ones(len(s), dtype=np.int32)
    yp[s < t_cb] = 0
    yp[s >= t_ba] = 2
    return yp


def _tune_ordinal_thresholds(p_ge_b: np.ndarray, p_a: np.ndarray, y_tr: np.ndarray) -> tuple[float, float]:
    best = (-1.0, 0.25, 0.50)
    for tb in np.r_[0.0, np.linspace(0.20, 0.65, 10)]:
        for ta in np.linspace(0.35, 0.70, 36):
            yp = np.ones(len(p_a), dtype=np.int32)
            yp[p_ge_b < tb] = 0
            yp[(p_ge_b >= tb) & (p_a >= ta)] = 2
            acc = float(np.mean(yp == y_tr))
            m = eval_3class(y_tr, yp)
            obj = acc + 0.25 * m["per_class_f1"]["A"] + 0.20 * m["per_class_f1"]["B"] + 0.08 * m["per_class_f1"]["C"]
            if obj > best[0]:
                best = (obj, float(tb), float(ta))
    return best[1], best[2]


def _apply_ordinal(p_ge_b: np.ndarray, p_a: np.ndarray, tb: float, ta: float) -> np.ndarray:
    yp = np.ones(len(p_a), dtype=np.int32)
    yp[p_ge_b < tb] = 0
    yp[(p_ge_b >= tb) & (p_a >= ta)] = 2
    return yp


def main() -> None:
    seed = 20261203
    with Path("/Users/auhuf/code/sl-agent/data/q1_discovery_engine_lens_catalog.csv").open("r", encoding="utf-8") as fh:
        zenodo = {r["id_str"]: r for r in csv.DictReader(fh)}

    ext = json.loads(Path("outputs/extended_features_4class.json").read_text(encoding="utf-8"))
    vlm_raw = json.loads(Path("outputs/vlm_veto_full/v1_all.json").read_text(encoding="utf-8"))

    def _build(split_dict: dict, vlm_dict: dict):
        X_p, y_abc, y_sc, y_mod, keys = [], [], [], [], []
        for k in sorted(split_dict.keys()):
            rec = split_dict[k]
            sid = rec["sample_id"]
            if sid not in zenodo:
                continue
            z = zenodo[sid]
            f = rec["features"]
            X_p.append([float(f.get(name, 0.0) or 0.0) for name in PHYS_NAMES])
            y_abc.append(ABC_TO_INT[z["grade"]])
            y_sc.append(float(z["expert_score"]))
            y_mod.append(0 if rec["category"] == "unsuccess" else 1)
            keys.append(k)
        X_v, _ = load_vlm_matrix(vlm_dict, keys)
        return (
            np.asarray(X_p, dtype=np.float64),
            X_v,
            np.asarray(y_abc, dtype=np.int32),
            np.asarray(y_sc, dtype=np.float64),
            np.asarray(y_mod, dtype=np.int32),
            keys,
        )

    X_tr_p, X_tr_v, y_tr, s_tr, mod_tr, _ = _build(ext["train"], vlm_raw["train"])
    X_te_p, X_te_v, y_te, s_te, mod_te, _ = _build(ext["test"], vlm_raw["test"])
    X_tr_f = np.hstack([X_tr_p, X_tr_v])
    X_te_f = np.hstack([X_te_p, X_te_v])
    vlm_names = [
        "fg_is_red_elliptical",
        "is_spiral_or_tidal_arm",
        "arc_detached_from_fg",
        "is_ring_or_companion_impostor",
        "lensing_geometry_plausibility",
        "lens_authenticity_score",
    ]
    fus_names = list(PHYS_NAMES) + vlm_names
    fus_signs = list(PHYS_SIGNS_Q) + list(VLM_MONO_Q)

    print("=== Train expert_score Distribution by Official Grade ===")
    for idx, g in INT_TO_ABC.items():
        vals = s_tr[y_tr == idx]
        print(f"  Grade {g} (n={len(vals):3d}): min={vals.min():.3f}, med={np.median(vals):.3f}, max={vals.max():.3f}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    all_res: dict[str, dict] = {}

    def _record(regime: str, name: str, oof_pred: np.ndarray, te_pred: np.ndarray, oof_score: np.ndarray, te_score: np.ndarray):
        cv_m = eval_3class(y_tr, oof_pred, oof_score, mod_tr)
        te_m = eval_3class(y_te, te_pred, te_score, mod_te)
        cv_m["spearman_expert_score"] = round(float(spearmanr(s_tr, oof_score).statistic), 3)
        te_m["spearman_expert_score"] = round(float(spearmanr(s_te, te_score).statistic), 3)
        all_res[f"{regime}::{name}"] = {"regime": regime, "model": name, "train_cv": cv_m, "test": te_m}

    # =========================================================================
    # REGIME 1: DISCRETE A/B/C SUPERVISION ONLY
    # =========================================================================
    for tag, Xtr, Xte, fnames, signs in [
        ("38Phys", X_tr_p, X_te_p, PHYS_NAMES, PHYS_SIGNS_Q),
        ("44Fusion", X_tr_f, X_te_f, fus_names, fus_signs),
    ]:
        # 1A. Ordinal Monotone GAM
        oof_gb, oof_pa = np.zeros(len(y_tr)), np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            gb = MonotoneBinaryGAM(signs, n_knots=3, l2=4.0).fit(Xtr[tr_i], (y_tr[tr_i] >= 1).astype(int))
            ga = MonotoneBinaryGAM(signs, n_knots=3, l2=4.0).fit(Xtr[tr_i], (y_tr[tr_i] == 2).astype(int))
            oof_gb[va_i], oof_pa[va_i] = gb.predict_proba_pos(Xtr[va_i]), ga.predict_proba_pos(Xtr[va_i])
        tb, ta = _tune_ordinal_thresholds(oof_gb, oof_pa, y_tr)
        gb_f = MonotoneBinaryGAM(signs, n_knots=3, l2=4.0).fit(Xtr, (y_tr >= 1).astype(int))
        ga_f = MonotoneBinaryGAM(signs, n_knots=3, l2=4.0).fit(Xtr, (y_tr == 2).astype(int))
        te_gb, te_pa = gb_f.predict_proba_pos(Xte), ga_f.predict_proba_pos(Xte)
        _record("R1_Discrete_ABC", f"Ordinal_Monotone_GAM_{tag}", _apply_ordinal(oof_gb, oof_pa, tb, ta), _apply_ordinal(te_gb, te_pa, tb, ta), oof_pa, te_pa)

        # 1B. Ordinal Monotone EBM
        oof_gb, oof_pa = np.zeros(len(y_tr)), np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            eb = ExplainableBoostingClassifier(feature_names=fnames, monotone_constraints=signs, interactions=0, max_bins=32, max_rounds=1000, learning_rate=0.015, min_samples_leaf=6, random_state=seed).fit(Xtr[tr_i], (y_tr[tr_i] >= 1).astype(int))
            ea = ExplainableBoostingClassifier(feature_names=fnames, monotone_constraints=signs, interactions=0, max_bins=32, max_rounds=1000, learning_rate=0.015, min_samples_leaf=6, random_state=seed).fit(Xtr[tr_i], (y_tr[tr_i] == 2).astype(int))
            oof_gb[va_i], oof_pa[va_i] = eb.predict_proba(Xtr[va_i])[:, 1], ea.predict_proba(Xtr[va_i])[:, 1]
        tb, ta = _tune_ordinal_thresholds(oof_gb, oof_pa, y_tr)
        eb_f = ExplainableBoostingClassifier(feature_names=fnames, monotone_constraints=signs, interactions=0, max_bins=32, max_rounds=1000, learning_rate=0.015, min_samples_leaf=6, random_state=seed).fit(Xtr, (y_tr >= 1).astype(int))
        ea_f = ExplainableBoostingClassifier(feature_names=fnames, monotone_constraints=signs, interactions=0, max_bins=32, max_rounds=1000, learning_rate=0.015, min_samples_leaf=6, random_state=seed).fit(Xtr, (y_tr == 2).astype(int))
        te_gb, te_pa = eb_f.predict_proba(Xte)[:, 1], ea_f.predict_proba(Xte)[:, 1]
        _record("R1_Discrete_ABC", f"Ordinal_Monotone_EBM_{tag}", _apply_ordinal(oof_gb, oof_pa, tb, ta), _apply_ordinal(te_gb, te_pa, tb, ta), oof_pa, te_pa)

        # 1C. Direct 3-Class CatBoost (SqrtBalanced)
        oof_p3 = np.zeros((len(y_tr), 3))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            cb = CatBoostClassifier(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0).fit(Xtr[tr_i], y_tr[tr_i])
            oof_p3[va_i] = cb.predict_proba(Xtr[va_i])
        cb_f = CatBoostClassifier(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, auto_class_weights="SqrtBalanced", random_seed=seed, verbose=0).fit(Xtr, y_tr)
        te_p3 = cb_f.predict_proba(Xte)
        # Expected ordinal score E[y] = 0*P(C) + 1*P(B) + 2*P(A) for ranking metric
        _record("R1_Discrete_ABC", f"Direct_3Class_CatBoost_{tag}", np.argmax(oof_p3, axis=1), np.argmax(te_p3, axis=1), oof_p3[:, 1] + 2.0 * oof_p3[:, 2], te_p3[:, 1] + 2.0 * te_p3[:, 2])

    # =========================================================================
    # REGIME 2: CONTINUOUS expert_score SOFT-LABEL SUPERVISION
    # =========================================================================
    exported_models = {}
    for tag, Xtr, Xte, fnames, signs in [
        ("38Phys", X_tr_p, X_te_p, list(PHYS_NAMES), list(PHYS_SIGNS_Q)),
        ("44Fusion", X_tr_f, X_te_f, fus_names, fus_signs),
    ]:
        # 2A. Monotone Continuous GAM Regressor
        oof_s = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            mg = MonotoneContinuousGAM(signs, n_knots=3, l2=6.0).fit(Xtr[tr_i], s_tr[tr_i])
            oof_s[va_i] = mg.predict(Xtr[va_i])
        t_cb, t_ba = _tune_continuous_thresholds(oof_s, y_tr)
        mg_f = MonotoneContinuousGAM(signs, n_knots=3, l2=6.0).fit(Xtr, s_tr)
        te_s = mg_f.predict(Xte)
        _record("R2_SoftLabel_Score", f"Monotone_GAM_Reg_{tag}", _apply_thresholds(oof_s, t_cb, t_ba), _apply_thresholds(te_s, t_cb, t_ba), oof_s, te_s)
        exported_models[tag] = mg_f.to_dict(fnames, t_cb, t_ba)

        # 2B. Monotone EBM Regressor
        oof_s = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            er = ExplainableBoostingRegressor(feature_names=fnames, monotone_constraints=signs, interactions=0, max_bins=32, max_rounds=1000, learning_rate=0.015, min_samples_leaf=6, random_state=seed).fit(Xtr[tr_i], s_tr[tr_i])
            oof_s[va_i] = er.predict(Xtr[va_i])
        t_cb, t_ba = _tune_continuous_thresholds(oof_s, y_tr)
        er_f = ExplainableBoostingRegressor(feature_names=fnames, monotone_constraints=signs, interactions=0, max_bins=32, max_rounds=1000, learning_rate=0.015, min_samples_leaf=6, random_state=seed).fit(Xtr, s_tr)
        te_s = er_f.predict(Xte)
        _record("R2_SoftLabel_Score", f"Monotone_EBM_Reg_{tag}", _apply_thresholds(oof_s, t_cb, t_ba), _apply_thresholds(te_s, t_cb, t_ba), oof_s, te_s)
        terms = []
        for j, fn in enumerate(fnames):
            cuts = er_f.bins_[j][0].tolist()
            scores = er_f.term_scores_[j][1 : len(cuts) + 2].tolist()
            terms.append({"feature": fn, "cuts": cuts, "scores": scores})
        exported_models[f"ebm_{tag}"] = {
            "intercept": float(er_f.intercept_),
            "thresholds": {"c_to_b": float(t_cb), "b_to_a": float(t_ba)},
            "terms": terms,
        }

        # 2C. Monotone CatBoost Regressor
        oof_s = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            cr = CatBoostRegressor(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, monotone_constraints=signs, random_seed=seed, verbose=0).fit(Xtr[tr_i], s_tr[tr_i])
            oof_s[va_i] = cr.predict(Xtr[va_i])
        t_cb, t_ba = _tune_continuous_thresholds(oof_s, y_tr)
        cr_f = CatBoostRegressor(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, monotone_constraints=signs, random_seed=seed, verbose=0).fit(Xtr, s_tr)
        te_s = cr_f.predict(Xte)
        _record("R2_SoftLabel_Score", f"Monotone_CatBoost_Reg_{tag}", _apply_thresholds(oof_s, t_cb, t_ba), _apply_thresholds(te_s, t_cb, t_ba), oof_s, te_s)

        # 2D. Unconstrained CatBoost Regressor
        oof_s = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(Xtr, y_tr):
            cru = CatBoostRegressor(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=seed, verbose=0).fit(Xtr[tr_i], s_tr[tr_i])
            oof_s[va_i] = cru.predict(Xtr[va_i])
        t_cb, t_ba = _tune_continuous_thresholds(oof_s, y_tr)
        cru_f = CatBoostRegressor(iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=seed, verbose=0).fit(Xtr, s_tr)
        te_s = cru_f.predict(Xte)
        _record("R2_SoftLabel_Score", f"Unconstrained_CatBoost_Reg_{tag}", _apply_thresholds(oof_s, t_cb, t_ba), _apply_thresholds(te_s, t_cb, t_ba), oof_s, te_s)

    # Save results + production lightweight GAM weights
    out_dir = Path("outputs/zenodo_dual_supervision")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dual_supervision_results.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")

    prod_model_path = Path("src/sl_vision/models/zenodo_gam_v1.json")
    prod_model_path.parent.mkdir(parents=True, exist_ok=True)
    prod_model_path.write_text(json.dumps(exported_models, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== REGIME 1 (DISCRETE A/B/C) vs REGIME 2 (SOFT-LABEL expert_score) ON FROZEN TEST (n=92) ===")
    print(f"{'Regime':<18} | {'Model':<32} | {'CV 3Acc':>7} | {'Te 3Acc':>7} | {'A-AUC':>5} | {'Spearm':>6} | {'A-F1':>5} | {'B-F1':>5} | {'Acc(S)':>6} | {'Acc(U)':>6}")
    print("-" * 122)
    for k, r in all_res.items():
        cv, te = r["train_cv"], r["test"]
        print(f"{r['regime']:<18} | {r['model']:<32} | {cv['acc_3class']:7.3f} | {te['acc_3class']:7.3f} | "
              f"{te['roc_auc_A_vs_BC']:5.3f} | {te['spearman_expert_score']:+6.3f} | {te['per_class_f1']['A']:5.3f} | "
              f"{te['per_class_f1']['B']:5.3f} | {te['acc_on_modeling_success']:6.3f} | {te['acc_on_modeling_unsuccess']:6.3f}")


if __name__ == "__main__":
    main()
