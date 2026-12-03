"""Benchmark 3 modern non-neural ML models on 4-class (A/B/C/unsuccess) strong-lens grading:
  1. Dual-Head Monotone GAM (K: A/B/C vs unsuccess; Q: A vs B/C — sign-constrained piecewise linear ramps)
  2. Explainable Boosting Machine (EBM, InterpretML — glass-box GA2M, both 4-class & dual-head K+Q)
  3. CatBoost (shallow oblivious trees depth=3, both 4-class & dual-head monotone K+Q)

Strict zero-leakage protocol:
  - Fit & 5-fold CV ONLY on full_train_v10 (372 samples)
  - Freeze models & thresholds, evaluate ONCE on full_test_v10 (92 frozen samples)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any
import warnings
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

warnings.filterwarnings("ignore")

CLASSES = ("A", "B", "C", "unsuccess")
CLS_TO_INT = {"unsuccess": 0, "C": 1, "B": 2, "A": 3}
INT_TO_CLS = {0: "unsuccess", 1: "C", 2: "B", 3: "A"}

# 20 deterministic physical + PS image features and their physical monotone directions (+1 higher=more likely lens/A, -1 lower, 0 unconstrained)
FEATURE_SPEC: list[tuple[str, int]] = [
    ("max_angular_span_deg", +1),
    ("total_angular_span_deg", +1),
    ("has_arc_center_on_fg", +1),
    ("max_curvature_vs_line_ratio", +1),
    ("max_axis_ratio", +1),
    ("max_tangential_alignment", +1),
    ("has_counter_image_180", +1),
    ("n_quadrants", +1),
    ("max_color_dist_to_fg", +1),
    ("bluest_dmag_vis_h", -1),        # more negative = bluer = better
    ("max_blue_excess_snr", +1),
    ("n_matched_blue_images", +1),
    ("max_peak_snr", +1),
    ("max_diag_snr", +1),
    ("radial_sharpness_grad_p90", +1),
    ("annulus_res_p98_p50", +1),
    ("annulus_bex_p98_p50", +1),
    ("annulus_bex_skewness", +1),
    ("fg_companion_frac", -1),
    ("min_fg_overlap", -1),
]
FEAT_NAMES = [k for k, _ in FEATURE_SPEC]
MONO_SIGNS = [s for _, s in FEATURE_SPEC]


def load_split_dataset(split_dir: Path, manifest_records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X_list, y_list, ids = [], [], []
    for rec in manifest_records:
        cat = rec["category"]
        sid = rec["sample_id"]
        rf = split_dir / f"{cat}_{sid}" / "result.json"
        if not rf.exists():
            continue
        d = json.loads(rf.read_text(encoding="utf-8"))
        if "error" in d or "grading" not in d:
            continue
        f = d["grading"]["features"]
        row = [float(f.get(k, 0.0) or 0.0) for k in FEAT_NAMES]
        X_list.append(row)
        y_list.append(CLS_TO_INT[cat])
        ids.append(f"{cat}_{sid}")
    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.int32), ids


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class MonotoneBinaryGAM:
    """Sign-constrained piecewise-linear (ramp/hinge) binary logistic GAM with L2 regularization."""

    def __init__(self, signs: list[int], n_knots: int = 3, l2: float = 2.0):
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
            if len(edges) < 2:
                continue
            for left, right in zip(edges[:-1], edges[1:]):
                span = max(float(right - left), 1e-6)
                ramp = np.clip((xj - left) / span, 0.0, 1.0)
                cols.append(ramp)
                if fit:
                    self.col_signs_.append(self.signs[j])
        return np.column_stack(cols)

    def fit(self, X: np.ndarray, y_bin: np.ndarray) -> "MonotoneBinaryGAM":
        B = self._build_basis(X, fit=True)
        n, m = B.shape
        # Balanced sample weights
        pos = max(int((y_bin == 1).sum()), 1)
        neg = max(int((y_bin == 0).sum()), 1)
        sw = np.where(y_bin == 1, n / (2.0 * pos), n / (2.0 * neg))

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            z = B @ w + b
            p = _sigmoid(z)
            # Weighted binary cross-entropy + L2
            eps = 1e-12
            bce = -np.mean(sw * (y_bin * np.log(p + eps) + (1.0 - y_bin) * np.log(1.0 - p + eps)))
            reg = 0.5 * self.l2 * float(np.sum(w ** 2)) / n
            diff = (sw * (p - y_bin)) / n
            gw = B.T @ diff + (self.l2 / n) * w
            gb = float(np.sum(diff))
            return float(bce + reg), np.r_[gw, gb]

        bounds = []
        for s in self.col_signs_:
            if s > 0:
                bounds.append((0.0, None))
            elif s < 0:
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))
        bounds.append((None, None))  # intercept

        res = minimize(loss_and_grad, np.zeros(m + 1), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        self.w_ = res.x[:-1]
        self.b_ = float(res.x[-1])
        return self

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        B = self._build_basis(X, fit=False)
        return _sigmoid(B @ self.w_ + self.b_)


def _dual_head_predict(p_k: np.ndarray, p_q: np.ndarray, k_thr: float, q_thr: float, c_margin: float = 0.06) -> np.ndarray:
    """Nested dual-head decision: K < k_thr -> unsuccess (0); K < k_thr+c_margin -> C (1); Q >= q_thr -> A (3); else B (2)."""
    yp = np.full(len(p_k), 2, dtype=np.int32)
    yp[p_k < k_thr] = 0
    yp[(p_k >= k_thr) & (p_k < k_thr + c_margin) & (p_q < 0.35)] = 1
    yp[(p_k >= k_thr) & (p_q >= q_thr)] = 3
    return yp


def _tune_dual_thresholds(p_k: np.ndarray, p_q: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best = (-1.0, 0.5, 0.5)
    for kt in np.linspace(0.35, 0.65, 13):
        for qt in np.linspace(0.35, 0.65, 13):
            yp = _dual_head_predict(p_k, p_q, float(kt), float(qt))
            acc = float(np.mean(yp == y))
            # Binary accepted-vs-unsuccess F1 + 4-class accuracy + low A<->unsuccess flip
            tp_u = int(((y == 0) & (yp == 0)).sum())
            fp_u = int(((y > 0) & (yp == 0)).sum())
            fn_u = int(((y == 0) & (yp > 0)).sum())
            f1_u = 2 * tp_u / max(2 * tp_u + fp_u + fn_u, 1)
            flips = int(((y == 3) & (yp == 0)).sum() + ((y == 0) & (yp == 3)).sum())
            obj = acc + 0.35 * f1_u - 0.004 * flips
            if obj > best[0]:
                best = (obj, float(kt), float(qt))
    return best[1], best[2]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, p_accept: np.ndarray | None = None) -> dict[str, Any]:
    cm = Counter(zip(y_true.tolist(), y_pred.tolist()))
    acc = float(np.mean(y_true == y_pred))
    f1s = {}
    for idx, name in INT_TO_CLS.items():
        tp = cm[(idx, idx)]
        fp = sum(cm[(t, idx)] for t in range(4) if t != idx)
        fn = sum(cm[(idx, p)] for p in range(4) if p != idx)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1s[name] = round(2 * pr * rc / max(pr + rc, 1e-8), 3)

    # Binary Accepted (A/B/C) vs Unsuccess
    yt_acc = (y_true > 0).astype(int)
    yp_acc = (y_pred > 0).astype(int)
    bin_acc = float(np.mean(yt_acc == yp_acc))
    tp_u = int(((y_true == 0) & (y_pred == 0)).sum())
    fp_u = int(((y_true > 0) & (y_pred == 0)).sum())
    fn_u = int(((y_true == 0) & (y_pred > 0)).sum())
    u_prec = tp_u / max(tp_u + fp_u, 1)
    u_rec = tp_u / max(tp_u + fn_u, 1)
    u_f1 = 2 * u_prec * u_rec / max(u_prec + u_rec, 1e-8)
    auc_accept = round(float(roc_auc_score(yt_acc, p_accept)), 3) if p_accept is not None and len(set(yt_acc)) == 2 else None
    catastrophic_a_u = cm[(3, 0)] + cm[(0, 3)]

    return {
        "n": int(len(y_true)),
        "acc_4class": round(acc, 3),
        "macro_f1_4class": round(float(np.mean(list(f1s.values()))), 3),
        "per_class_f1": f1s,
        "binary_lens_vs_unsuccess_acc": round(bin_acc, 3),
        "unsuccess_precision": round(u_prec, 3),
        "unsuccess_recall": round(u_rec, 3),
        "unsuccess_f1": round(u_f1, 3),
        "roc_auc_lens_vs_unsuccess": auc_accept,
        "catastrophic_A_vs_unsuccess_flips": int(catastrophic_a_u),
        "confusion_matrix": {
            INT_TO_CLS[t]: {INT_TO_CLS[p]: cm[(t, p)] for p in (3, 2, 1, 0)}
            for t in (3, 2, 1, 0)
        },
    }


def run_benchmark() -> dict[str, Any]:
    manifest = json.loads(Path("data_splits/full_splits_4class.json").read_text(encoding="utf-8"))
    X_tr, y_tr, _ = load_split_dataset(Path("outputs/full_train_v10"), manifest["train"])
    X_te, y_te, _ = load_split_dataset(Path("outputs/full_test_v10"), manifest["test"])
    print(f"Loaded 4-class datasets: Train={len(y_tr)} {Counter(INT_TO_CLS[i] for i in y_tr)} | "
          f"Test={len(y_te)} {Counter(INT_TO_CLS[i] for i in y_te)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261203)
    results: dict[str, Any] = {}

    # === 1. Dual-Head Monotone GAM (K: A/B/C vs unsuccess, Q: A vs B/C) ===
    oof_pk, oof_pq = np.zeros(len(y_tr)), np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        gk = MonotoneBinaryGAM(MONO_SIGNS, n_knots=3, l2=3.0).fit(X_tr[tr_i], (y_tr[tr_i] > 0).astype(int))
        acc_m = y_tr[tr_i] > 0
        gq = MonotoneBinaryGAM(MONO_SIGNS, n_knots=3, l2=3.0).fit(X_tr[tr_i][acc_m], (y_tr[tr_i][acc_m] == 3).astype(int))
        oof_pk[va_i] = gk.predict_proba_pos(X_tr[va_i])
        oof_pq[va_i] = gq.predict_proba_pos(X_tr[va_i])
    kt_gam, qt_gam = _tune_dual_thresholds(oof_pk, oof_pq, y_tr)
    cv_gam = evaluate_predictions(y_tr, _dual_head_predict(oof_pk, oof_pq, kt_gam, qt_gam), oof_pk)

    gk_full = MonotoneBinaryGAM(MONO_SIGNS, n_knots=3, l2=3.0).fit(X_tr, (y_tr > 0).astype(int))
    gq_full = MonotoneBinaryGAM(MONO_SIGNS, n_knots=3, l2=3.0).fit(X_tr[y_tr > 0], (y_tr[y_tr > 0] == 3).astype(int))
    te_pk_gam, te_pq_gam = gk_full.predict_proba_pos(X_te), gq_full.predict_proba_pos(X_te)
    te_gam = evaluate_predictions(y_te, _dual_head_predict(te_pk_gam, te_pq_gam, kt_gam, qt_gam), te_pk_gam)
    results["1_DualHead_Monotone_GAM"] = {"thresholds": {"K": kt_gam, "Q": qt_gam}, "train_5fold_cv": cv_gam, "frozen_test": te_gam}

    # === 2. Dual-Head Monotone EBM (InterpretML GA2M) ===
    oof_pk, oof_pq = np.zeros(len(y_tr)), np.zeros(len(y_tr))
    ebm_kwargs = dict(
        feature_names=FEAT_NAMES,
        monotone_constraints=MONO_SIGNS,
        interactions=0,  # strict monotone additive glass-box
        max_bins=32,
        outer_bags=8,
        learning_rate=0.02,
        max_rounds=800,
        random_state=20261203,
    )
    for tr_i, va_i in skf.split(X_tr, y_tr):
        ek = ExplainableBoostingClassifier(**ebm_kwargs).fit(X_tr[tr_i], (y_tr[tr_i] > 0).astype(int))
        acc_m = y_tr[tr_i] > 0
        eq = ExplainableBoostingClassifier(**ebm_kwargs).fit(X_tr[tr_i][acc_m], (y_tr[tr_i][acc_m] == 3).astype(int))
        oof_pk[va_i] = ek.predict_proba(X_tr[va_i])[:, 1]
        oof_pq[va_i] = eq.predict_proba(X_tr[va_i])[:, 1]
    kt_ebm, qt_ebm = _tune_dual_thresholds(oof_pk, oof_pq, y_tr)
    cv_ebm = evaluate_predictions(y_tr, _dual_head_predict(oof_pk, oof_pq, kt_ebm, qt_ebm), oof_pk)

    ek_full = ExplainableBoostingClassifier(**ebm_kwargs).fit(X_tr, (y_tr > 0).astype(int))
    eq_full = ExplainableBoostingClassifier(**ebm_kwargs).fit(X_tr[y_tr > 0], (y_tr[y_tr > 0] == 3).astype(int))
    te_pk_ebm, te_pq_ebm = ek_full.predict_proba(X_te)[:, 1], eq_full.predict_proba(X_te)[:, 1]
    te_ebm = evaluate_predictions(y_te, _dual_head_predict(te_pk_ebm, te_pq_ebm, kt_ebm, qt_ebm), te_pk_ebm)
    results["2_DualHead_Monotone_EBM"] = {"thresholds": {"K": kt_ebm, "Q": qt_ebm}, "train_5fold_cv": cv_ebm, "frozen_test": te_ebm}

    # === 3. Dual-Head Monotone CatBoost (depth=3, L2 regularized) ===
    oof_pk, oof_pq = np.zeros(len(y_tr)), np.zeros(len(y_tr))
    cb_kwargs = dict(
        iterations=260,
        depth=3,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        monotone_constraints=MONO_SIGNS,
        auto_class_weights="SqrtBalanced",
        random_seed=20261203,
        verbose=False,
    )
    for tr_i, va_i in skf.split(X_tr, y_tr):
        ck = CatBoostClassifier(**cb_kwargs).fit(X_tr[tr_i], (y_tr[tr_i] > 0).astype(int))
        acc_m = y_tr[tr_i] > 0
        cq = CatBoostClassifier(**cb_kwargs).fit(X_tr[tr_i][acc_m], (y_tr[tr_i][acc_m] == 3).astype(int))
        oof_pk[va_i] = ck.predict_proba(X_tr[va_i])[:, 1]
        oof_pq[va_i] = cq.predict_proba(X_tr[va_i])[:, 1]
    kt_cb, qt_cb = _tune_dual_thresholds(oof_pk, oof_pq, y_tr)
    cv_cb = evaluate_predictions(y_tr, _dual_head_predict(oof_pk, oof_pq, kt_cb, qt_cb), oof_pk)

    ck_full = CatBoostClassifier(**cb_kwargs).fit(X_tr, (y_tr > 0).astype(int))
    cq_full = CatBoostClassifier(**cb_kwargs).fit(X_tr[y_tr > 0], (y_tr[y_tr > 0] == 3).astype(int))
    te_pk_cb, te_pq_cb = ck_full.predict_proba(X_te)[:, 1], cq_full.predict_proba(X_te)[:, 1]
    te_cb = evaluate_predictions(y_te, _dual_head_predict(te_pk_cb, te_pq_cb, kt_cb, qt_cb), te_pk_cb)
    results["3_DualHead_Monotone_CatBoost"] = {"thresholds": {"K": kt_cb, "Q": qt_cb}, "train_5fold_cv": cv_cb, "frozen_test": te_cb}

    # === 4. Unconstrained Shallow CatBoost (4-class reference ceiling) ===
    oof_p4 = np.zeros((len(y_tr), 4))
    cb4_kwargs = dict(
        iterations=260,
        depth=3,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        loss_function="MultiClass",
        auto_class_weights="SqrtBalanced",
        random_seed=20261203,
        verbose=False,
    )
    for tr_i, va_i in skf.split(X_tr, y_tr):
        m4 = CatBoostClassifier(**cb4_kwargs).fit(X_tr[tr_i], y_tr[tr_i])
        oof_p4[va_i] = m4.predict_proba(X_tr[va_i])
    cv_cb4 = evaluate_predictions(y_tr, np.argmax(oof_p4, axis=1), 1.0 - oof_p4[:, 0])

    m4_full = CatBoostClassifier(**cb4_kwargs).fit(X_tr, y_tr)
    te_p4 = m4_full.predict_proba(X_te)
    te_cb4 = evaluate_predictions(y_te, np.argmax(te_p4, axis=1), 1.0 - te_p4[:, 0])
    results["4_Direct_4Class_CatBoost"] = {"train_5fold_cv": cv_cb4, "frozen_test": te_cb4}

    out_dir = Path("outputs/benchmark_4class_graders")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 4-Class (A / B / C / unsuccess) Non-Neural Grader Benchmark",
        "",
        f"- **Train**: {len(y_tr)} samples | **Frozen Test**: {len(y_te)} samples (20 deterministic physical+PS features from full `v10` LLM-refined outlines)",
        "",
        "## Side-by-Side Comparison",
        "| Model | Train CV 4-Acc | Test 4-Acc | Test Macro-F1 | Test Lens-vs-Unsuccess Acc | Test ROC-AUC | Test Unsuccess F1 | Test A F1 | A↔Unsuccess Flips |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        cv, te = r["train_5fold_cv"], r["frozen_test"]
        lines.append(
            f"| `{name}` | {cv['acc_4class']:.3f} | **{te['acc_4class']:.3f}** | {te['macro_f1_4class']:.3f} | "
            f"**{te['binary_lens_vs_unsuccess_acc']:.3f}** | **{te['roc_auc_lens_vs_unsuccess']}** | "
            f"{te['unsuccess_f1']:.3f} | {te['per_class_f1']['A']:.3f} | {te['catastrophic_A_vs_unsuccess_flips']} |"
        )
    for name, r in results.items():
        te = r["frozen_test"]
        lines += ["", f"### Frozen Test Confusion Matrix: `{name}`", "| True \\ Pred | A | B | C | unsuccess |", "|---|---:|---:|---:|---:|"]
        for t in ("A", "B", "C", "unsuccess"):
            c = te["confusion_matrix"][t]
            lines.append(f"| **{t}** | {c['A']} | {c['B']} | {c['C']} | {c['unsuccess']} |")
    (out_dir / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:14]))
    return results


if __name__ == "__main__":
    run_benchmark()
