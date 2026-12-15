"""Zero-leakage benchmark comparing v5 Zero-Training 4-Gate Rules vs. ML Graders trained on v5 physical features.

Also computes the v5-internal ablation: Single-Path (`main` branch only) vs. Full `SL-Graph Lite`
across both Train (368) and Frozen Test (92).

Strict SPEC-001 isolation:
  - All imputers, scalers, model weights, and probability/score thresholds are fitted ONLY on
    Train v5 (5-fold Stratified CV for OOF selection/calibration).
  - Frozen Test v5 (N=92) is evaluated once blindly.
"""
from __future__ import annotations

from collections import Counter
import csv
import glob
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier, CatBoostRegressor
from interpret.glassbox import ExplainableBoostingClassifier

warnings.filterwarnings("ignore")

ABC_TO_INT = {"C": 0, "B": 1, "A": 2}
INT_TO_ABC = {0: "C", 1: "B", 2: "A"}

TRAIN_DIR = Path("outputs/full_train_zenodo_v12_rule_v5")
TEST_DIR = Path("outputs/full_test_zenodo_v12_rule_v5")
ZENODO_CSV = Path("/Users/auhuf/code/sl-agent/data/q1_discovery_engine_lens_catalog.csv")
OUT_JSON = Path("outputs/v5_ml_grading_benchmark.json")


def _to_float(v) -> float:
    if v is None:
        return np.nan
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


def load_v5_split(split_dir: Path, zenodo: dict[str, dict]) -> dict:
    records = []
    for rp in sorted(glob.glob(str(split_dir / "*" / "result.json"))):
        d = json.loads(Path(rp).read_text(encoding="utf-8"))
        sid = d["sample_id"]
        if sid not in zenodo:
            continue
        z = zenodo[sid]
        gf = dict(d.get("grading", {}).get("features", {}) or {})
        mge = dict(d.get("mge_audit", {}) or {})
        ev = dict(d.get("best_evaluation", {}) or {})
        sc = dict(d.get("grading", {}).get("scorecard", {}) or {})

        # Pure deterministic physical features (strictly excluding VLM outlining_eval_score)
        phys = {}
        for k, v in gf.items():
            if k == "outlining_eval_score":
                continue
            phys[k] = _to_float(v)
        for mk in ("mge_arc_snr", "mge_ci_peak_snr", "mge_ci_integrated_snr", "mge_dipole_score", "mge_total_snr", "fg_reff_arcsec", "fg_q"):
            if mk in mge:
                phys[f"mge_{mk}"] = _to_float(mge[mk])
        phys["scorecard_total"] = _to_float(sc.get("scorecard_total"))

        # Optional VLM outlining quality sub-scores
        vlm_eval = {
            "eval_foreground": _to_float(ev.get("foreground_score")),
            "eval_arc_recall": _to_float(ev.get("arc_recall_score")),
            "eval_fp_control": _to_float(ev.get("false_positive_score")),
            "eval_boundary": _to_float(ev.get("boundary_and_label_score")),
            "eval_overall": _to_float(ev.get("overall_score")),
        }

        records.append({
            "sample_id": sid,
            "gt_grade": z["grade"],
            "y_abc": ABC_TO_INT[z["grade"]],
            "expert_score": float(z["expert_score"]),
            "rule_pred": ABC_TO_INT[d["grading"]["pred_grade"]],
            "scorecard_total": float(sc.get("scorecard_total") or 0.0),
            "phys": phys,
            "vlm_eval": vlm_eval,
        })
    return records


def compute_v5_internal_ablation(split_dir: Path) -> dict:
    """Compare Single-Path (`main` best node) vs. Full `SL-Graph Lite` (winning node) within v5."""
    keys = ["overall_score", "foreground_score", "arc_recall_score", "false_positive_score", "boundary_and_label_score"]
    main_vals = {k: [] for k in keys}
    win_vals = {k: [] for k in keys}
    n_non_main_won = 0
    n_total = 0

    for tp in sorted(glob.glob(str(split_dir / "*" / "tree.json"))):
        rp = Path(tp).parent / "result.json"
        if not rp.exists():
            continue
        t = json.loads(Path(tp).read_text(encoding="utf-8"))
        nodes = t.get("nodes", [])
        if not nodes:
            continue
        main_nodes = [n for n in nodes if n.get("branch_id") == "main" and n.get("overall_score") is not None]
        win_id = t.get("winner_node_id")
        win_node = next((n for n in nodes if n.get("node_id") == win_id), None)
        if not main_nodes or not win_node:
            continue
        main_best = max(main_nodes, key=lambda n: float(n.get("overall_score") or -1.0))
        n_total += 1
        if win_node.get("branch_id") != "main":
            n_non_main_won += 1
        for k in keys:
            if main_best.get(k) is not None and win_node.get(k) is not None:
                main_vals[k].append(float(main_best[k]))
                win_vals[k].append(float(win_node[k]))

    out = {"n": n_total, "non_main_wins": n_non_main_won, "non_main_win_rate": round(n_non_main_won / max(n_total, 1), 3)}
    for k in keys:
        m = float(np.mean(main_vals[k]))
        w = float(np.mean(win_vals[k]))
        out[k] = {"main_only": round(m, 3), "sl_graph_lite": round(w, 3), "delta": round(w - m, 3)}
    return out


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, score_a: np.ndarray | None = None, y_exp: np.ndarray | None = None) -> dict:
    cm = Counter(zip(y_true.tolist(), y_pred.tolist()))
    acc = float(np.mean(y_true == y_pred))
    prec, rec, f1 = {}, {}, {}
    for idx, name in INT_TO_ABC.items():
        tp = cm[(idx, idx)]
        fp = sum(cm[(t, idx)] for t in range(3) if t != idx)
        fn = sum(cm[(idx, p)] for p in range(3) if p != idx)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        prec[name] = round(pr, 3)
        rec[name] = round(rc, 3)
        f1[name] = round(2 * pr * rc / max(pr + rc, 1e-8), 3)
    ac_flips = cm[(2, 0)] + cm[(0, 2)]
    out = {
        "n": int(len(y_true)),
        "accuracy": round(acc, 3),
        "macro_f1": round(float(np.mean(list(f1.values()))), 3),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "catastrophic_A_C_flips": int(ac_flips),
        "confusion_matrix": {
            INT_TO_ABC[t]: {INT_TO_ABC[p]: int(cm[(t, p)]) for p in (2, 1, 0)}
            for t in (2, 1, 0)
        },
    }
    if score_a is not None:
        out["roc_auc_A_vs_BC"] = round(float(roc_auc_score((y_true == 2).astype(int), score_a)), 3)
        if y_exp is not None:
            rho, _ = spearmanr(score_a, y_exp)
            r_p, _ = pearsonr(score_a, y_exp)
            out["spearman_rho"] = round(float(rho), 3)
            out["pearson_r"] = round(float(r_p), 3)
    return out


def tune_two_thresholds_oof(scores_oof: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Tune (t_C, t_A) on Train OOF continuous scores maximizing Acc + 0.25*MacroF1."""
    best_obj = -1.0
    best_pair = (1.1, 2.0)
    c_grid = np.percentile(scores_oof, np.linspace(1, 15, 15))
    a_grid = np.percentile(scores_oof, np.linspace(35, 75, 41))
    for tc in c_grid:
        for ta in a_grid:
            if ta <= tc:
                continue
            yp = np.where(scores_oof >= ta, 2, np.where(scores_oof <= tc, 0, 1))
            m = eval_metrics(y_true, yp)
            obj = m["accuracy"] + 0.25 * m["macro_f1"]
            if obj > best_obj:
                best_obj = obj
                best_pair = (float(tc), float(ta))
    return best_pair


def build_matrix(records: list[dict], feat_names: list[str], include_vlm: bool = False) -> np.ndarray:
    rows = []
    for r in records:
        src = dict(r["phys"])
        if include_vlm:
            src.update(r["vlm_eval"])
        rows.append([src.get(k, np.nan) for k in feat_names])
    return np.asarray(rows, dtype=np.float64)


def run_benchmark() -> None:
    with ZENODO_CSV.open("r", encoding="utf-8") as fh:
        zenodo = {r["id_str"]: r for r in csv.DictReader(fh)}

    tr_recs = load_v5_split(TRAIN_DIR, zenodo)
    te_recs = load_v5_split(TEST_DIR, zenodo)
    print(f"Loaded v5 matched records: Train={len(tr_recs)}, Frozen Test={len(te_recs)}")

    # 1. v5-internal ablation (Single-Path main vs Full SL-Graph Lite)
    ablation = {
        "train": compute_v5_internal_ablation(TRAIN_DIR),
        "test": compute_v5_internal_ablation(TEST_DIR),
    }
    print("\n=== v5-Internal Ablation: Main-Only vs Full SL-Graph Lite ===")
    for sp, ab in ablation.items():
        print(f"  {sp.upper()} (n={ab['n']}, non-main won={ab['non_main_wins']} [{ab['non_main_win_rate']*100:.1f}%]):")
        for k in ("overall_score", "foreground_score", "arc_recall_score", "false_positive_score", "boundary_and_label_score"):
            print(f"    {k:26s}: main={ab[k]['main_only']:.3f} -> sl-graph={ab[k]['sl_graph_lite']:.3f} ({ab[k]['delta']:+.3f})")

    # Feature names (pure physical, excluding >40% missing columns)
    all_phys_keys = sorted(tr_recs[0]["phys"].keys())
    X_tr_raw = build_matrix(tr_recs, all_phys_keys, include_vlm=False)
    valid_phys_keys = [k for i, k in enumerate(all_phys_keys) if np.mean(np.isnan(X_tr_raw[:, i])) < 0.40]
    vlm_keys = sorted(tr_recs[0]["vlm_eval"].keys())
    print(f"\nValid pure-physical features: {len(valid_phys_keys)} | VLM outlining features: {len(vlm_keys)}")

    y_tr = np.asarray([r["y_abc"] for r in tr_recs], dtype=np.int32)
    y_te = np.asarray([r["y_abc"] for r in te_recs], dtype=np.int32)
    e_tr = np.asarray([r["expert_score"] for r in tr_recs], dtype=np.float64)
    e_te = np.asarray([r["expert_score"] for r in te_recs], dtype=np.float64)
    rule_tr = np.asarray([r["rule_pred"] for r in tr_recs], dtype=np.int32)
    rule_te = np.asarray([r["rule_pred"] for r in te_recs], dtype=np.int32)
    sc_tr = np.asarray([r["scorecard_total"] for r in tr_recs], dtype=np.float64)
    sc_te = np.asarray([r["scorecard_total"] for r in te_recs], dtype=np.float64)

    results = {
        "n_train": len(tr_recs),
        "n_test": len(te_recs),
        "n_phys_features": len(valid_phys_keys),
        "phys_feature_names": valid_phys_keys,
        "v5_internal_ablation": ablation,
        "models": {},
    }

    # Baseline 0: Zero-Training 4-Gate Rules
    results["models"]["ZeroTrain_4Gate_Rules"] = {
        "feature_set": "v5_physical_rules",
        "train_oof": eval_metrics(y_tr, rule_tr, score_a=sc_tr, y_exp=e_tr),
        "test": eval_metrics(y_te, rule_te, score_a=sc_te, y_exp=e_te),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261209)

    for tag, feat_names, inc_vlm in [
        ("PhysOnly", valid_phys_keys, False),
        ("PhysPlusEval", valid_phys_keys + vlm_keys, True),
    ]:
        X_tr = build_matrix(tr_recs, feat_names, include_vlm=inc_vlm)
        X_te = build_matrix(te_recs, feat_names, include_vlm=inc_vlm)

        # (A) Regularized Logistic Regression (3-class)
        oof_p = np.zeros((len(y_tr), 3))
        for tr_i, va_i in skf.split(X_tr, y_tr):
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.2, max_iter=1000, random_state=42)),
            ])
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            oof_p[va_i] = pipe.predict_proba(X_tr[va_i])
        pipe_full = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.2, max_iter=1000, random_state=42)),
        ]).fit(X_tr, y_tr)
        te_p = pipe_full.predict_proba(X_te)
        results["models"][f"LogReg_3Class_{tag}"] = {
            "feature_set": tag,
            "train_oof": eval_metrics(y_tr, oof_p.argmax(1), score_a=oof_p[:, 2], y_exp=e_tr),
            "test": eval_metrics(y_te, te_p.argmax(1), score_a=te_p[:, 2], y_exp=e_te),
        }

        # (B) Random Forest (3-class)
        oof_p = np.zeros((len(y_tr), 3))
        for tr_i, va_i in skf.split(X_tr, y_tr):
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=4, random_state=42)),
            ])
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            oof_p[va_i] = pipe.predict_proba(X_tr[va_i])
        pipe_rf = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=4, random_state=42)),
        ]).fit(X_tr, y_tr)
        te_p = pipe_rf.predict_proba(X_te)
        results["models"][f"RandomForest_3Class_{tag}"] = {
            "feature_set": tag,
            "train_oof": eval_metrics(y_tr, oof_p.argmax(1), score_a=oof_p[:, 2], y_exp=e_tr),
            "test": eval_metrics(y_te, te_p.argmax(1), score_a=te_p[:, 2], y_exp=e_te),
        }

        # (C) CatBoost Classifier (3-class)
        oof_p = np.zeros((len(y_tr), 3))
        for tr_i, va_i in skf.split(X_tr, y_tr):
            cb = CatBoostClassifier(iterations=350, depth=4, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=42, verbose=0)
            cb.fit(X_tr[tr_i], y_tr[tr_i])
            oof_p[va_i] = cb.predict_proba(X_tr[va_i])
        cb_full = CatBoostClassifier(iterations=350, depth=4, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=42, verbose=0)
        cb_full.fit(X_tr, y_tr)
        te_p = cb_full.predict_proba(X_te)
        top_imp = sorted(zip(feat_names, cb_full.get_feature_importance().tolist()), key=lambda x: -x[1])[:12]
        results["models"][f"CatBoost_3Class_{tag}"] = {
            "feature_set": tag,
            "train_oof": eval_metrics(y_tr, oof_p.argmax(1), score_a=oof_p[:, 2], y_exp=e_tr),
            "test": eval_metrics(y_te, te_p.argmax(1), score_a=te_p[:, 2], y_exp=e_te),
            "top_features": [(k, round(v, 2)) for k, v in top_imp],
        }

        # (D) EBM Glassbox Classifier (3-class)
        oof_p = np.zeros((len(y_tr), 3))
        imp = SimpleImputer(strategy="median")
        X_tr_i = imp.fit_transform(X_tr)
        X_te_i = imp.transform(X_te)
        for tr_i, va_i in skf.split(X_tr_i, y_tr):
            ebm = ExplainableBoostingClassifier(interactions=0, max_bins=32, random_state=42)
            ebm.fit(X_tr_i[tr_i], y_tr[tr_i])
            oof_p[va_i] = ebm.predict_proba(X_tr_i[va_i])
        ebm_full = ExplainableBoostingClassifier(interactions=0, max_bins=32, random_state=42).fit(X_tr_i, y_tr)
        te_p = ebm_full.predict_proba(X_te_i)
        results["models"][f"EBM_Glassbox_{tag}"] = {
            "feature_set": tag,
            "train_oof": eval_metrics(y_tr, oof_p.argmax(1), score_a=oof_p[:, 2], y_exp=e_tr),
            "test": eval_metrics(y_te, te_p.argmax(1), score_a=te_p[:, 2], y_exp=e_te),
        }

        # (E) Continuous expert_score Regression -> OOF-calibrated A/B/C (CatBoost Regressor)
        oof_s = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(X_tr, y_tr):
            reg = CatBoostRegressor(iterations=350, depth=4, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=42, verbose=0)
            reg.fit(X_tr[tr_i], e_tr[tr_i])
            oof_s[va_i] = reg.predict(X_tr[va_i])
        tc, ta = tune_two_thresholds_oof(oof_s, y_tr)
        reg_full = CatBoostRegressor(iterations=350, depth=4, learning_rate=0.04, l2_leaf_reg=6.0, random_seed=42, verbose=0)
        reg_full.fit(X_tr, e_tr)
        te_s = reg_full.predict(X_te)
        oof_pred = np.where(oof_s >= ta, 2, np.where(oof_s <= tc, 0, 1))
        te_pred = np.where(te_s >= ta, 2, np.where(te_s <= tc, 0, 1))
        top_reg_imp = sorted(zip(feat_names, reg_full.get_feature_importance().tolist()), key=lambda x: -x[1])[:12]
        results["models"][f"CatBoost_ScoreReg_{tag}"] = {
            "feature_set": tag,
            "oof_thresholds": {"t_C": round(tc, 3), "t_A": round(ta, 3)},
            "train_oof": eval_metrics(y_tr, oof_pred, score_a=oof_s, y_exp=e_tr),
            "test": eval_metrics(y_te, te_pred, score_a=te_s, y_exp=e_te),
            "top_features": [(k, round(v, 2)) for k, v in top_reg_imp],
        }

        # (F) Ridge Regression on expert_score (ultra-simple linear baseline)
        oof_s = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(X_tr, y_tr):
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", Ridge(alpha=50.0)),
            ])
            pipe.fit(X_tr[tr_i], e_tr[tr_i])
            oof_s[va_i] = pipe.predict(X_tr[va_i])
        tc, ta = tune_two_thresholds_oof(oof_s, y_tr)
        pipe_r = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=50.0)),
        ]).fit(X_tr, e_tr)
        te_s = pipe_r.predict(X_te)
        oof_pred = np.where(oof_s >= ta, 2, np.where(oof_s <= tc, 0, 1))
        te_pred = np.where(te_s >= ta, 2, np.where(te_s <= tc, 0, 1))
        results["models"][f"Ridge_ScoreReg_{tag}"] = {
            "feature_set": tag,
            "oof_thresholds": {"t_C": round(tc, 3), "t_A": round(ta, 3)},
            "train_oof": eval_metrics(y_tr, oof_pred, score_a=oof_s, y_exp=e_tr),
            "test": eval_metrics(y_te, te_pred, score_a=te_s, y_exp=e_te),
        }

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ZERO-LEAKAGE GRADING BENCHMARK SUMMARY (Train OOF vs Frozen Test) ===")
    hdr = f"{'Model':30s} | {'Tr-Acc':>6s} {'Tr-MF1':>6s} {'Tr-AUC':>6s} | {'Te-Acc':>6s} {'Te-MF1':>6s} {'Te-AUC':>6s} {'Te-rho':>6s} | {'A-Pr/Rc':>11s} {'B-Pr/Rc':>11s} {'A<->C':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in results["models"].items():
        tr, te = m["train_oof"], m["test"]
        ap = f"{te['precision']['A']*100:4.1f}/{te['recall']['A']*100:4.1f}"
        bp = f"{te['precision']['B']*100:4.1f}/{te['recall']['B']*100:4.1f}"
        print(
            f"{name:30s} | {tr['accuracy']*100:5.1f}% {tr['macro_f1']:6.3f} {tr.get('roc_auc_A_vs_BC',0):6.3f} "
            f"| {te['accuracy']*100:5.1f}% {te['macro_f1']:6.3f} {te.get('roc_auc_A_vs_BC',0):6.3f} {te.get('spearman_rho',0):6.3f} "
            f"| {ap:>11s} {bp:>11s} {te['catastrophic_A_C_flips']:5d}"
        )

    print("\nTop 10 Physical Features (CatBoost_ScoreReg_PhysOnly):")
    for k, v in results["models"]["CatBoost_ScoreReg_PhysOnly"]["top_features"][:10]:
        print(f"  {k:32s}: {v:5.2f}")


if __name__ == "__main__":
    run_benchmark()
