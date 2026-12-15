"""WP-012 Final: Multi-Scale Gray-Zone VLM Cascade (Exp A+ 38-feat + v1 14" Full-View + v6_zoom 6" Core-Zoom).

Runs v6_zoom ONLY on the ~45% Gray-Zone samples (P_phys in [0.30, 0.70]) with resumable JSONL checkpointing,
then fits the multi-scale VLM calibrator & operating points STRICTLY on 368 Train OOF and evaluates ONCE on 92 frozen Test.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import time
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_4class_graders import evaluate_predictions
from run_exp_a_physics import run_suite
from run_exp_bc_fusion import load_vlm_matrix
from run_wp012_iter1 import (
    PHYS_NAMES,
    PHYS_SIGNS_K,
    PHYS_SIGNS_Q,
    _cascade_4class_probs,
    _predict_with_u_threshold,
    _tune_operating_points,
    load_phys_matrices,
)
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.vlm_veto import VLMRedFlagScorer
from test_zoomed_vlm_dev import render_6arcsec_zoom_panel

warnings.filterwarnings("ignore")


def _load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "key" in rec and "error" not in rec:
                out[rec["key"]] = rec
        except Exception:
            pass
    return out


def run_zoom_on_keys(
    split_name: str,
    target_keys: list[str],
    split_feats: dict[str, dict],
    panel_root: Path,
    zoom_dir: Path,
    out_jsonl: Path,
    seed_cache: dict[str, dict] | None = None,
    workers: int = 10,
) -> dict[str, dict]:
    done = _load_jsonl(out_jsonl)
    if seed_cache:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for k, rec in seed_cache.items():
                if k in split_feats and k not in done:
                    entry = {"key": k, "category": split_feats[k]["category"], **rec}
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    done[k] = entry

    todo = [k for k in target_keys if k not in done]
    print(f"[v6_zoom {split_name}] gray-zone={len(target_keys)}, cached={len([k for k in target_keys if k in done])}, todo={len(todo)}", flush=True)
    if not todo:
        return done

    # Render missing 6"x6" panels sequentially (matplotlib is not thread-safe)
    zoom_paths: dict[str, Path] = {}
    for k in todo:
        rec = split_feats[k]
        cat, sid = rec["category"], rec["sample_id"]
        sdir = Path(f"data_extracted_full/{split_name}") / cat / sid
        if not sdir.exists():
            from sl_vision.paths import DEFAULT_UNSUCCESS_DIR
            sdir = DEFAULT_UNSUCCESS_DIR / sid
        rdir = panel_root / k
        r = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        st_path = rdir / f"state_{r.get('best_iteration', 0)}.json"
        zp = zoom_dir / f"{k}_zoom6.png"
        if not zp.exists():
            render_6arcsec_zoom_panel(sdir, st_path, zp)
        zoom_paths[k] = zp

    lock = threading.Lock()
    t0 = time.time()
    completed = 0
    errors = 0

    def _worker(key: str) -> tuple[str, dict | None, str | None]:
        try:
            client = DeepSeekVisionClient()
            scorer = VLMRedFlagScorer(client, prompt_version="v6_zoom")
            panel_path = panel_root / key / "final_outline.png"
            res = scorer.score_sample(panel_path, split_feats[key]["features"], extra_image_paths=[zoom_paths[key]])
            entry = {"key": key, "category": split_feats[key]["category"], **res}
            return key, entry, None
        except Exception as exc:
            return key, None, str(exc)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, k): k for k in todo}
        for fut in as_completed(futs):
            k, entry, err = fut.result()
            with lock:
                completed += 1
                if entry is not None:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    done[k] = entry
                else:
                    errors += 1
                    print(f"  [v6_zoom {split_name}] ERROR {k}: {err}", flush=True)
                if completed % 20 == 0 or completed == len(todo):
                    elapsed = time.time() - t0
                    print(f"  [v6_zoom {split_name}] {completed}/{len(todo)} (err={errors}, elapsed={elapsed:.0f}s)", flush=True)
    return done


def main() -> None:
    ext_path = Path("outputs/extended_features_4class.json")
    ext_raw = json.loads(ext_path.read_text(encoding="utf-8"))
    X_tr, y_tr, k_tr, X_te, y_te, k_te = load_phys_matrices(ext_path)

    # Get Exp A+ 38-feat CatBoost OOF & Test probabilities (deterministic seed)
    _, probs_ap = run_suite(X_tr, y_tr, X_te, y_te, PHYS_NAMES, PHYS_SIGNS_K, PHYS_SIGNS_Q)
    oof_p4 = np.array(probs_ap["4_Direct_4Class_CatBoost"]["oof_p4"])
    te_p4 = np.array(probs_ap["4_Direct_4Class_CatBoost"]["te_p4"])
    oof_p_lens = 1.0 - oof_p4[:, 0]
    te_p_lens = 1.0 - te_p4[:, 0]

    lo, hi = 0.30, 0.70
    gz_tr_mask = (oof_p_lens >= lo) & (oof_p_lens <= hi)
    gz_te_mask = (te_p_lens >= lo) & (te_p_lens <= hi)
    gz_tr_keys = [k for k, m in zip(k_tr, gz_tr_mask) if m]
    gz_te_keys = [k for k, m in zip(k_te, gz_te_mask) if m]

    out_dir = Path("outputs/vlm_veto_full")
    out_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir = Path("outputs/vlm_veto_tune/zoom_6arcsec")
    dev_v6_path = Path("outputs/vlm_veto_tune/dev_v6_zoom.json")
    seed_cache = json.loads(dev_v6_path.read_text(encoding="utf-8")) if dev_v6_path.exists() else None

    v6_tr = run_zoom_on_keys("train", gz_tr_keys, ext_raw["train"], Path("outputs/full_train_v10"), zoom_dir, out_dir / "v6_zoom_gz_train.jsonl", seed_cache=seed_cache)
    v6_te = run_zoom_on_keys("test", gz_te_keys, ext_raw["test"], Path("outputs/full_test_v10"), zoom_dir, out_dir / "v6_zoom_gz_test.jsonl", seed_cache=None)

    # Load v1 + v6_zoom matrices for gray-zone samples
    v1_raw = json.loads((out_dir / "v1_all.json").read_text(encoding="utf-8"))
    X_tr_v1, _ = load_vlm_matrix(v1_raw["train"], k_tr)
    X_te_v1, _ = load_vlm_matrix(v1_raw["test"], k_te)
    X_tr_v6, m_tr_v6 = load_vlm_matrix(v6_tr, k_tr)
    X_te_v6, m_te_v6 = load_vlm_matrix(v6_te, k_te)

    # Multi-scale VLM calibration STRICTLY on gray-zone Train samples (5-fold CV -> full fit)
    y_tr_lens = (y_tr > 0).astype(int)
    X_tr_ms = np.hstack([X_tr_v1, X_tr_v6])  # 12 features: 6 from 14" v1 + 6 from 6" v6_zoom
    X_te_ms = np.hstack([X_te_v1, X_te_v6])

    gz_idx_tr = np.where(gz_tr_mask & m_tr_v6)[0]
    oof_p_ms = np.full(len(y_tr), 0.5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261203)
    for tr_sub, va_sub in skf.split(X_tr_ms[gz_idx_tr], y_tr[gz_idx_tr]):
        tr_i, va_i = gz_idx_tr[tr_sub], gz_idx_tr[va_sub]
        lr = LogisticRegression(C=0.3, class_weight="balanced", max_iter=500).fit(X_tr_ms[tr_i], y_tr_lens[tr_i])
        oof_p_ms[va_i] = lr.predict_proba(X_tr_ms[va_i])[:, 1]
    lr_ms_full = LogisticRegression(C=0.3, class_weight="balanced", max_iter=500).fit(X_tr_ms[gz_idx_tr], y_tr_lens[gz_idx_tr])
    te_p_ms = lr_ms_full.predict_proba(X_te_ms)[:, 1]

    # Also simple average of calibrated v1 + calibrated v6_zoom (low-variance regularized option)
    oof_pv1, oof_pv6 = np.full(len(y_tr), 0.5), np.full(len(y_tr), 0.5)
    for tr_sub, va_sub in skf.split(X_tr_v1[gz_idx_tr], y_tr[gz_idx_tr]):
        tr_i, va_i = gz_idx_tr[tr_sub], gz_idx_tr[va_sub]
        oof_pv1[va_i] = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_v1[tr_i], y_tr_lens[tr_i]).predict_proba(X_tr_v1[va_i])[:, 1]
        oof_pv6[va_i] = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_v6[tr_i], y_tr_lens[tr_i]).predict_proba(X_tr_v6[va_i])[:, 1]
    te_pv1 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_v1[gz_idx_tr], y_tr_lens[gz_idx_tr]).predict_proba(X_te_v1)[:, 1]
    te_pv6 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(X_tr_v6[gz_idx_tr], y_tr_lens[gz_idx_tr]).predict_proba(X_te_v6)[:, 1]

    oof_p_avg = 0.5 * oof_pv1 + 0.5 * oof_pv6
    te_p_avg = 0.5 * te_pv1 + 0.5 * te_pv6

    print(f"\n=== GRAY-ZONE TRAIN-OOF DIAGNOSTIC (n={len(gz_idx_tr)}) ===")
    print(f"  Phys-only CatBoost38 AUC in GZ : {roc_auc_score(y_tr_lens[gz_idx_tr], oof_p_lens[gz_idx_tr]):.3f}")
    print(f"  v1 (14\" full) AUC in GZ        : {roc_auc_score(y_tr_lens[gz_idx_tr], oof_pv1[gz_idx_tr]):.3f}")
    print(f"  v6_zoom (6\" zoom) AUC in GZ    : {roc_auc_score(y_tr_lens[gz_idx_tr], oof_pv6[gz_idx_tr]):.3f}")
    print(f"  MultiScale Avg (v1+v6) in GZ   : {roc_auc_score(y_tr_lens[gz_idx_tr], oof_p_avg[gz_idx_tr]):.3f}")
    print(f"  MultiScale 12f Joint in GZ     : {roc_auc_score(y_tr_lens[gz_idx_tr], oof_p_ms[gz_idx_tr]):.3f}")

    # Tune alpha strictly on Train OOF for both MultiScale Avg and v6-only
    results = {}
    for tag, (o_vlm, t_vlm) in [
        ("C3a_MultiScale_GZ_v1_plus_v6", (oof_p_avg, te_p_avg)),
        ("C3b_ZoomOnly_GZ_v6", (oof_pv6, te_pv6)),
        ("C3c_MultiScale_12f_Joint_GZ", (oof_p_ms, te_p_ms)),
    ]:
        best_a, best_auc = 0.5, -1.0
        for a in np.linspace(0.25, 0.85, 13):
            p4_c, _ = _cascade_4class_probs(oof_p4, o_vlm, lo, hi, float(a))
            auc = float(roc_auc_score(y_tr_lens, 1.0 - p4_c[:, 0]))
            if auc > best_auc:
                best_auc, best_a = auc, float(a)
        p4_tr_c, _ = _cascade_4class_probs(oof_p4, o_vlm, lo, hi, best_a)
        p4_te_c, _ = _cascade_4class_probs(te_p4, t_vlm, lo, hi, best_a)
        ops = _tune_operating_points(p4_tr_c, y_tr)
        for op_name, op_cfg in ops.items():
            yp_tr = _predict_with_u_threshold(p4_tr_c, op_cfg["u_thr"], op_cfg["a_boost"])
            yp_te = _predict_with_u_threshold(p4_te_c, op_cfg["u_thr"], op_cfg["a_boost"])
            results[f"{tag}__{op_name}"] = {
                "alpha_phys": round(best_a, 2),
                "vlm_call_rate_test": round(float(gz_te_mask.mean()), 3),
                "operating_point": op_cfg,
                "train_cv": evaluate_predictions(y_tr, yp_tr, 1.0 - p4_tr_c[:, 0]),
                "test": evaluate_predictions(y_te, yp_te, 1.0 - p4_te_c[:, 0]),
            }

    res_dir = Path("outputs/wp012_final")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "multiscale_cascade_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'Strategy':<44} | {'VLM%':>4} | {'CV 4Acc':>7} | {'Te 4Acc':>7} | {'MacF1':>5} | {'BinAcc':>6} | {'AUC':>5} | {'U-F1':>5} | {'A-F1':>5} | {'A<>U':>4}")
    print("-" * 118)
    for name, r in results.items():
        cv, te = r["train_cv"], r["test"]
        vr = f"{r['vlm_call_rate_test']*100:.0f}%"
        print(f"{name:<44} | {vr:>4} | {cv['acc_4class']:7.3f} | {te['acc_4class']:7.3f} | "
              f"{te['macro_f1_4class']:5.3f} | {te['binary_lens_vs_unsuccess_acc']:6.3f} | "
              f"{te['roc_auc_lens_vs_unsuccess']:5.3f} | {te['unsuccess_f1']:5.3f} | "
              f"{te['per_class_f1']['A']:5.3f} | {te['catastrophic_A_vs_unsuccess_flips']:4d}")


if __name__ == "__main__":
    main()
