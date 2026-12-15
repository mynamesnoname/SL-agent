"""Zero-training evaluation of the 4-Gate Auditable Physics Rule Grader (with multi-band PSF-MGE)
strictly on the Euclid Q1 Train split (367 samples; frozen 92 Test split untouched per SPEC-001).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from sl_vision.color_photometry import PSFColorWorkbench
from sl_vision.grader import score_physics_rule_grade
from sl_vision.io_utils import load_sample
from sl_vision.mge import run_mge_subtraction
from sl_vision.paths import REPO_ROOT

REPO = REPO_ROOT


def _find_train_dir(sample_id: str, source_cat: str) -> Path | None:
    for root in (REPO / "data_extracted_full/train", REPO / "data_extracted/train"):
        p = root / source_cat / sample_id
        if p.is_dir():
            return p
        for cand in root.glob(f"*/{sample_id}"):
            if cand.is_dir():
                return cand
    return None


def _extract_one_mge(item: tuple[str, str, str]) -> tuple[str, dict[str, Any]]:
    sid, source_cat, cat = item
    sdir = _find_train_dir(sid, source_cat)
    if sdir is None:
        return sid, {}
    try:
        sample = load_sample(sdir, category=cat)
        mge_res = run_mge_subtraction(sample.data, sample.rms, sample.psf, pixel_scale_arcsec=sample.pixel_scale_arcsec)
    except Exception:
        return sid, {}

    # Also compute MGE-cleaned Blue-Excess color signal on the detected arc & counter-image
    mge_bex_arc_p90 = 0.0
    mge_bex_ci_p90 = 0.0
    if sample.extra_bands:
        h, w = sample.data.shape
        yy, xx = np.indices((h, w))
        sky = np.hypot(xx - w / 2.0, yy - h / 2.0) > 80.0
        nir_bgsub = {}
        for bname, arr in sample.extra_bands.items():
            if arr.shape == (h, w):
                bg_b = float(np.median(arr[sky])) if sky.any() else float(np.median(arr))
                nir_bgsub[bname] = arr - bg_b
        if nir_bgsub:
            wb = PSFColorWorkbench(
                vis_bgsub=sample.data - mge_res.bg,
                vis_res=mge_res.residual,
                vis_rms=sample.rms,
                vis_psf=sample.psf,
                nir_bgsub=nir_bgsub,
                nir_psfs=sample.extra_psfs,
                nir_rms=sample.extra_rms,
                fg_center_xy=(mge_res.x0, mge_res.y0),
                fg_q=mge_res.q,
                fg_pa_rad=math.radians(mge_res.pa_deg),
                exclude_mask=mge_res.arc_mask,
                use_mge_foreground=True,
                mge_fit_mode=mge_res.fit_mode,
            )
            if wb.blue_excess_snr is not None:
                if mge_res.arc_mask.any():
                    vals = wb.blue_excess_snr[mge_res.arc_mask]
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        mge_bex_arc_p90 = float(np.percentile(vals, 90))
                if mge_res.ci_mask.any():
                    vals = wb.blue_excess_snr[mge_res.ci_mask]
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        mge_bex_ci_p90 = float(np.percentile(vals, 90))

    summary = mge_res.to_summary_dict()
    summary["mge_bex_arc_p90"] = round(mge_bex_arc_p90, 2)
    summary["mge_bex_ci_p90"] = round(mge_bex_ci_p90, 2)
    return sid, summary


def _eval_preds(rows: list[dict[str, Any]], pred_key: str, label: str) -> None:
    n = len(rows)
    acc = sum(1 for r in rows if r["true_grade"] == r[pred_key]) / max(n, 1)
    cm = Counter((r["true_grade"], r[pred_key]) for r in rows)
    ac_flips = cm[("A", "C")] + cm[("C", "A")]
    succ = [r for r in rows if r["source_category"] != "unsuccess"]
    unsucc = [r for r in rows if r["source_category"] == "unsuccess"]
    acc_s = sum(1 for r in succ if r["true_grade"] == r[pred_key]) / max(len(succ), 1)
    acc_u = sum(1 for r in unsucc if r["true_grade"] == r[pred_key]) / max(len(unsucc), 1)

    gmap = {"C": 1, "B": 2, "A": 3}
    rho = spearmanr([r["expert_score"] for r in rows], [gmap[r[pred_key]] for r in rows]).statistic

    f1s = {}
    for c in ("A", "B", "C"):
        tp = cm[(c, c)]
        fp = sum(cm[(t, c)] for t in ("A", "B", "C") if t != c)
        fn = sum(cm[(c, p)] for p in ("A", "B", "C") if p != c)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1s[c] = (prec, rec, 2 * prec * rec / max(prec + rec, 1e-9))

    print(f"\n=== {label} (N={n}) ===")
    print(f"  3-Class Acc: {acc*100:.1f}% | Acc(Succ)={acc_s*100:.1f}% ({len(succ)}) | Acc(Unsucc)={acc_u*100:.1f}% ({len(unsucc)}) | A<->C flips={ac_flips} | Spearman={rho:+.3f}")
    for c in ("A", "B", "C"):
        p, r, f1 = f1s[c]
        print(f"  Grade {c}: Prec={p*100:.1f}% Rec={r*100:.1f}% F1={f1:.3f}")
    print("  Confusion (True \\ Pred):    A    B    C")
    for t in ("A", "B", "C"):
        print(f"                      {t}:  {cm[(t,'A')]:3d}  {cm[(t,'B')]:3d}  {cm[(t,'C')]:3d}")


def main() -> None:
    splits = json.loads((REPO / "data_splits/full_splits_zenodo_3class.json").read_text(encoding="utf-8"))
    train_list = splits["train"]

    ext_raw = json.loads((REPO / "outputs/extended_features_4class.json").read_text(encoding="utf-8"))
    ext_map = dict(ext_raw.get("train", {}))

    vlm_raw = json.loads((REPO / "outputs/vlm_veto_full/v1_all.json").read_text(encoding="utf-8"))
    vlm_map = dict(vlm_raw.get("train", {}))

    cache_path = REPO / "outputs/mge_train_features.json"
    if cache_path.exists():
        mge_map = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Loaded cached MGE train features: {len(mge_map)} samples")
    else:
        print(f"Extracting multi-band PSF-MGE features on {len(train_list)} Train samples...")
        items = [(s["sample_id"], s["source_category"], s["category"]) for s in train_list]
        mge_map = {}
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_extract_one_mge, it) for it in items]
            for fut in as_completed(futs):
                sid, summ = fut.result()
                if summ:
                    mge_map[sid] = summ
        cache_path.write_text(json.dumps(mge_map, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved MGE train features to {cache_path} ({len(mge_map)} samples)")

    rows = []
    for s in train_list:
        sid = s["sample_id"]
        if sid not in mge_map:
            continue
        k = f"{s['source_category']}_{sid}"
        ext_entry = ext_map.get(k) or ext_map.get(sid) or {}
        feats = dict(ext_entry.get("features", ext_entry)) if isinstance(ext_entry, dict) else {}
        mge_s = mge_map[sid]
        feats["mge_bex_arc_p90"] = mge_s.get("mge_bex_arc_p90", 0.0)
        vlm_s = vlm_map.get(k) or vlm_map.get(sid)

        r_phys = score_physics_rule_grade(feats, mge_summary=mge_s, vlm_audit=None)
        r_vlm = score_physics_rule_grade(feats, mge_summary=mge_s, vlm_audit=vlm_s)
        rows.append({
            "sample_id": sid,
            "true_grade": s["category"],
            "expert_score": float(s["expert_score"]),
            "source_category": s["source_category"],
            "pred_phys": r_phys["rule_grade"],
            "path_phys": r_phys["rule_path"],
            "pred_vlm": r_vlm["rule_grade"],
            "path_vlm": r_vlm["rule_path"],
            "mge_arc_snr": mge_s["arc_integrated_snr"],
            "mge_ci_clean": mge_s["ci_clean_peak_snr"],
        })

    _eval_preds(rows, "pred_phys", "Zero-Training 4-Gate Physics Rules (Pure MGE + Physics, 0% VLM)")
    _eval_preds(rows, "pred_vlm", "Zero-Training 4-Gate Physics Rules (+ VLM Contaminant Guardrail)")

    # Print Rule-Path Audit Table for Rule+VLM (shows exact Euclid score distribution per physical rule path!)
    print("\n=== Rule-Path Compliance & Euclid Expert Score Audit (Physics+MGE+VLM) ===")
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_path[r["path_vlm"]].append(r)
    print(f"{'Rule Path':30s} | {'N':>4s} | {'MeanScore':>9s} | {'True A':>6s} | {'True B':>6s} | {'True C':>6s}")
    print("-" * 76)
    for path in sorted(by_path.keys()):
        grp = by_path[path]
        ms = float(np.mean([x["expert_score"] for x in grp]))
        ca = sum(1 for x in grp if x["true_grade"] == "A")
        cb = sum(1 for x in grp if x["true_grade"] == "B")
        cc = sum(1 for x in grp if x["true_grade"] == "C")
        print(f"{path:30s} | {len(grp):4d} | {ms:9.3f} | {ca:6d} | {cb:6d} | {cc:6d}")


if __name__ == "__main__":
    main()
