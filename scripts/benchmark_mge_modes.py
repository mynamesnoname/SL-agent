"""Live comparative benchmark of Mode A (integrated MGE) vs Mode B (post-audit MGE)
on 4 diverse Train-only Euclid Q1 samples (strictly obeying SPEC-001 frozen test isolation).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

from sl_vision.agent import IterativeLensAgent, StrategyConfig
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.paths import REPO_ROOT

REPO = REPO_ROOT


def find_train_sample_dir(sample_id: str, source_cat: str) -> Path:
    for root in (REPO / "data_extracted_full/train", REPO / "data_extracted/train"):
        p = root / source_cat / sample_id
        if p.is_dir():
            return p
        for cand in root.glob(f"*/{sample_id}"):
            if cand.is_dir():
                return cand
    raise FileNotFoundError(f"Train sample not found: {sample_id}")


def make_mode_config(mode_key: str) -> StrategyConfig:
    base = dict(
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=False,
        use_topo_peaks=True,
        use_color_ellipse=True,
        angular_radius_threshold_arcsec=3.0,
        core_mask_radius_arcsec=0.45,
        core_mask_mode="gaussian_3sigma",
        core_mask_n_sigma=3.0,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        use_unified_zenodo_grader=True,
        use_vlm_morphological_audit=False,  # isolate MGE Mode A vs Mode B cleanly
        prompt_addendum=(
            "0. 本轮采用【无神经网络 + 2D 高斯前景核 3σ 椭圆挖空 + RingFinder PSF 测色 + 颜色空间椭圆轨迹自动补桥/拾取 + YattaLens 多像一致性 + 3.0″ 阈值圆】协同策略。\n"
            "1. 严格执行【3.0″ 物理角半径阈值】：凡 outside_lens_radius_flag=true 的目标默认视为外围其他星系，直接 remove_region。\n"
            "2. 结合 YattaLens 颜色判定与弧心落于前景（× 标记）：FG_COLOR_COMP 重点核查剔除；PRIMARY_ARC/MATCH_ARC 优先保留并精准标注。"
        ),
    )
    if mode_key == "mode_a":
        return StrategyConfig(version="v12a_mge_integrated", mge_mode="integrated", **base)
    if mode_key == "mode_a_plus":
        return StrategyConfig(version="v12ap_mge_integrated_plus", mge_mode="integrated_plus", **base)
    if mode_key == "mode_b":
        return StrategyConfig(version="v12b_mge_post_audit", mge_mode="post_audit", mge_max_audit_rounds=2, **base)
    raise ValueError(mode_key)


def main() -> None:
    splits = json.loads((REPO / "data_splits/full_splits_zenodo_3class.json").read_text(encoding="utf-8"))
    train_by_id = {s["sample_id"]: s for s in splits["train"]}

    # 4 diverse Train-only samples:
    # 1. Cluster BCG halo lens (user-inspected sample)
    # 2. Edge-on disk foreground lens
    # 3. Clean elliptical LRG high-score Grade A lens
    # 4. Borderline Grade B lens (~1.65)
    b_cands = [s for s in splits["train"] if s["category"] == "B" and 1.55 <= s["expert_score"] <= 1.75]
    b_sample = b_cands[0]

    selected = [
        (train_by_id["102020060_NEG598920538496078263"], "BCG外晕+近核样本"),
        (train_by_id["102019127_NEG598523367504401932"], "侧视盘前景样本"),
        (train_by_id["102020064_NEG630441470494718517"], "经典椭圆LRG高分A类"),
        (b_sample, "边界B类样本"),
    ]

    out_root = REPO / "outputs/mge_modes_benchmark"
    out_root.mkdir(parents=True, exist_ok=True)

    client = DeepSeekVisionClient()
    tasks = []
    for meta, tag in selected:
        sdir = find_train_sample_dir(meta["sample_id"], meta["source_category"])
        for mode_key in ("mode_a", "mode_a_plus", "mode_b"):
            tasks.append((meta, tag, sdir, mode_key))

    def _run_one(item: tuple[dict[str, Any], str, Path, str]) -> dict[str, Any]:
        meta, tag, sdir, mode_key = item
        sid = meta["sample_id"]
        out_dir = out_root / mode_key / sid
        res_file = out_dir / "result.json"
        if res_file.exists():
            res = json.loads(res_file.read_text(encoding="utf-8"))
            dt = 0.0
        else:
            cfg = make_mode_config(mode_key)
            agent = IterativeLensAgent(client=client, config=cfg)
            t0 = time.perf_counter()
            res = agent.run_sample(sdir, category=meta["category"], out_dir=out_dir)
            dt = time.perf_counter() - t0
        return {
            "sample_id": sid,
            "tag": tag,
            "true_grade": meta["category"],
            "expert_score": meta["expert_score"],
            "mode": mode_key,
            "elapsed_s": round(dt, 1),
            "initial_score": res["initial_overall_score"],
            "best_score": res["best_overall_score"],
            "score_gain": res["score_gain"],
            "num_iterations": res["num_iterations"],
            "total_tokens": res["total_tokens"],
            "pred_grade": res["grading"]["pred_grade"],
            "mge_audit": res.get("mge_audit"),
            "mge_actions_in_outlining": [
                act["action"]
                for it in res["iterations"]
                for act in (it.get("action_results") or [])
                if (act.get("action") or {}).get("tool") == "mge_subtract"
            ],
            "final_outline_path": res["final_outline_path"],
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            mge_fin = (rec.get("mge_audit") or {}).get("final_mge") or {}
            verdict = ((rec.get("mge_audit") or {}).get("final_verdict") or {}).get("counter_image_verdict", "-")
            print(
                f"[{rec['mode']}] {rec['sample_id']} ({rec['tag']}, {rec['true_grade']}={rec['expert_score']:.2f}) | "
                f"outline={rec['initial_score']:.2f}->{rec['best_score']:.2f} | pred={rec['pred_grade']} | "
                f"mge_mode={mge_fin.get('fit_mode')} dipole={mge_fin.get('core_dipole_score')} "
                f"arcSNR={mge_fin.get('arc_integrated_snr')} ciClean={mge_fin.get('ci_clean_peak_snr')} "
                f"verdict={verdict} | mge_calls={len(rec['mge_actions_in_outlining'])} | "
                f"{rec['total_tokens']} tok | {rec['elapsed_s']}s",
                flush=True,
            )

    records.sort(key=lambda r: (r["sample_id"], r["mode"]))
    summary_path = out_root / "benchmark_summary.json"
    summary_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full summary to: {summary_path}")


if __name__ == "__main__":
    main()
