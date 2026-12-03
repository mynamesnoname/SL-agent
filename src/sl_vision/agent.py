"""Iterative LLM-vision + deterministic astronomical tools outlining agent."""
from __future__ import annotations

from dataclasses import dataclass
import json
import shutil
from pathlib import Path
from typing import Any

from .evaluator import DeepSeekFlashEvaluator
from .grader import compute_grading_features, score_lens_grade, score_unified_zenodo_grade
from .io_utils import load_sample
from .morphology_features import compute_extended_morphology_features
from .render import render_iteration_panel
from .tools import LensToolbox
from .vlm_veto import VLMRedFlagScorer


@dataclass
class StrategyConfig:
    version: str = "v1"
    max_iterations: int = 3          # Iter 0 (init) + up to (max_iterations - 1) refinement rounds
    init_snr_thresh: float = 2.8
    max_init_candidates: int = 8
    use_nn_preselector: bool = False
    nn_prob_thresh: float | None = None
    use_topo_peaks: bool = False
    use_color_ellipse: bool = False
    angular_radius_threshold_arcsec: float = 3.0
    core_mask_radius_arcsec: float = 0.45
    core_mask_mode: str = "gaussian_3sigma"
    core_mask_n_sigma: float = 3.0
    stop_score_threshold: float = 8.4
    pass_eval_feedback: bool = True
    rollback_on_regression: bool = False
    use_unified_zenodo_grader: bool = False
    use_vlm_morphological_audit: bool = False
    prompt_addendum: str = ""


AGENT_BASE_PROMPT = """你是一位强引力透镜视觉分析与迭代圈选智能体。你的任务是观察 4 联诊断图（Panel 1 VIS Raw、Panel 2 残差、Panel 3 RGB 彩色图、Panel 4 当前圈选叠加图），结合程序提供的精确测光与几何数据，通过调用确定性天文工具，精准圈出：
1. 前景透镜星系（FG）
2. 引力透镜弧（kind="arc"）
3. 其他可能的透镜多像，例如对侧暗弱反像（kind="counter_image"）、爱因斯坦十字成员（kind="einstein_cross_component"）或其他多像（kind="other_lensed_image"）

重要原则：
- 本阶段【不做】A/B/C/D 分类。
- 坐标均为原生像素 xy（原点左下，x 向右、y 向上），直接读取图上的坐标网格。
- 不要盲目信任初始 SEP 种子：
  * 如果中心残差呈正负偶极/四极且与 FG 高度重合（fg_overlap_frac 高、radius_px < 5），很可能是前景拟合泄漏，应考虑删除误报或先用 refit_foreground 排除真实弧再重拟合。
  * 远离主透镜环带（如 radius_px > 45）的孤立场星系通常不是透镜多像，结合 RGB 颜色与切向对齐度判断是否移除。
  * 如果 RGB 彩色图或残差图中存在蓝色/切向弧段或对称位置的小点像（如爱因斯坦十字的 4 个像或双像的对侧反像）尚未被圈出，请使用 extract_region 或 add_point_source 精准提取。
- 【强物理几何约束——弧心必在前景上】：程序已对每个候选结构自动执行鲁棒圆弧拟合，给出 `arc_center_xy`（拟合弧心）、`arc_radius_px`（拟合弧半径）、`arc_span_deg`（弧度跨角）、`arc_center_offset_from_fg_px`（弧心距前景中心偏移）、`arc_center_on_fg`（弧心是否落在前景上）与 `concavity_toward_fg`（凹面是否朝向前景）。同时在 Panel 4 上绘制了拟合弧心标记 `×`（绿色 `×` = 弧心在前景上，红色 `×` = 弧心偏离前景）。
  * 若一个标为 `arc` 的结构（`arc_fit_status="curved_fit"`）出现 `arc_center_on_fg=false` 或 `concavity_toward_fg=false`（图中呈红色 `×`），说明它向外弯曲、偏离前景或混入了伴星系/场星系：应考虑 `split_region` 剥离粘连污染物、`remove_region` 剔除假弧，或若其本为紧致点像则 `relabel_region` 为 `counter_image`/`other_lensed_image`。
  * 若多段紧邻碎片合并后能形成更完整、弧心更稳健落于前景的弧，使用 `merge_regions` 合并并观察新弧心是否收敛到前景中心。

可用工具列表（在 JSON 的 "actions" 数组中按顺序提交，每轮最多 5 个动作；若当前结果已足够好，可设 "stop": true 且 actions 为空）：
1. {"tool": "refit_foreground", "args": {"center_xy": [x, y], "exclude_boxes": [[x0,y0,x1,y1], ...], "mask_existing_detections": true}}
2. {"tool": "extract_region", "args": {"bounds": [x0, y0, x1, y1], "snr_thresh": 2.2, "plane": "residual", "kind": "arc", "split_peaks": false}}
3. {"tool": "add_point_source", "args": {"x": 150.0, "y": 130.0, "radius_px": 5.0, "snr_thresh": 1.8, "kind": "counter_image"}}
4. {"tool": "merge_regions", "args": {"region_ids": ["R1", "R2"], "new_kind": "arc"}}
5. {"tool": "split_region", "args": {"region_id": "R1", "by_peaks": true}}  (或传 "bounds": [x0,y0,x1,y1])
6. {"tool": "remove_region", "args": {"region_id": "R3"}}
7. {"tool": "relabel_region", "args": {"region_id": "R2", "new_kind": "einstein_cross_component"}}
8. {"tool": "extract_topo_peaks", "args": {"bounds": [x0, y0, x1, y1], "min_persistence": 1.4, "foot_snr": 1.5, "kind": "arc"}}  (基于 VIS 残差 3D 等高线切片提取显著山峰与完整流域)
9. {"tool": "trace_color_ellipse", "args": {"min_blue_excess": 1.6, "min_res_snr": 1.0, "max_trajectories": 2}}  (在 RingFinder 蓝超量颜色空间沿拟合椭圆轨迹补桥断裂巨弧并拾取漏检的暗弱反像/十字成员)

只输出严格 JSON：
{
  "observation": "简述你看到的真实前景、弧/多像及当前圈选的主要偏差",
  "actions": [ ... ],
  "stop": false
}
"""


def _execute_action(toolbox: LensToolbox, action: dict[str, Any]) -> dict[str, Any]:
    tool = action.get("tool", "")
    args = action.get("args") or {}
    try:
        if tool == "refit_foreground":
            return toolbox.refit_foreground(
                center_xy=args.get("center_xy"),
                exclude_boxes=args.get("exclude_boxes"),
                mask_existing_detections=bool(args.get("mask_existing_detections", True)),
                axis_ratio_q=args.get("axis_ratio_q"),
                pa_deg=args.get("pa_deg"),
            )
        if tool == "extract_region":
            return toolbox.extract_region(
                bounds=args["bounds"],
                snr_thresh=float(args.get("snr_thresh", 2.2)),
                plane=str(args.get("plane", "residual")),
                kind=str(args.get("kind", "arc")),
                split_peaks=bool(args.get("split_peaks", False)),
                label_note=str(args.get("label_note", "llm_extract")),
            )
        if tool == "add_point_source":
            return toolbox.add_point_source(
                x=float(args["x"]),
                y=float(args["y"]),
                radius_px=float(args.get("radius_px", 5.0)),
                snr_thresh=float(args.get("snr_thresh", 1.8)),
                kind=str(args.get("kind", "counter_image")),
                label_note=str(args.get("label_note", "llm_point")),
            )
        if tool == "merge_regions":
            return toolbox.merge_regions(
                region_ids=list(args.get("region_ids", [])),
                new_kind=str(args.get("new_kind", "arc")),
            )
        if tool == "split_region":
            return toolbox.split_region(
                region_id=str(args["region_id"]),
                bounds=args.get("bounds"),
                by_peaks=bool(args.get("by_peaks", True)),
            )
        if tool == "remove_region":
            return toolbox.remove_region(region_id=str(args["region_id"]))
        if tool == "relabel_region":
            return toolbox.relabel_region(
                region_id=str(args["region_id"]),
                new_kind=str(args["new_kind"]),
            )
        if tool == "extract_topo_peaks":
            return toolbox.extract_topo_peaks(
                bounds=args["bounds"],
                min_persistence=float(args.get("min_persistence", 1.4)),
                foot_snr=float(args.get("foot_snr", 1.5)),
                kind=str(args.get("kind", "arc")),
            )
        if tool == "trace_color_ellipse":
            return toolbox.trace_color_ellipse(
                min_blue_excess=float(args.get("min_blue_excess", 1.6)),
                min_res_snr=float(args.get("min_res_snr", 1.0)),
                max_trajectories=int(args.get("max_trajectories", 2)),
            )
        return {"status": "error", "message": f"Unknown tool: {tool}"}
    except Exception as exc:
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}


class IterativeLensAgent:
    """Runs multi-round visual outlining with per-iteration deepseek-flash evaluation."""

    def __init__(self, client: Any, config: StrategyConfig | None = None):
        self.client = client
        self.config = config or StrategyConfig()
        self.evaluator = DeepSeekFlashEvaluator(client)

    def run_sample(self, sample_dir: Path, category: str, out_dir: Path) -> dict[str, Any]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sample = load_sample(sample_dir, category=category)
        tb = LensToolbox(
            sample,
            angular_radius_threshold_arcsec=self.config.angular_radius_threshold_arcsec,
            core_mask_radius_arcsec=self.config.core_mask_radius_arcsec,
            core_mask_mode=self.config.core_mask_mode,
            core_mask_n_sigma=self.config.core_mask_n_sigma,
        )
        tb.auto_init(
            init_snr_thresh=self.config.init_snr_thresh,
            max_init_candidates=self.config.max_init_candidates,
            use_nn_preselector=self.config.use_nn_preselector,
            nn_prob_thresh=self.config.nn_prob_thresh,
            use_topo_peaks=self.config.use_topo_peaks,
            use_color_ellipse=self.config.use_color_ellipse,
        )

        system_prompt = AGENT_BASE_PROMPT
        if self.config.prompt_addendum:
            system_prompt = system_prompt + "\n\n补充调优策略：\n" + self.config.prompt_addendum

        iterations: list[dict[str, Any]] = []
        total_tokens = 0
        best_snap: dict[str, Any] | None = None
        best_panel_path: Path | None = None
        best_eval: dict[str, Any] | None = None
        best_score = -1.0
        prev_action_results: list[dict[str, Any]] = []

        for it in range(self.config.max_iterations):
            state = tb.summary()
            panel_path = render_iteration_panel(tb, out_dir / f"iter_{it}.png", iteration=it, title_suffix=f"[{self.config.version}]")
            (out_dir / f"state_{it}.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

            # Independent deepseek-flash evaluation of this iteration's image
            eval_res = self.evaluator.evaluate(panel_path, state, iteration=it)
            (out_dir / f"eval_{it}.json").write_text(json.dumps(eval_res, ensure_ascii=False, indent=2), encoding="utf-8")
            total_tokens += eval_res.get("usage", {}).get("total_tokens", 0)

            rolled_back = False
            if eval_res["overall_score"] >= best_score:
                best_score = eval_res["overall_score"]
                best_snap = tb.snapshot()
                best_panel_path = panel_path
                best_eval = eval_res
            elif self.config.rollback_on_regression and best_snap is not None and it < self.config.max_iterations - 1:
                tb.restore(best_snap)
                rolled_back = True

            iter_record: dict[str, Any] = {
                "iteration": it,
                "panel_path": str(panel_path),
                "state": state,
                "evaluation": eval_res,
                "rolled_back_after_eval": rolled_back,
                "agent_decision": None,
                "action_results": [],
            }
            iterations.append(iter_record)

            # Check stopping criteria
            if it == self.config.max_iterations - 1:
                break
            if (not eval_res["needs_more_iteration"]) and (eval_res["overall_score"] >= self.config.stop_score_threshold):
                break

            # Ask vision agent for next refinement actions; when rolled back, pass the matching best image & eval!
            active_state = tb.summary() if rolled_back else state
            active_panel = best_panel_path if (rolled_back and best_panel_path is not None) else panel_path
            active_eval = best_eval if (rolled_back and best_eval is not None) else eval_res
            user_payload: dict[str, Any] = {
                "iteration": it,
                "remaining_refinement_rounds": self.config.max_iterations - 1 - it,
                "rolled_back_to_best_state": rolled_back,
                "current_state": active_state,
            }
            if prev_action_results:
                user_payload["previous_action_results"] = prev_action_results[-5:]
            if self.config.pass_eval_feedback:
                user_payload["evaluator_feedback"] = {
                    "overall_score": active_eval["overall_score"],
                    "issues": active_eval["issues"],
                    "suggested_fixes": active_eval["suggested_fixes"],
                }

            decision, usage, _ = self.client.chat_json(
                system_prompt=system_prompt,
                user_text=f"当前状态与反馈：\n{json.dumps(user_payload, ensure_ascii=False)}\n请结合 4 联图输出本轮迭代工具动作 JSON。",
                image_paths=[active_panel],
                max_tokens=8192,
            )
            total_tokens += usage.get("total_tokens", 0)
            iter_record["agent_decision"] = {**decision, "usage": usage}

            actions = list(decision.get("actions") or [])[:5]
            if decision.get("stop") or not actions:
                break

            action_results = []
            for act in actions:
                res = _execute_action(tb, act)
                action_results.append({"action": act, "result": res})
            iter_record["action_results"] = action_results
            prev_action_results = action_results

        # Select best iteration by deepseek-flash overall_score (tie-break: later iteration)
        best = max(iterations, key=lambda r: (r["evaluation"]["overall_score"], r["iteration"]))
        final_outline = out_dir / "final_outline.png"
        shutil.copyfile(best["panel_path"], final_outline)

        # Post-outlining deterministic 5-dimension A/B/C grading on the best iteration state
        if best_snap is not None:
            tb.restore(best_snap)
        grading_features = compute_grading_features(tb)
        grading_scorecard = score_lens_grade(grading_features)

        grading_block: dict[str, Any] = {
            "pred_grade": grading_scorecard["scorecard_grade"],
            "scorecard": grading_scorecard,
            "features": grading_features,
        }
        if self.config.use_unified_zenodo_grader:
            ext_feats = compute_extended_morphology_features(
                sample,
                best["state"],
                {"best_overall_score": best["evaluation"]["overall_score"]},
            )
            grading_features.update(ext_feats)
            vlm_audit = None
            if self.config.use_vlm_morphological_audit:
                scorer = VLMRedFlagScorer(self.client, prompt_version="v1")
                vlm_audit = scorer.score_sample(final_outline, grading_features)
                total_tokens += int((vlm_audit.get("usage") or {}).get("total_tokens", 0))
            unified = score_unified_zenodo_grade(grading_features, vlm_audit=vlm_audit)
            grading_block["pred_grade"] = unified["pred_grade"]
            grading_block["predicted_expert_score"] = unified["predicted_expert_score"]
            grading_block["unified_model"] = unified["model_key"]
            grading_block["morphological_audit"] = unified["morphological_audit"]

        result = {
            "sample_id": sample.sample_id,
            "category": category,
            "strategy_version": self.config.version,
            "num_iterations": len(iterations),
            "best_iteration": best["iteration"],
            "initial_overall_score": iterations[0]["evaluation"]["overall_score"],
            "best_overall_score": best["evaluation"]["overall_score"],
            "score_gain": round(best["evaluation"]["overall_score"] - iterations[0]["evaluation"]["overall_score"], 2),
            "best_evaluation": best["evaluation"],
            "grading": grading_block,
            "final_outline_path": str(final_outline),
            "total_tokens": total_tokens,
            "iterations": iterations,
        }
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
