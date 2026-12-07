"""Iterative LLM-vision + deterministic astronomical tools outlining agent."""
from __future__ import annotations

from dataclasses import dataclass
import json
import shutil
from pathlib import Path
from typing import Any
import numpy as np

from .branch_tree import (
    HypothesisBranchTree,
    adjudicate_branches,
    build_pruned_branch_specs,
    find_bridged_blob_candidates,
    find_peripheral_prune_candidates,
    should_fork_fg_ambiguity,
    should_fork_mge_mode_ambiguity,
    should_run_candidate_vetting,
    vet_candidates,
)
from .evaluator import DeepSeekFlashEvaluator
from .grader import compute_grading_features, score_lens_grade, score_physics_rule_grade, score_unified_zenodo_grade
from .io_utils import load_sample
from .mge import render_mge_diagnostic
from .morphology_features import compute_extended_morphology_features
from .render import render_iteration_panel, render_raw_fg_locator_panel
from .reporter import generate_sample_system_summary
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
    use_physics_rule_grader: bool = False
    use_vlm_morphological_audit: bool = False
    mge_mode: str = "none"           # "none" | "integrated" (Mode A) | "integrated_plus" (Mode A+) | "post_audit" (Mode B)
    mge_max_audit_rounds: int = 2    # Mode B post-outlining MGE audit rounds
    fg_confirm_mode: str = "off"     # "off" | "always" (Stage 0 raw FG locate -> MGE preview -> confirm)
    use_branch_tree: bool = False    # SL-Graph Lite: selective ambiguity branching + cross-branch adjudicator
    max_branches: int = 3            # Max competing branches to explore & adjudicate
    generate_system_summary: bool = True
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
  * 如果 RGB 彩色图、Panel 3 色差图或残差图中存在异色（偏蓝或显著比前景更红）/切向弧段或对称位置的小点像（如爱因斯坦十字的 4 个像或双像的对侧反像）尚未被圈出，请使用 extract_region 或 add_point_source 精准提取。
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

11. 【相对爱因斯坦半径外围误报与伴星系清理护栏】：若某检测带 `far_outside_primary_ring_flag=true`（内圈已有清晰主弧/环，而该目标远在 `>2.2×` 主环半径之外且 `arc_center_on_fg!=true`）或 `outer_fgcol_companion_flag=true`（`r>=2.0″` 的前景同色伴星系），除非你在原图确认它是以当前前景为弧心的清晰大尺度弯曲巨弧，否则请果断 `remove_region` 删除！相反，`r<=1.5″` 且在 Panel 3 呈蓝超量的 `?fgcol` 多为前景光晕混色内弧，切勿误删。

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
        if tool == "mge_subtract":
            return toolbox.mge_subtract(
                center_xy=args.get("center_xy"),
                core_radius_px=float(args.get("core_radius_px", 3.5)),
                fit_mode=str(args.get("fit_mode", "elliptical")),
                exclude_boxes=args.get("exclude_boxes"),
                mask_existing_detections=bool(args.get("mask_existing_detections", True)),
                refine_centroid=bool(args.get("refine_centroid", True)),
                apply_to_residual=bool(args.get("apply_to_residual", True)),
            )
        if tool == "test_lens_hypothesis":
            rids = args.get("region_ids")
            return toolbox.test_lens_hypothesis(region_ids=list(rids) if rids is not None else None)
        return {"status": "error", "message": f"Unknown tool: {tool}"}
    except Exception as exc:
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}


MGE_MODE_A_ADDENDUM = """【模式 A · MGE 前景光减除与反像协同迭代】
你现在额外拥有 PSF 卷积多高斯展开工具 `mge_subtract`，并且每轮会同时看到第 2 张附图——4 联 MGE 残差诊断图（1. Original VIS / 2. MGE Model / 3. MGE Residual / 4. Residual SNR & 180° 反像搜索扇区）：
10. {"tool": "mge_subtract", "args": {"center_xy": [x, y], "core_radius_px": 3.5, "fit_mode": "elliptical", "exclude_boxes": [[x0,y0,x1,y1]], "mask_existing_detections": true, "refine_centroid": true}}
使用规范：
- `fit_mode` 可选 `"elliptical"`（常规椭圆前景）、`"edge_on"`（侧视盘前景，放宽轴比下限）、`"multi_core"`（群/团前景含邻近亮星系双核减除）。
- 若你在 MGE 残差图中看到前景中心 `+` 两侧紧邻**一黑（负残差）一亮（正残差）偶极子**（或 `mge_summary.core_dipole_alert=true`），说明质心或核心半径受主弧/伴星系干扰——请先调小 `core_radius_px`（如 `2.5–3.0`）、把干扰弧或伴星系坐标放入 `exclude_boxes` 并开启 `refine_centroid: true` 重跑 `mge_subtract`，**切勿将偶极子假象误圈为 `counter_image`**！
- 若前景为侧视盘导致残差留有长条盘面，切换 `fit_mode: "edge_on"` 重跑；若下方/邻近存在大星系外晕干扰，可尝试 `fit_mode: "multi_core"` 或将其框入 `exclude_boxes`。
- 当 MGE 残差干净无偶极子且在主弧 180° 对侧显露出独立暗反像时，直接用 `add_point_source` / `extract_region` 将该反像精准圈出（`kind="counter_image"`）！
- 你还拥有【强透镜物理假设检验工具】`test_lens_hypothesis`（用于把真多像/真弧与随机闯入视场的场星系彻底分开）：
  11. {"tool": "test_lens_hypothesis", "args": {"region_ids": ["R1", "R2", "R3"]}}
  它会同时计算：无量纲半径 `r / fg_reff_arcsec`、椭圆共环一致性、Liouville 表面亮度守恒差（mag）、径向极薄度（相对 PSF）以及 **解析 SIE 源平面反投重合度（`sie_normalized_scatter`）**，并明确点出破坏共源一致性的 `outlier_regions`。
- 【反锚定外圈主动巡检（重要！）】：不要只盯着 Iter 0 核区最亮的单个种子打转！由于 Iter 0 自动种子仅覆盖内环 `<=3.0″`（避免远场杂星系干扰），每轮请务必检查 `state.outer_blue_excess_alerts`（程序在 `3.0″–5.5″` 外圈扫描到的强蓝超量候选提示）并扫视 Panel 3 蓝超量图与 10″×10″ MGE 残差图：若外圈存在多段同半径、切向拉长的深蓝弧段尚未被圈出，务必先用 `extract_region`（可直接参考 `suggested_bounds`）提取，再调用 `test_lens_hypothesis` 检验不同组合的 SIE 源平面重合度，根据 `outlier_regions` 剔除随机闯入的远场星系（通常 `r/Reff > 5.5` 或不满足共源反投）！
- 【高红移红源强透镜（Red-Red Strong Lenses）排查（避免蓝源偏置！）】：Panel 3 展示的是相对前景的 4 波段色差：深蓝 = 比前景更蓝，**深红（强负蓝超量，`dmag_vis_h >= +0.35` 且 `color_dist_to_fg > 0.45`）= 显著比前景更红的高红移/尘埃红化源**，白/淡色 = 与前景同色。若在前景近旁（`r ≈ 0.5″–2.5″`）看到**位于 180° 对侧的一对紧凑深红亮团（或深红切向弧 + 对侧深红反像）**，切勿因它不是蓝色就漏圈！应先用 `extract_region` / `add_point_source` 把这对红像圈出，再调用 `mge_subtract`（开启 `mask_existing_detections: true`）避免未掩膜红主像拉偏前景质心产生假偶极子！
- 【极坐标细淡切向弧脊巡检】：若 `state.faint_tangential_ridge_alerts` 非空，说明程序通过极坐标切向平滑 + 径向二阶梯度（`-∂²I/∂r² ≥ 5.5σ`，跨角 `≥ 18°`）在 MGE 残差中发现了单像素较淡（`~2–3σ`）但细长相干的真实切向弧脊！请务必对照 MGE Panel 3 与 VIS Panel 2 核验，若确为围绕前景的细长弯弧，直接用 `extract_region`（参考 `suggested_bounds`，将 `snr_thresh` 设为 `1.6–1.8`）将其完整提取出来！
- 【区分“锐利真实透镜弧”与“外围弥散蓝晕/尘埃/低面亮度外盘”】：Panel 3 色差图经过较宽的 NIR PSF 平滑，**外围大面积弥散尘埃、低面亮度旋臂或恒星形成外晕在 Panel 3 上也会显蓝，但在原生高分辨 VIS（Panel 1/2 与 MGE Panel 3）里缺乏锐利弧脊**！请重点核查程序给出的 `diffuse_halo_flag` 与 `mean_pixel_snr`：若某区域 `diffuse_halo_flag=true`（`pixels >= 45`、`mean_pixel_snr < 1.8`、`peak_snr < 4.5`、`local_contrast_residual` 极低），极可能是弥散外晕/尘埃噪声而非真实透镜弧，应果断剔除或收缩边界，**切勿被外围大块弥散蓝晕带偏而漏掉前景核边 `r ≈ 0.5″–1.0″` 处 VIS 极锐利（`peak_snr >= 10`、`mean_pixel_snr >= 3.5`、可能因宽 NIR PSF 漏光标为 `NEAR_CORE_BLENDED`）的真正紧凑透镜弧！若 MGE 无偶极且 VIS 残差显示贴核锐利弯弧，应保留并 `merge_regions` 而非删除。**
"""

MGE_MODE_A_PLUS_EXTRA = """【模式 A+ · 同步输出结构化 MGE 反像判决（零额外轮次）】
请在你输出的 JSON 顶层额外附加 `"mge_verdict"` 字段（随每轮认知更新，作为最终反像物理判决）：
"mge_verdict": {
  "residual_quality": "clean | minor_core_residual | dipole_present | complex_halo",
  "counter_image_verdict": "confirmed | tentative | dipole_artifact | absent",
  "ci_estimated_xy": [x, y],
  "reasoning": "一句话物理依据（结合 MGE 残差、偶极子排查与 MGE 净化后的 Color Map 颜色一致性）"
}
"""

MGE_POST_AUDIT_PROMPT = """你是一位强引力透镜 MGE 前景减除与暗反像审查专家。
你当前会看到两张图：
- 图 1：已完成圈选的 4 联诊断图（含 VIS、旧残差、RGB 彩色图、当前圈选叠加图）；
- 图 2：当前轮次的 4 联 MGE 诊断图（1. Original VIS / 2. MGE Model / 3. MGE Residual / 4. Residual SNR & 180° 共轭反像搜索扇区）。

你的任务是通过最多 2 轮“观察—调参—复审”闭环，把前景星系用 MGE 剥干净，并给出严谨的暗反像物理核验结论：
1. 检查图 2 面板 3 和面板 4 的前景中心 `+`：
   - 如果中心紧邻**一黑（深蓝负残差）一亮（深红正残差）偶极子**（或 `core_dipole_alert=true`），说明核心质心或形状受主弧/伴星系拉偏，**绝不能把偶极子当反像**！应调整 `core_radius_px`（如 `2.5` 或 `4.5`）、微调 `center_xy`、或把亮伴星系放入 `exclude_boxes` 重跑 `mge_subtract`；
   - 如果前景是侧视盘导致沿长轴残留两条亮翼，切换 `fit_mode="edge_on"` 重跑；
   - 如果附近存在大星系/伴星系外晕干扰，切换 `fit_mode="multi_core"` 或将其坐标写入 `exclude_boxes` 重跑。
2. 当残差已干净（或已达最后一轮）时，设 `"stop": true` 并给出最终 `verdict`：
   - `"confirmed"`：在主弧 180° 对侧看到独立、无伴生黑坑（非偶极子）的显著反像；
   - `"tentative"`：对侧存在微弱信号或受邻近核区/外晕轻度干扰，疑似反像但尚需更高信噪比确认；
   - `"dipole_artifact"`：所谓对侧亮斑实质为核心减除偶极子假象；
   - `"absent"`：前景剥离干净后对侧无反像信号（疑似单像或非透镜）。

只输出严格 JSON：
{
  "observation": "简述你在 MGE 残差图中看到的前景减除质量、是否存在偶极子/侧视盘/伴星系残留，以及对侧反像特征",
  "stop": false,
  "mge_action": {
    "core_radius_px": 3.0,
    "fit_mode": "elliptical",
    "center_xy": null,
    "exclude_boxes": [],
    "mask_existing_detections": true,
    "refine_centroid": true
  },
  "verdict": {
    "residual_quality": "clean | minor_core_residual | dipole_present | complex_halo",
    "counter_image_verdict": "confirmed | tentative | dipole_artifact | absent",
    "ci_estimated_xy": [x, y],
    "reasoning": "一句话物理依据（说明为何判定为真反像/偶极子/无反像）"
  }
}
"""


FG_STAGE0_LOCATE_PROMPT = """你是一位强引力透镜前景定位专家。你看到的是一张干净的 2 联原始图像（1. VIS 原图，2. RGB 彩色图；尚未画任何十字或掩膜，避免锚定偏差），坐标为原生像素 xy（原点左下，x 向右、y 向上）。

你的任务是先准确找出**真正产生引力透镜效应的主前景透镜星系（FG）**：
1. 常规星系尺度强透镜：主前景星系通常位于视场中央附近（如 `(150, 150)` 附近），呈光滑的黄/红椭圆星系或侧视盘星系。**重要先验**：只要图心 `(150, 150)` 在 VIS 原图中是一颗独立、明亮、光滑的椭圆星系（即便 RGB 图中因 Euclid NIR 芯片缺口带/坏道而显紫色伪色），它大概率就是目标主前景星系，请优先定心在图心！
2. **偏心星系团/星系群巨弧切图**：**只有当**图心 `(150, 150)` 本身是一条狭长弯曲的**引力透镜巨弧**、宇宙线或纯空天区（而非独立亮椭圆星系核球），且真正的大质量前景星系（巨型椭圆 BCG）明显偏在视场角落（距图心 `30–75 px`）时，才将 `fg_center_xy` 指向角落 BCG 并设 `"is_center_actually_arc": true`！切勿被视场边缘的无关亮星系或卫星迹带偏。
3. 同时根据前景星系形态给出初始 MGE 拟合模式 `fit_mode`：
   - `"elliptical"`：常规椭圆/核球前景；
   - `"edge_on"`：极扁侧视盘前景；
   - `"multi_core"`：双核并合或邻近有第二颗大星系晕干扰。

只输出严格 JSON：
{
  "fg_center_xy": [x, y],
  "fit_mode": "elliptical | edge_on | multi_core",
  "is_center_actually_arc": false,
  "reasoning": "一句话说明主前景透镜星系位置、形态以及图心目标是否为弧"
}
"""

FG_STAGE0_CONFIRM_PROMPT = """你是一位强引力透镜 MGE 前景拟合质检专家。你会看到两张图：
- 图 1：原始 2 联图（VIS + RGB）；
- 图 2：MGE 根据你给出的大致方位拟合出的 4 联诊断图（1. Original VIS / 2. MGE Model / 3. MGE Residual / 4. Residual SNR）。

请快速确认 MGE 拟合的前景中心与减除效果是否**基本 OK**（足以进入后续弧/多像迭代圈选）：
- 若前景中心对准了真正的主透镜星系、主体星光已大致扣掉（即便还有少量细微核残差，后续迭代可继续精修）→ 设 `"confirmed": true`；
- 只有当 MGE **定心跑偏到了错误的星系/巨弧上**，或者明显需要切换 `fit_mode`（如侧视盘未用 `edge_on`、伴星系未放 `exclude_boxes`）时，才设 `"confirmed": false` 并给出修正参数。

只输出严格 JSON：
{
  "confirmed": true,
  "adjust_center_xy": null,
  "adjust_fit_mode": null,
  "exclude_boxes": [],
  "reasoning": "一句话说明是否基本 OK 或微调理由"
}
"""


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
        is_integrated_mge = self.config.mge_mode in ("integrated", "integrated_plus")
        total_tokens = 0
        fg_stage0_record: dict[str, Any] | None = None

        if self.config.fg_confirm_mode == "always":
            fg_stage0_record, s0_tokens = self._run_fg_stage0(tb, sample, out_dir, is_integrated_mge=is_integrated_mge)
            total_tokens += s0_tokens
        else:
            tb.auto_init(
                init_snr_thresh=self.config.init_snr_thresh,
                max_init_candidates=self.config.max_init_candidates,
                use_nn_preselector=self.config.use_nn_preselector,
                nn_prob_thresh=self.config.nn_prob_thresh,
                use_topo_peaks=self.config.use_topo_peaks,
                use_color_ellipse=self.config.use_color_ellipse,
            )
            if is_integrated_mge:
                tb.mge_subtract(
                    core_radius_px=3.5,
                    fit_mode="elliptical",
                    mask_existing_detections=True,
                    refine_centroid=True,
                    apply_to_residual=True,
                )

        system_prompt = AGENT_BASE_PROMPT
        if is_integrated_mge:
            system_prompt = system_prompt + "\n\n" + MGE_MODE_A_ADDENDUM
        if self.config.mge_mode == "integrated_plus":
            system_prompt = system_prompt + "\n" + MGE_MODE_A_PLUS_EXTRA
        if self.config.prompt_addendum:
            system_prompt = system_prompt + "\n\n补充调优策略：\n" + self.config.prompt_addendum

        iterations: list[dict[str, Any]] = []
        best_snap: dict[str, Any] | None = None
        best_panel_path: Path | None = None
        best_mge_panel_path: Path | None = None
        best_eval: dict[str, Any] | None = None
        best_score = -1.0
        latest_mge_verdict: dict[str, Any] = {}
        prev_action_results: list[dict[str, Any]] = []
        branch_tree: HypothesisBranchTree | None = (
            HypothesisBranchTree(sample.sample_id) if self.config.use_branch_tree else None
        )
        last_main_node_id: str | None = None
        last_action_summary: list[str] = []

        # Adaptive FOV & Stage 0 off-center / giant-arc context injection (only when off-center or center-is-arc)
        img_h, img_w = sample.data.shape
        img_cx, img_cy = img_w / 2.0, img_h / 2.0
        fg_offset_px = float(np.hypot(tb.fg_center_xy[0] - img_cx, tb.fg_center_xy[1] - img_cy))
        is_center_arc = bool((fg_stage0_record or {}).get("locate", {}).get("is_center_actually_arc", False))
        panel_half_size = 70
        stage0_context: dict[str, Any] | None = None
        if is_center_arc or fg_offset_px >= 25.0:
            panel_half_size = min(115, max(75, int(round(fg_offset_px + 35.0))))
            center_arc_bounds = [
                int(max(0, round(img_cx - 30))),
                int(max(0, round(img_cy - 30))),
                int(min(img_w, round(img_cx + 30))),
                int(min(img_h, round(img_cy + 30))),
            ]
            stage0_context = {
                "fg_offset_from_image_center_arcsec": round(fg_offset_px * tb.pixel_scale_arcsec, 2),
                "image_center_xy": [round(img_cx, 1), round(img_cy, 1)],
                "is_center_actually_arc": is_center_arc,
                "suggested_center_arc_bounds": center_arc_bounds,
                "note": (
                    f"【Stage 0 偏心大尺度提示】主前景位于 ({tb.fg_center_xy[0]:.0f}, {tb.fg_center_xy[1]:.0f})，"
                    f"偏离图心 {fg_offset_px * tb.pixel_scale_arcsec:.1f}\""
                    + ("，且 Stage 0 已判定图心附近是引力透镜巨弧" if is_center_arc else "")
                    + f"。视场已放宽至 ±{panel_half_size}px；请**优先**核查图心搜索框 `bounds={center_arc_bounds}` "
                    "（可能为红色或蓝色外围巨弧，不受 3.0\" 初始播种半径限制）：若 Panel 1/2 中呈清晰弯曲弧脊且凹面朝向当前前景，"
                    "请立刻用 `extract_region` 将其圈出（并检查同半径其他方位是否存在共环外弧）；同时勿盲目圈选外围致密圆形伴星系。"
                ),
            }

        for it in range(self.config.max_iterations):
            state = tb.summary()
            if stage0_context is not None:
                state["stage0_context"] = stage0_context
            panel_path = render_iteration_panel(
                tb,
                out_dir / f"iter_{it}.png",
                iteration=it,
                half_size=panel_half_size,
                title_suffix=f"[{self.config.version}]",
            )
            mge_panel_path: Path | None = None
            if is_integrated_mge and tb.last_mge_result is not None:
                mge_panel_path = render_mge_diagnostic(
                    sample.data,
                    tb.rms,
                    tb.last_mge_result,
                    out_dir / f"mge_iter_{it}.png",
                    title_prefix=f"[Iter {it}] ",
                )
            (out_dir / f"state_{it}.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

            # Independent deepseek-flash evaluation of this iteration's image
            eval_res = self.evaluator.evaluate(panel_path, state, iteration=it)
            (out_dir / f"eval_{it}.json").write_text(json.dumps(eval_res, ensure_ascii=False, indent=2), encoding="utf-8")
            total_tokens += eval_res.get("usage", {}).get("total_tokens", 0)

            iter_snap = tb.snapshot()
            if branch_tree is not None:
                node = branch_tree.add_node(
                    parent_id=last_main_node_id,
                    branch_id="main",
                    fork_reason="root_init" if it == 0 else f"main_iter_{it}",
                    action_summary=last_action_summary,
                    state=state,
                    panel_path=panel_path,
                    mge_panel_path=mge_panel_path,
                    evaluation=eval_res,
                    snapshot=iter_snap,
                )
                last_main_node_id = node.node_id

            rolled_back = False
            if eval_res["overall_score"] >= best_score:
                best_score = eval_res["overall_score"]
                best_snap = iter_snap
                best_panel_path = panel_path
                best_mge_panel_path = mge_panel_path
                best_eval = eval_res
            elif self.config.rollback_on_regression and best_snap is not None and it < self.config.max_iterations - 1:
                tb.restore(best_snap)
                rolled_back = True

            iter_record: dict[str, Any] = {
                "iteration": it,
                "panel_path": str(panel_path),
                "mge_panel_path": str(mge_panel_path) if mge_panel_path is not None else None,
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
            if eval_res["overall_score"] >= self.config.stop_score_threshold:
                break
            if (not eval_res["needs_more_iteration"]) and (eval_res["overall_score"] >= self.config.stop_score_threshold - 0.4):
                break
            # Plateau early-stop: once already high quality (>= 7.8), stop after 2 consecutive non-improving rounds
            if (
                it >= 2
                and best_score >= 7.8
                and len(iterations) >= 3
                and eval_res["overall_score"] <= iterations[-2]["evaluation"]["overall_score"]
                and iterations[-2]["evaluation"]["overall_score"] <= iterations[-3]["evaluation"]["overall_score"]
            ):
                break

            # Ask vision agent for next refinement actions; when rolled back, pass the matching best image & eval!
            active_state = tb.summary() if rolled_back else state
            if rolled_back and stage0_context is not None:
                active_state["stage0_context"] = stage0_context
            active_panel = best_panel_path if (rolled_back and best_panel_path is not None) else panel_path
            active_mge_panel = best_mge_panel_path if (rolled_back and best_mge_panel_path is not None) else mge_panel_path
            active_eval = best_eval if (rolled_back and best_eval is not None) else eval_res
            user_payload: dict[str, Any] = {
                "iteration": it,
                "remaining_refinement_rounds": self.config.max_iterations - 1 - it,
                "rolled_back_to_best_state": rolled_back,
                "current_state": active_state,
            }
            if prev_action_results:
                user_payload["previous_action_results"] = prev_action_results[-5:]
            if len(iterations) > 1:
                history_brief: list[dict[str, Any]] = []
                for prev_rec in iterations[:-1]:
                    prev_dec = prev_rec.get("agent_decision") or {}
                    prev_acts = []
                    for ar in prev_rec.get("action_results") or []:
                        act = ar.get("action")
                        if isinstance(act, dict):
                            t = str(act.get("tool", ""))
                            a = act.get("args") or {}
                            key_arg = a.get("region_id") or a.get("region_ids") or a.get("fit_mode") or a.get("bounds")
                            prev_acts.append(f"{t}({key_arg})" if key_arg is not None else t)
                    history_brief.append({
                        "iter": prev_rec.get("iteration"),
                        "overall_score": (prev_rec.get("evaluation") or {}).get("overall_score"),
                        "rolled_back_next": bool(
                            iterations[prev_rec["iteration"] + 1].get("rolled_back_after_eval")
                            if prev_rec["iteration"] + 1 < len(iterations)
                            else False
                        ),
                        "actions": prev_acts,
                        "agent_note": str(prev_dec.get("observation", ""))[:120],
                    })
                user_payload["action_history_brief"] = history_brief
            if self.config.pass_eval_feedback:
                user_payload["evaluator_feedback"] = {
                    "overall_score": active_eval["overall_score"],
                    "issues": active_eval["issues"],
                    "suggested_fixes": active_eval["suggested_fixes"],
                }

            img_list = [active_panel] + ([active_mge_panel] if active_mge_panel is not None else [])
            stage0_banner = (
                f"{stage0_context['note']}\n\n"
                if stage0_context is not None
                else ""
            )
            decision, usage, _ = self.client.chat_json(
                system_prompt=system_prompt,
                user_text=f"{stage0_banner}当前状态与反馈：\n{json.dumps(user_payload, ensure_ascii=False)}\n请结合诊断图输出本轮迭代工具动作 JSON。",
                image_paths=img_list,
                max_tokens=16384,
            )
            total_tokens += usage.get("total_tokens", 0)
            iter_record["agent_decision"] = {**decision, "usage": usage}
            if isinstance(decision.get("mge_verdict"), dict) and decision["mge_verdict"]:
                latest_mge_verdict = decision["mge_verdict"]

            actions = list(decision.get("actions") or [])[:5]
            if decision.get("stop") or not actions:
                break

            action_results = []
            for act in actions:
                res = _execute_action(tb, act)
                action_results.append({"action": act, "result": res})
            iter_record["action_results"] = action_results
            prev_action_results = action_results
            last_action_summary = [
                f"{a.get('tool', '')}({(a.get('args') or {}).get('region_id') or (a.get('args') or {}).get('fit_mode') or (a.get('args') or {}).get('bounds') or ''})"
                for a in actions
                if isinstance(a, dict)
            ]

        # Select best iteration by deepseek-flash overall_score (tie-break: later iteration),
        # guarding against accidental empty-detection collapse when MGE shows strong clean lensed flux.
        non_empty_iters = [r for r in iterations if len((r.get("state") or {}).get("detections") or []) > 0]
        best = max(iterations, key=lambda r: (r["evaluation"]["overall_score"], r["iteration"]))
        if (
            len((best.get("state") or {}).get("detections") or []) == 0
            and non_empty_iters
            and tb.last_mge_result is not None
            and not tb.last_mge_result.core_dipole_alert
            and float(getattr(tb.last_mge_result, "total_lensed_snr", 0.0)) >= 15.0
        ):
            best = max(non_empty_iters, key=lambda r: (r["evaluation"]["overall_score"], r["iteration"]))

        # SL-Graph Lite: selective ambiguity branching + HS-style Cross-Branch Adjudicator
        tree_path: Path | None = None
        branch_tree_dict: dict[str, Any] | None = None
        if branch_tree is not None and branch_tree.nodes:
            main_best_node = branch_tree.get_branch_best_nodes(prefer_non_empty=True)[0]
            active_branches = 1
            max_b = max(1, int(self.config.max_branches))

            # Gate 1: Off-center FG ambiguity -> explore centered-FG counterfactual branch
            if (
                active_branches < max_b
                and should_fork_fg_ambiguity(fg_stage0_record, tb.fg_center_xy, sample.data.shape)
            ):
                tb.auto_init(
                    init_snr_thresh=self.config.init_snr_thresh,
                    max_init_candidates=self.config.max_init_candidates,
                    use_nn_preselector=self.config.use_nn_preselector,
                    nn_prob_thresh=self.config.nn_prob_thresh,
                    use_topo_peaks=self.config.use_topo_peaks,
                    use_color_ellipse=self.config.use_color_ellipse,
                    fg_center_hint=(img_cx, img_cy),
                )
                if is_integrated_mge:
                    tb.mge_subtract(
                        center_xy=tb.fg_center_xy,
                        core_radius_px=3.5,
                        fit_mode="elliptical",
                        mask_existing_detections=False,
                        refine_centroid=True,
                        apply_to_residual=True,
                    )
                alt_state = tb.summary()
                alt_panel = render_iteration_panel(
                    tb, out_dir / "branch_fg_centered.png", iteration=0, half_size=70, title_suffix="[branch:fg_centered]"
                )
                alt_mge_panel = (
                    render_mge_diagnostic(
                        sample.data, tb.rms, tb.last_mge_result, out_dir / "mge_branch_fg_centered.png", title_prefix="[Branch FG-Center] "
                    )
                    if is_integrated_mge and tb.last_mge_result is not None
                    else None
                )
                alt_eval = self.evaluator.evaluate(alt_panel, alt_state, iteration=0)
                total_tokens += alt_eval.get("usage", {}).get("total_tokens", 0)
                # Give fg_centered_alt 1 fair Actor refinement round so it competes on equal footing
                if alt_eval["overall_score"] < self.config.stop_score_threshold:
                    alt_payload = {
                        "iteration": 0,
                        "remaining_refinement_rounds": 1,
                        "current_state": alt_state,
                        "evaluator_feedback": {
                            "overall_score": alt_eval["overall_score"],
                            "issues": alt_eval["issues"],
                            "suggested_fixes": alt_eval["suggested_fixes"],
                        },
                    }
                    alt_imgs = [alt_panel] + ([alt_mge_panel] if alt_mge_panel is not None else [])
                    try:
                        alt_dec, alt_usage, _ = self.client.chat_json(
                            system_prompt=system_prompt,
                            user_text=f"当前状态与反馈（图心对照分支精修）：\n{json.dumps(alt_payload, ensure_ascii=False)}\n请结合诊断图输出本轮迭代工具动作 JSON。",
                            image_paths=alt_imgs,
                            max_tokens=16384,
                        )
                        total_tokens += int((alt_usage or {}).get("total_tokens", 0))
                        alt_acts = list(alt_dec.get("actions") or [])[:5]
                        if alt_acts and not alt_dec.get("stop"):
                            for a in alt_acts:
                                _execute_action(tb, a)
                            alt_state = tb.summary()
                            alt_panel = render_iteration_panel(
                                tb, out_dir / "branch_fg_centered.png", iteration=1, half_size=70, title_suffix="[branch:fg_centered]"
                            )
                            alt_eval = self.evaluator.evaluate(alt_panel, alt_state, iteration=1)
                            total_tokens += alt_eval.get("usage", {}).get("total_tokens", 0)
                    except Exception:
                        pass
                branch_tree.add_node(
                    parent_id=branch_tree.root_id,
                    branch_id="fg_centered_alt",
                    fork_reason="fg_offcenter_ambiguity",
                    action_summary=["auto_init(center)", "mge_subtract(elliptical, mask=False)"],
                    state=alt_state,
                    panel_path=alt_panel,
                    mge_panel_path=alt_mge_panel,
                    evaluation=alt_eval,
                    snapshot=tb.snapshot(),
                    status="leaf",
                )
                active_branches += 1

            # Gate 2: MGE mode ambiguity (core dipole or thin-disk residual) -> explore alt fit_mode branch
            alt_mge_mode = should_fork_mge_mode_ambiguity((main_best_node.state or {}).get("mge_summary"))
            if (
                active_branches < max_b
                and is_integrated_mge
                and alt_mge_mode is not None
                and main_best_node.snapshot is not None
            ):
                tb.restore(main_best_node.snapshot)
                tb.mge_subtract(
                    center_xy=tb.fg_center_xy,
                    core_radius_px=3.5,
                    fit_mode=alt_mge_mode,
                    mask_existing_detections=False,
                    refine_centroid=True,
                    apply_to_residual=True,
                )
                alt_state = tb.summary()
                alt_panel = render_iteration_panel(
                    tb,
                    out_dir / f"branch_mge_{alt_mge_mode}.png",
                    iteration=main_best_node.depth,
                    half_size=panel_half_size,
                    title_suffix=f"[branch:mge_{alt_mge_mode}]",
                )
                alt_mge_panel = (
                    render_mge_diagnostic(
                        sample.data, tb.rms, tb.last_mge_result, out_dir / f"mge_branch_{alt_mge_mode}.png", title_prefix=f"[Branch MGE-{alt_mge_mode}] "
                    )
                    if tb.last_mge_result is not None
                    else None
                )
                alt_eval = self.evaluator.evaluate(alt_panel, alt_state, iteration=main_best_node.depth)
                total_tokens += alt_eval.get("usage", {}).get("total_tokens", 0)
                branch_tree.add_node(
                    parent_id=main_best_node.node_id,
                    branch_id=f"mge_{alt_mge_mode}_alt",
                    fork_reason=f"mge_mode_ambiguity:{alt_mge_mode}",
                    action_summary=[f"mge_subtract(fit_mode={alt_mge_mode}, mask=False)"],
                    state=alt_state,
                    panel_path=alt_panel,
                    mge_panel_path=alt_mge_panel,
                    evaluation=alt_eval,
                    snapshot=tb.snapshot(),
                    status="leaf",
                )
                active_branches += 1

            # Gate 3: FORMA-style flat O(k) Candidate Vetting Registry -> up to 2 aggregated counterfactual branches
            branch_specs: list[tuple[str, str, list[str]]] = []
            if (
                active_branches < max_b
                and main_best_node.snapshot is not None
                and should_run_candidate_vetting(main_best_node.state)
            ):
                registry, vet_tokens = vet_candidates(
                    self.client,
                    main_best_node,
                    sample_id=sample.sample_id,
                )
                total_tokens += vet_tokens
                if registry:
                    branch_tree.candidate_registry = registry
                    all_ids = [str(d.get("id")) for d in (main_best_node.state or {}).get("detections") or [] if d.get("id")]
                    branch_specs = build_pruned_branch_specs(registry, all_ids)
            if not branch_specs and active_branches < max_b and main_best_node.snapshot is not None:
                prune_ids = find_peripheral_prune_candidates(main_best_node.state)
                if prune_ids:
                    branch_specs = [(
                        "pruned_peripheral_alt",
                        f"peripheral_fp_conflict:{','.join(prune_ids)}",
                        prune_ids,
                    )]

            # Gate 3: Run strict_lens_alt first, then Gate 3b (split_and_vet_alt) BEFORE inclusive_lens_alt
            # so bloated amoeba blobs are not starved out by max_branches=3!
            strict_node = None
            strict_specs = [s for s in branch_specs if s[0] != "inclusive_lens_alt"]
            inclusive_specs = [s for s in branch_specs if s[0] == "inclusive_lens_alt"]

            for b_id, f_reason, remove_ids in strict_specs:
                if active_branches >= max_b or main_best_node.snapshot is None:
                    break
                tb.restore(main_best_node.snapshot)
                for rid in remove_ids:
                    tb.remove_region(rid)
                alt_state = tb.summary()
                alt_panel = render_iteration_panel(
                    tb,
                    out_dir / f"branch_{b_id}.png",
                    iteration=main_best_node.depth,
                    half_size=panel_half_size,
                    title_suffix=f"[branch:{b_id}]",
                )
                alt_eval = self.evaluator.evaluate(alt_panel, alt_state, iteration=main_best_node.depth)
                total_tokens += alt_eval.get("usage", {}).get("total_tokens", 0)
                added = branch_tree.add_node(
                    parent_id=main_best_node.node_id,
                    branch_id=b_id,
                    fork_reason=f_reason,
                    action_summary=[f"remove_region({rid})" for rid in remove_ids],
                    state=alt_state,
                    panel_path=alt_panel,
                    mge_panel_path=main_best_node.mge_panel_path,
                    evaluation=alt_eval,
                    snapshot=tb.snapshot(),
                    status="leaf",
                )
                if b_id == "strict_lens_alt":
                    strict_node = added
                active_branches += 1

            # Gate 3b: Bloated / low-solidity amoeba contour -> split by prominent peaks + vet & prune
            # Check strict_node first (if present) so we split the already-cleaned blob; fallback to main_best_node.
            split_source_node = (
                strict_node
                if (strict_node is not None and find_bridged_blob_candidates(strict_node.state))
                else main_best_node
            )
            bridged_ids = find_bridged_blob_candidates(split_source_node.state)
            if (
                active_branches < max_b
                and bridged_ids
                and split_source_node.snapshot is not None
            ):
                tb.restore(split_source_node.snapshot)
                split_ok = False
                for bid in bridged_ids:
                    sres = tb.split_region(bid, by_peaks=True)
                    if sres.get("status") == "ok":
                        split_ok = True
                if split_ok and len(tb.detections) >= 2:
                    split_state = tb.summary()
                    split_panel = render_iteration_panel(
                        tb,
                        out_dir / "branch_split_raw.png",
                        iteration=split_source_node.depth,
                        half_size=panel_half_size,
                        title_suffix="[branch:split_raw]",
                    )
                    tmp_node = branch_tree.add_node(
                        parent_id=split_source_node.node_id,
                        branch_id="split_and_vet_alt",
                        fork_reason=f"bridged_blob_split:{','.join(bridged_ids)}",
                        action_summary=[f"split_region({bid}, by_peaks=True)" for bid in bridged_ids],
                        state=split_state,
                        panel_path=split_panel,
                        mge_panel_path=split_source_node.mge_panel_path,
                        evaluation=split_source_node.evaluation,
                        snapshot=tb.snapshot(),
                        status="active",
                    )
                    split_reg, s_vet_tokens = vet_candidates(
                        self.client,
                        tmp_node,
                        sample_id=sample.sample_id,
                    )
                    total_tokens += s_vet_tokens
                    removed_after_split: list[str] = []
                    if split_reg:
                        branch_tree.candidate_registry = split_reg
                        all_split_ids = [str(d.get("id")) for d in split_state.get("detections") or [] if d.get("id")]
                        sp_specs = build_pruned_branch_specs(split_reg, all_split_ids)
                        if sp_specs:
                            _, _, removed_after_split = sp_specs[0]
                            for rid in removed_after_split:
                                tb.remove_region(rid)
                    vetted_state = tb.summary()
                    vetted_panel = render_iteration_panel(
                        tb,
                        out_dir / "branch_split_and_vet.png",
                        iteration=split_source_node.depth,
                        half_size=panel_half_size,
                        title_suffix="[branch:split_and_vet]",
                    )
                    vetted_eval = self.evaluator.evaluate(vetted_panel, vetted_state, iteration=split_source_node.depth)
                    total_tokens += vetted_eval.get("usage", {}).get("total_tokens", 0)
                    branch_tree.add_node(
                        parent_id=tmp_node.node_id,
                        branch_id="split_and_vet_alt",
                        fork_reason=f"split_vet_prune:{','.join(removed_after_split) or 'keep_all'}",
                        action_summary=[f"remove_region({rid})" for rid in removed_after_split],
                        state=vetted_state,
                        panel_path=vetted_panel,
                        mge_panel_path=split_source_node.mge_panel_path,
                        evaluation=vetted_eval,
                        snapshot=tb.snapshot(),
                        status="leaf",
                    )
                    active_branches += 1

            # Remaining inclusive_lens_alt branch (only if branch budget still permits)
            for b_id, f_reason, remove_ids in inclusive_specs:
                if active_branches >= max_b or main_best_node.snapshot is None:
                    break
                tb.restore(main_best_node.snapshot)
                for rid in remove_ids:
                    tb.remove_region(rid)
                alt_state = tb.summary()
                alt_panel = render_iteration_panel(
                    tb,
                    out_dir / f"branch_{b_id}.png",
                    iteration=main_best_node.depth,
                    half_size=panel_half_size,
                    title_suffix=f"[branch:{b_id}]",
                )
                alt_eval = self.evaluator.evaluate(alt_panel, alt_state, iteration=main_best_node.depth)
                total_tokens += alt_eval.get("usage", {}).get("total_tokens", 0)
                branch_tree.add_node(
                    parent_id=main_best_node.node_id,
                    branch_id=b_id,
                    fork_reason=f_reason,
                    action_summary=[f"remove_region({rid})" for rid in remove_ids],
                    state=alt_state,
                    panel_path=alt_panel,
                    mge_panel_path=main_best_node.mge_panel_path,
                    evaluation=alt_eval,
                    snapshot=tb.snapshot(),
                    status="leaf",
                )
                active_branches += 1

            # Cross-branch adjudication (zero VLM cost when only 1 branch exists)
            branch_reps = branch_tree.get_branch_best_nodes(prefer_non_empty=True)
            winner_node, adj_record, adj_tokens = adjudicate_branches(
                self.client,
                branch_reps,
                sample_id=sample.sample_id,
                max_compare=max_b,
            )
            total_tokens += adj_tokens
            branch_tree.mark_winner(winner_node.node_id, adj_record)
            branch_tree_dict = branch_tree.to_dict()
            tree_path = out_dir / "tree.json"
            tree_path.write_text(json.dumps(branch_tree_dict, ensure_ascii=False, indent=2), encoding="utf-8")

            if winner_node.snapshot is not None:
                best_snap = winner_node.snapshot
            best = {
                **best,
                "panel_path": winner_node.panel_path,
                "mge_panel_path": winner_node.mge_panel_path,
                "state": winner_node.state,
                "evaluation": winner_node.evaluation,
                "winner_branch_id": winner_node.branch_id,
                "winner_node_id": winner_node.node_id,
            }
            if winner_node.mge_panel_path is not None:
                best_mge_panel_path = Path(winner_node.mge_panel_path)

        final_outline = out_dir / "final_outline.png"
        shutil.copyfile(best["panel_path"], final_outline)

        # Post-outlining deterministic 5-dimension A/B/C grading on the best iteration state
        if best_snap is not None:
            tb.restore(best_snap)

        # Mode B (post_audit): standalone 1-2 round interactive MGE subtraction & counter-image audit
        mge_audit_block: dict[str, Any] | None = None
        if self.config.mge_mode == "post_audit":
            mge_audit_block, audit_tokens = self._run_mge_post_audit(tb, sample, final_outline, out_dir)
            total_tokens += audit_tokens
        elif is_integrated_mge and tb.last_mge_result is not None:
            mge_audit_block = {
                "mode": self.config.mge_mode,
                "final_mge": tb.last_mge_result.to_summary_dict(),
                "final_mge_panel_path": str(best_mge_panel_path) if best_mge_panel_path is not None else None,
                **({"final_verdict": latest_mge_verdict} if latest_mge_verdict else {}),
            }

        grading_features = compute_grading_features(tb)
        grading_scorecard = score_lens_grade(grading_features)

        grading_block: dict[str, Any] = {
            "pred_grade": grading_scorecard["scorecard_grade"],
            "scorecard": grading_scorecard,
            "features": grading_features,
        }
        if self.config.use_physics_rule_grader:
            ext_feats = compute_extended_morphology_features(
                sample,
                best["state"],
                {"best_overall_score": best["evaluation"]["overall_score"]},
            )
            grading_features.update(ext_feats)
            if (
                tb.color_workbench is not None
                and tb.color_workbench.blue_excess_snr is not None
                and tb.last_mge_result is not None
                and tb.last_mge_result.arc_mask.any()
            ):
                bvals = tb.color_workbench.blue_excess_snr[tb.last_mge_result.arc_mask]
                bvals = bvals[np.isfinite(bvals)]
                if bvals.size:
                    grading_features["mge_bex_arc_p90"] = float(np.percentile(bvals, 90))
            vlm_audit = None
            if self.config.use_vlm_morphological_audit:
                scorer = VLMRedFlagScorer(self.client, prompt_version="v1")
                vlm_audit = scorer.score_sample(final_outline, grading_features)
                total_tokens += int((vlm_audit.get("usage") or {}).get("total_tokens", 0))
            mge_summ = (mge_audit_block or {}).get("final_mge")
            mge_verd = (mge_audit_block or {}).get("final_verdict")
            rule_res = score_physics_rule_grade(
                grading_features,
                mge_summary=mge_summ,
                mge_verdict=mge_verd,
                vlm_audit=vlm_audit,
            )
            grading_block["pred_grade"] = rule_res["rule_grade"]
            grading_block["rule_trace"] = rule_res
            if vlm_audit is not None:
                grading_block["morphological_audit"] = vlm_audit
        elif self.config.use_unified_zenodo_grader:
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

        # Export ordered closed contour pixel trajectories (native xy) for best state
        final_contours = tb.export_contours()
        contours_path = out_dir / "contours.json"
        contours_path.write_text(json.dumps(final_contours, ensure_ascii=False, indent=2), encoding="utf-8")

        # Collect any test_lens_hypothesis results from iterations for the system summary
        hypothesis_logs: list[dict[str, Any]] = []
        for it_rec in iterations:
            for ar in it_rec.get("action_results") or []:
                act = ar.get("action")
                if isinstance(act, dict) and act.get("tool") == "test_lens_hypothesis":
                    res_obj = ar.get("result")
                    if isinstance(res_obj, dict):
                        hypothesis_logs.append({
                            "iteration": it_rec.get("iteration"),
                            "region_ids": res_obj.get("region_ids"),
                            "hypothesis_verdict": res_obj.get("hypothesis_verdict"),
                            "sie_fitted_theta_e_arcsec": res_obj.get("sie_fitted_theta_e_arcsec"),
                            "sie_normalized_scatter": res_obj.get("sie_normalized_scatter"),
                            "liouville_sb_spread_mag": res_obj.get("liouville_sb_spread_mag"),
                            "outlier_regions": res_obj.get("outlier_regions"),
                        })

        system_summary_text: str | None = None
        system_summary_path: Path | None = None
        if self.config.generate_system_summary:
            system_summary_path = out_dir / "system_summary.md"
            system_summary_text, summ_tokens = generate_sample_system_summary(
                self.client,
                sample_id=sample.sample_id,
                best_state=best["state"],
                grading=grading_block,
                mge_audit=mge_audit_block,
                hypothesis_logs=hypothesis_logs,
                best_evaluation=best["evaluation"],
                out_path=system_summary_path,
            )
            total_tokens += summ_tokens

        result = {
            "sample_id": sample.sample_id,
            "category": category,
            "strategy_version": self.config.version,
            "mge_mode": self.config.mge_mode,
            "fg_stage0": fg_stage0_record,
            "num_iterations": len(iterations),
            "best_iteration": best["iteration"],
            "initial_overall_score": iterations[0]["evaluation"]["overall_score"],
            "best_overall_score": best["evaluation"]["overall_score"],
            "score_gain": round(best["evaluation"]["overall_score"] - iterations[0]["evaluation"]["overall_score"], 2),
            "best_evaluation": best["evaluation"],
            "mge_audit": mge_audit_block,
            "tree_path": str(tree_path) if tree_path is not None else None,
            "branch_tree": branch_tree_dict,
            "grading": grading_block,
            "final_outline_path": str(final_outline),
            "contours_path": str(contours_path),
            "final_contours": final_contours,
            "system_summary_path": str(system_summary_path) if system_summary_path is not None else None,
            "system_summary": system_summary_text,
            "total_tokens": total_tokens,
            "iterations": iterations,
        }
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def _run_fg_stage0(
        self,
        tb: LensToolbox,
        sample: Any,
        out_dir: Path,
        *,
        is_integrated_mge: bool,
    ) -> tuple[dict[str, Any], int]:
        """Stage 0: Unanchored Agent FG locate -> MGE preview fit -> Agent confirm (max 1 adjust)."""
        stage0_tokens = 0
        raw_panel = render_raw_fg_locator_panel(sample, out_dir / "stage0_raw.png", crop_half=75)
        h, w = sample.data.shape
        locate_text = (
            f"图像尺寸为 {w}×{h}（图心 [{w/2.0:.1f}, {h/2.0:.1f}]，像素尺度 {tb.pixel_scale_arcsec:.3f}\"/px）。\n"
            "请观察下方 2 联原始图像，判断真正的主前景透镜星系位置 `fg_center_xy` 与 `fit_mode`，输出严格 JSON。"
        )
        loc_dec, loc_usage, _ = self.client.chat_json(
            system_prompt=FG_STAGE0_LOCATE_PROMPT,
            user_text=locate_text,
            image_paths=[raw_panel],
            max_tokens=8192,
        )
        stage0_tokens += int(loc_usage.get("total_tokens", 0))

        raw_xy = loc_dec.get("fg_center_xy")
        fg_hint: tuple[float, float] | None = None
        empty_sky_fallback = False

        def _guard_empty_sky(xy: tuple[float, float] | None) -> tuple[float, float] | None:
            nonlocal empty_sky_fallback
            if xy is None:
                return None
            dist_from_center = float(np.hypot(xy[0] - w / 2.0, xy[1] - h / 2.0))
            if dist_from_center <= 15.0:
                return xy
            ix, iy = int(round(xy[0])), int(round(xy[1]))
            x0, x1 = max(0, ix - 6), min(w, ix + 7)
            y0, y1 = max(0, iy - 6), min(h, iy + 7)
            bg_med = float(np.median(sample.data))
            patch_snr = (sample.data[y0:y1, x0:x1] - bg_med) / np.maximum(sample.rms[y0:y1, x0:x1], 1e-8)
            if patch_snr.size == 0 or float(np.nanmax(patch_snr)) < 5.0:
                empty_sky_fallback = True
                return (w / 2.0, h / 2.0)
            return xy

        if isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2:
            fg_hint = _guard_empty_sky((
                float(np.clip(float(raw_xy[0]), 5.0, w - 6.0)),
                float(np.clip(float(raw_xy[1]), 5.0, h - 6.0)),
            ))
        fit_mode = str(loc_dec.get("fit_mode") or "elliptical").strip().lower()
        if fit_mode not in ("elliptical", "edge_on", "multi_core"):
            fit_mode = "elliptical"

        tb.auto_init(
            init_snr_thresh=self.config.init_snr_thresh,
            max_init_candidates=self.config.max_init_candidates,
            use_nn_preselector=self.config.use_nn_preselector,
            nn_prob_thresh=self.config.nn_prob_thresh,
            use_topo_peaks=self.config.use_topo_peaks,
            use_color_ellipse=self.config.use_color_ellipse,
            fg_center_hint=fg_hint,
        )
        mge_preview_path: Path | None = None
        if is_integrated_mge:
            # Stage 0 precedes Agent-verified detections; do not mask unverified auto_init seeds
            # (which may sit on an unsubtracted thin-disk tip and blind MGE from fitting the disk).
            tb.mge_subtract(
                center_xy=tb.fg_center_xy,
                core_radius_px=3.5,
                fit_mode=fit_mode,
                mask_existing_detections=False,
                refine_centroid=True,
                apply_to_residual=True,
            )
            if tb.last_mge_result is not None:
                mge_preview_path = render_mge_diagnostic(
                    sample.data,
                    tb.rms,
                    tb.last_mge_result,
                    out_dir / "stage0_mge_preview.png",
                    title_prefix="[Stage 0 Preview] ",
                )

        confirm_dec: dict[str, Any] = {"confirmed": True, "reasoning": "MGE preview skipped"}
        adjusted = False
        if mge_preview_path is not None and tb.last_mge_result is not None:
            mge_summ = tb.last_mge_result.to_summary_dict()
            confirm_payload = {
                "stage0_locate": {
                    "fg_center_xy": list(fg_hint) if fg_hint is not None else None,
                    "fit_mode": fit_mode,
                    "is_center_actually_arc": bool(loc_dec.get("is_center_actually_arc", False)),
                },
                "mge_fitted": {
                    "center_xy": mge_summ.get("center_xy"),
                    "axis_ratio_q": mge_summ.get("axis_ratio_q"),
                    "pa_deg": mge_summ.get("pa_deg"),
                    "fit_mode": mge_summ.get("fit_mode"),
                    "core_dipole_score": mge_summ.get("core_dipole_score"),
                    "core_dipole_alert": mge_summ.get("core_dipole_alert"),
                },
            }
            confirm_dec, conf_usage, _ = self.client.chat_json(
                system_prompt=FG_STAGE0_CONFIRM_PROMPT,
                user_text=(
                    f"Stage 0 MGE 拟合摘要：\n{json.dumps(confirm_payload, ensure_ascii=False)}\n"
                    "请对照图 1（原图）与图 2（MGE 预拟合残差）确认前景是否基本 OK，输出严格 JSON。"
                ),
                image_paths=[raw_panel, mge_preview_path],
                max_tokens=8192,
            )
            stage0_tokens += int(conf_usage.get("total_tokens", 0))

            if not bool(confirm_dec.get("confirmed", True)):
                adj_xy_raw = confirm_dec.get("adjust_center_xy")
                adj_xy = fg_hint
                moved_far = False
                if isinstance(adj_xy_raw, (list, tuple)) and len(adj_xy_raw) >= 2:
                    adj_xy = _guard_empty_sky((
                        float(np.clip(float(adj_xy_raw[0]), 5.0, w - 6.0)),
                        float(np.clip(float(adj_xy_raw[1]), 5.0, h - 6.0)),
                    ))
                    if fg_hint is None or (adj_xy is not None and np.hypot(adj_xy[0] - fg_hint[0], adj_xy[1] - fg_hint[1]) > 4.0):
                        moved_far = True
                adj_mode = str(confirm_dec.get("adjust_fit_mode") or fit_mode).strip().lower()
                if adj_mode not in ("elliptical", "edge_on", "multi_core"):
                    adj_mode = fit_mode
                adj_boxes = confirm_dec.get("exclude_boxes") or None
                if moved_far:
                    tb.auto_init(
                        init_snr_thresh=self.config.init_snr_thresh,
                        max_init_candidates=self.config.max_init_candidates,
                        use_nn_preselector=self.config.use_nn_preselector,
                        nn_prob_thresh=self.config.nn_prob_thresh,
                        use_topo_peaks=self.config.use_topo_peaks,
                        use_color_ellipse=self.config.use_color_ellipse,
                        fg_center_hint=adj_xy,
                    )
                tb.mge_subtract(
                    center_xy=tb.fg_center_xy if moved_far else adj_xy,
                    core_radius_px=3.5,
                    fit_mode=adj_mode,
                    exclude_boxes=adj_boxes,
                    mask_existing_detections=False,
                    refine_centroid=True,
                    apply_to_residual=True,
                )
                adjusted = True

        return {
            "mode": self.config.fg_confirm_mode,
            "raw_panel_path": str(raw_panel),
            "mge_preview_path": str(mge_preview_path) if mge_preview_path is not None else None,
            "locate": loc_dec,
            "confirm": confirm_dec,
            "adjusted": adjusted,
            "empty_sky_fallback": empty_sky_fallback,
            "final_fg_center_xy": [round(tb.fg_center_xy[0], 2), round(tb.fg_center_xy[1], 2)],
            "tokens": stage0_tokens,
        }, stage0_tokens

    def _run_mge_post_audit(
        self,
        tb: LensToolbox,
        sample: Any,
        final_outline_path: Path,
        out_dir: Path,
    ) -> tuple[dict[str, Any], int]:
        """Mode B: standalone interactive MGE foreground subtraction & counter-image audit sub-loop."""
        max_rounds = max(1, int(self.config.mge_max_audit_rounds))
        audit_tokens = 0
        rounds: list[dict[str, Any]] = []

        # Initial non-destructive MGE pass using best outlining detections as exclusion masks
        cur_params: dict[str, Any] = {
            "center_xy": None,
            "core_radius_px": 3.5,
            "fit_mode": "elliptical",
            "exclude_boxes": None,
            "mask_existing_detections": True,
            "refine_centroid": True,
        }
        last_verdict: dict[str, Any] = {}
        last_panel: Path | None = None

        for r_idx in range(max_rounds):
            tb.mge_subtract(
                center_xy=cur_params.get("center_xy"),
                core_radius_px=float(cur_params.get("core_radius_px", 3.5)),
                fit_mode=str(cur_params.get("fit_mode", "elliptical")),
                exclude_boxes=cur_params.get("exclude_boxes"),
                mask_existing_detections=bool(cur_params.get("mask_existing_detections", True)),
                refine_centroid=bool(cur_params.get("refine_centroid", True)),
                apply_to_residual=False,
            )
            assert tb.last_mge_result is not None
            mge_summary = tb.last_mge_result.to_summary_dict()
            mge_panel = render_mge_diagnostic(
                sample.data,
                tb.rms,
                tb.last_mge_result,
                out_dir / f"mge_audit_{r_idx}.png",
                title_prefix=f"[Audit R{r_idx}] ",
            )
            last_panel = mge_panel

            payload = {
                "audit_round": r_idx,
                "remaining_rounds": max_rounds - 1 - r_idx,
                "current_mge_params": cur_params,
                "mge_summary": mge_summary,
                "outlining_detections": [
                    {"id": d.id, "kind": d.kind, "radius_px": d.metrics.get("radius_px"), "peak_snr": d.metrics.get("peak_snr")}
                    for d in tb.detections.values()
                ],
            }
            decision, usage, _ = self.client.chat_json(
                system_prompt=MGE_POST_AUDIT_PROMPT,
                user_text=f"MGE 后置审查数据：\n{json.dumps(payload, ensure_ascii=False)}\n请结合图 1（圈选图）与图 2（MGE 残差图）输出审查 JSON。",
                image_paths=[final_outline_path, mge_panel],
                max_tokens=12288,
            )
            audit_tokens += int(usage.get("total_tokens", 0))
            last_verdict = decision.get("verdict") or {}
            rounds.append({
                "round": r_idx,
                "params": dict(cur_params),
                "mge_summary": mge_summary,
                "panel_path": str(mge_panel),
                "observation": decision.get("observation", ""),
                "stop": bool(decision.get("stop", False)),
                "next_action": decision.get("mge_action"),
                "verdict": last_verdict,
                "usage": usage,
            })

            if decision.get("stop") or r_idx == max_rounds - 1 or not decision.get("mge_action"):
                break
            nxt = decision["mge_action"]
            cur_params = {
                "center_xy": nxt.get("center_xy"),
                "core_radius_px": float(nxt.get("core_radius_px", cur_params["core_radius_px"])),
                "fit_mode": str(nxt.get("fit_mode", cur_params["fit_mode"])),
                "exclude_boxes": nxt.get("exclude_boxes"),
                "mask_existing_detections": bool(nxt.get("mask_existing_detections", True)),
                "refine_centroid": bool(nxt.get("refine_centroid", True)),
            }

        return {
            "mode": "post_audit",
            "num_rounds": len(rounds),
            "final_mge": tb.last_mge_result.to_summary_dict() if tb.last_mge_result is not None else None,
            "final_mge_panel_path": str(last_panel) if last_panel is not None else None,
            "final_verdict": last_verdict,
            "rounds": rounds,
        }, audit_tokens
