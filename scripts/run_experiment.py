"""Batch runner for training-set tuning and frozen test-set evaluation using deepseek-flash."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any
import numpy as np

from sl_vision.agent import IterativeLensAgent, StrategyConfig
from sl_vision.llm_client import DeepSeekVisionClient
from sl_vision.reporter import generate_llm_markdown_report

STRATEGIES: dict[str, StrategyConfig] = {
    "v1": StrategyConfig(
        version="v1",
        max_iterations=3,
        init_snr_thresh=2.8,
        max_init_candidates=8,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        prompt_addendum="",
    ),
    "v2": StrategyConfig(
        version="v2",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=6,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "1. 禁止把全部候选删空：如果 Panel 1/2/3 中存在可见弧或反像，删除误报的同时必须保留或补提取真实弧/像。\n"
            "2. 精准剔除误报：凡是 radius_px < 4.5 且 fg_overlap_frac > 0.8 且 local_contrast_raw <= 0 的核区偶极残差，优先 remove_region；"
            "凡是 radius_px > 42 且在 RGB 中颜色与前景相似的孤立场星系，优先移除。\n"
            "3. 消除重叠与碎片：同一条弯曲弧被拆成多个紧邻/重叠 R# 时，用 merge_regions 合并为一条完整 arc；若弧与橙黄伴星系粘连，用 split_region(by_peaks=True) 拆分后移除伴星系。\n"
            "4. 补全暗弱反像与爱因斯坦十字：沿主弧对称方位角（azimuth_deg + 180°）及垂直方位角（±90°）在相近半径处仔细检查残差与 RGB，"
            "用 add_point_source(snr_thresh=1.6) 或 extract_region(snr_thresh=1.8) 补齐遗漏点像，严格使用合法 kind（arc / counter_image / einstein_cross_component / other_lensed_image）。"
        ),
    ),
    "v3": StrategyConfig(
        version="v3",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=6,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "1. 严格应用【弧心落于前景】物理校验：检查每个 arc 候选的 arc_center_on_fg、concavity_toward_fg、arc_center_offset_from_fg_px 以及 Panel 4 的弧心 × 标记。"
            "若 arc_fit_status='curved_fit' 且 arc_center_on_fg=false（红色 ×）：判断是粘连了伴星系（优先 split_region(by_peaks=True) 剥离后保留真实弧段）、还是非透镜直条/背景星系（remove_region）、或是紧致点像被误标为 arc（relabel_region）。\n"
            "2. 禁止把全部候选删空：如果 Panel 1/2/3 中存在可见弧或反像，删除误报的同时必须保留或补提取真实弧/像。\n"
            "3. 精准剔除误报：凡是 radius_px < 4.5 且 fg_overlap_frac > 0.8 且 local_contrast_raw <= 0 的核区偶极残差优先 remove_region；"
            "凡是 radius_px > 42 且在 RGB 中颜色与前景相似的孤立场星系优先移除。\n"
            "4. 补全暗弱反像与爱因斯坦十字：沿主弧对称方位角（azimuth_deg + 180°）及垂直方位角（±90°）在相近半径处仔细检查残差与 RGB，"
            "用 add_point_source(snr_thresh=1.6) 或 extract_region(snr_thresh=1.8) 补齐遗漏点像，严格使用合法 kind。"
        ),
    ),
    "v4": StrategyConfig(
        version="v4",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=True,
        nn_prob_thresh=None,  # uses bundled model's calibrated 0.777 threshold
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "0. 本轮 Iter 0 候选由原仓库内置的像素级神经网络集成模型（MLP16, nn_mean_prob/nn_max_prob）预选生成；"
            "NN 概率高代表像素响应强，但仍须结合原图/RGB与弧心几何校验剔除前景残差或无关星系。\n"
            "1. 严格应用【弧心落于前景】物理校验：检查每个 arc 候选的 arc_center_on_fg、concavity_toward_fg、arc_center_offset_from_fg_px 以及 Panel 4 的弧心 × 标记。"
            "若 arc_fit_status='curved_fit' 且 arc_center_on_fg=false（红色 ×）：判断是粘连了伴星系（优先 split_region(by_peaks=True) 剥离后保留真实弧段）、还是非透镜直条/背景星系（remove_region）、或是紧致点像被误标为 arc（relabel_region）。\n"
            "2. 禁止把全部候选删空：如果 Panel 1/2/3 中存在可见弧或反像，删除误报的同时必须保留或补提取真实弧/像。\n"
            "3. 精准剔除误报：凡是 radius_px < 4.5 且 fg_overlap_frac > 0.8 且 local_contrast_raw <= 0 的核区偶极残差优先 remove_region；"
            "凡是 radius_px > 42 且在 RGB 中颜色与前景相似的孤立场星系优先移除。\n"
            "4. 补全暗弱反像与爱因斯坦十字：沿主弧对称方位角（azimuth_deg + 180°）及垂直方位角（±90°）在相近半径处仔细检查残差与 RGB，"
            "用 add_point_source(snr_thresh=1.6) 或 extract_region(snr_thresh=1.8) 补齐遗漏点像，严格使用合法 kind。"
        ),
    ),
    "v5": StrategyConfig(
        version="v5",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=True,
        nn_prob_thresh=None,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "0. 本轮 Iter 0 候选由原仓库 MLP16 神经网络（含暗弱样本自适应降阈 0.58）预选生成。\n"
            "1. 重点核查【椭圆伴星系警告（interloper_galaxy_flag=true / Panel 4 黄色 ?gal 标记）】：程序已计算 ellipse_iou、solidity、self_symmetry_180 与 RGB 颜色差（rgb_color_dist_to_fg / blue_excess_vs_fg）。"
            "凡带 ?gal 警告的目标：\n"
            "   - 若在 Panel 3 RGB 中颜色接近前景（偏黄/橙，blue_excess_vs_fg<=0.03）或孤立在环带外，属于周围椭圆伴星系/场星系，必须 remove_region；\n"
            "   - 若与真弧粘连，用 split_region(by_peaks=True) 剥离伴星系后删除伴星系；\n"
            "   - 只有当它明显偏蓝（blue_excess_vs_fg>0.04）且与主弧处于对称反像/十字位置时，才保留并 relabel_region 为 counter_image 或 einstein_cross_component（不要标为 arc）。\n"
            "2. 严格应用【弧心落于前景】物理校验：检查 arc_center_on_fg 与 Panel 4 的 × 标记（绿=在前景，红=偏离）。\n"
            "3. 禁止把全部候选删空；沿主弧对称（azimuth_deg + 180°）与垂直方位（±90°）补全暗弱反像或爱因斯坦十字成员。"
        ),
    ),
    "v6": StrategyConfig(
        version="v6",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=True,
        nn_prob_thresh=None,
        use_topo_peaks=True,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "0. 本轮采用【高分辨 VIS 3D 等高线切片山峰/山谷（0D持续同调）+ MLP16 预选 + FITS 多波段 VIS/NIR_H 颜色验身】协同策略：\n"
            "   - Iter 0 已用 MLP16 与高显著度 3D 残差山峰（topo_3d_peak_seed）联合预选；如发现漏检的暗弱弧段或紧贴前景的爱因斯坦十字山峰，优先调用 extract_topo_peaks(bounds, min_persistence=1.3, foot_snr=1.5) 精准提取完整流域。\n"
            "   - 善用 FITS 校准颜色比值 vis_to_nirh_vs_fg（>1.35 表示在标定流量上显著比前景偏蓝，强烈支持背景透镜源；0.7~1.15 表示与前景同色偏红/黄，疑似伴星系或前景残差）。\n"
            "1. 重点核查【椭圆伴星系警告（?gal）】与【弧心落于前景（× 标记）】：对带 ?gal 且颜色不偏蓝的孤立椭圆目标执行 remove_region；粘连在弧上的伴星系用 split_region(by_peaks=True) 剥离；弧心红 × 目标核查后拆分/删除/改标。\n"
            "2. 禁止把全部候选删空；对偏蓝且与主弧对称的紧凑像标注为 counter_image 或 einstein_cross_component（不触发 ?gal）。"
        ),
    ),
    "v7": StrategyConfig(
        version="v7",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=False,
        use_topo_peaks=True,
        angular_radius_threshold_arcsec=3.0,
        core_mask_radius_arcsec=0.0,
        core_mask_mode="none",
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "0. 本轮已【关闭原 MLP16 神经网络】，纯采用【VIS 残差 3D 等高线切片山峰/山谷（0D持续同调）+ FITS WCS 物理角半径（radius_arcsec）+ VIS/NIR_H 颜色比值】协同策略。\n"
            "1. 严格执行【3.0″ 物理角半径阈值（Panel 2/4 琥珀色虚线圆）】：星系级强透镜爱因斯坦半径典型为 0.5″~2.5″（最大阈值设定为 3.0″）。"
            "凡是 outside_lens_radius_flag=true（图中标为 gal(>3.0\")）的目标，默认视为外围无关其他星系，直接 remove_region（仅当 Panel 1/3 明显是巨型星系群/星系团且存在清晰同心大弧时才可破例保留）。\n"
            "2. 结合【弧心落于前景（× 标记）】、【椭圆伴星系警告（?gal）】与【VIS/NIR_H 颜色比值 vis_to_nirh_vs_fg（>1.35 偏蓝）】：剔除 3.0″ 内的核区偶极残差与黄/橙色伴星系；粘连伴星系用 split_region(by_peaks=True) 剥离。\n"
            "3. 若 3.0″ 黄金环带（0.4″~3.0″）内仍有漏检弧段或对侧反像/爱因斯坦十字成员，调用 extract_topo_peaks(bounds, min_persistence=1.2, foot_snr=1.5) 或 add_point_source(snr_thresh=1.6) 精准补齐。"
        ),
    ),
    "v8": StrategyConfig(
        version="v8",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=False,
        use_topo_peaks=True,
        angular_radius_threshold_arcsec=3.0,
        core_mask_radius_arcsec=0.45,
        core_mask_mode="fixed",
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "0. 本轮采用【无神经网络 + 紧核挖空（r<=0.45\" PSF 核区暗孔掩膜）+ VIS 残差 3D 等高线切片（0D持续同调）+ 3.0″ WCS 角半径阈值 + VIS/NIR_H 颜色比值】协同策略。\n"
            "   - Panel 2 中心青色细点圆内的纯黑暗孔（r<=0.45\"）是程序刻意挖空的前景 PSF 核区，用于彻底屏蔽核区偶极假残差并保护紧贴核外的紧凑内弧（如 0.5″~1.0″ 处的爱因斯坦环/内弧），不属于过扣。\n"
            "1. 严格执行【3.0″ 物理角半径阈值（Panel 2/4 琥珀色虚线圆）】：凡是 outside_lens_radius_flag=true（图中标为 gal(>3.0\")）的目标，默认视为外围无关其他星系，直接 remove_region（仅当 Panel 1/3 明显是巨型星系群/星系团且存在清晰同心大弧时才可破例保留）。\n"
            "2. 结合【弧心落于前景（× 标记）】、【椭圆伴星系警告（?gal）】与【VIS/NIR_H 颜色比值 vis_to_nirh_vs_fg（>1.35 偏蓝）】：剔除 3.0″ 内的黄/橙色椭圆伴星系与剩余前景泄漏；若紧贴 0.45″ 核孔外缘出现光滑弯曲、弧心落于前景的内弧（arc_center_on_fg=true），请优先保留并标注为 arc。\n"
            "3. 若 0.45″~3.0″ 黄金环带内仍有漏检弧段或对侧反像/爱因斯坦十字成员，调用 extract_topo_peaks(bounds, min_persistence=1.2, foot_snr=1.5) 或 add_point_source(snr_thresh=1.6) 精准补齐。"
        ),
    ),
    "v9": StrategyConfig(
        version="v9",
        max_iterations=3,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=False,
        use_topo_peaks=True,
        angular_radius_threshold_arcsec=3.0,
        core_mask_radius_arcsec=0.45,
        core_mask_mode="gaussian_3sigma",
        core_mask_n_sigma=3.0,
        stop_score_threshold=8.5,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        prompt_addendum=(
            "0. 本轮采用【无神经网络 + 自适应 2D 高斯前景核 3σ 椭圆挖空 + RingFinder PSF 交叉卷积蓝超量测色 + YattaLens 多像颜色一致性 + 3.0″ WCS 角半径阈值】协同策略。\n"
            "   - Panel 2 中心青色细点椭圆内的纯黑暗孔是程序按原图前景核 2D 高斯 3.0σ 自动挖空的核区（屏蔽偶极假残差、保护紧邻内弧），不属于过扣。\n"
            "   - Panel 3（RingFinder Blue Excess `VIS - αH`）已用官方 PSF 精确匹配分辨率：红/黄前景与同色伴星系在此图中消失（白/红），而真实偏蓝透镜弧、内环与暗弱反像呈深蓝色高亮！\n"
            "1. 严格执行【3.0″ 物理角半径阈值（琥珀色虚线圆）】：凡是 outside_lens_radius_flag=true（`gal(>3.0\")`）的目标，默认视为外围无关其他星系，直接 remove_region。\n"
            "2. 严格执行【YattaLens 多像颜色一致性（`dmag_vis_y/j/h` 负值越蓝，`color_verdict`）】与【弧心落于前景（× 标记）】：\n"
            "   - `color_verdict=\"FG_COLOR_COMP\"`（图中标 `?fgcol`，`color_dist_to_fg <= 0.45`）代表与前景同色的红/黄伴星系或前景残差：除非有极强对称蓝弧证据，否则直接 remove_region！\n"
            "   - `color_verdict` 为 `PRIMARY_ARC` 或 `MATCH_ARC` 且在 3.0″ 内（尤其 `arc_center_on_fg=true`）是强透镜真弧/真反像：优先保留并标注为 `arc` / `counter_image` / `einstein_cross_component`。\n"
            "3. 对照 Panel 3（RingFinder 蓝超量图）：若 3.0″ 黄金环带内存在明显深蓝色高亮结构尚未被圈出，立即调用 extract_topo_peaks(bounds, min_persistence=1.1, foot_snr=1.5) 或 add_point_source(snr_thresh=1.6) 补齐！"
        ),
    ),
    "v10": StrategyConfig(
        version="v10",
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
        prompt_addendum=(
            "0. 本轮采用【无神经网络 + 2D 高斯前景核 3σ 椭圆挖空 + RingFinder PSF 测色 + 颜色空间椭圆轨迹自动补桥/拾取（trace_color_ellipse）+ YattaLens 多像一致性 + 3.0″ 阈值圆】协同策略。\n"
            "   - Iter 0 已自动在 RingFinder 蓝超量空间拟合椭圆轨迹，将断裂的同环蓝弧补桥连成完整弧，并拾取轨迹上漏检的暗弱反像/十字成员；如迭代中弧仍断开或漏像，可再次调用 trace_color_ellipse。\n"
            "   - Panel 2 中心青色细点椭圆内纯黑暗孔为 2D 高斯 3.0σ 核挖空；Panel 3 为 RingFinder PSF 匹配蓝超量图（深蓝=真实偏蓝透镜弧/多像，白/红=前景与红/黄伴星系）。\n"
            "1. 严格执行【3.0″ 物理角半径阈值】：凡 outside_lens_radius_flag=true（`gal(>3.0\")`）的目标，默认视为外围其他星系，直接 remove_region。\n"
            "2. 结合【YattaLens 颜色判定（`color_verdict`）】与【弧心落于前景（× 标记）】：`FG_COLOR_COMP`（`?fgcol`）重点核查剔除；`PRIMARY_ARC`/`MATCH_ARC` 优先保留并精准标注为 `arc`/`counter_image`/`einstein_cross_component`。"
        ),
    ),
    "v11": StrategyConfig(
        version="v11",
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
        use_vlm_morphological_audit=True,
        prompt_addendum=(
            "0. 本轮采用【无神经网络 + 2D 高斯前景核 3σ 椭圆挖空 + RingFinder PSF 测色 + 颜色空间椭圆轨迹自动补桥/拾取（trace_color_ellipse）+ YattaLens 多像一致性 + 3.0″ 阈值圆】协同策略。\n"
            "   - Iter 0 已自动在 RingFinder 蓝超量空间拟合椭圆轨迹，将断裂的同环蓝弧补桥连成完整弧，并拾取轨迹上漏检的暗弱反像/十字成员；如迭代中弧仍断开或漏像，可再次调用 trace_color_ellipse。\n"
            "   - Panel 2 中心青色细点椭圆内纯黑暗孔为 2D 高斯 3.0σ 核挖空；Panel 3 为 RingFinder PSF 匹配蓝超量图（深蓝=真实偏蓝透镜弧/多像，白/红=前景与红/黄伴星系）。\n"
            "1. 严格执行【3.0″ 物理角半径阈值】：凡 outside_lens_radius_flag=true（`gal(>3.0\")`）的目标，默认视为外围其他星系，直接 remove_region。\n"
            "2. 结合【YattaLens 颜色判定（`color_verdict`）】与【弧心落于前景（× 标记）】：`FG_COLOR_COMP`（`?fgcol`）重点核查剔除；`PRIMARY_ARC`/`MATCH_ARC` 优先保留并精准标注为 `arc`/`counter_image`/`einstein_cross_component`。"
        ),
    ),
    "v12_rule": StrategyConfig(
        version="v12_rule",
        max_iterations=4,
        init_snr_thresh=2.6,
        max_init_candidates=8,
        use_nn_preselector=False,
        use_topo_peaks=True,
        use_color_ellipse=True,
        angular_radius_threshold_arcsec=0.0,
        core_mask_radius_arcsec=0.45,
        core_mask_mode="gaussian_3sigma",
        core_mask_n_sigma=3.0,
        stop_score_threshold=8.2,
        pass_eval_feedback=True,
        rollback_on_regression=True,
        mge_mode="integrated_plus",
        fg_confirm_mode="always",
        use_branch_tree=True,
        max_branches=3,
        use_physics_rule_grader=True,
        use_vlm_morphological_audit=False,
        prompt_addendum=(
            "0. 本轮采用【Mode A+ 多波段 PSF-MGE 前景扣减 + 严格交叉 PSF 原图色差 Color Map + 爱因斯坦环总信噪比 + 四门控透明物理规则分级】协同策略。\n"
            "1. 已取消 3.0″ 物理角半径硬限制：允许保留星系群/团尺度的大半径真实异色透镜弧（如 3.0″–5.5″），请结合 Panel 3 色差图与弧心落于前景（× 标记）及 `test_lens_hypothesis` 区分真实大半径透镜弧与无关场星系。\n"
            "2. 结合 MGE 残差图、Panel 3 色差图与【弧心落于前景（× 标记）】：`FG_COLOR_COMP`（与前景同色伴星系）重点核查剔除；`PRIMARY_ARC`/`MATCH_ARC`/`NEAR_CORE_BLENDED` 与 MGE 确证对侧反像优先保留并精准标注。"
        ),
    ),
}


def _grading_metrics(ok_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    pairs = [
        (r["category"], r["grading"]["pred_grade"])
        for r in ok_results
        if r.get("grading") and r["grading"].get("pred_grade") in ("A", "B", "C")
    ]
    if not pairs:
        return None
    n = len(pairs)
    cm = Counter(pairs)
    acc = sum(1 for t, p in pairs if t == p) / max(n, 1)
    f1s = {}
    for c in ("A", "B", "C"):
        tp = cm[(c, c)]
        fp = sum(cm[(t, c)] for t in ("A", "B", "C") if t != c)
        fn = sum(cm[(c, p)] for p in ("A", "B", "C") if p != c)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1s[c] = round(2 * prec * rec / max(prec + rec, 1e-8), 3)
    return {
        "n": n,
        "accuracy": round(acc, 3),
        "macro_f1": round(sum(f1s.values()) / 3.0, 3),
        "per_class_f1": f1s,
        "catastrophic_A_C_flips": cm[("A", "C")] + cm[("C", "A")],
        "confusion_matrix": {t: {p: cm[(t, p)] for p in ("A", "B", "C")} for t in ("A", "B", "C")},
    }


def run_split(
    manifest_path: Path,
    extracted_dir: Path,
    split_name: str,
    strategy_name: str,
    output_dir: Path,
    workers: int = 4,
    limit: int | None = None,
    resume: bool = False,
    llm_report: bool = True,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    records = list(manifest[split_name])
    if limit is not None:
        records = records[:limit]

    cfg = STRATEGIES[strategy_name]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _run_one(rec: dict[str, Any]) -> dict[str, Any]:
        src_cat = rec.get("source_category", rec["category"])
        sample_dir = Path(extracted_dir) / split_name / src_cat / rec["sample_id"]
        if not sample_dir.exists() and src_cat == "unsuccess":
            from sl_vision.paths import DEFAULT_UNSUCCESS_DIR
            alt = DEFAULT_UNSUCCESS_DIR / rec["sample_id"]
            if alt.exists():
                sample_dir = alt
        sample_out = output_dir / f"{rec['category']}_{rec['sample_id']}"
        res_file = sample_out / "result.json"
        outline_file = sample_out / "final_outline.png"
        if resume and res_file.exists() and outline_file.exists() and outline_file.stat().st_size >= 20_000:
            try:
                cached = json.loads(res_file.read_text(encoding="utf-8"))
                if "error" not in cached and "best_overall_score" in cached:
                    cached["_resumed"] = True
                    return cached
            except Exception:
                pass
        client = DeepSeekVisionClient()
        agent = IterativeLensAgent(client, config=cfg)
        try:
            return agent.run_sample(sample_dir, category=rec["category"], out_dir=sample_out)
        except Exception as exc:
            return {
                "sample_id": rec["sample_id"],
                "category": rec["category"],
                "error": f"{type(exc).__name__}: {exc}",
            }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_run_one, rec): rec for rec in records}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if "error" in res:
                print(f"[ERR] {res['category']}/{res['sample_id']}: {res['error']}", flush=True)
            else:
                tag = "RESUMED" if res.get("_resumed") else "OK"
                pg = (res.get("grading") or {}).get("pred_grade", "-")
                print(
                    f"[{tag}] {res['category']}/{res['sample_id']} | "
                    f"iter0={res['initial_overall_score']:.2f} -> best={res['best_overall_score']:.2f} "
                    f"(gain={res['score_gain']:+.2f}, grade={pg}, iters={res['num_iterations']}, tokens={res['total_tokens']})",
                    flush=True,
                )

    results.sort(key=lambda r: (r.get("category", ""), r.get("sample_id", "")))
    ok = [r for r in results if "error" not in r]
    errs = [r for r in results if "error" in r]

    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 3) if vals else 0.0

    gm = _grading_metrics(ok)
    summary = {
        "split": split_name,
        "strategy": strategy_name,
        "total_samples": len(records),
        "succeeded": len(ok),
        "failed": len(errs),
        "mean_initial_overall": _mean([r["initial_overall_score"] for r in ok]),
        "mean_best_overall": _mean([r["best_overall_score"] for r in ok]),
        "mean_score_gain": _mean([r["score_gain"] for r in ok]),
        "mean_foreground_score": _mean([r["best_evaluation"]["foreground_score"] for r in ok]),
        "mean_arc_recall_score": _mean([r["best_evaluation"]["arc_recall_score"] for r in ok]),
        "mean_false_positive_score": _mean([r["best_evaluation"]["false_positive_score"] for r in ok]),
        "mean_boundary_and_label_score": _mean([r["best_evaluation"]["boundary_and_label_score"] for r in ok]),
        "mean_iterations": _mean([r["num_iterations"] for r in ok]),
        "total_tokens": int(sum(r["total_tokens"] for r in ok)),
        "grading_metrics": gm,
        "per_category": {},
        "samples": [
            {
                "sample_id": r["sample_id"],
                "category": r["category"],
                "initial_overall": r.get("initial_overall_score"),
                "best_overall": r.get("best_overall_score"),
                "score_gain": r.get("score_gain"),
                "best_iteration": r.get("best_iteration"),
                "pred_grade": (r.get("grading") or {}).get("pred_grade"),
                "predicted_expert_score": (r.get("grading") or {}).get("predicted_expert_score"),
                "morphological_audit": (r.get("grading") or {}).get("morphological_audit"),
                "scorecard_total": ((r.get("grading") or {}).get("scorecard") or {}).get("scorecard_total"),
                "final_outline_path": r.get("final_outline_path"),
                "issues": r.get("best_evaluation", {}).get("issues", []),
                "rule_path": ((r.get("grading") or {}).get("rule_trace") or {}).get("rule_path"),
                "rule_explanation": ((r.get("grading") or {}).get("rule_trace") or {}).get("explanation"),
                "mge_verdict": ((r.get("mge_audit") or {}).get("final_verdict") or {}).get("counter_image_verdict"),
                "error": r.get("error"),
            }
            for r in results
        ],
    }

    for cat in ("A", "B", "C", "unsuccess"):
        sub = [r for r in ok if r["category"] == cat]
        if sub:
            summary["per_category"][cat] = {
                "count": len(sub),
                "mean_initial_overall": _mean([r["initial_overall_score"] for r in sub]),
                "mean_best_overall": _mean([r["best_overall_score"] for r in sub]),
                "mean_score_gain": _mean([r["score_gain"] for r in sub]),
            }

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# {split_name.upper()} Set Report (Strategy `{strategy_name}`)",
        "",
        f"- Samples: {summary['succeeded']}/{summary['total_samples']} succeeded (failed={summary['failed']})",
        f"- Mean Overall Score (deepseek-flash): **{summary['mean_initial_overall']} -> {summary['mean_best_overall']}** (gain `{summary['mean_score_gain']:+.3f}`)",
        f"- Foreground: {summary['mean_foreground_score']} | Arc Recall: {summary['mean_arc_recall_score']} | FP Control: {summary['mean_false_positive_score']} | Boundary/Label: {summary['mean_boundary_and_label_score']}",
        f"- Mean Iterations: {summary['mean_iterations']} | Total Tokens: {summary['total_tokens']}",
    ]
    if gm is not None:
        lines.append(
            f"- Deterministic 5-Dim A/B/C Grading: Acc = **{gm['accuracy']:.3f}**, Macro-F1 = **{gm['macro_f1']:.3f}**, A↔C flips = `{gm['catastrophic_A_C_flips']}`"
        )
    lines += [
        "",
        "## Per-Category Summary",
        "| Cat | Count | Iter0 Overall | Best Overall | Gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat, stats in summary["per_category"].items():
        lines.append(f"| {cat} | {stats['count']} | {stats['mean_initial_overall']} | {stats['mean_best_overall']} | {stats['mean_score_gain']:+.3f} |")
    if gm is not None:
        lines += ["", "## Deterministic A/B/C Grading Confusion Matrix", "| True \\ Pred | A | B | C |", "|---|---:|---:|---:|"]
        for t in ("A", "B", "C"):
            c = gm["confusion_matrix"][t]
            lines.append(f"| **{t}** | {c['A']} | {c['B']} | {c['C']} |")
    lines += ["", "## Sample Results", "| Cat | Sample | Iter0 | Best | Gain | Pred | Score | Outline |", "|---|---|---:|---:|---:|:---:|---:|---|"]
    for s in summary["samples"]:
        if s["error"]:
            lines.append(f"| {s['category']} | {s['sample_id']} | ERR | ERR | - | - | - | {s['error']} |")
        else:
            lines.append(
                f"| {s['category']} | {s['sample_id']} | {s['initial_overall']} | {s['best_overall']} | "
                f"{s['score_gain']:+.2f} | {s.get('pred_grade') or '-'} | {s.get('scorecard_total') or '-'} | `{s['final_outline_path']}` |"
            )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if llm_report and ok:
        rep_path = generate_llm_markdown_report(DeepSeekVisionClient(), summary, output_dir / "final_llm_report.md")
        summary["llm_report_path"] = str(rep_path)
        (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data_splits/splits.json"))
    parser.add_argument("--extracted", type=Path, default=Path("data_extracted"))
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--strategy", choices=tuple(STRATEGIES.keys()), default="v10")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-llm-report", action="store_true")
    args = parser.parse_args()
    summary = run_split(
        manifest_path=args.manifest,
        extracted_dir=args.extracted,
        split_name=args.split,
        strategy_name=args.strategy,
        output_dir=args.output,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
        llm_report=not args.no_llm_report,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
