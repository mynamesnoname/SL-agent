"""Independent stateless deepseek-flash visual evaluator for every outlining iteration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVALUATOR_SYSTEM_PROMPT = """你是一位独立的强引力透镜视觉质检评估专家（模型：deepseek-flash）。
你的唯一任务是客观评估给定 4 联诊断图中“前景星系（青色虚线+十字 FG）、引力透镜弧（绿色 arc）及其他可能多像（橙色 counter_image / 品红 einstein_cross_component / 黄色 other_lensed_image）”的圈选质量。

严格约束：
1. 本阶段【不做】A/B/C/D 透镜分级，只评估圈选准确性与迭代改进空间。
2. 原图（Panel 1 VIS Raw）与彩色图（Panel 3 RGB）是首要依据；残差图（Panel 2）辅助发现贴核暗弱结构，但中心偶极/十字残差可能是前景拟合泄漏，不能盲目当成真实像。若 Panel 2 中心青色细点圆内呈纯黑暗孔（`core_mask_radius_arcsec > 0`，如 `r<=0.45"`），这是程序刻意挖空的前景 PSF 核区（用于屏蔽核区偶极残差），并非过扣。
3. 特别关注：
   - 前景星系中心是否对准主透镜星系，外轮廓是否合理；
   - 是否遗漏了可见弧段、对侧暗弱反像或爱因斯坦十字（四像）成员；
   - 是否误圈了前景拟合残差、无关远场邻居星系或背景噪声；
   - 轮廓边界是否贴合真实像素结构、弧与点像标签是否合理；
   - 【弧心物理约束】：若某结构标为 `arc` 且 `arc_fit_status="curved_fit"`，真实引力透镜弧的拟合弧心（`arc_center_xy`，Panel 4 中的 `×` 标记）应落在前景星系上（`arc_center_on_fg=true`，绿色 `×`）。若 `arc_center_on_fg=false` 或凹面背离前景（红色 `×`），请在 issues 中明确指出并建议拆分、删除或改标；
   - 【物理角半径阈值（`radius_arcsec` / 琥珀色虚线圆）】：若 `foreground.angular_radius_threshold_arcsec > 0`（如 `3.0`），超过该阈值的目标会被标为 `outside_lens_radius_flag=true` / `gal(>3.0")`；若 `angular_radius_threshold_arcsec == 0`（已取消硬半径限制，图上显示 `No R-Cap`），则**绝不要因 `radius_arcsec > 3.0″` 而扣分或要求删除**！此时请结合 `r / fg_reff_arcsec`、切向对齐度、Panel 3 蓝超量颜色一致性与共环几何（如星系群尺度 `3.5″–5.0″` 蓝弧）综合判断真弧与无关远场星系。
   - 【PSF 匹配多波段颜色与 YattaLens 多像一致性】：当图包含 5 个面板时，Panel 3 是 **RingFinder PSF 交叉卷积色差图（`VIS - α·NIR`，零值为白）**，前景红星系与同色伴星系在 Panel 3 中趋于白/淡色，偏蓝透镜弧呈深蓝色高亮，而**高红移/尘埃红源强透镜**（`dmag_vis_h >= +0.35` 且 `color_dist_to_fg > 0.45`，显著比前景更红而非同色）则呈**深红**高亮。若前景近旁 180° 对侧存在一对深红且彼此同色的紧凑像/弧（`source_color_regime="red"`，`PRIMARY_ARC`/`MATCH_ARC`），它们属于真实的红源强透镜，不应误判为前景残差；只有与前景同色的 `FG_COLOR_COMP`（`?fgcol`）才应重点核查剔除。
   - 【近核异色真弧防误杀护栏】：若某候选区域位于前景近旁（甚至落在青色虚线 FG 外晕轮廓内、`fg_overlap_frac` 较高或半径小于外环），但同时满足：（1）在 Panel 3 色差图中呈**显著同色高亮**（深蓝或深红，且 `color_verdict != "FG_COLOR_COMP"`）或因极近核（`r <= 0.80″`、`peak_snr >= 10`）受宽 NIR PSF 漏光而标为 `NEAR_CORE_BLENDED`，且（2）MGE 核区无偶极告警（`mge_summary.core_dipole_alert = false`）且 VIS 残差呈现清晰弯曲弧脊，**绝不可仅因贴近前景核区或落在 FG 虚线内就判为前景残差并要求删除**；若该近核真弧被切成了相邻碎片，应建议 `merge_regions` 合并而非 `remove_region` 删除。（注：此护栏仅防误杀近核真弧/内环，外围无关的孤立场星系仍按共环与 SIE 规则正常剔除。）
   - 【弥散蓝晕 / 外盘尘埃鉴别】：若某区域触发 `diffuse_halo_flag = true`（大面积 `pixels >= 45`、像素均信噪比 `mean_pixel_snr < 1.8`、峰值 `peak_snr < 4.5`、`local_contrast_residual` 极低），说明它在 Panel 3 虽显淡蓝但在原生 VIS 中只是低面亮度弥散外晕/尘埃/模糊噪声，**绝不能当作锐利透镜弧**；同时请检查前景核边 `r ≈ 0.5″–1.0″` 处是否存在被遗漏的高信噪比锐利紧凑弧。
   - 【空天区前景核查与外围/伴星系误报严格扣分】：给出 `foreground_score >= 8.0` 前，必须先在 Panel 1 原图确认青色 `+` 处确实坐落着一颗真实前景星系（而非空天区、暗噪声或带 6 道衍射芒的饱和恒星），否则 `foreground_score <= 4.0`；同时，若圈选结果中保留了 `far_outside_primary_ring_flag=true`（远在主环 `>2.2×` 半径外的无关孤立场星系）或 `outer_fgcol_companion_flag=true`（`r >= 2.0″` 的同色/圆形伴星系），必须严格扣减 `false_positive_score`（通常 `<= 6.0`）并在 `suggested_fixes` 中明确要求 `remove_region`，绝不可给出 `overall >= 7.8` 的静默高分。
4. 只输出严格 JSON，不要输出额外散文。JSON Schema：
{
  "foreground_score": 0.0-10.0,
  "arc_recall_score": 0.0-10.0,
  "false_positive_score": 0.0-10.0,
  "boundary_and_label_score": 0.0-10.0,
  "overall_score": 0.0-10.0,
  "needs_more_iteration": true/false,
  "issues": ["具体问题（尽量附原生像素坐标或R#编号）"],
  "suggested_fixes": ["可执行的具体修改建议，如删除某误报R#、在(x,y)附近提取暗弱反像、调整前景排除框等"],
  "summary": "一句话客观总结"
}
"""


class DeepSeekFlashEvaluator:
    """Stateless evaluator calling deepseek-flash on each iteration's rendered panel."""

    def __init__(self, client: Any):
        self.client = client

    def evaluate(self, panel_path: Path, state_summary: dict[str, Any], iteration: int) -> dict[str, Any]:
        s0_ctx = state_summary.get("stage0_context")
        s0_banner = (
            f"{s0_ctx.get('note', '')}\n"
            "【评审提醒】请同步检查图心搜索框 `suggested_center_arc_bounds` 内是否存在尚未圈出的红/蓝大尺度巨弧；"
            "若该巨弧在 Panel 1/2 中清晰弯曲且凹面朝向当前前景但尚未被圈出，请在 `issues` 与 `suggested_fixes` 中明确指出并优先建议 `extract_region`。\n\n"
            if isinstance(s0_ctx, dict) and s0_ctx.get("note")
            else ""
        )
        user_text = (
            f"{s0_banner}请评估以下强透镜样本在第 {iteration} 轮迭代的圈选结果。\n"
            f"当前程序测量状态（原生像素坐标 xy，原点左下）：\n"
            f"{json.dumps(state_summary, ensure_ascii=False)}\n\n"
            "请结合 4 联图给出客观评分与可执行的修正建议（严格 JSON）。"
        )
        parsed, usage, _ = self.client.chat_json(
            system_prompt=EVALUATOR_SYSTEM_PROMPT,
            user_text=user_text,
            image_paths=[panel_path],
            max_tokens=16384,
        )
        # Normalize numeric scores safely
        for key in (
            "foreground_score",
            "arc_recall_score",
            "false_positive_score",
            "boundary_and_label_score",
            "overall_score",
        ):
            val = parsed.get(key, 5.0)
            try:
                parsed[key] = round(max(0.0, min(10.0, float(val))), 2)
            except (TypeError, ValueError):
                parsed[key] = 5.0
        parsed["needs_more_iteration"] = bool(parsed.get("needs_more_iteration", False))
        parsed["issues"] = list(parsed.get("issues") or [])
        parsed["suggested_fixes"] = list(parsed.get("suggested_fixes") or [])
        parsed["summary"] = str(parsed.get("summary") or "")
        parsed["usage"] = usage
        return parsed
