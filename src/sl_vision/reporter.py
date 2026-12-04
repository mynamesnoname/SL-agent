"""LLM-powered Markdown report generator summarizing outlining quality and deterministic A/B/C grading results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPORT_SYSTEM_PROMPT = """你是一位强引力透镜巡天项目首席科学家，负责将自动化多模态迭代圈选与后置 A/B/C 确定性分级实验的汇总结果，撰写为一份结构清晰、严谨客观、可直接用于科研汇报与项目归档的中文 **Markdown 实验报告**。

写作要求：
1. 只基于提供的真实统计数据、混淆矩阵与代表样本明细撰写，严禁编造任何未给出的数字或样本编号。
2. 必须包含以下章节：
   - `# 强引力透镜自主迭代圈选与 A/B/C 分级实验报告`（标明划分名称、策略版本、样本总数与成功率）
   - `## 1. 核心结论与总体表现`（高亮 Iter0 → Best 圈选均分增益、前景/弧召回/误报/边界四项得分、确定性 5 维评分卡 A/B/C 准确率、Macro-F1、A↔C 极端误判数）
   - `## 2. 迭代圈选质量分析`（按 A/B/C 三类拆解圈选表现与迭代收益，点评多波段 4 波段加权蓝超量图、2D 高斯 3σ 核挖空与颜色空间椭圆轨迹补桥的贡献）
   - `## 3. 后置确定性 A/B/C 分级表现与混淆矩阵`（完整列出 3×3 混淆矩阵、各类 F1、高分/边界案例特征分析）
   - `## 4. 视觉形态与星系本体干扰复核（VLM Morphological Audit）`（若 JSON 中包含 `vlm_morphological_audit_summary` 且 `audited_samples > 0`，汇总旋涡臂 `spiral_arm`、星暴环 `ring_galaxy`、近邻伴星系 `companion_or_field`、卫星条纹 `satellite_streak` 等风险标记统计及代表性预警样本，供天文学家在透镜建模前参考；若无此数据则简述待启用视觉复核）
   - `## 5. 代表性优秀样本与疑难样本诊断`（引用数据中真实给出的最高分与最低分样本 ID、得分与问题摘要）
   - `## 6. 局限性与下一步迭代建议`（基于真实短板提出 3–4 条可执行的物理/算法优化方向）
3. 请保持行文凝练高效，全文控制在 1800–2600 字以内，避免冗长思维链挤占正文配额，确保第 1 至第 6 节全部完整输出收尾。
4. 直接输出纯 Markdown 正文，不要用 ```markdown 代码块包裹整篇文档。
"""


def _slim_sample(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": s.get("sample_id"),
        "category": s.get("category"),
        "initial_overall": s.get("initial_overall"),
        "best_overall": s.get("best_overall"),
        "score_gain": s.get("score_gain"),
        "pred_grade": s.get("pred_grade"),
        "predicted_expert_score": s.get("predicted_expert_score"),
        "rule_path": s.get("rule_path"),
        "mge_verdict": s.get("mge_verdict"),
        "issues": (s.get("issues") or [])[:2],
    }


def _build_report_payload(summary: dict[str, Any]) -> dict[str, Any]:
    samples = [s for s in summary.get("samples", []) if not s.get("error")]
    sorted_by_outline = sorted(samples, key=lambda s: s.get("best_overall", 0.0))
    lowest_5 = [_slim_sample(s) for s in sorted_by_outline[:5]]
    highest_5 = [_slim_sample(s) for s in sorted_by_outline[-5:][::-1]]
    misgraded = [
        {
            "sample_id": s["sample_id"],
            "true_grade": s["category"],
            "pred_grade": s.get("pred_grade"),
            "scorecard_total": s.get("scorecard_total"),
            "best_outline_score": s.get("best_overall"),
        }
        for s in samples
        if s.get("pred_grade") and s.get("pred_grade") != s.get("category")
    ][:12]
    # Summarize optional VLM morphological galaxy/impostor audit flags for astronomer reference
    audited = [s for s in samples if isinstance(s.get("morphological_audit"), dict)]
    flagged_cases = []
    impostor_counts: dict[str, int] = {}
    for s in audited:
        ma = s["morphological_audit"]
        imp = str(ma.get("impostor_type") or "none")
        impostor_counts[imp] = impostor_counts.get(imp, 0) + 1
        if ma.get("has_galaxy_structure_warning"):
            flagged_cases.append({
                "sample_id": s["sample_id"],
                "pred_grade": s.get("pred_grade"),
                "predicted_expert_score": s.get("predicted_expert_score"),
                "impostor_type": imp,
                "lens_authenticity_score": ma.get("lens_authenticity_score"),
                "reason": ma.get("reason"),
            })
    audit_summary = {
        "audited_samples": len(audited),
        "flagged_warning_count": len(flagged_cases),
        "impostor_type_counts": impostor_counts,
        "sample_flagged_warnings": flagged_cases[:10],
    }
    rule_path_counts: dict[str, int] = {}
    mge_verdict_counts: dict[str, int] = {}
    for s in samples:
        rp = s.get("rule_path")
        if rp:
            rule_path_counts[str(rp)] = rule_path_counts.get(str(rp), 0) + 1
        mv = s.get("mge_verdict")
        if mv:
            mge_verdict_counts[str(mv)] = mge_verdict_counts.get(str(mv), 0) + 1
    if rule_path_counts:
        audit_summary["physics_rule_path_counts"] = rule_path_counts
    if mge_verdict_counts:
        audit_summary["mge_counter_image_verdict_counts"] = mge_verdict_counts

    return {
        "split": summary.get("split"),
        "strategy": summary.get("strategy"),
        "total_samples": summary.get("total_samples"),
        "succeeded": summary.get("succeeded"),
        "failed": summary.get("failed"),
        "outlining_metrics": {
            "mean_initial_overall": summary.get("mean_initial_overall"),
            "mean_best_overall": summary.get("mean_best_overall"),
            "mean_score_gain": summary.get("mean_score_gain"),
            "mean_foreground_score": summary.get("mean_foreground_score"),
            "mean_arc_recall_score": summary.get("mean_arc_recall_score"),
            "mean_false_positive_score": summary.get("mean_false_positive_score"),
            "mean_boundary_and_label_score": summary.get("mean_boundary_and_label_score"),
            "mean_iterations": summary.get("mean_iterations"),
            "total_tokens": summary.get("total_tokens"),
            "per_category": summary.get("per_category"),
        },
        "grading_metrics": summary.get("grading_metrics"),
        "vlm_morphological_audit_summary": audit_summary,
        "highest_5_outline_samples": highest_5,
        "lowest_5_outline_samples": lowest_5,
        "sample_misgraded_cases": misgraded,
    }


def generate_llm_markdown_report(
    client: Any,
    summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Use LLM (deepseek-flash) to synthesize a comprehensive Markdown experiment report."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_report_payload(summary)

    try:
        resp = client.client.chat.completions.create(
            model=client.model,
            messages=[
                {"role": "system", "content": REPORT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "请根据以下真实实验汇总 JSON 撰写完整的中文 Markdown 实验报告：\n\n"
                        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=16384,
        )
        content = (resp.choices[0].message.content or "").strip()
        if content.startswith("```markdown"):
            content = content[len("```markdown"):].strip()
        if content.startswith("```"):
            content = content[3:].strip()
        if content.endswith("```"):
            content = content[:-3].strip()
        if len(content) >= 200:
            out_path.write_text(content + "\n", encoding="utf-8")
            return out_path
    except Exception as exc:
        fallback_note = f"> 注：LLM 报告生成调用异常（`{type(exc).__name__}: {exc}`），以下为确定性回退摘要。\n\n"
    else:
        fallback_note = "> 注：LLM 返回内容过短，以下为确定性回退摘要。\n\n"

    gm = summary.get("grading_metrics") or {}
    lines = [
        f"# 强引力透镜自主迭代圈选与 A/B/C 分级实验报告（{summary.get('split', '').upper()} / `{summary.get('strategy', '')}`）",
        "",
        fallback_note,
        f"- 样本完成率：`{summary.get('succeeded')}/{summary.get('total_samples')}`（失败 `{summary.get('failed')}`）",
        f"- 迭代圈选综合均分：**{summary.get('mean_initial_overall')} → {summary.get('mean_best_overall')}**（增益 `{summary.get('mean_score_gain', 0):+.3f}`）",
        f"- 确定性 5 维 A/B/C 分级：准确率 **{gm.get('accuracy', 'N/A')}**，Macro-F1 **{gm.get('macro_f1', 'N/A')}**，`A↔C` 极端误判 `{gm.get('catastrophic_A_C_flips', 'N/A')}`",
    ]
    audit = payload.get("vlm_morphological_audit_summary") or {}
    if audit.get("audited_samples", 0) > 0:
        lines.extend([
            "",
            "## 视觉形态与星系本体干扰复核（VLM Morphological Audit）",
            f"- 已复核样本：`{audit['audited_samples']}`，触发星系结构/伪影风险提示：`{audit['flagged_warning_count']}`",
            f"- 形态分类统计：`{json.dumps(audit['impostor_type_counts'], ensure_ascii=False)}`",
        ])
        for fc in audit.get("sample_flagged_warnings", [])[:5]:
            lines.append(
                f"  - `{fc['sample_id']}`（预测 `{fc['pred_grade']}`，真实性分 `{fc['lens_authenticity_score']}`，疑似 `{fc['impostor_type']}`）：{fc['reason']}"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


SAMPLE_SUMMARY_SYSTEM_PROMPT = """你是一位强引力透镜天体物理研究员。请基于给定单个候选系统的最终圈选状态、多波段测光、MGE 减除结果、SIE 假设检验记录与确定性分级轨迹，撰写一份简洁、严谨、可直接供天文学家审阅的中文 **Markdown 单系统科学总结**（250–450 字）。

写作要求：
1. 严格基于输入 JSON 中的实测数据撰写，严禁编造任何未给出的数值、坐标或结论。
2. 必须包含以下 4 个简明小节：
   - `### 1. 系统总评与分级依据`（给出预测等级、规则路径与核心判据）
   - `### 2. 前景星系与 MGE 残差质量`（前景位置、有效半径 `fg_reff_arcsec`、轴比、MGE 反像判决与偶极子状态）
   - `### 3. 透镜弧/多像几何与多波段颜色特征`（概述最终保留区域的半径分布、切向对齐/弧心收敛、蓝超量与颜色一致性，以及 SIE 假设检验结论若有）
   - `### 4. 不确定性与建模建议`（指出触发的护栏/疑似干扰源或待进一步建模验证的要点）
3. 直接输出纯 Markdown 正文，不要用 ```markdown 代码块包裹。
"""


def _build_sample_summary_payload(
    sample_id: str,
    best_state: dict[str, Any],
    grading: dict[str, Any],
    mge_audit: dict[str, Any] | None = None,
    hypothesis_logs: list[dict[str, Any]] | None = None,
    best_evaluation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fg = best_state.get("foreground") or {}
    dets = []
    for d in best_state.get("detections") or []:
        dets.append({
            "id": d.get("id"),
            "kind": d.get("kind"),
            "radius_arcsec": d.get("radius_arcsec"),
            "azimuth_deg": d.get("azimuth_deg"),
            "pixels": d.get("pixels"),
            "peak_snr": d.get("peak_snr"),
            "diagonal_snr": d.get("diagonal_snr"),
            "axis_ratio": d.get("axis_ratio"),
            "tangential_alignment": d.get("tangential_alignment"),
            "arc_center_on_fg": d.get("arc_center_on_fg"),
            "dmag_vis_h": d.get("dmag_vis_h"),
            "blue_excess_vs_fg": d.get("blue_excess_vs_fg"),
            "color_verdict": d.get("color_verdict"),
            "interloper_galaxy_flag": d.get("interloper_galaxy_flag"),
        })
    return {
        "sample_id": sample_id,
        "foreground": {
            "center_xy": fg.get("center_xy"),
            "fg_reff_arcsec": fg.get("fg_reff_arcsec"),
            "axis_ratio_q": fg.get("axis_ratio_q"),
            "pa_deg": fg.get("pa_deg"),
            "method": fg.get("method"),
            "core_dipole_score": fg.get("core_dipole_score"),
        },
        "detections": dets,
        "mge_summary": best_state.get("mge_summary"),
        "mge_verdict": (mge_audit or {}).get("final_verdict"),
        "hypothesis_tests": (hypothesis_logs or [])[-3:],
        "outlining_evaluation": {
            "overall_score": (best_evaluation or {}).get("overall_score"),
            "summary": (best_evaluation or {}).get("summary"),
        },
        "grading": {
            "pred_grade": grading.get("pred_grade"),
            "rule_trace": grading.get("rule_trace"),
            "scorecard_total": (grading.get("scorecard") or {}).get("scorecard_total"),
            "morphological_audit": grading.get("morphological_audit"),
        },
    }


def _deterministic_sample_summary(payload: dict[str, Any]) -> str:
    sid = payload["sample_id"]
    fg = payload.get("foreground") or {}
    dets = payload.get("detections") or []
    gr = payload.get("grading") or {}
    rt = gr.get("rule_trace") or {}
    mv = payload.get("mge_verdict") or {}
    lines = [
        f"## 强引力透镜系统科学总结：`{sid}`",
        "",
        "### 1. 系统总评与分级依据",
        f"- 最终预测等级：**{gr.get('pred_grade', 'N/A')}**（规则路径：`{rt.get('rule_path', 'scorecard')}`，评分卡总分：`{gr.get('scorecard_total', 'N/A')}`）。",
        f"- 判定说明：{rt.get('explanation') or (payload.get('outlining_evaluation') or {}).get('summary') or '已完成自动圈选与后置分级。'}",
        "",
        "### 2. 前景星系与 MGE 残差质量",
        f"- 前景中心：`{fg.get('center_xy')}`，有效半径 `Reff = {fg.get('fg_reff_arcsec')}″`，轴比 `q = {fg.get('axis_ratio_q')}`，方法 `{fg.get('method')}`。",
        f"- MGE 反像判决：`{mv.get('counter_image_verdict', 'N/A')}`（残差质量：`{mv.get('residual_quality', 'N/A')}`）— {mv.get('reasoning', '无额外说明')}。",
        "",
        "### 3. 透镜弧/多像几何与多波段颜色特征",
        f"- 最终保留 `{len(dets)}` 个候选结构："
        + (
            "；".join(
                f"`{d['id']}`({d['kind']}, r={d['radius_arcsec']}″, SNR={d['peak_snr']}, 颜色={d['color_verdict']})"
                for d in dets[:6]
            )
            if dets
            else "无显著残留弧/像。"
        ),
        "",
        "### 4. 不确定性与建模建议",
        f"- 圈选质量综合评分：`{(payload.get('outlining_evaluation') or {}).get('overall_score', 'N/A')}`。"
        + (f" 评估备注：{(payload.get('outlining_evaluation') or {}).get('summary')}" if (payload.get("outlining_evaluation") or {}).get("summary") else ""),
    ]
    return "\n".join(lines).strip()


def generate_sample_system_summary(
    client: Any,
    sample_id: str,
    best_state: dict[str, Any],
    grading: dict[str, Any],
    mge_audit: dict[str, Any] | None = None,
    hypothesis_logs: list[dict[str, Any]] | None = None,
    best_evaluation: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> tuple[str, int]:
    """Generate a concise ground-truth-blind scientific summary for a single lens system."""
    payload = _build_sample_summary_payload(
        sample_id=sample_id,
        best_state=best_state,
        grading=grading,
        mge_audit=mge_audit,
        hypothesis_logs=hypothesis_logs,
        best_evaluation=best_evaluation,
    )
    tokens = 0
    content = ""
    if client is not None and hasattr(client, "client") and hasattr(client.client, "chat"):
        try:
            resp = client.client.chat.completions.create(
                model=getattr(client, "model", "deepseek-chat"),
                messages=[
                    {"role": "system", "content": SAMPLE_SUMMARY_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "请根据以下单个强引力透镜系统的实测数据撰写简洁中文 Markdown 科学总结：\n\n"
                            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
                        ),
                    },
                ],
                temperature=0.2,
                max_tokens=8192,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content.startswith("```markdown"):
                content = content[len("```markdown"):].strip()
            if content.startswith("```"):
                content = content[3:].strip()
            if content.endswith("```"):
                content = content[:-3:].strip() if False else content[:-3].strip()
            usage = getattr(resp, "usage", None)
            if usage is not None:
                tokens = int(getattr(usage, "total_tokens", 0) or 0)
        except Exception:
            content = ""
    if len(content) < 80:
        content = _deterministic_sample_summary(payload)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content + "\n", encoding="utf-8")
    return content, tokens
