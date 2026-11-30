---
id: "EVAL-001"
title: "强透镜 LLM 视觉迭代圈选系统 v2 里程碑独立视角评鉴"
kind: "quality_review"
verdict: "concerns"
perspective: "PtM Spec & Quality Auditor (isolated_subagent)"
reviewer_mode: "isolated_subagent"
updated: "2026-11-29"
summary: "SPEC-001 全部硬红线与训练/测试零泄漏均通过验证，冻结测试集 12/12 均分由 5.550 提升至 6.542（+0.992）；但边界贴合度（5.917）与弧召回（6.125）仍受 3 处可明确修复的代码细节制约，给出 concerns 结论并附 v3 改进清单。"
evaluates_intents: ["INT-001"]
evaluates_specs: ["SPEC-001"]
evaluates_plans: ["LT-001", "MT-001", "ST-001", "WP-001", "WP-002", "WP-003", "WP-004"]
evaluates_scripts: ["src/sl_vision/dataset.py", "src/sl_vision/tools.py", "src/sl_vision/agent.py", "src/sl_vision/evaluator.py", "scripts/run_experiment.py"]
preserved_qualities: ["迭代过程可追溯、每轮有独立deepseek-flash客观视觉评估反馈", "训练集调优与冻结测试集评估严格隔离、零数据泄漏"]
at_risk_qualities: ["输出图片中前景、arc与其他多像（如爱因斯坦十字）圈选清晰、边界贴合真实像素结构（冻结测试集 deepseek-flash 边界/标签分 5.917、弧召回 6.125，受 fg_mask 偏宽、嵌套子弧去重与回滚图状态未同步影响）"]
evidence_refs: ["_aiHumanInteract/plan/evaluations/EXP-001-train-test-report.md", "data_splits/splits.json"]
recommended_action: "接受当前 v2 作为已验证基线并在 llm-vision-iterative 分支提交；若开启 v3 调优，须严格在训练集上修复 rollback 图状态同步、fg_mask 范围与嵌套去重，且不得在当前冻结测试集上反复调参。"
---

# EVAL-001 · 强透镜 LLM 视觉迭代圈选系统 v2 里程碑独立视角评鉴

- **Perspective:** PtM Spec & Quality Auditor (isolated_subagent) (`isolated_subagent`)
- **Verdict:** `concerns`

## Substantive Findings

SPEC-001 全部硬红线与训练/测试零泄漏均通过验证，冻结测试集 12/12 均分由 5.550 提升至 6.542（+0.992）；但边界贴合度（5.917）与弧召回（6.125）仍受 3 处可明确修复的代码细节制约，给出 concerns 结论并附 v3 改进清单。

独立隔离视角评鉴：SPEC-001 全部硬红线（空白分支、sl-agent 环境、无密钥泄漏、100% deepseek-flash 自动评估、24/12 训练测试严格隔离、无分类混入）均完全通过；冻结测试集综合分 5.550->6.542（+0.992）无过拟合。建议下一轮 v3 仅在训练集上修复 4 项代码级改进点：1）rollback_on_regression 同步回滚 panel_path 与 eval 反馈；2）收紧 fg_mask 轮廓定义避免吞没紧致爱因斯坦环；3）_register_or_dedup 增加包含度 inter/min(|A|,|B|)>0.75；4）区分质心方位角 azimuth_deg 与主轴 PA。
