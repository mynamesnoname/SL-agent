---
id: "SPEC-001"
title: "强透镜 LLM 视觉迭代圈选系统的核心红线与数据隔离规范"
kind: "invariant"
status: "enforced"
enforcement: "must"
updated: "2026-11-29"
summary: "规范空白分支、sl-agent conda 环境、确定性像素提取、deepseek-flash 自动评估与训练/测试集隔离等不可违反红线。"
parent: null
depends_on: []
enables: []
validates: []
supersedes: []
conflicts_with: []
do_rules: ["所有开发与实验均在空白 orphan 分支 llm-vision-iterative 与 conda 环境 sl-agent 中进行", "每例运行均输出清晰标注前景、arc 及其他多像（如爱因斯坦十字）的叠加图片与结构化 JSON", "每次迭代均由 /Users/auhuf/code/sl-agent/.env 中配置的 deepseek-flash 自动评估", "训练集（24例）与测试集（12例）按固定随机种子分层划分且严格隔离，调优仅允许使用训练集"]
dont_rules: ["严禁将 .env 或任何 API Key 写入代码或提交进 git", "严禁以人工目视检查替代 deepseek-flash 的迭代评估与测试集测试", "严禁在调优阶段查看或依据测试集表现修改提示词、工具或超参数", "本阶段严禁在输出中混入未校准的 A/B/C/D 分类任务"]
intent_refs: ["INT-001"]
plan_refs: ["LT-001", "MT-001", "ST-001", "WP-001", "WP-002", "WP-003", "WP-004"]
knowledge_debt_refs: []
governs_scripts: ["src/sl_vision/dataset.py", "src/sl_vision/tools.py", "src/sl_vision/agent.py", "src/sl_vision/evaluator.py", "scripts/run_experiment.py"]
verified_by_scripts: ["tests/test_dataset.py", "tests/test_tools.py", "tests/test_agent_loop.py"]
---

## Standing Invariants

1. **环境与分支隔离**：全部代码与 PtM 治理文件仅存在于 `llm-vision-iterative` 分支；Python 运行时统一使用 `conda run -n sl-agent`。
2. **工具与视觉分工**：LLM 负责视觉诊断、目标定位与迭代决策；SEP / 前景拟合 / 测光 / 连通域提取负责生成原生 300×300 精确像素掩膜与量化指标。
3. **自动评估与防泄漏**：迭代质量评估完全由 `deepseek-flash` 执行；测试集清单生成后冻结，仅在最终验收时一次性运行并输出报告。
