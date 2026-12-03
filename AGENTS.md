<!-- paths-to-modernity:protocol:start -->
<!-- schema-version: paths-to-modernity-protocol-v4 -->
## Paths to Modernity

This project is planned and governed with the Paths to Modernity infrastructure.
Load the `paths-to-modernity` skill before acting on a materially ambiguous
intent, an architecture decomposition, or a consequential technical choice. When
the skill cannot be loaded, follow the invariants and entry routes below; do not
invent a parallel planning structure.

Invariants that hold whether or not the skill loads:

- **Epistemic before pragmatic; physical rotation over mental rotation.** Use
  dialogue and quick reversible prototypes to clarify intents and concepts;
  declare consequential technical choices (3-way triage) before pragmatic coding.
- **Silence is not permission.** Authorization must be given explicitly. It may
  be granted once for a stated scope; it is never inferred from an unanswered
  report.
- **Authorization, understanding, and evidence are separate.** A recorded gap in
  understanding never widens what may be done, and recording a gap never
  substitutes for a test, a measurement, or a reference.
- **Readiness is relative to the next commitment.** A plan is ready when the next
  responsible step is well founded, not when every question has an answer.
- **One editable source per decision.** Generated views, indexes, and summaries
  are outputs. Never edit them as the authority.

Recovery entry routes under `_aiHumanInteract/`:

- `intent/nodes/` (`intent/structure/graph.json`) — Intent Graph & concepts (epistemic)
- `specs/nodes/` (`specs/structure/graph.json`) — Spec Graph: standing invariants, glossary, standards & contracts
- `plan/` (`plan/structure/graph.json`) — Plan Graph v4 sources & views (pragmatic)
- `knowledge-debt/nodes/` (`knowledge-debt/structure/graph.json`) — Knowledge-debt bookmarks
- `scripts/structure/graph.json` — Scripts Graph AST dependencies & plan/spec coverage
- `hebbian/associations.json` — Embedding + Hebbian associative memory & hubs
- `studio/index.html` — Self-contained interactive three-stratum five-graph studio
- `state/active.md` — Active session checkpoint for recovery after compaction

After compaction, or in a new session, read the Project Portrait block (if
present) and `_aiHumanInteract/state/active.md` first, verify that pointers and
authorization still hold, and load only the neighborhood needed for the next step.
<!-- paths-to-modernity:protocol:end -->

<!-- paths-to-modernity:portrait:start -->
<!-- generated: 2026-12-03 | synthesizer: deterministic -->
### Project Recovery Portrait (Generated — Do Not Hand-Edit)

- **意图画像 (Intent Portrait):** `INT-001` LLM 视觉与天文工具协同迭代圈选强透镜前景与多像 (`crystallized`) · `INT-002` 前景、引力透镜弧与多像的多波段精确颜色测量 (`crystallized`) · `INT-003` 圈选后置的强引力透镜 A/B/C 分级评分与迭代校准 (`crystallized`)；核心体验品质：不牺牲 VIS 原生高分辨率几何轮廓提取精度；分级标准与圈选阶段解耦，不干扰圈选精度；定量指标物理可解释（色差、径向锐度、局部对比度、直方图偏度、弧心与多像对称性）；测色不引入跨波段 PSF 宽度不匹配导致的孔径漏光偏差。
- **常驻规范与术语 (Spec & Glossary Portrait):** `SPEC-001` [invariant] 强透镜 LLM 视觉迭代圈选系统的核心红线与数据隔离规范。
- **规划与验证画像 (Plan, Scripts & Verification Portrait):** 状态分布（done=19, in_progress=2, proposed=2）；当前焦点：LT-001 (基于 LLM 视觉与天文工具的强引力透镜自主迭代圈选系统), MT-002 (未来阶段：专用深度学习分割预选模型训练与复杂伴星系抑制)；核心代码枢纽：`scripts/benchmark_4class_graders.py`, `src/sl_vision/io_utils.py`, `scripts/run_exp_a_physics.py`；形式验证：17/17 用例通过且 SHA-256 指纹保鲜。
- **评鉴关注、认知书签与关联枢纽 (Evaluations, Watchlist & Hubs):** 评鉴关注：`EVAL-001`(concerns · PtM Spec & Quality Auditor (isolated_subagent)) · 当前无开放 `KD` 书签；赫布高连接枢纽：`SPEC-001`(11.99), `INT-001`(9.27), `SCR:src/sl_vision/tools.py`(7.92)。
- **认知结晶与阶段志 (Stage & Topic Syntheses):** 共 2 篇（已签注确证 1 · 待审草稿 0）· `SYN-002` [endorsed] 认知纠偏：Zenodo 15025832 官方标签核验——unsuccess 实为建模失败的 A/B/C 样本而非非透镜第 4 类（经 Zenodo 15025832 官方星表核验，unsuccess 并非“非透镜假阳性”，而是 Euclid Q1 视觉评为 A/B/C（含 39 例 A、85 例 B、12 例 C）但 PyAutoLens 自动建模失败的子集；恢复真实官方标签重跑后，VLM 结构化评分跃居 ）。

- **快速恢复入口 (Quick Routes):** 意图 `_aiHumanInteract/intent/structure/graph.json` · 规范 `_aiHumanInteract/specs/structure/graph.json` · 规划 `_aiHumanInteract/plan/structure/graph.json` · 知识债 `_aiHumanInteract/knowledge-debt/structure/graph.json` · 脚本 `_aiHumanInteract/scripts/structure/graph.json` · 工作台 `_aiHumanInteract/studio/index.html` · 会话断点 `_aiHumanInteract/state/active.md`
<!-- paths-to-modernity:portrait:end -->
