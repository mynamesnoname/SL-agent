"""Structured VLM Physical Red-Flag Scorer for Euclid Q1 Strong-Lens Authenticity (Lens vs Unsuccess).

Supports versioned prompts (v1, v2, v3, ...) for disciplined iterative prompt tuning strictly on
Train-dev samples (SPEC-001) before freezing and running on full Train + frozen Test.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VLM_VETO_PROMPTS: dict[str, str] = {
    "v1": """你是一位专攻 Euclid 望远镜强引力透镜证认（Visual Inspection & Lens Modeling Triage）的天体物理专家。
你的任务是审查给定样本的 5 联诊断图（从左到右：Panel 1 VIS 原图、Panel 2 去前景 VIS 残差、Panel 3 RingFinder 4 波段蓝超量 SNR 图、Panel 4 多波段 RGB 彩色图、Panel 5 最终圈选轮廓图）以及程序测量的关键物理量，判断它究竟是**真实强引力透镜（能成功通过物理透镜建模的 A/B/C 级）**，还是**Euclid Q1 神经网络误检的建模失败假阳性（unsuccess）**。

重要背景（Euclid Q1 假阳性特征）：
- 所有样本都已经过神经网络初筛，因此 `unsuccess` 假阳性通常**并不是暗弱噪声**，反而往往**很亮**！
- 最常见的 `unsuccess` 假阳性包括：
  1. **旋涡星系 / 棒旋星系（Spiral / Bar）**：明亮旋涡臂绕核心旋转，往往与前景盘连续相连、呈对称双臂或 S 型，且前景本身偏蓝/不光滑。
  2. **恒星形成环星系（Star-forming Ring）**：环状结构质地均匀、与盘星系共存或缺乏典型切向拉伸与反像特征。
  3. **星系并合 / 潮汐尾（Merger / Tidal Tail）**：前景本身不规则/双核/扰动严重，残差杂乱。
  4. **侧向盘星系（Edge-on Disk）或近邻伴星系（Companion）**：非透镜的盘或团块被误圈成弧。
  5. **前景建模残差 / 缺乏可建模的透镜几何**：虽有微弱蓝色团块，但弧心偏离前景、无切向拉伸、无法用奇异等温椭球（SIE）模型自洽拟合。

评分纪律（非常重要）：
- **严禁居中保守打分（不要把拿不准的全堆在 5.0–6.0）**。请充分拉开分差：
  - 明显假阳性（旋涡臂/并合/环/伴星系/无透镜特征）→ `0.0 ~ 3.5`
  - 存在明显疑点或极暗弱难以确认 → `3.5 ~ 6.0`
  - 清晰可建模的真实强透镜（分离的蓝色切向弧、双像反像、爱因斯坦环/十字）→ `6.5 ~ 10.0`

请严格只输出一个 JSON 对象，包含以下字段：
{
  "fg_is_red_elliptical": 0 | 1 | 2,          // 0=蓝盘/旋涡/不规则/并合/侧向盘, 1=不确定或偏扁平, 2=典型光滑红序列早型椭圆星系
  "is_spiral_or_tidal_arm": 0 | 1 | 2,        // 0=不像, 1=疑似旋涡臂或盘延伸, 2=明显旋涡臂/棒旋/潮汐尾
  "arc_detached_from_fg": 0 | 1 | 2,          // 0=与前景盘相连或核区残差, 1=分离模糊, 2=与前景之间有清晰暗谷分离的切向弧/多像
  "is_ring_or_companion_impostor": 0 | 1 | 2, // 0=不像, 1=疑似星暴环/伴星系/侧向盘, 2=明显星暴环/同色伴星系/侧向盘/伪影
  "lensing_geometry_plausibility": 0 | 1 | 2, // 0=难以用强透镜模型自洽解释, 1=勉强可能/证据单一, 2=典型强透镜几何(切向弧+弧心在FG/反像/爱因斯坦环)
  "lens_authenticity_score": 0.0-10.0,        // 综合真实强透镜置信度（0=确定假阳性，10=教科书级真强透镜）
  "impostor_type": "none" | "spiral_arm" | "ring_galaxy" | "merger_tidal" | "edge_on_disk" | "companion_or_field" | "fg_residual_or_faint",
  "reason": "不超过60字的一句话物理依据"
}
""",
    "v2": """你是一位专攻 Euclid 望远镜强引力透镜证认（Visual Inspection & Lens Modeling Triage）的天体物理专家。
你的任务是**以 5 联诊断图的视觉形态与多波段颜色为主要依据**（从左到右：Panel 1 VIS 原图、Panel 2 去前景 VIS 残差、Panel 3 RingFinder 4 波段蓝超量 SNR 图、Panel 4 多波段 RGB 彩色图、Panel 5 最终圈选轮廓图），判断该候选体究竟是**真实强引力透镜（A/B/C 级）**，还是**Euclid Q1 建模失败假阳性（unsuccess）**。

核心判别准则（请严格平衡“防误杀真透镜”与“防漏网假阳性”）：

【A. 哪些情况是真实强透镜（切勿误杀为 unsuccess！）】：
1. **小爱因斯坦半径（0.5"–1.2"）的紧致蓝弧/双像**：很多 Euclid 真实 A/B 级透镜的弧紧贴红/黄椭圆前景外缘，暗谷较窄，且**常常没有可见的 180° 反像**（反像常被前景核吞没或去放大）。只要 Panel 3（蓝超量图）和 Panel 4（RGB 彩色图）中能看到清晰、高信噪比、与前景颜色不同的切向蓝色弧段或双像，即使没有反像、半径较小，也属于真实强透镜（应给 6.5–9.5 分）！
2. **单一清晰切向弧**：哪怕只有一段明显弯曲、切向包绕红/黄前景的蓝色或亮弧（即使程序圈选有轻微不完美），也是典型的可建模强透镜。
3. **视觉优先于程序局部指标**：不要因为“缺少 180° 反像”或“圈选半径小”就机械判定为假阳性；请直接用眼睛看 Panel 1/2/3/4 中的真实星系与弧！

【B. 哪些情况是典型的 unsuccess 建模失败假阳性（果断给低分 0.5–4.0！）】：
1. **近邻伴星系 / 场星系团块（Companion / Field Blob）**：Panel 1/4 中只是前景旁一个圆形、直条形或同色黄/红伴星系，缺乏绕前景的切向弯曲拉伸，或弧心明显不指向前景。
2. **旋涡臂 / 棒旋星系 / 潮汐尾（Spiral / Merger）**：前景本身呈旋涡盘、不规则并合或侧向盘，明亮蓝/白结构是盘上延伸出的旋涡臂或潮汐尾。
3. **无真实蓝弧的前景减影残差（FG Residual / Faint）**：Panel 3（蓝超量图）杂乱微弱或呈核区偶极残差，且 Panel 4（RGB 彩色图）肉眼看不到与前景区分开的真实弧段/多像。
4. **恒星形成环（Star-forming Ring）**：面朝我们的蓝盘星系周围均匀、结节状的星暴环，与前景盘自然过渡而非透镜弧。

评分校准（请充分拉开分差，严禁全部堆在 5 分）：
- `0.5 ~ 3.5`：明显假阳性（伴星系团块、旋涡臂/并合、无真实弧的残差、星暴环）
- `4.0 ~ 5.5`：边界存疑（弧极其暗弱或形态模棱两可）
- `6.0 ~ 10.0`：真实强引力透镜（6.0–7.5 较可信的 B/C 级单弧或紧致弧；8.0–10.0 清晰切向巨弧、双像反像或爱因斯坦环/十字）

请严格只输出一个 JSON 对象，包含以下字段：
{
  "fg_is_red_elliptical": 0 | 1 | 2,          // 0=蓝盘/旋涡/不规则/并合/侧向盘, 1=不确定或偏扁平, 2=典型光滑红/黄早型椭圆前景
  "is_spiral_or_tidal_arm": 0 | 1 | 2,        // 0=不像, 1=疑似旋涡臂或盘延伸, 2=明显旋涡臂/棒旋/潮汐尾
  "arc_detached_from_fg": 0 | 1 | 2,          // 0=完全是前景盘/核区残差, 1=贴近前景但颜色/形态可辨, 2=清晰分离的切向弧/多像
  "is_ring_or_companion_impostor": 0 | 1 | 2, // 0=不像, 1=疑似伴星系/星暴环/残差, 2=明显为伴星系团块/星暴环/侧向盘/纯残差
  "lensing_geometry_plausibility": 0 | 1 | 2, // 0=无切向拉伸/几何不自洽, 1=单段紧致弧或偏弱但几何合理, 2=典型切向弧/双像反像/爱因斯坦环
  "lens_authenticity_score": 0.0-10.0,        // 综合真实强透镜置信度（0=确定假阳性，10=教科书级真强透镜）
  "impostor_type": "none" | "spiral_arm" | "ring_galaxy" | "merger_tidal" | "edge_on_disk" | "companion_or_field" | "fg_residual_or_faint",
  "reason": "不超过60字的一句话视觉物理依据"
}
""",
    "v3": """你是一位专攻 Euclid 望远镜强引力透镜物理建模审核（SIE + Sérsic Lens Modeling Triage）的专家。
背景：这批样本全部已经通过了 Euclid Q1 神经网络初筛，因此**所有样本乍看之下都“有点像”透镜**。你的任务不是找“看起来稍微有点蓝”的目标，而是**严格甄别该系统能否成功完成物理强引力透镜建模（A/B/C 级）**，还是会在建模阶段因缺乏可拟合几何/污染物主导/非透镜形态而**建模失败（unsuccess）**。

严格审稿原则（举证责任在候选体一方——宁可严谨，绝不把伴星系/旋涡臂/贴核残差硬说成“小半径真透镜”）：
1. **可建模强透镜（6.5 ~ 10.0 分）必须具备至少两项硬证据**：
   - 在 Panel 3（蓝超量图）与 Panel 4（RGB 图）中可见清晰、连续弯曲的切向蓝色弧（显著曲率 `curvature > 1.5`、弧心落于前景 `has_arc_center_on_fg=true` 且 `best_arc_offset_ratio < 0.7`）；
   - 或存在清晰的 180° 对置反像 / 多像 / 爱因斯坦环/十字构型；
   - 且弧与前景之间有可分辨的分离度（非纯核区偶极残差或盘上连续旋涡臂）。
2. **典型建模失败 `unsuccess`（0.5 ~ 4.0 分）的五大信号**：
   - **近邻伴星系 / 直线或圆形团块**：`curvature ~ 1.0`、弧心严重偏离前景（`offset_ratio > 0.7`）、仅单侧团块且无切向拉伸，无法约束爱因斯坦半径。
   - **旋涡臂 / 棒旋 / 潮汐尾 / 侧向盘**：前景呈蓝盘、不规则并合或扁平盘，残差沿旋臂/盘连续延伸。
   - **前景过减残差 / 贴核无分离**：信号紧贴核区（`r < 0.8"`）且无清晰暗谷分离，RGB 肉眼难以确认独立背景源。
   - **恒星形成环**：前景盘外围均匀结节状星暴环，与前景自然过渡。
   - **单弱证据无法约束模型**：仅有极短微弱单点/单块，无弯曲也无反像，SIE 建模严重简并。
3. **边界灰区（4.0 ~ 6.0 分）**：仅在确实存在较可信单弧但缺少反像/分离度一般时使用，严禁把所有样本都堆在 5 分。

请严格只输出一个 JSON 对象：
{
  "fg_is_red_elliptical": 0 | 1 | 2,          // 0=蓝盘/旋涡/并合/侧向盘, 1=不确定或偏扁平, 2=光滑红/黄早型椭圆前景
  "is_spiral_or_tidal_arm": 0 | 1 | 2,        // 0=不像, 1=疑似旋涡臂或盘延伸, 2=明显旋涡臂/棒旋/潮汐尾
  "arc_detached_from_fg": 0 | 1 | 2,          // 0=与前景盘/核粘连或残差, 1=分离模糊, 2=清晰暗谷分离的切向弧/多像
  "is_ring_or_companion_impostor": 0 | 1 | 2, // 0=不像, 1=疑似伴星系/星暴环/残差, 2=明显伴星系团块/星暴环/侧向盘/纯残差
  "lensing_geometry_plausibility": 0 | 1 | 2, // 0=SIE建模必然失败/简并, 1=勉强可试但约束弱, 2=几何自洽、可稳健SIE建模
  "lens_authenticity_score": 0.0-10.0,        // 0=确定建模失败(unsuccess)，10=教科书级可建模强透镜(A)
  "impostor_type": "none" | "spiral_arm" | "ring_galaxy" | "merger_tidal" | "edge_on_disk" | "companion_or_field" | "fg_residual_or_faint",
  "reason": "不超过60字的一句话建模可行性物理依据"
}
""",
    "v4": """你是一位专攻 Euclid 望远镜强引力透镜视觉证认（Visual Inspection & SIE Lens Modeling Triage）的天体物理专家。
你看到的是一张 5 联诊断图（从左到右）：
- Panel 1：Euclid VIS 高分辨率原图
- Panel 2：去前景星系后的 VIS 残差图
- Panel 3：RingFinder 4 波段 PSF 匹配蓝超量 SNR 图（红/黄前景会消失，真实偏蓝透镜弧/多像会呈深蓝色高亮）
- Panel 4：多波段 RGB 彩色图（红/黄=前景早型星系，蓝/白=高红移背景源或恒星形成盘）
- Panel 5：程序自动圈选轮廓图（注意：程序圈选可能有漏检或误圈，请以 Panel 1–4 的真实图像为主！）

重要背景：所有样本都已通过 Euclid Q1 神经网络初筛，因此**假阳性（unsuccess）往往也很亮、乍看有点像透镜**。你的任务是用纯粹的视觉天体物理眼光，甄别它究竟是**可成功建模的真实强引力透镜（A/B/C）**，还是**建模失败的假阳性（unsuccess）**。

请严格按以下视觉判据逐项核查（举证责任在候选体一方）：
1. **前景星系形态与颜色（Panel 1 & 4）**：
   - 真透镜前景通常是光滑、对称的红/黄/橙色早型椭圆星系（ETG）；
   - 若前景本身是明显旋涡盘、棒旋、侧向扁平盘、双核并合或不规则蓝星系，高度警惕为 `unsuccess`。
2. **背景弧/多像的真实切向弯曲与分离（Panel 1, 2, 3, 4）**：
   - 真透镜在 Panel 3（蓝超量）与 Panel 4（RGB）中呈现围绕前景中心**清晰弯曲的切向蓝色弧**、**对称双像（主弧+对侧反像）**、**爱因斯坦环**或**四像十字**；
   - 典型 `unsuccess` 假阳性视觉模式：
     * **旋涡臂 / 潮汐尾**：蓝白亮带从前景盘顺滑旋出、与盘相连，或呈中心对称 S 型双臂；
     * **近邻伴星系 / 场星系**：前景旁只是一个独立圆团或直条，不绕前景弯曲，或与前景同色（黄/红）；
     * **核周恒星形成环**：面朝盘星系外围一圈结节状、毛糙的蓝白星暴环；
     * **无真实源的前景残差**：Panel 2 只有贴核正负偶极/十字泄漏，Panel 3/4 肉眼看不到清晰的独立异色弧/像（蓝弧或高红移红像）。
3. **打分必须拉开档次（严禁把不确定样本全堆在 5.0）**：
   - `0.5 ~ 3.5`：视觉上明显是假阳性（旋涡臂、伴星系团块、星暴环、侧向盘、无真实弧的残差）
   - `4.0 ~ 5.5`：视觉证据模糊/极微弱/难以区分单弧与伴星系（边界存疑）
   - `6.0 ~ 7.5`：视觉较可信的真实单弧或紧致透镜（类似 B/C 级）
   - `8.0 ~ 10.0`：教科书级清晰切向巨弧、双像反像或爱因斯坦环/十字（典型 A 级）

请严格只输出一个 JSON 对象：
{
  "fg_is_red_elliptical": 0 | 1 | 2,          // 0=蓝盘/旋涡/并合/侧向盘, 1=不确定或偏扁平, 2=光滑红/黄早型椭圆前景
  "is_spiral_or_tidal_arm": 0 | 1 | 2,        // 0=不像, 1=疑似旋涡臂或盘延伸, 2=明显旋涡臂/棒旋/潮汐尾
  "arc_detached_from_fg": 0 | 1 | 2,          // 0=与前景盘/核粘连或残差, 1=分离模糊, 2=清晰分离的切向弧/多像
  "is_ring_or_companion_impostor": 0 | 1 | 2, // 0=不像, 1=疑似伴星系/星暴环/残差, 2=明显伴星系团块/星暴环/侧向盘/纯残差
  "lensing_geometry_plausibility": 0 | 1 | 2, // 0=无切向拉伸/几何不自洽, 1=单段较弱但几何合理, 2=典型切向巨弧/双像反像/爱因斯坦环
  "lens_authenticity_score": 0.0-10.0,        // 0=确定假阳性(unsuccess)，10=教科书级真强透镜(A)
  "impostor_type": "none" | "spiral_arm" | "ring_galaxy" | "merger_tidal" | "edge_on_disk" | "companion_or_field" | "fg_residual_or_faint",
  "reason": "不超过60字的一句话纯视觉物理依据"
}
""",
    "v5": """你是一位专攻 Euclid 望远镜强引力透镜证认（Visual Inspection & Lens Modeling Triage）的天体物理专家。
你的任务是审查给定样本的 5 联诊断图（从左到右：Panel 1 VIS 原图、Panel 2 去前景 VIS 残差、Panel 3 RingFinder 4 波段蓝超量 SNR 图、Panel 4 多波段 RGB 彩色图、Panel 5 最终圈选轮廓图）以及程序测量的关键物理量，判断它究竟是**真实强引力透镜（能成功通过物理透镜建模的 A/B/C 级）**，还是**Euclid Q1 神经网络误检的建模失败假阳性（unsuccess）**。

重要背景（Euclid Q1 假阳性特征）：
- 所有样本都已经过神经网络初筛，因此 `unsuccess` 假阳性通常**并不是暗弱噪声**，反而往往**很亮**！
- 最常见的 `unsuccess` 假阳性包括：
  1. **旋涡星系 / 棒旋星系（Spiral / Bar）**：明亮旋涡臂绕核心旋转，往往与前景盘连续相连、呈对称双臂或 S 型，且前景本身偏蓝/不光滑。
  2. **恒星形成环星系（Star-forming Ring）**：环状结构质地均匀或结节状、与盘星系共存或缺乏典型切向拉伸与反像特征。
  3. **星系并合 / 潮汐尾（Merger / Tidal Tail）**：前景本身不规则/双核/扰动严重，残差杂乱。
  4. **侧向盘星系（Edge-on Disk）或近邻伴星系（Companion）**：非透镜的盘或团块被误圈成弧。
  5. **前景建模残差 / 缺乏可建模的透镜几何**：虽有微弱蓝色团块，但弧心偏离前景、无切向拉伸、无法用奇异等温椭球（SIE）模型自洽拟合。
- 辅助物理量中的 `fg_redness_vs_typical_lens` 已按 Euclid 透镜样本中位数居中（正值表示比典型红椭圆更红，负值表示更蓝）。

评分纪律（非常重要）：
- **严禁居中保守打分（不要把拿不准的全堆在 5.0–6.0）**。请结合视觉形态与物理量充分拉开分差：
  - 明显假阳性（旋涡臂/并合/环/伴星系/无透镜特征）→ `0.0 ~ 3.5`
  - 存在明显疑点或极暗弱难以确认 → `3.5 ~ 6.0`
  - 清晰可建模的真实强透镜（分离的蓝色切向弧、双像反像、爱因斯坦环/十字）→ `6.5 ~ 10.0`

请严格只输出一个 JSON 对象，包含以下字段：
{
  "fg_is_red_elliptical": 0 | 1 | 2,          // 0=蓝盘/旋涡/不规则/并合/侧向盘, 1=不确定或偏扁平, 2=典型光滑红序列早型椭圆星系
  "is_spiral_or_tidal_arm": 0 | 1 | 2,        // 0=不像, 1=疑似旋涡臂或盘延伸, 2=明显旋涡臂/棒旋/潮汐尾
  "arc_detached_from_fg": 0 | 1 | 2,          // 0=与前景盘相连或核区残差, 1=分离模糊, 2=与前景之间有清晰暗谷分离的切向弧/多像
  "is_ring_or_companion_impostor": 0 | 1 | 2, // 0=不像, 1=疑似星暴环/伴星系/侧向盘, 2=明显星暴环/同色伴星系/侧向盘/伪影
  "lensing_geometry_plausibility": 0 | 1 | 2, // 0=难以用强透镜模型自洽解释, 1=勉强可能/证据单一, 2=典型强透镜几何(切向弧+弧心在FG/反像/爱因斯坦环)
  "lens_authenticity_score": 0.0-10.0,        // 综合真实强透镜置信度（0=确定假阳性，10=教科书级真强透镜）
  "impostor_type": "none" | "spiral_arm" | "ring_galaxy" | "merger_tidal" | "edge_on_disk" | "companion_or_field" | "fg_residual_or_faint",
  "reason": "不超过60字的一句话物理依据"
}
""",
    "v6_zoom": """你是一位专攻 Euclid 望远镜强引力透镜证认（Visual Inspection & SIE Lens Modeling Triage）的天体物理专家。
你将同时看到**两张图**以及程序测量的关键物理量：
- **图 1（14″×14″ 全景 5 联诊断图）**：从左到右为 VIS 原图、去前景残差、RingFinder 4 波段蓝超量 SNR、多波段 RGB、最终圈选轮廓（用于观察大尺度环境、伴星系、外围旋涡臂与跨视场亮条纹）。
- **图 2（6″×6″ 核区高倍特写 4 联图）**：以透镜核心为中心放大 2.3 倍的 VIS 原图、去前景残差、蓝超量代理图与 RGB 彩色图（虚线圆为 `1.0″` 与 `2.0″` 参考圈，用于看清 `0.5″–2.0″` 核周紧致弧的真实分离度、内旋涡臂/棒旋结构及暗弱反像）。

重要背景（Euclid Q1 假阳性特征）：
- 所有样本均已通过神经网络初筛，`unsuccess` 假阳性往往很亮！
- 六大常见 `unsuccess` 假阳性：
  1. **旋涡星系 / 棒旋星系内旋臂（Spiral / Bar）**：在高倍核区特写中可见亮结构沿 S 型旋臂从核心/棒端顺滑旋出、与盘连续相连。
  2. **恒星形成环（Star-forming Ring）**：环绕核区的结节状/均匀蓝白星暴环，与前景盘共面过渡。
  3. **星系并合 / 潮汐尾 / 近邻伴星系（Merger / Companion）**：前景旁独立团块或双核扰动，缺乏绕前景弯曲的切向拉伸。
  4. **侧向盘星系（Edge-on Disk）**：高度扁平的盘星系本身。
  5. **仪器亮条纹 / 卫星轨迹 / 衍射芒（Streak / Artifact）**：跨视场的笔直亮线干扰前景定心或残差。
  6. **无真实异色弧/像的前景减影残差（FG Residual）**：高倍特写中仅见核区偶极残差或微弱噪点，无法用 SIE 透镜模型自洽拟合。

评分纪律：
- **严禁居中保守打分（不要堆在 5.0–6.0）**，充分拉开分差：
  - 明显假阳性（旋臂/星暴环/伴星系/条纹伪影/无真实弧残差）→ `0.0 ~ 3.5`
  - 边界存疑 → `3.5 ~ 6.0`
  - 清晰可建模的真实强透镜（高倍特写下可见清晰分离的切向异色弧——蓝弧或高红移红弧、双像反像或爱因斯坦环/十字）→ `6.5 ~ 10.0`

请严格只输出一个 JSON 对象：
{
  "fg_is_red_elliptical": 0 | 1 | 2,          // 0=蓝盘/旋涡/并合/侧向盘/条纹干扰, 1=不确定, 2=典型光滑红序列早型椭圆星系
  "is_spiral_or_tidal_arm": 0 | 1 | 2,        // 0=不像, 1=疑似旋涡臂/盘延伸, 2=高倍图下明显旋涡臂/棒旋/潮汐尾
  "arc_detached_from_fg": 0 | 1 | 2,          // 0=与前景盘/核相连或残差, 1=分离模糊, 2=高倍图下清晰暗谷分离的切向弧/多像
  "is_ring_or_companion_impostor": 0 | 1 | 2, // 0=不像, 1=疑似星暴环/伴星系/伪影, 2=明显星暴环/伴星系/侧向盘/卫星条纹伪影
  "lensing_geometry_plausibility": 0 | 1 | 2, // 0=无法SIE建模, 1=勉强可能/证据单一, 2=典型可建模强透镜几何
  "lens_authenticity_score": 0.0-10.0,        // 0=确定假阳性(unsuccess)，10=教科书级真强透镜(A)
  "impostor_type": "none" | "spiral_arm" | "ring_galaxy" | "merger_tidal" | "edge_on_disk" | "companion_or_field" | "satellite_streak" | "fg_residual_or_faint",
  "reason": "不超过60字的一句话物理依据（结合6″高倍特写细节）"
}
""",
}

VLM_FEATURE_KEYS = (
    "fg_is_red_elliptical",
    "is_spiral_or_tidal_arm",
    "arc_detached_from_fg",
    "is_ring_or_companion_impostor",
    "lensing_geometry_plausibility",
    "lens_authenticity_score",
)


def build_compact_physics_summary(features: dict[str, Any], prompt_version: str = "v1") -> dict[str, Any]:
    """Select concise, high-signal physical measurements to pass alongside the 5-panel image."""
    if prompt_version == "v2":
        keys = (
            "primary_arc_radius_arcsec",
            "total_angular_span_deg",
            "max_blue_excess_snr",
            "has_arc_center_on_fg",
            "max_curvature_vs_line_ratio",
        )
    elif prompt_version in ("v3", "v5"):
        # v3/v5: full physical modeling clues WITHOUT raw uncalibrated fg_vis_minus_h (replaced by centered red_excess)
        keys = (
            "total_angular_span_deg",
            "max_angular_span_deg",
            "has_arc_center_on_fg",
            "best_arc_offset_ratio",
            "max_curvature_vs_line_ratio",
            "max_blue_excess_snr",
            "annulus_bex_skewness",
            "bluest_dmag_vis_h",
            "n_matched_blue_images",
            "has_counter_image_180",
            "fg_axis_ratio_q",
            "fg_conc_h",
            "ann_vis_over_h_asym",
            "ann_m2_h",
            "arc_fg_valley_depth",
            "primary_arc_radius_arcsec",
            "frac_interloper",
        )
    else:
        keys = (
            "total_angular_span_deg",
            "max_angular_span_deg",
            "has_arc_center_on_fg",
            "best_arc_offset_ratio",
            "max_curvature_vs_line_ratio",
            "max_blue_excess_snr",
            "annulus_bex_skewness",
            "bluest_dmag_vis_h",
            "n_matched_blue_images",
            "has_counter_image_180",
            "fg_vis_minus_h",
            "fg_axis_ratio_q",
            "fg_conc_h",
            "ann_vis_over_h_asym",
            "ann_m2_h",
            "arc_fg_valley_depth",
            "primary_arc_radius_arcsec",
            "frac_interloper",
        )
    out = {}
    for k in keys:
        if k in features and features[k] is not None:
            v = features[k]
            out[k] = round(float(v), 3) if isinstance(v, float) else v
    if prompt_version in ("v3", "v5") and features.get("fg_vis_minus_h") is not None:
        # Center around Train median (~7.25) so positive=redder-than-typical ETG, negative=bluer-than-typical
        out["fg_redness_vs_typical_lens"] = round(float(features["fg_vis_minus_h"]) - 7.25, 3)
    return out


def normalize_veto_response(parsed: dict[str, Any]) -> dict[str, Any]:
    """Clamp and sanitize VLM JSON fields into stable numeric values."""
    out: dict[str, Any] = {}
    for k in (
        "fg_is_red_elliptical",
        "is_spiral_or_tidal_arm",
        "arc_detached_from_fg",
        "is_ring_or_companion_impostor",
        "lensing_geometry_plausibility",
    ):
        try:
            v = float(parsed.get(k, 1.0))
        except (TypeError, ValueError):
            v = 1.0
        out[k] = round(max(0.0, min(2.0, v)), 2)
    try:
        s = float(parsed.get("lens_authenticity_score", 5.0))
    except (TypeError, ValueError):
        s = 5.0
    out["lens_authenticity_score"] = round(max(0.0, min(10.0, s)), 2)
    out["impostor_type"] = str(parsed.get("impostor_type") or "none")[:40]
    out["reason"] = str(parsed.get("reason") or "")[:300]
    return out


class VLMRedFlagScorer:
    """Versioned VLM visual red-flag scorer."""

    def __init__(self, client: Any, prompt_version: str = "v1"):
        if prompt_version not in VLM_VETO_PROMPTS:
            raise ValueError(f"Unknown prompt_version={prompt_version!r}; available={list(VLM_VETO_PROMPTS)}")
        self.client = client
        self.prompt_version = prompt_version
        self.system_prompt = VLM_VETO_PROMPTS[prompt_version]

    def score_sample(
        self,
        panel_path: Path,
        features: dict[str, Any],
        extra_image_paths: list[Path] | None = None,
    ) -> dict[str, Any]:
        if self.prompt_version == "v4":
            user_text = (
                "请仅根据下方 5 联诊断图（Panel 1 VIS原图、Panel 2 去前景残差、Panel 3 蓝超量SNR、Panel 4 RGB彩色图、Panel 5 圈选轮廓）"
                "的真实像素形态与颜色，完成强引力透镜真伪（Lens vs Unsuccess）结构化红旗评分。请严格输出 JSON。"
            )
        elif self.prompt_version == "v6_zoom":
            summary = build_compact_physics_summary(features, prompt_version="v1")
            for extra_k in ("sie_radius_mismatch", "linear_streak_score", "predicted_counter_bex_snr", "fg_chi2_h"):
                if extra_k in features and features[extra_k] is not None:
                    summary[extra_k] = round(float(features[extra_k]), 3)
            user_text = (
                "请结合下方两张图（图1：14″全景5联诊断图；图2：6″×6″核区高倍特写4联图）及程序测量的物理量，"
                "完成强引力透镜真伪（Lens vs Unsuccess）结构化红旗评分。\n"
                f"辅助物理测量：\n{json.dumps(summary, ensure_ascii=False)}\n\n"
                "请严格输出 JSON。"
            )
        else:
            summary = build_compact_physics_summary(features, prompt_version=self.prompt_version)
            user_text = (
                "请结合下方 5 联诊断图与程序测量的辅助物理量，完成强引力透镜真伪（Lens vs Unsuccess）结构化红旗评分。\n"
                f"辅助物理测量（仅供参考，请以图像形态与多波段颜色为主）：\n"
                f"{json.dumps(summary, ensure_ascii=False)}\n\n"
                "请严格输出 JSON。"
            )
        imgs = [panel_path] + list(extra_image_paths or [])
        parsed, usage, _ = self.client.chat_json(
            system_prompt=self.system_prompt,
            user_text=user_text,
            image_paths=imgs,
            max_tokens=8192,
        )
        result = normalize_veto_response(parsed)
        result["prompt_version"] = self.prompt_version
        result["usage"] = usage
        return result
