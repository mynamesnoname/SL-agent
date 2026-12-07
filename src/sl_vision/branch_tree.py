"""SL-Graph Lite: Backtrackable hypothesis branch tree and cross-branch VLM adjudicator.

Inspired by FORMA's separation of immutable evidence from competing hypothesis branches,
this module upgrades linear iterative outlining into a selective branching tree:
- Unambiguous samples (~70%) stay on a single branch (zero extra VLM cost).
- Ambiguous samples (~30%) fork cleanly via LensToolbox.snapshot()/restore() at three
  physical ambiguity gates (FG identity, MGE morphology, peripheral/companion pruning),
  keeping every node immutable and backtrackable.
- When >= 2 competing leaf branches survive, a single HS-style Cross-Branch Adjudicator
  compares their rendered panels and structured physics evidence side-by-side to pick
  the physically superior hypothesis while preserving the full tree in `tree.json`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CROSS_BRANCH_ADJUDICATOR_PROMPT = """你是一位强引力透镜多假设跨分支裁判专家（Cross-Branch Adjudicator）。
针对同一个天体样本，系统在物理歧义节点分叉探索了 2–3 条候选假设分支（例如：偏心前景 vs 图心前景、不同 MGE 减除模式、或“保留外围目标” vs “剪除远场/伴星系误报”）。

你会按顺序看到每条候选分支的最终 5 联诊断图（图 1 对应第 1 个分支，图 2 对应第 2 个分支……），以及对应的结构化物理证据表。

请严格按以下物理优先级做横向对比择优（绝不盲从单分支绝对打分）：
1. **前景定心真实性（一票否决）**：青色 `+` 必须真正落在产生引力透镜效应的主前景星系亮核上（绝不能落在空天区、暗噪声、饱和星衍射芒或弧本身上）。若某分支前景更准、MGE 残差更干净（无严重核偶极或薄盘翼残留），优先选它。
2. **主弧与反像完整度**：在前景正确的前提下，优先选择完整捕捉真实爱因斯坦环/主弧与对侧反像、未遗漏明显蓝/红弧脊的分支。
3. **误报洁净度（反伴星系 / 反远场星系）**：若两条分支都准确圈出了内环主弧，但一条分支额外圈了 `far_outside_primary_ring_flag=true` 的远场无关星系或 `outer_fgcol_companion_flag=true` 的同色伴星系，而另一条剪枝分支干净地剔除了这些误报，**必须优先选择更干净的分支**！只有当外围目标在原图中清晰呈围绕当前前景弯曲的共环巨弧时，才选保留它的分支。

只输出严格 JSON：
{
  "winner_node_id": "N#",
  "reasoning": "简明对比各分支优劣并给出胜出物理依据（1–3 句）",
  "rejected_reasons": {
    "N#": "该分支被淘汰的一句话原因"
  }
}
"""


@dataclass
class BranchNode:
    """Immutable node in a sample's hypothesis exploration tree."""

    node_id: str
    parent_id: str | None
    branch_id: str
    depth: int
    fork_reason: str
    action_summary: list[str]
    state: dict[str, Any]
    panel_path: str
    mge_panel_path: str | None
    evaluation: dict[str, Any]
    status: str = "active"  # active | leaf | pruned | winner
    snapshot: dict[str, Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        ev = self.evaluation or {}
        fg = (self.state or {}).get("foreground") or {}
        dets = (self.state or {}).get("detections") or []
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "branch_id": self.branch_id,
            "depth": self.depth,
            "fork_reason": self.fork_reason,
            "action_summary": list(self.action_summary),
            "panel_path": self.panel_path,
            "mge_panel_path": self.mge_panel_path,
            "status": self.status,
            "overall_score": ev.get("overall_score"),
            "foreground_score": ev.get("foreground_score"),
            "arc_recall_score": ev.get("arc_recall_score"),
            "false_positive_score": ev.get("false_positive_score"),
            "boundary_and_label_score": ev.get("boundary_and_label_score"),
            "fg_center_xy": fg.get("center_xy"),
            "n_detections": len(dets),
            "detection_ids": [d.get("id") for d in dets],
        }


class HypothesisBranchTree:
    """Manages immutable nodes, parent-child edges, and backtracking lineages for one sample."""

    def __init__(self, sample_id: str):
        self.sample_id = sample_id
        self.nodes: dict[str, BranchNode] = {}
        self.root_id: str | None = None
        self.winner_node_id: str | None = None
        self.adjudication: dict[str, Any] | None = None
        self.candidate_registry: dict[str, dict[str, str]] | None = None
        self._seq = 0

    def add_node(
        self,
        *,
        parent_id: str | None,
        branch_id: str,
        fork_reason: str,
        action_summary: list[str],
        state: dict[str, Any],
        panel_path: str | Path,
        mge_panel_path: str | Path | None,
        evaluation: dict[str, Any],
        snapshot: dict[str, Any] | None,
        status: str = "active",
    ) -> BranchNode:
        node_id = f"N{self._seq}"
        self._seq += 1
        depth = 0 if parent_id is None else (self.nodes[parent_id].depth + 1)
        node = BranchNode(
            node_id=node_id,
            parent_id=parent_id,
            branch_id=branch_id,
            depth=depth,
            fork_reason=fork_reason,
            action_summary=list(action_summary),
            state=state,
            panel_path=str(panel_path),
            mge_panel_path=str(mge_panel_path) if mge_panel_path is not None else None,
            evaluation=evaluation,
            status=status,
            snapshot=snapshot,
        )
        self.nodes[node_id] = node
        if self.root_id is None:
            self.root_id = node_id
        return node

    def get_node(self, node_id: str) -> BranchNode:
        return self.nodes[node_id]

    def get_lineage(self, node_id: str) -> list[BranchNode]:
        chain: list[BranchNode] = []
        cur: str | None = node_id
        seen: set[str] = set()
        while cur is not None and cur in self.nodes and cur not in seen:
            seen.add(cur)
            node = self.nodes[cur]
            chain.append(node)
            cur = node.parent_id
        chain.reverse()
        return chain

    def get_branch_best_nodes(self, *, prefer_non_empty: bool = True) -> list[BranchNode]:
        """Return the highest-scoring representative node for each distinct branch_id."""
        by_branch: dict[str, list[BranchNode]] = {}
        for node in self.nodes.values():
            by_branch.setdefault(node.branch_id, []).append(node)

        reps: list[BranchNode] = []
        for branch_nodes in by_branch.values():
            pool = branch_nodes
            if prefer_non_empty:
                non_empty = [n for n in branch_nodes if len((n.state or {}).get("detections") or []) > 0]
                if non_empty:
                    pool = non_empty
            best = max(
                pool,
                key=lambda n: (float((n.evaluation or {}).get("overall_score", 0.0)), n.depth),
            )
            if best.status == "active":
                best.status = "leaf"
            reps.append(best)
        reps.sort(key=lambda n: -float((n.evaluation or {}).get("overall_score", 0.0)))
        return reps

    def mark_winner(self, winner_node_id: str, adjudication: dict[str, Any]) -> None:
        self.winner_node_id = winner_node_id
        self.adjudication = adjudication
        for nid, node in self.nodes.items():
            if nid == winner_node_id:
                node.status = "winner"
            elif node.status == "leaf":
                node.status = "pruned"

    def to_dict(self) -> dict[str, Any]:
        edges = [
            {
                "from": n.parent_id,
                "to": n.node_id,
                "branch_id": n.branch_id,
                "fork_reason": n.fork_reason,
            }
            for n in self.nodes.values()
            if n.parent_id is not None
        ]
        branches = sorted({n.branch_id for n in self.nodes.values()})
        return {
            "schema_version": "sl-graph-lite-v1",
            "sample_id": self.sample_id,
            "root_id": self.root_id,
            "winner_node_id": self.winner_node_id,
            "num_nodes": len(self.nodes),
            "num_branches": len(branches),
            "branches": branches,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": edges,
            "candidate_registry": self.candidate_registry,
            "adjudication": self.adjudication,
        }


# ---------------------------------------------------------------------------
# Deterministic Physical Ambiguity Fork Detectors (Zero LLM Cost)
# ---------------------------------------------------------------------------

def should_fork_fg_ambiguity(
    fg_stage0_record: dict[str, Any] | None,
    fg_center_xy: tuple[float, float],
    img_shape: tuple[int, int],
) -> bool:
    """Gate 1: Fork a centered-FG counterfactual branch when Stage 0 chose an off-center FG."""
    if not fg_stage0_record or fg_stage0_record.get("empty_sky_fallback"):
        return False
    h, w = img_shape
    offset_px = math.hypot(fg_center_xy[0] - w / 2.0, fg_center_xy[1] - h / 2.0)
    is_center_arc = bool((fg_stage0_record.get("locate") or {}).get("is_center_actually_arc", False))
    return offset_px >= 18.0 or (is_center_arc and offset_px >= 12.0)


def should_fork_mge_mode_ambiguity(mge_summary: dict[str, Any] | None) -> str | None:
    """Gate 2: Suggest an alternative MGE fit_mode when core dipole or disk-wing ambiguity appears."""
    if not mge_summary:
        return None
    cur_mode = str(mge_summary.get("fit_mode") or "elliptical").lower()
    q = float(mge_summary.get("axis_ratio_q", 1.0) or 1.0)
    dipole = bool(mge_summary.get("core_dipole_alert", False))
    neg_min = float(mge_summary.get("core_neg_min_snr", 0.0) or 0.0)
    if dipole:
        if cur_mode != "edge_on" and q <= 0.60:
            return "edge_on"
        if cur_mode != "multi_core":
            return "multi_core"
    if q <= 0.55 and cur_mode == "elliptical" and neg_min <= -3.5:
        return "edge_on"
    return None


def find_peripheral_prune_candidates(state: dict[str, Any]) -> list[str]:
    """Gate 3: Identify flagged peripheral/companion FPs to test a clean counterfactual branch."""
    dets = list((state or {}).get("detections") or [])
    if len(dets) < 2:
        return []
    flagged: list[str] = []
    for d in dets:
        rid = d.get("id")
        if not rid:
            continue
        is_far = bool(d.get("far_outside_primary_ring_flag", False))
        is_fgcol_comp = bool(d.get("outer_fgcol_companion_flag", False))
        is_bad_outer_arc = (
            d.get("arc_fit_status") == "curved_fit"
            and d.get("arc_center_on_fg") is False
            and float(d.get("radius_arcsec", 0.0) or 0.0) >= 2.2
        )
        if is_far or is_fgcol_comp or is_bad_outer_arc:
            flagged.append(str(rid))
    # Only fork a pruned counterfactual if at least 1 core/primary detection survives
    if flagged and len(flagged) < len(dets):
        return flagged
    return []


def find_bridged_blob_candidates(state: dict[str, Any]) -> list[str]:
    """Detect bloated, low-solidity amoeba contours that likely bridge an arc with a companion/star."""
    dets = list((state or {}).get("detections") or [])
    bridged: list[str] = []
    for d in dets:
        rid = d.get("id")
        if not rid:
            continue
        px = int(d.get("pixels", 0) or 0)
        sol = d.get("solidity")
        rwidth = d.get("radial_fractional_width")
        if sol is None:
            continue
        sol_f = float(sol)
        rw_f = float(rwidth) if rwidth is not None else 0.0
        if (px >= 120 and sol_f < 0.62 and rw_f >= 0.62) or (px >= 180 and sol_f < 0.58):
            bridged.append(str(rid))
    return bridged


# ---------------------------------------------------------------------------
# Layer-1 Flat Candidate Review Registry (FORMA FA-Style O(k) Vetting)
# ---------------------------------------------------------------------------

CANDIDATE_VETTING_PROMPT = """你是一位强引力透镜候选目标物理甄别专家（Candidate Vetting Registry）。
你会看到一张 5 联诊断图（1. VIS Raw / 2. Residual / 3. RingFinder 色差 / 4. RGB / 5. 当前圈选）以及每个已圈出候选 `R#` 的精确物理特征表。

请对表中的**每一个**候选 `R#` 逐一独立判定其物理归属，归入以下三态之一：
1. `"CONFIRMED_LENS"`：确认为真实引力透镜弧、爱因斯坦环成员或共环对侧反像（切向拉伸或与主弧共环同色、满足 Liouville 表面亮度一致性）。
2. `"REJECTED_INTERLOPER"`：明确为无关伴星系、远场独立星系、恒星或前景核/盘拟合残差。典型判据：
   - 当内圈已存在清晰爱因斯坦环/主弧（半径 $R_E$）时，位于 `> 1.9× R_E` 外的孤立紧凑圆形星系（高实心度 `sol >= 0.85`、非切向或无 180° 共环外弧特征）；
   - 表面亮度（`peak_snr`）与主环相差数倍以上、明显违反 Liouville 表面亮度守恒的浑圆亮星系；
   - `r >= 2.0″` 且与前景同色（`FG_COLOR_COMP`）的伴星系，或紧贴前景核的同色/红化小残差结（与主弧色差 `d_primary > 1.5 mag`）。
3. `"AMBIGUOUS"`：物理证据确实存在歧义、介于真像与星系之间（例如颜色接近主弧但略偏径向、或较暗弱的疑似次像），值得分叉留给跨分支裁判做系统级横评。

严格约束：
- **绝不能**把所有候选都标为 `REJECTED_INTERLOPER`（若存在真实内环/主弧，至少保留主弧为 `CONFIRMED_LENS`）；
- 若 Panel 3 中央存在 NIR 芯片缺口带（导致 `dmag=10.0`），请完全依据 VIS 形态、半径倍比、实心度与表面亮度对比判别。

只输出严格 JSON：
{
  "candidates": {
    "R#": {
      "status": "CONFIRMED_LENS | REJECTED_INTERLOPER | AMBIGUOUS",
      "reason": "一句话物理判据（结合半径倍比、形态切向性、表面亮度或颜色）"
    }
  }
}
"""


def should_run_candidate_vetting(state: dict[str, Any]) -> bool:
    """Zero-LLM pre-filter: trigger flat per-candidate vetting only when >=2 detections have ambiguity cues."""
    dets = list((state or {}).get("detections") or [])
    if len(dets) < 2:
        return False
    if len(dets) >= 3:
        return True
    radii = [float(d.get("radius_arcsec", 0.0) or 0.0) for d in dets]
    r_min, r_max = min(radii), max(radii)
    if r_max / max(r_min, 0.4) >= 1.8:
        return True
    for d in dets:
        if (
            d.get("far_outside_primary_ring_flag")
            or d.get("outer_fgcol_companion_flag")
            or d.get("interloper_galaxy_flag")
            or d.get("color_verdict") == "FG_COLOR_COMP"
            or (d.get("arc_fit_status") == "curved_fit" and d.get("arc_center_on_fg") is False)
        ):
            return True
    return False


def vet_candidates(
    client: Any,
    node: BranchNode,
    *,
    sample_id: str,
) -> tuple[dict[str, dict[str, str]], int]:
    """Run 1 structured VLM call to classify every candidate R# into CONFIRMED / REJECTED / AMBIGUOUS."""
    st = node.state or {}
    dets = list(st.get("detections") or [])
    if len(dets) < 2:
        return {}, 0

    radii = [float(d.get("radius_arcsec", 0.0) or 0.0) for d in dets]
    ref_r = max(min(r for r in radii if r >= 0.35) if any(r >= 0.35 for r in radii) else 0.5, 0.4)
    table = [
        {
            "id": d.get("id"),
            "kind": d.get("kind"),
            "r_arcsec": d.get("radius_arcsec"),
            "r_over_inner_r": round(float(d.get("radius_arcsec", 0.0) or 0.0) / ref_r, 2),
            "az_deg": d.get("azimuth_deg"),
            "peak_snr": d.get("peak_snr"),
            "pixels": d.get("pixels"),
            "dmag_vis_yjh": [d.get("dmag_vis_y"), d.get("dmag_vis_j"), d.get("dmag_vis_h")],
            "d_fg": d.get("color_dist_to_fg"),
            "d_primary": d.get("color_dist_to_primary_arc"),
            "color_verdict": d.get("color_verdict"),
            "tang": d.get("tangential_alignment"),
            "solidity": d.get("solidity"),
            "on_fg": d.get("arc_center_on_fg"),
            "interloper_flag": d.get("interloper_galaxy_flag"),
            **({"far_outside_primary_ring_flag": True} if d.get("far_outside_primary_ring_flag") else {}),
            **({"outer_fgcol_companion_flag": True} if d.get("outer_fgcol_companion_flag") else {}),
        }
        for d in dets
    ]
    user_text = (
        f"样本 `{sample_id}` 当前共有 {len(dets)} 个圈选候选（前景中心 {(st.get('foreground') or {}).get('center_xy')}，"
        f"内圈参考半径约 {ref_r:.2f}\"）：\n"
        f"{json.dumps(table, ensure_ascii=False, indent=2)}\n\n"
        "请结合 5 联诊断图对每个 R# 逐一给出三态物理判定 JSON。"
    )
    img_paths = [Path(node.panel_path)] if node.panel_path and Path(node.panel_path).exists() else []
    try:
        dec, usage, _ = client.chat_json(
            system_prompt=CANDIDATE_VETTING_PROMPT,
            user_text=user_text,
            image_paths=img_paths,
            max_tokens=8192,
        )
        tokens = int((usage or {}).get("total_tokens", 0))
        raw_map = dec.get("candidates") if isinstance(dec, dict) else None
        if not isinstance(raw_map, dict):
            return {}, tokens
        registry: dict[str, dict[str, str]] = {}
        allowed = {"CONFIRMED_LENS", "REJECTED_INTERLOPER", "AMBIGUOUS"}
        for d in dets:
            rid = str(d.get("id") or "")
            if not rid:
                continue
            item = raw_map.get(rid) or {}
            status = str(item.get("status") or "CONFIRMED_LENS").strip().upper()
            if status not in allowed:
                status = "CONFIRMED_LENS"
            registry[rid] = {
                "status": status,
                "reason": str(item.get("reason") or ""),
            }
        return registry, tokens
    except Exception:
        return {}, 0


def build_pruned_branch_specs(
    registry: dict[str, dict[str, str]],
    all_det_ids: list[str],
) -> list[tuple[str, str, list[str]]]:
    """Aggregate flat 3-state candidate registry into at most 2 system-level counterfactual branches.

    Returns list of `(branch_id, fork_reason, remove_ids)` tuples — avoiding O(2^k) explosion!
    """
    if not registry or not all_det_ids:
        return []
    confirmed = [rid for rid in all_det_ids if (registry.get(rid) or {}).get("status") == "CONFIRMED_LENS"]
    rejected = [rid for rid in all_det_ids if (registry.get(rid) or {}).get("status") == "REJECTED_INTERLOPER"]
    ambiguous = [rid for rid in all_det_ids if (registry.get(rid) or {}).get("status") == "AMBIGUOUS"]

    specs: list[tuple[str, str, list[str]]] = []
    # Branch 1 (strict): keep ONLY CONFIRMED_LENS (removes REJECTED + AMBIGUOUS)
    strict_remove = rejected + ambiguous
    if strict_remove and len(confirmed) >= 1:
        specs.append((
            "strict_lens_alt",
            f"candidate_registry_strict_prune:{','.join(strict_remove)}",
            strict_remove,
        ))
    # Branch 2 (inclusive): remove ONLY REJECTED_INTERLOPER, keeping CONFIRMED + AMBIGUOUS
    # (only create if it differs from both `main` and `strict_lens_alt`!)
    if rejected and ambiguous and (len(confirmed) + len(ambiguous)) >= 1:
        specs.append((
            "inclusive_lens_alt",
            f"candidate_registry_inclusive_prune:{','.join(rejected)}",
            rejected,
        ))
    return specs


# ---------------------------------------------------------------------------
# Cross-Branch VLM Adjudicator (HS-Style Head-to-Head Comparison)
# ---------------------------------------------------------------------------

def _compact_branch_evidence(node: BranchNode) -> dict[str, Any]:
    st = node.state or {}
    fg = st.get("foreground") or {}
    mge = st.get("mge_summary") or {}
    ev = node.evaluation or {}
    dets_brief = [
        {
            "id": d.get("id"),
            "kind": d.get("kind"),
            "r_arcsec": d.get("radius_arcsec"),
            "span_deg": d.get("angular_span_deg"),
            "peak_snr": d.get("peak_snr"),
            "on_fg": d.get("arc_center_on_fg"),
            "color": d.get("color_verdict"),
            **({"far_outside_primary_ring_flag": True} if d.get("far_outside_primary_ring_flag") else {}),
            **({"outer_fgcol_companion_flag": True} if d.get("outer_fgcol_companion_flag") else {}),
        }
        for d in (st.get("detections") or [])[:8]
    ]
    return {
        "node_id": node.node_id,
        "branch_id": node.branch_id,
        "fork_reason": node.fork_reason,
        "fg_center_xy": fg.get("center_xy"),
        "mge": {
            "fit_mode": mge.get("fit_mode"),
            "q": mge.get("axis_ratio_q"),
            "core_dipole_alert": mge.get("core_dipole_alert"),
            "core_neg_min_snr": mge.get("core_neg_min_snr"),
            "total_lensed_snr": mge.get("total_lensed_snr"),
        } if mge else None,
        "eval_scores": {
            "overall": ev.get("overall_score"),
            "fg": ev.get("foreground_score"),
            "arc": ev.get("arc_recall_score"),
            "fp": ev.get("false_positive_score"),
            "bnd": ev.get("boundary_and_label_score"),
        },
        "n_detections": len(st.get("detections") or []),
        "detections": dets_brief,
    }


def adjudicate_branches(
    client: Any,
    candidates: list[BranchNode],
    *,
    sample_id: str,
    max_compare: int = 3,
) -> tuple[BranchNode, dict[str, Any], int]:
    """Compare surviving branch leaves head-to-head and select the winning hypothesis node."""
    if not candidates:
        raise ValueError("adjudicate_branches requires at least 1 candidate BranchNode")
    if len(candidates) == 1:
        winner = candidates[0]
        return (
            winner,
            {
                "mode": "single_branch_fast_path",
                "winner_node_id": winner.node_id,
                "winner_branch_id": winner.branch_id,
                "reasoning": "无物理歧义分叉，单分支直接胜出（零额外裁判开销）。",
            },
            0,
        )

    top = candidates[:max(2, max_compare)]
    evidence_table = [_compact_branch_evidence(n) for n in top]
    img_paths = [Path(n.panel_path) for n in top if n.panel_path and Path(n.panel_path).exists()]
    user_text = (
        f"样本 `{sample_id}` 共产生 {len(top)} 条候选假设分支（图片顺序与下方列表一致）：\n"
        f"{json.dumps(evidence_table, ensure_ascii=False, indent=2)}\n\n"
        "请并排对照各分支诊断图与物理证据，输出严格 JSON 裁定胜出节点 `winner_node_id`。"
    )
    tokens = 0
    try:
        dec, usage, _ = client.chat_json(
            system_prompt=CROSS_BRANCH_ADJUDICATOR_PROMPT,
            user_text=user_text,
            image_paths=img_paths,
            max_tokens=8192,
        )
        tokens = int((usage or {}).get("total_tokens", 0))
        chosen_id = str(dec.get("winner_node_id") or "").strip()
        by_id = {n.node_id: n for n in top}
        if chosen_id in by_id:
            winner = by_id[chosen_id]
            return (
                winner,
                {
                    "mode": "vlm_cross_branch_adjudicator",
                    "compared_node_ids": [n.node_id for n in top],
                    "winner_node_id": winner.node_id,
                    "winner_branch_id": winner.branch_id,
                    "reasoning": str(dec.get("reasoning") or ""),
                    "rejected_reasons": dec.get("rejected_reasons") or {},
                    "tokens": tokens,
                },
                tokens,
            )
    except Exception as exc:
        fallback_err = f"{type(exc).__name__}: {exc}"
    else:
        fallback_err = "invalid_winner_node_id"

    # Safe deterministic fallback: highest overall_score
    winner = max(top, key=lambda n: (float((n.evaluation or {}).get("overall_score", 0.0)), n.depth))
    return (
        winner,
        {
            "mode": "score_fallback",
            "compared_node_ids": [n.node_id for n in top],
            "winner_node_id": winner.node_id,
            "winner_branch_id": winner.branch_id,
            "reasoning": f"跨分支 VLM 裁决回退至最高评分分支（{fallback_err}）。",
            "tokens": tokens,
        },
        tokens,
    )
