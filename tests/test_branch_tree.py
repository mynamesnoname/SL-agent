"""Unit tests for SL-Graph Lite: HypothesisBranchTree, ambiguity gates, and Cross-Branch Adjudicator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sl_vision.branch_tree import (
    HypothesisBranchTree,
    adjudicate_branches,
    build_pruned_branch_specs,
    find_peripheral_prune_candidates,
    should_fork_fg_ambiguity,
    should_fork_mge_mode_ambiguity,
    should_run_candidate_vetting,
)


class _StubAdjudicatorClient:
    def __init__(self, winner_id: str = "N2"):
        self.winner_id = winner_id
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, system_prompt: str, user_text: str, image_paths=None, max_tokens: int = 4096):
        self.calls.append({"user_text": user_text, "n_images": len(image_paths or [])})
        return (
            {
                "winner_node_id": self.winner_id,
                "reasoning": "剪枝分支干净剔除了远场无关伴星系，同时完整保留了内环主弧。",
                "rejected_reasons": {"N1": "保留了远场伴星系误报"},
            },
            {"total_tokens": 1234},
            "{}",
        )


def test_branch_tree_lineage_and_serialization(tmp_path: Path):
    p0 = tmp_path / "iter_0.png"
    p1 = tmp_path / "iter_1.png"
    p2 = tmp_path / "branch_pruned.png"
    for p in (p0, p1, p2):
        p.write_bytes(b"png")

    tree = HypothesisBranchTree("TEST_SAMPLE_001")
    n0 = tree.add_node(
        parent_id=None,
        branch_id="main",
        fork_reason="root_init",
        action_summary=[],
        state={"foreground": {"center_xy": [150.0, 150.0]}, "detections": [{"id": "R1"}, {"id": "R2"}]},
        panel_path=p0,
        mge_panel_path=None,
        evaluation={"overall_score": 6.8},
        snapshot={"snap": 0},
    )
    n1 = tree.add_node(
        parent_id=n0.node_id,
        branch_id="main",
        fork_reason="main_iter_1",
        action_summary=["extract_region([140,140,160,160])"],
        state={"foreground": {"center_xy": [150.0, 150.0]}, "detections": [{"id": "R1"}, {"id": "R2"}]},
        panel_path=p1,
        mge_panel_path=None,
        evaluation={"overall_score": 7.9},
        snapshot={"snap": 1},
    )
    n2 = tree.add_node(
        parent_id=n1.node_id,
        branch_id="pruned_peripheral_alt",
        fork_reason="peripheral_fp_conflict:R2",
        action_summary=["remove_region(R2)"],
        state={"foreground": {"center_xy": [150.0, 150.0]}, "detections": [{"id": "R1"}]},
        panel_path=p2,
        mge_panel_path=None,
        evaluation={"overall_score": 7.6},
        snapshot={"snap": 2},
        status="leaf",
    )

    # Lineage backtracking from pruned leaf back to root
    lineage = [n.node_id for n in tree.get_lineage(n2.node_id)]
    assert lineage == ["N0", "N1", "N2"]

    # Best representative per branch
    reps = tree.get_branch_best_nodes(prefer_non_empty=True)
    assert len(reps) == 2
    assert {n.node_id for n in reps} == {"N1", "N2"}

    # Cross-branch adjudicator picks N2 even though N1 had slightly higher raw score (7.9 vs 7.6)
    client = _StubAdjudicatorClient(winner_id="N2")
    winner, adj, tok = adjudicate_branches(client, reps, sample_id="TEST_SAMPLE_001")
    assert winner.node_id == "N2"
    assert tok == 1234
    assert adj["mode"] == "vlm_cross_branch_adjudicator"
    assert client.calls[0]["n_images"] == 2

    tree.mark_winner(winner.node_id, adj)
    d = tree.to_dict()
    assert d["winner_node_id"] == "N2"
    assert d["num_nodes"] == 3
    assert d["num_branches"] == 2
    assert len(d["edges"]) == 2
    # Snapshots must never leak into serialized JSON dict
    for node_dict in d["nodes"]:
        assert "snapshot" not in node_dict


def test_single_branch_fast_path_zero_extra_tokens(tmp_path: Path):
    p0 = tmp_path / "iter_0.png"
    p0.write_bytes(b"png")
    tree = HypothesisBranchTree("UNAMBIGUOUS_001")
    n0 = tree.add_node(
        parent_id=None,
        branch_id="main",
        fork_reason="root_init",
        action_summary=[],
        state={"foreground": {"center_xy": [150.0, 150.0]}, "detections": [{"id": "R1"}]},
        panel_path=p0,
        mge_panel_path=None,
        evaluation={"overall_score": 8.6},
        snapshot={"snap": 0},
    )
    client = _StubAdjudicatorClient(winner_id="N0")
    winner, adj, tok = adjudicate_branches(client, [n0], sample_id="UNAMBIGUOUS_001")
    assert winner.node_id == "N0"
    assert tok == 0
    assert adj["mode"] == "single_branch_fast_path"
    assert len(client.calls) == 0


def test_ambiguity_gate_detectors():
    # Gate 1: FG ambiguity
    assert should_fork_fg_ambiguity({"locate": {"is_center_actually_arc": True}}, (105.0, 200.0), (300, 300)) is True
    assert should_fork_fg_ambiguity({"empty_sky_fallback": True}, (105.0, 200.0), (300, 300)) is False
    assert should_fork_fg_ambiguity({"locate": {"is_center_actually_arc": False}}, (151.0, 149.0), (300, 300)) is False

    # Gate 2: MGE mode ambiguity
    assert should_fork_mge_mode_ambiguity({"fit_mode": "elliptical", "axis_ratio_q": 0.45, "core_dipole_alert": True}) == "edge_on"
    assert should_fork_mge_mode_ambiguity({"fit_mode": "elliptical", "axis_ratio_q": 0.85, "core_dipole_alert": True}) == "multi_core"
    assert should_fork_mge_mode_ambiguity({"fit_mode": "elliptical", "axis_ratio_q": 0.88, "core_dipole_alert": False, "core_neg_min_snr": -1.5}) is None

    # Gate 3: Peripheral prune candidates (must keep >= 1 surviving detection)
    state = {
        "detections": [
            {"id": "R1", "radius_arcsec": 1.1, "arc_center_on_fg": True},
            {"id": "R2", "radius_arcsec": 3.8, "far_outside_primary_ring_flag": True},
            {"id": "R3", "radius_arcsec": 2.6, "outer_fgcol_companion_flag": True},
        ]
    }
    assert find_peripheral_prune_candidates(state) == ["R2", "R3"]
    # If all detections are flagged, do NOT prune to empty
    all_flagged = {"detections": [{"id": "R2", "radius_arcsec": 3.8, "far_outside_primary_ring_flag": True}]}
    assert find_peripheral_prune_candidates(all_flagged) == []


def test_candidate_vetting_registry_aggregates_without_2k_explosion():
    # Single detection never triggers vetting
    assert should_run_candidate_vetting({"detections": [{"id": "R1", "radius_arcsec": 1.0}]}) is False
    # Two co-radial clean detections do not trigger vetting
    assert should_run_candidate_vetting({
        "detections": [
            {"id": "R1", "radius_arcsec": 1.0, "arc_center_on_fg": True},
            {"id": "R2", "radius_arcsec": 1.1, "arc_center_on_fg": True},
        ]
    }) is False
    # 3+ detections or radius ratio >= 1.8 triggers vetting
    assert should_run_candidate_vetting({
        "detections": [
            {"id": "R1", "radius_arcsec": 1.0},
            {"id": "R2", "radius_arcsec": 2.3},
        ]
    }) is True

    # 5 candidates -> produces at most 2 aggregated branches (NOT 2^5 = 32!)
    registry = {
        "R9": {"status": "CONFIRMED_LENS", "reason": "inner arc"},
        "R10": {"status": "CONFIRMED_LENS", "reason": "primary arc"},
        "R11": {"status": "REJECTED_INTERLOPER", "reason": "core residual"},
        "R12": {"status": "AMBIGUOUS", "reason": "radial blue source"},
        "R13": {"status": "REJECTED_INTERLOPER", "reason": "bright compact star"},
    }
    specs = build_pruned_branch_specs(registry, ["R9", "R10", "R11", "R12", "R13"])
    assert len(specs) == 2
    assert specs[0][0] == "strict_lens_alt"
    assert set(specs[0][2]) == {"R11", "R12", "R13"}
    assert specs[1][0] == "inclusive_lens_alt"
    assert set(specs[1][2]) == {"R11", "R13"}

    # When no AMBIGUOUS items exist, only 1 clean strict branch is created
    reg_no_amb = {
        "R6": {"status": "CONFIRMED_LENS", "reason": "inner ring"},
        "R7": {"status": "CONFIRMED_LENS", "reason": "inner ring"},
        "R4": {"status": "REJECTED_INTERLOPER", "reason": "companion wing"},
        "R5": {"status": "REJECTED_INTERLOPER", "reason": "outer galaxy"},
    }
    specs2 = build_pruned_branch_specs(reg_no_amb, ["R4", "R5", "R6", "R7"])
    assert len(specs2) == 1
    assert specs2[0][0] == "strict_lens_alt"
    assert set(specs2[0][2]) == {"R4", "R5"}

