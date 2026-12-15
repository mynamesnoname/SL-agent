"""Extensible Form 2 (`SL-p3m`) deterministic parallel inspection tools.

Mirrors the high-efficiency 2-turn parallel microscope protocol (`p3m`):
  - Turn 1: Agent inspects `panel_raw2x2` (RGB_0, RGB_1, MGE Residual, Blue Excess)
            and issues a single parallel tool batch to fetch deterministic candidate
            photometry, counter-image predictions, and outlined detections.
  - Turn 2: Tool harness returns the compact structured readout + `panel_outline2x2`
            in one turn; agent outputs per-candidate vetting (`CONFIRMED_LENS` /
            `AMBIGUOUS` / `REJECTED_INTERLOPER`) and final VI / modeling verdict.

This module is intentionally decoupled from training loops so tools and readout
features can be iteratively upgraded based on `val` error analysis without
breaking training code or `SPEC-001` test isolation.
"""
from __future__ import annotations

from typing import Any


def build_p3m_parallel_tool_call(sample_id: str) -> str:
    """Canonical compact Turn-1 parallel tool call emitted by the SL-p3m agent."""
    return (
        "<tool_call>\n"
        f'{{"tool": "sl_p3m_parallel_inspect", "sample_id": "{sample_id}", '
        '"queries": ["candidate_geometry", "counter_image_check", "mge_residual_audit", "outline_overlay"]}}\n'
        "</tool_call>"
    )


def execute_p3m_parallel_inspect(
    physics_features: dict[str, float | None],
    vetting_record: dict[str, Any],
) -> str:
    """Deterministic parallel readout returned by the astronomical tool harness."""
    dets = vetting_record.get("final_detections") or []
    reg = vetting_record.get("candidate_registry") or {}

    det_lines = []
    for d in dets[:8]:
        rid = d.get("id", "R?")
        kind = d.get("kind", "unknown")
        rad = d.get("radius_arcsec")
        px = d.get("pixels")
        rad_s = f"{rad:.2f} arcsec" if isinstance(rad, (int, float)) else "n/a"
        px_s = f"{int(px)} px" if isinstance(px, (int, float)) else "n/a"
        det_lines.append(f"  - {rid}: kind={kind}, radius={rad_s}, area={px_s}")
    if not det_lines:
        det_lines.append("  - none detected")

    # Key high-importance physical metrics (empirically ranked on Train v5 CV)
    key_order = [
        ("total_angular_span_deg", "total_angular_span_deg"),
        ("r_einstein_arcsec", "r_einstein_arcsec"),
        ("best_arc_vis_snr", "best_arc_vis_snr"),
        ("best_arc_blue_excess_snr", "best_arc_blue_excess_snr"),
        ("best_arc_offset_ratio", "best_arc_offset_ratio"),
        ("arc_fg_color_diff_mag", "arc_fg_color_diff_mag"),
        ("predicted_counter_vis_snr", "predicted_counter_vis_snr"),
        ("predicted_counter_bex_snr", "predicted_counter_bex_snr"),
        ("fg_core_res_snr", "fg_core_res_snr"),
        ("fg_y_minus_h", "fg_y_minus_h"),
        ("mge_mge_arc_snr", "mge_arc_snr"),
        ("mge_mge_ci_peak_snr", "mge_ci_peak_snr"),
        ("mge_mge_dipole_score", "mge_dipole_score"),
        ("scorecard_total", "scorecard_total"),
    ]
    phys_parts = []
    for key, label in key_order:
        val = physics_features.get(key)
        if val is not None:
            phys_parts.append(f"{label}={val:.3g}")

    reg_ids = sorted(reg.keys())
    reg_hint = ", ".join(reg_ids) if reg_ids else "none"

    return (
        "<tool_response>\n"
        f"Winning branch: {vetting_record.get('winning_branch', 'main')} "
        f"(branches explored: {vetting_record.get('num_branches', 1)})\n"
        f"Tracked candidates in registry: {reg_hint}\n"
        "Final outlined regions (see attached 2x2 outline panel):\n"
        + "\n".join(det_lines)
        + "\n"
        + "Physics readout: "
        + ("; ".join(phys_parts) if phys_parts else "unavailable")
        + "\n</tool_response>"
    )
