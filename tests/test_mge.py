"""Unit tests for PSF-convolved MGE foreground subtraction, centroid refinement, and dipole veto."""
from __future__ import annotations

import numpy as np

from sl_vision.color_photometry import PSFColorWorkbench
from sl_vision.grader import score_physics_rule_grade
from sl_vision.mge import fit_mge_fixed_geometry, render_mge_diagnostic, run_mge_subtraction


def _make_synthetic_lens(seed: int = 42, include_counter_image: bool = True, q_fg: float = 0.78):
    rng = np.random.default_rng(seed)
    h, w = 101, 101
    yy, xx = np.mgrid[0:h, 0:w]
    x0, y0 = 50.3, 49.7  # sub-pixel true center

    # Foreground: sum of 2 elliptical Gaussians (core + halo)
    dx, dy = xx - x0, yy - y0
    r_ell2 = dx * dx + (dy / q_fg) ** 2
    fg = 80.0 * np.exp(-0.5 * r_ell2 / (2.0 ** 2)) + 15.0 * np.exp(-0.5 * r_ell2 / (8.5 ** 2))

    # Main arc at r=12 px, top (+y)
    rr = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    arc = 6.5 * np.exp(-0.5 * ((rr - 12.0) / 1.3) ** 2) * np.exp(-0.5 * ((ang - np.pi / 2) / 0.35) ** 2)

    # Optional faint inner counter-image at r=6 px, bottom (-y, 180 deg opposite)
    ci = np.zeros_like(fg)
    if include_counter_image:
        ci = 4.5 * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - (y0 - 6.0)) ** 2) / (1.2 ** 2))

    rms = np.full((h, w), 0.35, dtype=np.float64)
    noise = rng.normal(0.0, 0.35, size=(h, w))
    data = fg + arc + ci + noise
    return data, rms, (x0, y0)


def test_mge_recovers_arc_and_counter_image_without_dipole(tmp_path):
    data, rms, (tx, ty) = _make_synthetic_lens(include_counter_image=True)
    res = run_mge_subtraction(data, rms, psf=None, core_radius_px=3.5, refine_centroid=True)
    assert abs(res.x0 - tx) < 0.25
    assert abs(res.y0 - ty) < 0.25
    assert not res.core_dipole_alert
    assert res.arc_integrated_snr > 40.0
    assert res.total_lensed_snr >= res.arc_integrated_snr
    assert res.ci_clean_peak_snr > 6.0
    assert not res.ci_dipole_vetoed
    out = render_mge_diagnostic(data, rms, res, tmp_path / "mge_test.png")
    assert out.exists() and out.stat().st_size > 1000


def test_mge_no_false_counter_image_when_absent():
    data, rms, _ = _make_synthetic_lens(include_counter_image=False)
    res = run_mge_subtraction(data, rms, psf=None, core_radius_px=3.5, refine_centroid=True)
    assert res.arc_integrated_snr > 40.0
    assert res.ci_clean_peak_snr < 4.5


def test_mge_edge_on_mode_handles_thin_disk():
    data, rms, _ = _make_synthetic_lens(include_counter_image=True, q_fg=0.22)
    res = run_mge_subtraction(data, rms, psf=None, fit_mode="edge_on", core_radius_px=3.5, refine_centroid=True)
    assert res.fit_mode == "edge_on"
    assert res.q < 0.35
    assert res.arc_integrated_snr > 35.0


def test_mge_prefers_elongated_tangential_arc_over_bright_round_knot():
    rng = np.random.default_rng(7)
    h, w = 101, 101
    yy, xx = np.mgrid[0:h, 0:w]
    x0, y0 = 50.0, 50.0
    dx, dy = xx - x0, yy - y0
    rr = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    fg = 70.0 * np.exp(-0.5 * (rr / 2.2) ** 2) + 12.0 * np.exp(-0.5 * (rr / 8.0) ** 2)
    # Long tangential arc on top (+90 deg), moderate surface brightness
    arc = 3.2 * np.exp(-0.5 * ((rr - 13.0) / 1.2) ** 2) * np.exp(-0.5 * ((ang - np.pi / 2) / 0.42) ** 2)
    # Bright compact round knot on bottom (-90 deg)
    knot = 11.0 * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - (y0 - 13.0)) ** 2) / (1.3 ** 2))
    rms = np.full((h, w), 0.35, dtype=np.float64)
    data = fg + arc + knot + rng.normal(0.0, 0.35, size=(h, w))

    res = run_mge_subtraction(data, rms, psf=None, refine_centroid=True)
    # Main arc should be the top (+90 deg) elongated tangential arc, NOT the bottom round knot!
    assert abs(res.arc_angle_deg - 90.0) < 25.0
    assert res.ci_clean_peak_snr > 15.0


def test_mge_color_workbench_strips_foreground_radial_color_gradient():
    rng = np.random.default_rng(11)
    h, w = 81, 81
    yy, xx = np.mgrid[0:h, 0:w]
    x0, y0 = 40.0, 40.0
    rr = np.hypot(xx - x0, yy - y0)
    # Foreground with strong radial color gradient: core redder (higher NIR), outer wing bluer (higher VIS)
    vis_fg = 60.0 * np.exp(-0.5 * (rr / 2.2) ** 2) + 22.0 * np.exp(-0.5 * (rr / 7.5) ** 2)
    nir_fg = 90.0 * np.exp(-0.5 * (rr / 2.2) ** 2) + 12.0 * np.exp(-0.5 * (rr / 7.5) ** 2)
    rms = np.full((h, w), 0.3, dtype=np.float64)
    vis = vis_fg + rng.normal(0.0, 0.3, size=(h, w))
    nir = nir_fg + rng.normal(0.0, 0.3, size=(h, w))

    mge_v = run_mge_subtraction(vis, rms, psf=None, refine_centroid=True)
    wb_raw = PSFColorWorkbench(
        vis_bgsub=vis, vis_res=mge_v.residual, vis_rms=rms, vis_psf=None,
        nir_bgsub={"NIR_J": nir}, nir_psfs={}, nir_rms={"NIR_J": rms},
        fg_center_xy=(mge_v.x0, mge_v.y0), fg_q=mge_v.q, fg_pa_rad=np.deg2rad(mge_v.pa_deg),
        exclude_mask=np.zeros((h, w), dtype=bool), use_mge_foreground=False,
    )
    wb_mge = PSFColorWorkbench(
        vis_bgsub=vis, vis_res=mge_v.residual, vis_rms=rms, vis_psf=None,
        nir_bgsub={"NIR_J": nir}, nir_psfs={}, nir_rms={"NIR_J": rms},
        fg_center_xy=(mge_v.x0, mge_v.y0), fg_q=mge_v.q, fg_pa_rad=np.deg2rad(mge_v.pa_deg),
        exclude_mask=np.zeros((h, w), dtype=bool), use_mge_foreground=True,
    )
    # In the foreground halo (4 <= r <= 12 px), MGE color map should dramatically suppress the radial color-gradient bias!
    halo = (rr >= 4.0) & (rr <= 12.0)
    raw_bias = float(np.mean(np.abs(wb_raw.blue_excess_snr[halo])))
    mge_bias = float(np.mean(np.abs(wb_mge.blue_excess_snr[halo])))
    assert mge_bias < raw_bias * 0.25


def test_physics_rule_grader_auditable_gates():
    # 1. Clear Grade A: strong arc + confirmed MGE counter-image + clean geometry/color + no contaminant
    res_a = score_physics_rule_grade(
        {"has_arc_center_on_fg": True, "max_tangential_alignment": 0.85, "annulus_bex_p98_p50": 5.5},
        mge_summary={"arc_integrated_snr": 55.0, "ci_clean_peak_snr": 7.5, "ci_integrated_snr": 18.0, "ci_dipole_vetoed": False},
    )
    assert res_a["rule_grade"] == "A"
    assert res_a["rule_path"] == "A1_COUNTER_IMAGE_CONFIRMED"

    # 2. Capped to Grade B when contaminant guardrail triggers
    res_b_cap = score_physics_rule_grade(
        {"has_arc_center_on_fg": True, "max_tangential_alignment": 0.85, "annulus_bex_p98_p50": 5.5},
        mge_summary={"arc_integrated_snr": 55.0, "ci_clean_peak_snr": 7.5, "ci_integrated_snr": 18.0, "ci_dipole_vetoed": False},
        vlm_audit={"impostor_type": "spiral_arm", "lens_authenticity_score": 2.5},
    )
    assert res_b_cap["rule_grade"] == "B"
    assert res_b_cap["rule_path"] == "B_CAPPED_BY_CONTAMINANT"

    # 3. Grade C when arc S/N < 15 (Paper A low-SNR regime)
    res_c = score_physics_rule_grade(
        {"has_arc_center_on_fg": False, "annulus_bex_p98_p50": 1.0},
        mge_summary={"arc_integrated_snr": 11.2, "ci_clean_peak_snr": 0.0, "ci_integrated_snr": 0.0},
    )
    assert res_c["rule_grade"] == "C"
    assert res_c["rule_path"] == "C_LOW_SNR"


