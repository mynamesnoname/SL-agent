"""Unit tests for PSF-convolved MGE foreground subtraction, centroid refinement, and dipole veto."""
from __future__ import annotations

import numpy as np

from sl_vision.color_photometry import PSFColorWorkbench
from sl_vision.grader import score_physics_rule_grade
from sl_vision.lens_hypothesis import evaluate_lens_hypothesis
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


def test_mge_color_workbench_no_fake_blue_blob_for_red_companion():
    """Regression test (102019125): a near-core companion with the SAME red color as the FG
    must cancel cleanly in RingFinder Blue-Excess Color Map even when use_mge_foreground=True!"""
    rng = np.random.default_rng(11)
    h, w = 81, 81
    yy, xx = np.mgrid[0:h, 0:w]
    x0, y0 = 40.0, 40.0
    rr = np.hypot(xx - x0, yy - y0)
    # FG + near-core red companion with identical VIS/NIR flux ratio (0.5)
    fg = 70.0 * np.exp(-0.5 * (rr / 2.4) ** 2) + 15.0 * np.exp(-0.5 * (rr / 8.0) ** 2)
    comp = 25.0 * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - (y0 - 7.0)) ** 2) / (1.8 ** 2))
    rms = np.full((h, w), 0.3, dtype=np.float64)
    vis = 0.5 * (fg + comp) + rng.normal(0.0, 0.3, size=(h, w))
    nir = 1.0 * (fg + comp) + rng.normal(0.0, 0.3, size=(h, w))

    mge_v = run_mge_subtraction(vis, rms, psf=None, refine_centroid=True)
    wb_mge = PSFColorWorkbench(
        vis_bgsub=vis, vis_res=mge_v.residual, vis_rms=rms, vis_psf=None,
        nir_bgsub={"NIR_J": nir}, nir_psfs={}, nir_rms={"NIR_J": rms},
        fg_center_xy=(mge_v.x0, mge_v.y0), fg_q=mge_v.q, fg_pa_rad=np.deg2rad(mge_v.pa_deg),
        exclude_mask=np.zeros((h, w), dtype=bool), use_mge_foreground=True,
    )
    comp_zone = np.hypot(xx - x0, yy - (y0 - 7.0)) <= 3.0
    # Red companion must NOT produce a fake blue excess (>3 sigma)
    assert float(np.mean(wb_mge.blue_excess_snr[comp_zone])) < 2.0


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


def test_lens_hypothesis_separates_true_quad_from_random_interloper():
    from types import SimpleNamespace
    h, w = 121, 121
    yy, xx = np.mgrid[0:h, 0:w]
    x0, y0 = 60.0, 60.0
    res = np.zeros((h, w), dtype=np.float64)
    rms = np.full((h, w), 0.2, dtype=np.float64)

    # 3 true co-source SIS/SIE images at r=15 px with matching surface brightness (~5.0)
    coords = [("R1", 60.0, 75.0, 5.0), ("R2", 75.0, 60.0, 4.8), ("R3", 60.0, 45.0, 5.2)]
    # 1 random far-field interloper at r=48 px with completely different SB (~22.0)
    coords.append(("R4_interloper", 18.0, 35.0, 22.0))

    dets = {}
    for rid, cx, cy, amp in coords:
        m = np.hypot(xx - cx, yy - cy) <= 2.2
        res[m] = amp
        dets[rid] = SimpleNamespace(id=rid, kind="arc", mask=m)

    # Pure true system -> STRONG_CO_SOURCE_SYSTEM with tiny SIE scatter
    ok_res = evaluate_lens_hypothesis(
        dets, ["R1", "R2", "R3"], res, rms,
        x0=x0, y0=y0, q_fg=0.95, pa_rad=0.0, fg_reff_px=8.0,
    )
    assert ok_res["hypothesis_verdict"] == "STRONG_CO_SOURCE_SYSTEM"
    assert ok_res["sie_normalized_scatter"] < 0.15
    assert ok_res["outlier_regions"] == []

    # Including the random far-field interloper -> explicitly flags R4_interloper!
    mix_res = evaluate_lens_hypothesis(
        dets, ["R1", "R2", "R3", "R4_interloper"], res, rms,
        x0=x0, y0=y0, q_fg=0.95, pa_rad=0.0, fg_reff_px=8.0,
    )
    assert mix_res["hypothesis_verdict"] in ("MIXED_WITH_INTERLOPER", "LIKELY_RANDOM_INTERLOPERS")
    outlier_ids = [o["id"] for o in mix_res["outlier_regions"]]
    assert "R4_interloper" in outlier_ids


def test_init_seeding_scoped_to_inner_core_when_uncapped():
    """With angular_radius_threshold_arcsec=0 (No R-Cap), iter_0 auto-seeding stays within 3.0\"
    while explicit Agent extract_region remains uncapped for outer 3.5\"-5.0\" group-scale arcs."""
    from pathlib import Path
    from sl_vision.io_utils import LoadedSample
    from sl_vision.tools import LensToolbox

    h, w = 151, 151
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = 75.0, 75.0
    # Smooth FG + one inner arc at r=14 px (1.4") + one outer bright field source at r=44 px (4.4")
    fg = 40.0 * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (5.5 ** 2))
    inner_arc = 12.0 * np.exp(-0.5 * ((xx - cx) ** 2 / 4.0 ** 2 + (yy - (cy + 14.0)) ** 2 / 1.5 ** 2))
    outer_src = 15.0 * np.exp(-0.5 * ((xx - (cx + 44.0)) ** 2 + (yy - cy) ** 2) / (2.5 ** 2))
    img = fg + inner_arc + outer_src
    rms = np.full((h, w), 0.3, dtype=np.float64)
    psf = np.exp(-0.5 * ((np.arange(15) - 7)[:, None] ** 2 + (np.arange(15) - 7)[None, :] ** 2) / 1.1 ** 2)
    psf /= psf.sum()

    sample = LoadedSample(
        sample_id="synth_init_scope",
        category="A",
        sample_dir=Path("."),
        fits_path=Path("synth.fits"),
        rgb_paths={},
        data=img,
        rms=rms,
        psf=psf,
        pixel_scale_arcsec=0.1,
    )
    tb = LensToolbox(sample, angular_radius_threshold_arcsec=0.0, init_seed_max_radius_arcsec=3.0)
    tb.auto_init(use_nn_preselector=False, use_topo_peaks=True, use_color_ellipse=False)

    # All iter_0 auto-seeded detections must stay within 3.0" (30 px)
    assert len(tb.detections) >= 1
    for det in tb.detections.values():
        assert det.metrics["radius_arcsec"] <= 3.1, f"Unexpected outer auto-seed: {det.metrics['radius_arcsec']}"

    # Agent can still explicitly extract the 4.4" outer source without any radius cap
    ext = tb.extract_region(bounds=[112, 68, 126, 82], snr_thresh=2.5, plane="residual", kind="arc")
    assert ext["status"] == "ok"
    outer_id = ext["created"][0]["id"]
    outer_det = tb.detections[outer_id]
    assert outer_det.metrics["radius_arcsec"] >= 4.0
    assert outer_det.metrics["outside_lens_radius_flag"] is False

    # Contours export produces closed native (x, y) pixel trajectories
    contours = tb.export_contours()
    assert contours["coordinate_frame"] == "native_pixel_xy_origin_lower_left"
    assert len(contours["foreground"]["contours_xy"]) >= 1
    det_contours = {d["id"]: d["contours_xy"] for d in contours["detections"]}
    assert outer_id in det_contours and len(det_contours[outer_id]) >= 1
    pts = det_contours[outer_id][0]
    assert len(pts) >= 4 and len(pts[0]) == 2


def test_outer_blue_excess_advisory_and_sample_system_summary(tmp_path):
    """Advisory scan surfaces >=6sigma outer blue-excess knots without auto-outlining,
    and generate_sample_system_summary writes a 4-section Markdown report."""
    from pathlib import Path
    from sl_vision.io_utils import LoadedSample
    from sl_vision.reporter import generate_sample_system_summary
    from sl_vision.tools import LensToolbox

    h, w = 151, 151
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = 75.0, 75.0
    fg = 40.0 * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (5.5 ** 2))
    rms = np.full((h, w), 0.3, dtype=np.float64)
    psf = np.exp(-0.5 * ((np.arange(15) - 7)[:, None] ** 2 + (np.arange(15) - 7)[None, :] ** 2) / 1.1 ** 2)
    psf /= psf.sum()
    sample = LoadedSample(
        sample_id="synth_outer_bex",
        category="A",
        sample_dir=Path("."),
        fits_path=Path("synth.fits"),
        rgb_paths={},
        data=fg,
        rms=rms,
        psf=psf,
        pixel_scale_arcsec=0.1,
    )
    tb = LensToolbox(sample, angular_radius_threshold_arcsec=0.0, init_seed_max_radius_arcsec=3.0)
    tb.auto_init(use_nn_preselector=False, use_topo_peaks=False, use_color_ellipse=False)

    # Inject a synthetic +9.5sigma blue-excess knot at r=42 px (4.2")
    bex = np.zeros((h, w), dtype=np.float64)
    bex[np.hypot(xx - cx, yy - (cy + 42.0)) <= 2.5] = 9.5
    tb.blue_excess_snr = bex
    summ = tb.summary()
    alerts = summ.get("outer_blue_excess_alerts", [])
    assert len(alerts) == 1
    assert 4.0 <= alerts[0]["radius_arcsec"] <= 4.4
    assert alerts[0]["peak_bex_snr"] >= 9.0
    assert len(alerts[0]["suggested_bounds"]) == 4

    out_md = tmp_path / "system_summary.md"
    text, toks = generate_sample_system_summary(
        client=None,
        sample_id="synth_outer_bex",
        best_state=summ,
        grading={"pred_grade": "A", "rule_trace": {"rule_path": "A1_COUNTER_IMAGE_CONFIRMED", "explanation": "ok"}},
        mge_audit={"final_verdict": {"counter_image_verdict": "confirmed", "residual_quality": "clean", "reasoning": "ok"}},
        out_path=out_md,
    )
    assert toks == 0
    assert out_md.exists()
    assert "### 1. 系统总评与分级依据" in text
    assert "### 4. 不确定性与建模建议" in text





