from pathlib import Path
import numpy as np
from sl_vision.io_utils import LoadedSample
from sl_vision.render import render_iteration_panel
from sl_vision.tools import LensToolbox


def _synthetic_lens_sample(tmp_path: Path) -> LoadedSample:
    """Create a synthetic 300x300 cutout with central foreground galaxy + tangential arc + counter-image."""
    h, w = 300, 300
    yy, xx = np.indices((h, w))
    r = np.hypot(xx - 150.0, yy - 150.0)
    theta = np.arctan2(yy - 150.0, xx - 150.0)

    rng = np.random.default_rng(42)
    fg = 40.0 * np.exp(-0.5 * (r / 7.5) ** 2)
    # Tangential arc at r=22, upper side
    arc = 9.0 * np.exp(-0.5 * ((r - 22.0) / 1.5) ** 2) * np.exp(-0.5 * ((theta - 1.5) / 0.45) ** 2)
    # Compact counter-image at r=19, lower side (Einstein-like counterpart)
    cimg = 6.5 * np.exp(-0.5 * ((xx - 150.0) ** 2 + (yy - 131.0) ** 2) / (1.8 ** 2))
    noise = rng.normal(0.0, 0.25, size=(h, w))
    data = fg + arc + cimg + noise
    rms = np.full((h, w), 0.25, dtype=np.float64)

    return LoadedSample(
        sample_id="SYNTH_LENS_01",
        category="A",
        sample_dir=tmp_path,
        fits_path=tmp_path / "synth.fits",
        data=data,
        rms=rms,
        psf=None,
        rgb_paths=[],
    )


def test_toolbox_foreground_arc_and_render(tmp_path: Path):
    sample = _synthetic_lens_sample(tmp_path)
    tb = LensToolbox(sample)
    summary = tb.auto_init()

    # Foreground center should be within 2px of (150, 150)
    fx, fy = summary["foreground"]["center_xy"]
    assert abs(fx - 150.0) < 2.0 and abs(fy - 150.0) < 2.0
    assert len(tb.detections) >= 2

    # Test refit_foreground, add_point_source, relabel, photometry, and rendering
    res = tb.refit_foreground(center_xy=(150.0, 150.0), mask_existing_detections=True)
    assert res["status"] == "ok"

    pt = tb.add_point_source(150.0, 131.0, radius_px=5.0, kind="counter_image")
    assert pt["status"] == "ok"
    new_id = pt["created"]["id"]
    assert tb.relabel_region(new_id, "einstein_cross_component")["status"] == "ok"

    phot = tb.measure_photometry()
    assert phot["status"] == "ok"
    assert new_id in phot["measurements"]

    png = render_iteration_panel(tb, tmp_path / "iter_0.png", iteration=0)
    assert png.exists() and png.stat().st_size > 10_000


def test_arc_center_on_foreground_geometry():
    from sl_vision.arc_geometry import analyze_arc_center

    h, w = 300, 300
    yy, xx = np.indices((h, w))
    fg_center = (150.0, 150.0)
    fg_mask = np.hypot(xx - 150.0, yy - 150.0) <= 9.0

    # True lensed arc centered at foreground (150, 150), radius 24px, spanning 80 deg
    r = np.hypot(xx - 150.0, yy - 150.0)
    theta = np.arctan2(yy - 150.0, xx - 150.0)
    true_arc = (np.abs(r - 24.0) <= 1.5) & (theta >= 0.4) & (theta <= 1.8)
    res_true = analyze_arc_center(true_arc, fg_center, fg_mask)
    assert res_true["arc_fit_status"] == "curved_fit"
    assert res_true["concavity_toward_fg"] is True
    assert res_true["arc_center_on_fg"] is True
    assert res_true["arc_center_offset_from_fg_px"] < 3.0

    # False outward-curving arc centered at (150, 210) curving AWAY from foreground (150, 150)
    r_bad = np.hypot(xx - 150.0, yy - 210.0)
    th_bad = np.arctan2(yy - 210.0, xx - 150.0)
    false_arc = (np.abs(r_bad - 24.0) <= 1.5) & (th_bad >= -2.2) & (th_bad <= -0.9)
    res_false = analyze_arc_center(false_arc, fg_center, fg_mask)
    assert res_false["arc_fit_status"] == "curved_fit"
    assert res_false["concavity_toward_fg"] is False
    assert res_false["arc_center_on_fg"] is False

    # Compact round blob must be classified as too_compact, never a tiny self-centered arc
    blob = np.hypot(xx - 170.0, yy - 150.0) <= 3.5
    res_blob = analyze_arc_center(blob, fg_center, fg_mask)
    assert res_blob["arc_fit_status"] == "too_compact"


def test_nn_preselector_mlp16(tmp_path: Path):
    sample = _synthetic_lens_sample(tmp_path)
    tb = LensToolbox(sample)
    summary = tb.auto_init(use_nn_preselector=True)
    assert tb.nn_preselector_used is True
    assert tb.nn_prob_map is not None
    finite = tb.nn_prob_map[np.isfinite(tb.nn_prob_map)]
    assert finite.size > 0 and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0
    assert len(summary["detections"]) >= 1


def test_ellipse_interloper_flag():
    from sl_vision.arc_geometry import analyze_arc_center, analyze_ellipse_interloper

    h, w = 300, 300
    yy, xx = np.indices((h, w))
    fg_center = (150.0, 150.0)
    fg_mask = np.hypot(xx - 150.0, yy - 150.0) <= 9.0

    # Smooth elliptical companion galaxy at (180, 155), a=7, b=4
    ell_r = np.hypot((xx - 180.0) / 7.0, (yy - 155.0) / 4.0)
    ell_mask = ell_r <= 1.0
    residual = 15.0 * np.exp(-1.5 * ell_r ** 2)
    arc_ell = analyze_arc_center(ell_mask, fg_center, fg_mask)
    res_ell = analyze_ellipse_interloper(ell_mask, residual, fg_mask=fg_mask, arc_center_on_fg=arc_ell["arc_center_on_fg"])
    assert res_ell["ellipse_iou"] >= 0.80
    assert res_ell["solidity"] >= 0.80
    assert res_ell["self_symmetry_180"] >= 0.80
    assert res_ell["interloper_galaxy_flag"] is True

    # Curved gravitational arc centered at foreground (150, 150) should NOT be flagged
    r = np.hypot(xx - 150.0, yy - 150.0)
    theta = np.arctan2(yy - 150.0, xx - 150.0)
    arc_mask = (np.abs(r - 24.0) <= 1.5) & (theta >= 0.3) & (theta <= 1.9)
    arc_res = 10.0 * arc_mask.astype(float)
    arc_g = analyze_arc_center(arc_mask, fg_center, fg_mask)
    res_arc = analyze_ellipse_interloper(arc_mask, arc_res, fg_mask=fg_mask, arc_center_on_fg=arc_g["arc_center_on_fg"])
    assert arc_g["arc_center_on_fg"] is True
    assert res_arc["interloper_galaxy_flag"] is False


def test_topo_peaks_and_multiband_color(tmp_path: Path):
    sample = _synthetic_lens_sample(tmp_path)
    # Add synthetic NIR_H band where foreground is 10x redder than arc
    yy, xx = np.indices((300, 300))
    r = np.hypot(xx - 150.0, yy - 150.0)
    sample.extra_bands["NIR_H"] = 100.0 * np.exp(-0.5 * (r / 7.5) ** 2) + 0.5

    tb = LensToolbox(sample)
    summary = tb.auto_init(use_nn_preselector=True, use_topo_peaks=True)
    assert len(summary["detections"]) >= 2
    # Check FITS VIS/NIR_H color ratio is computed
    assert any(d.get("vis_to_nirh_vs_fg") is not None for d in summary["detections"])
    # Check extract_topo_peaks tool directly on counter-image ROI
    res = tb.extract_topo_peaks(bounds=[135, 118, 165, 144], min_persistence=1.2, foot_snr=1.5, kind="counter_image")
    assert res["status"] == "ok" and len(res["created"]) >= 1


def test_angular_radius_threshold_flag(tmp_path: Path):
    sample = _synthetic_lens_sample(tmp_path)
    sample.pixel_scale_arcsec = 0.10
    # Add a bright unrelated outer galaxy at (195, 150) -> r = 45 px = 4.5" > 3.5"
    yy, xx = np.indices((300, 300))
    sample.data = sample.data + 12.0 * np.exp(-0.5 * ((xx - 195.0) ** 2 + (yy - 150.0) ** 2) / 9.0)

    tb = LensToolbox(sample, angular_radius_threshold_arcsec=3.0)
    tb.auto_init(use_nn_preselector=False, use_topo_peaks=True)
    outer = tb.extract_region(bounds=[185, 140, 205, 160], snr_thresh=2.5, kind="other_lensed_image")
    assert outer["status"] == "ok"
    m_outer = outer["created"][0]["metrics"]
    assert m_outer["radius_arcsec"] > 3.0
    assert m_outer["outside_lens_radius_flag"] is True
    assert m_outer["interloper_galaxy_flag"] is True

    # Inner arc at r ~ 22 px = 2.2" <= 3.0" should NOT trigger outside_lens_radius_flag
    inner_arcs = [d for d in tb.detections.values() if d.metrics["radius_arcsec"] <= 3.0]
    assert len(inner_arcs) >= 1
    assert all(d.metrics["outside_lens_radius_flag"] is False for d in inner_arcs)
    png = render_iteration_panel(tb, tmp_path / "v7_circle.png", iteration=0)
    assert png.exists() and png.stat().st_size > 10_000


def test_tight_core_mask_preserves_inner_arc(tmp_path: Path):
    """Plan A-Tight (r<=0.45\") should punch out central PSF dipole while preserving a tight inner arc at r=0.75\"."""
    sample = _synthetic_lens_sample(tmp_path)
    sample.pixel_scale_arcsec = 0.10
    yy, xx = np.indices((300, 300))
    r = np.hypot(xx - 150.0, yy - 150.0)
    theta = np.arctan2(yy - 150.0, xx - 150.0)
    # Inject a strong central PSF dipole inside r <= 3.5 px AND a tight inner arc at r = 7.5 px (0.75")
    dipole = 15.0 * np.exp(-0.5 * ((xx - 151.8) ** 2 + (yy - 150.0) ** 2) / 1.4)
    inner_arc = (
        9.0
        * np.exp(-0.5 * ((r - 7.5) / 1.1) ** 2)
        * np.exp(-0.5 * ((theta + np.pi / 2.0) / 0.55) ** 2)
    )
    sample.data = sample.data + dipole + inner_arc

    tb = LensToolbox(sample, angular_radius_threshold_arcsec=3.0, core_mask_radius_arcsec=0.45, core_mask_mode="gaussian_3sigma", core_mask_n_sigma=3.0)
    summary = tb.auto_init(use_nn_preselector=False, use_topo_peaks=True)
    core_info = summary["foreground"]["core_mask"]
    assert core_info["mode"] == "gaussian_3sigma"
    assert core_info["n_sigma"] == 3.0
    assert 0.25 <= core_info["semi_major_arcsec"] <= 0.90
    assert int(tb.fg_core_mask.sum()) >= 20
    # No detection peak/mask should intrude into the masked PSF nucleus
    assert all(not bool((d.mask & tb.fg_core_mask).any()) for d in tb.detections.values())
    # Tight inner arc around r ~ 0.75" should survive cleanly
    inner = [d for d in tb.detections.values() if 0.5 <= d.metrics["radius_arcsec"] <= 1.1]
    assert len(inner) >= 1
    png = render_iteration_panel(tb, tmp_path / "planA_tight.png", iteration=0)
    assert png.exists() and png.stat().st_size > 10_000


def test_psf_matched_color_and_yattalens_consistency(tmp_path: Path):
    """RingFinder PSF cross-convolution + YattaLens color consistency should separate blue arcs from FG-colored companions."""
    sample = _synthetic_lens_sample(tmp_path)
    sample.pixel_scale_arcsec = 0.10
    yy, xx = np.indices((300, 300))
    # Add a bright red companion galaxy at (170, 150) (r = 2.0", same color as FG)
    comp = 14.0 * np.exp(-0.5 * ((xx - 170.0) ** 2 + (yy - 150.0) ** 2) / 6.0)
    sample.data = sample.data + comp

    # Build synthetic PSF kernels (VIS narrow sigma=1.0, NIR_H wider sigma=2.2)
    gy, gx = np.mgrid[-7:8, -7:8]
    vis_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (1.0 ** 2))
    nir_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (2.2 ** 2))
    sample.psf = vis_psf / vis_psf.sum()
    sample.extra_psfs["NIR_H"] = nir_psf / nir_psf.sum()
    sample.extra_rms["NIR_H"] = np.full((300, 300), 0.15, dtype=np.float64)

    # In NIR_H: foreground + red companion are bright (same ratio as VIS), while blue arc/counter-image are 5x fainter!
    r = np.hypot(xx - 150.0, yy - 150.0)
    fg_nir = 60.0 * np.exp(-0.5 * (r / 7.5) ** 2)
    comp_nir = comp * 1.0  # same VIS/NIR_H ratio as FG
    sample.extra_bands["NIR_H"] = fg_nir + comp_nir + 0.5

    tb = LensToolbox(sample, angular_radius_threshold_arcsec=3.0, core_mask_mode="gaussian_3sigma")
    summary = tb.auto_init(use_nn_preselector=False, use_topo_peaks=True)
    assert tb.blue_excess_snr is not None
    dets = summary["detections"]
    verdicts = {d["color_verdict"] for d in dets if "color_verdict" in d}
    assert "PRIMARY_ARC" in verdicts
    assert "FG_COLOR_COMP" in verdicts
    # 5-panel render (including RingFinder Blue Excess panel) should succeed
    png = render_iteration_panel(tb, tmp_path / "v9_five_panel.png", iteration=0)
    assert png.exists() and png.stat().st_size > 10_000


def test_color_space_elliptical_trajectory_recovery(tmp_path: Path):
    """Color-space elliptical trajectory search should bridge broken blue arcs and recover missed images."""
    sample = _synthetic_lens_sample(tmp_path)
    sample.pixel_scale_arcsec = 0.10
    yy, xx = np.indices((300, 300))
    r = np.hypot(xx - 150.0, yy - 150.0)
    # Build synthetic PSF kernels and NIR_H where FG is bright/red and lensed arcs are blue
    gy, gx = np.mgrid[-7:8, -7:8]
    vis_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (1.0 ** 2))
    nir_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (2.2 ** 2))
    sample.psf = vis_psf / vis_psf.sum()
    sample.extra_psfs["NIR_H"] = nir_psf / nir_psf.sum()
    sample.extra_rms["NIR_H"] = np.full((300, 300), 0.15, dtype=np.float64)
    sample.extra_bands["NIR_H"] = 60.0 * np.exp(-0.5 * (r / 7.5) ** 2) + 0.5

    tb = LensToolbox(sample, angular_radius_threshold_arcsec=3.0, core_mask_mode="gaussian_3sigma")
    tb.auto_init(use_nn_preselector=False, use_topo_peaks=True, use_color_ellipse=True)
    res = tb.trace_color_ellipse()
    assert res["status"] == "ok"
    assert len(res["trajectories"]) >= 1
    assert len(tb.detections) >= 2


def test_four_band_weighted_blue_excess_outlier_guard(tmp_path: Path):
    """4-band weighted RingFinder map should fuse VIS + NIR_Y/J/H and suppress a single-band NIR artifact."""
    sample = _synthetic_lens_sample(tmp_path)
    sample.pixel_scale_arcsec = 0.10
    yy, xx = np.indices((300, 300))
    r = np.hypot(xx - 150.0, yy - 150.0)
    gy, gx = np.mgrid[-7:8, -7:8]
    vis_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (1.0 ** 2))
    nir_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (2.0 ** 2))
    sample.psf = vis_psf / vis_psf.sum()
    fg_nir = 60.0 * np.exp(-0.5 * (r / 7.5) ** 2) + 0.5
    for b in ("NIR_Y", "NIR_J", "NIR_H"):
        sample.extra_bands[b] = fg_nir.copy()
        sample.extra_psfs[b] = nir_psf / nir_psf.sum()
        sample.extra_rms[b] = np.full((300, 300), 0.15, dtype=np.float64)
    # Inject a huge fake hot-pixel artifact ONLY in NIR_H at (180, 180)
    sample.extra_bands["NIR_H"][180, 180] += 50.0

    tb = LensToolbox(sample, angular_radius_threshold_arcsec=3.0, core_mask_mode="gaussian_3sigma")
    tb.auto_init(use_nn_preselector=False, use_topo_peaks=True)
    assert tb.color_workbench is not None
    assert tb.color_workbench.blue_excess_bands == ["NIR_Y", "NIR_J", "NIR_H"]
    # Single-band NIR_H artifact at (180, 180) should be strongly attenuated in the 4-band weighted map
    h_only_art = abs(float(tb.color_workbench.bands["NIR_H"]["blue_excess_snr"][180, 180]))
    comb_art = abs(float(tb.blue_excess_snr[180, 180]))
    assert comb_art < 0.35 * h_only_art


def test_post_outlining_grading_scorecard(tmp_path: Path):
    """5-dimension physical+PS grading scorecard should score a clear synthetic blue lens higher than an empty field."""
    from sl_vision.grader import compute_grading_features, score_lens_grade

    sample = _synthetic_lens_sample(tmp_path)
    sample.pixel_scale_arcsec = 0.10
    yy, xx = np.indices((300, 300))
    r = np.hypot(xx - 150.0, yy - 150.0)
    gy, gx = np.mgrid[-7:8, -7:8]
    vis_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (1.0 ** 2))
    nir_psf = np.exp(-0.5 * (gx ** 2 + gy ** 2) / (2.0 ** 2))
    sample.psf = vis_psf / vis_psf.sum()
    sample.extra_psfs["NIR_H"] = nir_psf / nir_psf.sum()
    sample.extra_rms["NIR_H"] = np.full((300, 300), 0.15, dtype=np.float64)
    sample.extra_bands["NIR_H"] = 60.0 * np.exp(-0.5 * (r / 7.5) ** 2) + 0.5

    tb = LensToolbox(sample, angular_radius_threshold_arcsec=3.0, core_mask_mode="gaussian_3sigma")
    tb.auto_init(use_nn_preselector=False, use_topo_peaks=True, use_color_ellipse=True)
    feats = compute_grading_features(tb)
    sc = score_lens_grade(feats)
    assert feats["radial_sharpness_grad_p90"] > 0.5
    assert feats["annulus_bex_p98_p50"] > 0.0
    assert sc["scorecard_grade"] in ("A", "B")
    assert sc["scorecard_total"] >= 50.0

    # Clearing all detections should drop the grade to C via counter-evidence penalty
    tb.detections.clear()
    sc_empty = score_lens_grade(compute_grading_features(tb))
    assert sc_empty["scorecard_grade"] == "C"
    assert sc_empty["scorecard_total"] < sc["scorecard_total"]
