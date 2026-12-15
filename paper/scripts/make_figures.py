"""Generate publication-grade AAS (ApJ/ApJS) figures for the SL-Agent paper (final system only).

Produces both vector/high-res PDF (embedded by LaTeX) and 300 DPI PNG (for visual QA):
  1. paper/figures/fig1_gallery.pdf / .png
  2. paper/figures/fig2_slgraph_walkthrough.pdf / .png
  3. paper/figures/fig3_ablation_and_audit.pdf / .png
  4. paper/figures/fig4_ml_vs_rule_grading.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


from sl_vision.paths import DEFAULT_PNG_TRAIN_DIR, REPO_ROOT

REPO = REPO_ROOT
V5_DIR = REPO / "outputs" / "full_train_zenodo_v12_rule_v5"
BENCH_JSON = REPO / "outputs" / "v5_ml_grading_benchmark.json"
FIG_DIR = REPO / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def extract_5_panels(png_path: Path) -> list[np.ndarray]:
    """Auto-detect and crop the 5 square diagnostic image panels cleanly from a render.py strip."""
    im = np.array(Image.open(png_path).convert("RGB"))
    bg = im[0, 0].astype(int)
    diff = np.abs(im.astype(int) - bg).sum(axis=2) > 25
    row_has = diff.mean(axis=1) > 0.35
    col_has = diff.mean(axis=0) > 0.35
    ys = np.where(row_has)[0]
    y0, y1 = int(ys[0]) + 1, int(ys[-1])
    xs = np.where(col_has)[0]
    splits = np.where(np.diff(xs) > 5)[0]
    x_segs = [s for s in np.split(xs, splits + 1) if len(s) > 100]
    panels = []
    for s in x_segs[:5]:
        x0, x1 = int(s[0]) + 1, int(s[-1])
        panels.append(im[y0:y1, x0:x1])
    return panels


def make_fig1_gallery() -> None:
    """Figure 1: 5-row x 5-column representative Euclid Q1 outlining gallery."""
    cases = [
        ("A_102158891_2700857611652676803", "(a) Quad Lens\n102158891 (Grade A)\nmain | 9.0/10"),
        ("A_102020061_NEG612388468493726389", "(b) Einstein Ring\n102020061 (Grade A)\nmain | 7.6/10"),
        ("A_102046761_NEG531782867262094267", "(c) Giant Curved Arc\n102046761 (Grade A)\nmain | 8.7/10"),
        ("A_102158589_2738592709648339236", "(d) NIR Chip-Gap\n102158589 (Grade A)\nstrict_lens_alt | 7.3"),
        ("A_102157954_2679576312639125362", "(e) Edge-On + Gate 3b\n102157954 (Grade A)\nsplit_and_vet | 8.5"),
    ]
    col_titles = [
        "(1) VIS Raw + FG",
        "(2) MGE Residual",
        "(3) Blue Excess (VIS−NISP)",
        "(4) Euclid RGB",
        "(5) Final Outlines",
    ]

    fig, axes = plt.subplots(
        len(cases), 5, figsize=(11.2, 10.2), dpi=300,
        gridspec_kw={"wspace": 0.04, "hspace": 0.06},
    )
    fig.patch.set_facecolor("white")

    for r_idx, (key, row_label) in enumerate(cases):
        panels = extract_5_panels(V5_DIR / key / "final_outline.png")
        for c_idx in range(5):
            ax = axes[r_idx, c_idx]
            ax.imshow(panels[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.7)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.8, fontweight="bold", pad=6, color="#0f172a")
            if c_idx == 0:
                ax.set_ylabel(
                    row_label, fontsize=8.4, fontweight="bold", color="#1e293b",
                    rotation=0, labelpad=6, ha="right", va="center",
                )

    fig.subplots_adjust(left=0.175, right=0.99, top=0.955, bottom=0.015)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_gallery.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig1_gallery.pdf/.png")


def _draw_box(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    title: str, subtitle: str, fc: str, ec: str, lw: float = 1.4,
    title_color: str = "#0f172a", sub_color: str = "#334155",
) -> None:
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
            fontsize=7.4, color=sub_color, zorder=4)


def _draw_arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#475569", lw: float = 1.3) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=color, linewidth=lw, zorder=2))


def make_fig2_slgraph_walkthrough() -> None:
    """Figure 2: SL-Graph Lite schematic + real complete Einstein-ring rescue (A_102020538_NEG631689440492354239) with both official Euclid RGBs."""
    sid = "102020538_NEG631689440492354239"
    sample_dir = V5_DIR / f"A_{sid}"
    p_main = extract_5_panels(sample_dir / "iter_3.png")
    p_strict = extract_5_panels(sample_dir / "branch_strict_lens_alt.png")

    rgb_dir = DEFAULT_PNG_TRAIN_DIR
    rgb0 = np.array(Image.open(rgb_dir / f"{sid}_rgb_0.png").convert("RGB"))[80:220, 80:220]
    rgb1 = np.array(Image.open(rgb_dir / f"{sid}_rgb_1.png").convert("RGB"))[80:220, 80:220]

    fig = plt.figure(figsize=(11.2, 7.6), dpi=300)
    fig.patch.set_facecolor("white")

    ax_top = fig.add_axes([0.02, 0.55, 0.96, 0.42])
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    ax_top.text(
        0.5, 0.955,
        f"SL-Graph Lite Execution on Euclid Q1 System {sid} (Grade A Einstein Ring)",
        ha="center", va="center", fontsize=10.4, fontweight="bold", color="#0f172a",
    )

    _draw_box(ax_top, 0.012, 0.42, 0.140, 0.36, "Root Snapshot (N0)", "Stage 0 FG + MGE\n1 det | Overall 4.3", "#f1f5f9", "#64748b")
    _draw_arrow(ax_top, (0.157, 0.60), (0.193, 0.60))
    _draw_box(ax_top, 0.198, 0.42, 0.168, 0.36, "Main Converged (N3)", "Iter 1–3 Actor Loop\n6 dets: R3,R4,R10 + R7–R9\nOverall 6.6 | FP 5.0", "#eff6ff", "#3b82f6")

    _draw_arrow(ax_top, (0.371, 0.60), (0.405, 0.60))
    reg_box = FancyBboxPatch(
        (0.410, 0.23), 0.240, 0.63, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.6, zorder=3,
    )
    ax_top.add_patch(reg_box)
    ax_top.text(0.530, 0.795, "Gate 3: Flat $O(k)$ Vetting", ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#92400e", zorder=4)
    ax_top.text(0.530, 0.700, "(1 VLM pass avoids $2^6 = 64$ trees)", ha="center", va="center",
                fontsize=7.2, style="italic", color="#78350f", zorder=4)
    for i, (rids, st, col) in enumerate([
        ("R3, R4, R10", "CONFIRMED_LENS\n(360° ring, tang 0.94–0.99)", "#15803d"),
        ("R7, R8, R9", "REJECTED_INTERLOPER\n(5.3–7.0 $R_E$ field galaxies)", "#b91c1c"),
    ]):
        yy = 0.54 - i * 0.20
        ax_top.text(0.422, yy, f"{rids}:", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#0f172a", zorder=4)
        ax_top.text(0.498, yy, st, ha="left", va="center", fontsize=6.9, fontweight="bold", color=col, zorder=4)

    # Fork arrow to N4 (strict_lens_alt) + direct comparison arrow from N3
    _draw_arrow(ax_top, (0.655, 0.60), (0.694, 0.60), color="#15803d", lw=1.7)
    _draw_box(
        ax_top, 0.700, 0.40, 0.145, 0.40,
        "N4: strict_lens_alt", "Drop R7, R8, R9\n3 dets (R3, R4, R10)\nFP 8.7 (+3.7)\nOverall 8.0 (+1.4)",
        "#ecfdf5", "#16a34a", lw=2.0, title_color="#14532d",
    )

    _draw_arrow(ax_top, (0.850, 0.60), (0.876, 0.60), color="#15803d", lw=1.7)
    _draw_box(
        ax_top, 0.880, 0.34, 0.104, 0.48,
        "Cross-Branch\nAdjudicator", "Compares\nN3 vs. N4\nside-by-side\n\nWINNER: N4",
        "#dcfce7", "#15803d", lw=2.0, title_color="#14532d", sub_color="#166534",
    )

    ax_top.plot([0.01, 0.99], [0.06, 0.06], color="#cbd5e1", lw=1.0, ls="--")
    ax_top.text(0.5, 0.015, "Official Euclid RGB Context & Side-by-Side Branch Outlines (14″ × 14″ Matched Field of View)",
                ha="center", va="center", fontsize=8.8, fontweight="bold", color="#334155")

    bottom_specs = [
        (rgb0, "(a) Official Euclid RGB (0)", "High-contrast VIS+NISP stretch\nComplete ring & outer SW galaxies", "#64748b", 1.2, "#1e293b"),
        (rgb1, "(b) Official Euclid RGB (1)", "Soft dynamic-range stretch\nGolden FG core & crisp ring", "#64748b", 1.2, "#1e293b"),
        (p_main[4], "(c) N3: main (Pruned)", "6 dets | FP = 5.0 | Overall = 6.6\nRetains distant FPs R7, R8, R9", "#d97706", 1.6, "#92400e"),
        (p_strict[4], "(d) N4: strict_lens_alt [WINNER]", "3 dets (R3,R4,R10) | FP = 8.7 | 8.0\nComplete 360° ring, zero FPs (PASS)", "#16a34a", 2.6, "#15803d"),
    ]
    w_img, gap, x_start = 0.215, 0.025, 0.035
    for idx, (img, title, cap, ec, lw, tcol) in enumerate(bottom_specs):
        ax_im = fig.add_axes([x_start + idx * (w_img + gap), 0.11, w_img, 0.37])
        ax_im.imshow(img)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        ax_im.set_title(title, fontsize=8.8, fontweight="bold", color=tcol, pad=5)
        ax_im.set_xlabel(cap, fontsize=7.6, color="#334155", labelpad=5)
        for sp in ax_im.spines.values():
            sp.set_edgecolor(ec)
            sp.set_linewidth(lw)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_slgraph_walkthrough.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig2_slgraph_walkthrough.pdf/.png")


def make_fig3_ablation_and_audit() -> None:
    """Figure 3 (v5-only): (a) Single-Path vs SL-Graph Lite ablation, (b) 100% Visual Audit by Grade, (c) Branch wins."""
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    ab_te = bench["v5_internal_ablation"]["test"]
    ab_tr = bench["v5_internal_ablation"]["train"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), dpi=300, gridspec_kw={"wspace": 0.30})
    fig.patch.set_facecolor("white")

    # Panel (a): Within-system ablation (Single-Path main vs Full SL-Graph Lite)
    ax = axes[0]
    keys = ["foreground_score", "false_positive_score", "boundary_and_label_score", "arc_recall_score", "overall_score"]
    labels = ["Fore-\nground", "FP\nControl", "Boundary\n/ Label", "Arc\nRecall", "Overall"]
    te_main = [ab_te[k]["main_only"] for k in keys]
    te_slg = [ab_te[k]["sl_graph_lite"] for k in keys]
    tr_main = [ab_tr[k]["main_only"] for k in keys]
    tr_slg = [ab_tr[k]["sl_graph_lite"] for k in keys]

    x = np.arange(len(labels))
    w = 0.20
    ax.bar(x - 1.5 * w, te_main, w, label="Test: main only", color="#93c5fd", edgecolor="#1d4ed8", lw=0.6)
    ax.bar(x - 0.5 * w, te_slg, w, label="Test: SL-Graph Lite", color="#2563eb", edgecolor="#1e3a8a", lw=0.6)
    ax.bar(x + 0.5 * w, tr_main, w, label="Train: main only", color="#fed7aa", edgecolor="#c2410c", lw=0.6)
    ax.bar(x + 1.5 * w, tr_slg, w, label="Train: SL-Graph Lite", color="#ea580c", edgecolor="#7c2d12", lw=0.6)

    ax.annotate("+0.47\n(+0.54)", xy=(1 - 0.5 * w, 8.08), xytext=(1 + 0.2 * w, 8.62),
                ha="center", fontsize=7.5, fontweight="bold", color="#15803d",
                arrowprops=dict(arrowstyle="->", color="#15803d", lw=0.9))
    ax.annotate("-0.19", xy=(3 - 0.5 * w, 7.03), xytext=(3 - 0.1 * w, 7.82),
                ha="center", fontsize=7.6, fontweight="bold", color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(6.0, 9.6)
    ax.set_ylabel("Mean Evaluator Score (0–10)")
    ax.set_title("(a) Single-Path vs. SL-Graph Lite", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=1, loc="upper right", frameon=True, fontsize=6.9, handlelength=1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): 100% Train Visual Audit breakdown by True Grade (A / B / C / All)
    ax = axes[1]
    grades = ["Grade A\n(178)", "Grade B\n(173)", "Grade C\n(17)", "All Train\n(368)"]
    pass_p = np.array([62.4, 68.8, 70.6, 65.8])
    minor_p = np.array([20.8, 15.0, 17.6, 17.9])
    major_p = np.array([16.9, 16.2, 11.8, 16.3])
    xb = np.arange(len(grades))
    bw = 0.54

    ax.bar(xb, pass_p, bw, label="PASS", color="#16a34a", edgecolor="white", lw=0.8)
    ax.bar(xb, minor_p, bw, bottom=pass_p, label="MINOR_ISSUE", color="#f59e0b", edgecolor="white", lw=0.8)
    ax.bar(xb, major_p, bw, bottom=pass_p + minor_p, label="MAJOR_DEFECT", color="#dc2626", edgecolor="white", lw=0.8)

    for i in range(len(grades)):
        ax.text(xb[i], pass_p[i] / 2, f"{pass_p[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.8)
        ax.text(xb[i], pass_p[i] + minor_p[i] / 2, f"{minor_p[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.3)
        ax.text(xb[i], pass_p[i] + minor_p[i] + major_p[i] / 2, f"{major_p[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.3)

    ax.set_xticks(xb)
    ax.set_xticklabels(grades, fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Fraction of Audited Cutouts (%)")
    ax.set_title("(b) 100% Visual Audit by Grade (N=368)", fontweight="bold", pad=8)
    ax.legend(ncol=3, loc="upper center", frameon=False, fontsize=6.9, handlelength=1.0, columnspacing=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): SL-Graph Lite Non-Main Branch Construction & Win Counts
    ax = axes[2]
    b_names = ["strict_lens", "split_&_vet", "inclusive", "fg_centered", "mge_multi"]
    built = np.array([184, 68, 49, 11, 9])
    won = np.array([118, 11, 22, 2, 3])
    yb = np.arange(len(b_names))

    ax.barh(yb, built, height=0.58, color="#e2e8f0", edgecolor="#64748b", lw=0.7, label="Built")
    ax.barh(yb, won, height=0.58, color="#0d9488", edgecolor="#115e59", lw=0.7, label="Won Adjudication")
    for i in range(len(b_names)):
        pct = won[i] / built[i] * 100.0
        ax.text(built[i] + 4, yb[i], f"{won[i]}/{built[i]} ({pct:.0f}%)", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0f172a")

    ax.set_yticks(yb)
    ax.set_yticklabels(b_names, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 278)
    ax.set_xlabel("Train Systems (N = 369 trees)")
    ax.set_title("(c) Non-Main Branch Wins (42.8% total)", fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.17)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_ablation_and_audit.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig3_ablation_and_audit.pdf/.png")


def make_fig4_ml_vs_rule_grading() -> None:
    """Figure 4: Zero-Training 4-Gate Rules vs. Supervised ML Graders on Frozen Test + Top Physical Features."""
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    models = bench["models"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.15), dpi=300, gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.34})
    fig.patch.set_facecolor("white")

    # Panel (a): Frozen Test (N=92) metric comparison
    ax = axes[0]
    order = [
        ("ZeroTrain_4Gate_Rules", "Zero-Train\n4-Gate Rules"),
        ("LogReg_3Class_PhysOnly", "LogReg\n(PhysOnly)"),
        ("EBM_Glassbox_PhysOnly", "EBM Glassbox\n(PhysOnly)"),
        ("RandomForest_3Class_PhysOnly", "RandomForest\n(PhysOnly)"),
        ("CatBoost_3Class_PhysOnly", "CatBoost\n(PhysOnly)"),
        ("CatBoost_3Class_PhysPlusEval", "CatBoost\n(Phys+Eval)"),
    ]
    acc = [models[k]["test"]["accuracy"] * 100.0 for k, _ in order]
    auc = [models[k]["test"]["roc_auc_A_vs_BC"] * 100.0 for k, _ in order]
    bf1 = [models[k]["test"]["f1"]["B"] * 100.0 for k, _ in order]
    x = np.arange(len(order))
    w = 0.25

    b1 = ax.bar(x - w, acc, w, label="3-Class Accuracy (%)", color="#2563eb", edgecolor="#1e3a8a", lw=0.6)
    b2 = ax.bar(x, auc, w, label="ROC-AUC A vs. B/C (%)", color="#0d9488", edgecolor="#115e59", lw=0.6)
    b3 = ax.bar(x + w, bf1, w, label="Grade B F1 (%)", color="#f59e0b", edgecolor="#92400e", lw=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1e293b")

    ax.axhline(acc[0], color="#2563eb", ls="--", lw=0.8, alpha=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax.set_ylim(25, 74)
    ax.set_ylabel("Frozen Test Performance (%)  [N = 92]")
    ax.set_title("(a) Zero-Training Rules vs. ML Graders on Physical Features", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=3, loc="upper center", frameon=True, fontsize=7.2, handlelength=1.1, columnspacing=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Top 10 Physical Feature Importances (CatBoost ScoreReg PhysOnly)
    ax = axes[1]
    top_feats = models["CatBoost_ScoreReg_PhysOnly"]["top_features"][:10]
    pretty = {
        "total_angular_span_deg": "Total Arc Angular Span",
        "predicted_counter_bex_snr": "Pred. Counter-Img Blue-Excess S/N",
        "fg_core_res_snr": "FG Core MGE Residual S/N",
        "predicted_counter_vis_snr": "Pred. Counter-Img VIS S/N",
        "fg_y_minus_h": r"FG Color ($Y_{\rm E} - H_{\rm E}$)",
        "best_arc_offset_ratio": "Arc-Center Offset Ratio",
        "fg_vis_minus_h": r"FG Color ($I_{\rm E} - H_{\rm E}$)",
        "fg_vis_minus_j": r"FG Color ($I_{\rm E} - J_{\rm E}$)",
        "scorecard_total": "Physical Scorecard Total",
        "radial_sharpness_grad_p90": "Arc Radial Sharpness (p90)",
    }
    f_names = [pretty.get(k, k) for k, _ in top_feats]
    f_vals = [v for _, v in top_feats]
    yf = np.arange(len(f_names))
    colors = ["#0284c7" if i < 4 else "#64748b" for i in range(len(f_names))]

    ax.barh(yf, f_vals, height=0.62, color=colors, edgecolor="#0f172a", lw=0.5)
    for i, v in enumerate(f_vals):
        ax.text(v + 0.15, yf[i], f"{v:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#0f172a")

    ax.set_yticks(yf)
    ax.set_yticklabels(f_names, fontsize=7.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 9.8)
    ax.set_xlabel("CatBoost Feature Importance (%) [PhysOnly]")
    ax.set_title("(b) Top Predictive Physical Features (Zero-Leakage)", fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.16)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_ml_vs_rule_grading.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig4_ml_vs_rule_grading.pdf/.png")


def make_fig5_failure_modes() -> None:
    """Figure 5: Representative failure-mode gallery (2 rows x 4 columns: Euclid RGB vs. Final Outlines)."""
    cases = [
        (
            "B_102021493_NEG583380599480841946",
            "(a) Strict Over-Pruning",
            "102021493 (Grade B)\nstrict_lens_alt prunes SE arc",
            "#dc2626",
        ),
        (
            "A_102042913_NEG515847139291141021",
            "(b) Stage 0 FG Off-Center",
            "102042913 (Grade A)\nFG locks on blue arc, not red core",
            "#d97706",
        ),
        (
            "A_102157954_2678629431639725549",
            "(c) Star Diffraction Spike",
            "102157954 (Grade A)\nNW star spike outlined as arcs",
            "#7c3aed",
        ),
        (
            "B_102021010_NEG581199679484613010",
            "(d) Arc–Companion Bridge",
            "102021010 (Grade B)\nS arc merged with companion",
            "#0284c7",
        ),
    ]

    fig, axes = plt.subplots(
        2, 4, figsize=(11.2, 5.7), dpi=300,
        gridspec_kw={"wspace": 0.06, "hspace": 0.08},
    )
    fig.patch.set_facecolor("white")

    for c_idx, (key, title, cap, ec) in enumerate(cases):
        panels = extract_5_panels(V5_DIR / key / "final_outline.png")
        # Row 0: Euclid RGB context (panel index 3)
        ax_top = axes[0, c_idx]
        ax_top.imshow(panels[3])
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_top.set_title(title, fontsize=9.4, fontweight="bold", color="#0f172a", pad=6)
        for sp in ax_top.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.9)

        # Row 1: Final Outlines (panel index 4)
        ax_bot = axes[1, c_idx]
        ax_bot.imshow(panels[4])
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        ax_bot.set_xlabel(cap, fontsize=8.0, color="#334155", labelpad=5)
        for sp in ax_bot.spines.values():
            sp.set_edgecolor(ec)
            sp.set_linewidth(1.8)

    axes[0, 0].set_ylabel("Euclid RGB\nContext", fontsize=9.0, fontweight="bold", color="#1e293b", labelpad=6)
    axes[1, 0].set_ylabel("Final Outlines\n(Failure Mode)", fontsize=9.0, fontweight="bold", color="#991b1b", labelpad=6)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.10)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_failure_modes.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig5_failure_modes.pdf/.png")


if __name__ == "__main__":
    make_fig1_gallery()
    make_fig2_slgraph_walkthrough()
    make_fig3_ablation_and_audit()
    make_fig4_ml_vs_rule_grading()
    make_fig5_failure_modes()
