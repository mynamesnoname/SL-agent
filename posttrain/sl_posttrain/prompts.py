"""Canonical English astronomy-standard prompts & grounded SFT target synthesis.

Every output follows a clean, human-readable, machine-verifiable schema:
  <analysis>
  - Morphology: ...
  - Residual & Color: ...
  - Physics Grounding: ...
  - Decision: ...
  </analysis>
  <answer>{"label": "...", ...}</answer>

Crucial zero-hallucination rule:
  - In pure-vision modes (`vision_official_rgb`, `vision_raw2x2`), SFT targets NEVER
    cite hidden numerical feature values that were not supplied in the prompt!
  - In physics-augmented and `sl_p3m_2turn` modes, SFT targets cite ONLY verified
    measurements actually present in the prompt/tool readout.
"""
from __future__ import annotations

import json
from typing import Any

from .tools_p3m import build_p3m_parallel_tool_call, execute_p3m_parallel_inspect

TASK_DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "vi_3class": {
        "label_space": ["A", "B", "C"],
        "answer_key": "grade",
        "definition": (
            "Classify this Euclid Q1 strong gravitational lens candidate into its official "
            "Visual Inspection (VI) grade:\n"
            "  - A: Definite/high-confidence strong lens (clear tangential arc(s), Einstein ring, "
            "or symmetric multiple/counter images consistent with the foreground deflector).\n"
            "  - B: Probable/ambiguous strong lens (plausible arc or partial counter-image, but "
            "faint, low contrast, single-sided, or mildly confused with foreground/companion structure).\n"
            "  - C: Unlikely lens / likely contaminant (spiral arm, tidal feature, edge-on disk, "
            "unassociated interloper galaxy, or core residual artifact)."
        ),
    },
    "modeling_4class": {
        "label_space": ["A", "B", "C", "unsuccess"],
        "answer_key": "label",
        "definition": (
            "Classify this Euclid Q1 candidate into one of four modeling-aware classes:\n"
            "  - A: Successfully modeled Grade A strong lens.\n"
            "  - B: Successfully modeled Grade B strong lens.\n"
            "  - C: Successfully modeled Grade C candidate.\n"
            "  - unsuccess: Lens modeling unsuccessful (complex deflector, low-S/N or single faint arc, "
            "strong contaminant/companion interference, or degenerate geometry preventing clean lens fit)."
        ),
    },
    "modeling_binary": {
        "label_space": ["modeled_lens", "unsuccess"],
        "answer_key": "modeling_status",
        "definition": (
            "Determine whether this Euclid Q1 candidate belongs to the cleanly modeled strong-lens "
            "sample or the modeling-unsuccessful sample:\n"
            "  - modeled_lens: Clean lens configuration amenable to parametric lens modeling (real A/B/C modeled set).\n"
            "  - unsuccess: Modeling unsuccessful due to faint/ambiguous lensed signal, complex foreground/disk "
            "residuals, crowded companions, or non-lens morphology."
        ),
    },
    "sl_p3m_2turn": {
        "label_space": ["A", "B", "C"],
        "answer_key": "grade",
        "definition": (
            "Perform 2-turn parallel strong-lens inspection: vet outlined candidate regions against "
            "interlopers/residuals, assess modeling feasibility (`modeled_lens` vs `unsuccess`), "
            "and assign the final Euclid Q1 VI grade (`A`, `B`, or `C`)."
        ),
    },
}

SYSTEM_PROMPT = (
    "You are an expert observational astrophysicist specializing in Euclid strong gravitational lens "
    "visual inspection (VI). Write strictly in clear, concise academic English (no code-switching, "
    "no repetition, no fabricated measurements). Always output exactly two blocks:\n"
    "<analysis>\n"
    "- Morphology: ...\n"
    "- Residual & Color: ...\n"
    "- Physics Grounding: ...\n"
    "- Decision: ...\n"
    "</analysis>\n"
    "<answer>{...valid JSON...}</answer>\n"
    "Keep <analysis> between 65 and 200 words."
)


def _image_layout_note(input_mode: str, include_core_zoom: bool = False) -> str:
    if input_mode == "vision_official_rgb":
        return "Attached images: (1) Euclid VIS+NIR official RGB_0 (high-stretch) and (2) official RGB_1 (core-stretch)."
    if input_mode in ("vision_raw2x2", "vision_plus_physics"):
        extra = " Image 2 is a central ~5.5 arcsec zoom-in of the same four quadrants." if include_core_zoom else ""
        return (
            "Attached image: borderless 2x2 diagnostic composite "
            "[Top-Left: Euclid RGB_0 | Top-Right: Euclid RGB_1 | "
            "Bottom-Left: MGE foreground-subtracted VIS residual | Bottom-Right: VIS-NISP Blue Excess map]."
            + extra
        )
    if input_mode == "vision_outline_plus_physics":
        return (
            "Attached images: (1) raw 2x2 composite [RGB_0 | RGB_1 | MGE Residual | Blue Excess]; "
            "(2) outlined 2x2 composite [VIS Raw | MGE Residual | Blue Excess | Final Outlines with R# labels]."
        )
    if input_mode == "sl_p3m_2turn":
        return (
            "Attached image (Turn 1): borderless 2x2 composite "
            "[Top-Left: RGB_0 | Top-Right: RGB_1 | Bottom-Left: MGE Residual | Bottom-Right: Blue Excess]."
        )
    raise ValueError(f"Unknown input_mode: {input_mode!r}")


def build_user_prompt(
    task: str,
    input_mode: str,
    sample_id: str,
    physics_summary_text: str,
    include_core_zoom: bool = False,
) -> str:
    spec = TASK_DESCRIPTIONS[task]
    layout = _image_layout_note(input_mode, include_core_zoom=include_core_zoom)
    ans_key = spec["answer_key"]
    choices = ", ".join(f'"{c}"' for c in spec["label_space"])

    if task == "sl_p3m_2turn":
        json_schema = (
            '{"grade": "A|B|C", "modeling_status": "modeled_lens|unsuccess", '
            '"vetted_candidates": {"R#": "CONFIRMED_LENS|AMBIGUOUS|REJECTED_INTERLOPER"}, "confidence": 0.0-1.0}'
        )
    else:
        json_schema = f'{{"{ans_key}": {choices}, "confidence": 0.0-1.0}}'

    lines = [
        f"Target: Euclid Q1 candidate `{sample_id}`.",
        layout,
        spec["definition"],
    ]
    if input_mode in ("vision_plus_physics", "vision_outline_plus_physics"):
        lines.append(f"Deterministic astronomical measurements: {physics_summary_text}")
    elif input_mode == "sl_p3m_2turn":
        lines.append(
            "Step 1: Call `sl_p3m_parallel_inspect` to retrieve the outlined regions and physics readout. "
            "Step 2: After receiving `<tool_response>` and the outline image, output `<analysis>` and `<answer>`."
        )
    lines.append(f"Required <answer> JSON schema: {json_schema}")
    return "\n".join(lines)


def _qualitative_morph_phrase(phys: dict[str, float | None], vi_grade: str, modeling_binary: str) -> str:
    span = phys.get("total_angular_span_deg")
    ndet = phys.get("n_detections")
    if span is not None and span >= 120:
        arc_desc = "an extended curved arc or partial-to-complete Einstein ring wrapping around the central deflector"
    elif span is not None and span >= 55:
        arc_desc = "a distinct tangential arc segment concentric with the central foreground galaxy"
    elif ndet is not None and ndet >= 2:
        arc_desc = "multiple compact candidate features distributed around the deflector halo"
    else:
        arc_desc = "a subtle, compact, or single-sided peripheral feature near the foreground galaxy"

    if modeling_binary == "unsuccess":
        return (
            f"The cutout displays {arc_desc}, accompanied by complex foreground structure, "
            "low signal-to-noise contrast, or nearby companion clutter that complicates clean lens modeling."
        )
    if vi_grade == "A":
        return f"The cutout clearly exhibits {arc_desc} with coherent tangential alignment around the central deflector."
    if vi_grade == "B":
        return f"The cutout shows {arc_desc}, though with moderate surface brightness or partial azimuthal coverage."
    return f"The cutout shows {arc_desc} lacking convincing multi-image symmetry or coherent lensing curvature."


def _qualitative_residual_phrase(phys: dict[str, float | None]) -> str:
    bex = phys.get("best_arc_blue_excess_snr")
    dip = phys.get("mge_mge_dipole_score")
    res_part = (
        "The MGE foreground subtraction shows noticeable central dipole residuals near the galaxy core"
        if (dip is not None and dip >= 4.0)
        else "The MGE foreground subtraction leaves a relatively clean central core with localized outer residual emission"
    )
    bex_part = (
        "and a clear blue-excess contrast between the candidate source emission and the redder deflector."
        if (bex is not None and bex >= 4.5)
        else "while the VIS-NISP blue-excess contrast between the candidate feature and foreground remains modest or blended."
    )
    return f"{res_part}, {bex_part}"


def synthesize_grounded_target(
    task: str,
    input_mode: str,
    sample_row: dict[str, Any],
    physics_features: dict[str, float | None],
    vetting_record: dict[str, Any],
) -> str:
    """Synthesize a strictly factual, zero-hallucination English report for Stage 1 SFT."""
    vi_grade = sample_row["vi_grade"]
    m4 = sample_row["modeling_4class"]
    mbin = sample_row["modeling_binary"]
    exp_score = float(sample_row.get("expert_score") or 1.5)
    has_physics = input_mode in ("vision_plus_physics", "vision_outline_plus_physics", "sl_p3m_2turn")

    morph = _qualitative_morph_phrase(physics_features, vi_grade, mbin)
    res_color = _qualitative_residual_phrase(physics_features)

    if has_physics:
        cited = []
        for key, label, unit in (
            ("total_angular_span_deg", "angular span", " deg"),
            ("r_einstein_arcsec", "Einstein radius", " arcsec"),
            ("best_arc_vis_snr", "arc VIS S/N", ""),
            ("predicted_counter_vis_snr", "counter-image VIS S/N", ""),
            ("predicted_counter_bex_snr", "counter-image blue-excess S/N", ""),
            ("fg_core_res_snr", "foreground core residual S/N", ""),
            ("best_arc_offset_ratio", "arc-center offset ratio", ""),
            ("scorecard_total", "deterministic scorecard", ""),
        ):
            val = physics_features.get(key)
            if val is not None:
                cited.append(f"{label}={val:.3g}{unit}")
        physics_line = (
            "Key measured diagnostics support this interpretation: " + ", ".join(cited[:6]) + "."
            if cited
            else "Visual morphology and residual contrast provide the primary evidence where numeric metrics are sparse."
        )
        if input_mode == "sl_p3m_2turn":
            reg = vetting_record.get("candidate_registry") or {}
            if reg:
                reg_str = ", ".join(f"{k}={v.get('status', 'AMBIGUOUS')}" for k, v in sorted(reg.items())[:5])
                physics_line += f" Candidate vetting on branch `{vetting_record.get('winning_branch', 'main')}` assigns {reg_str}."
    else:
        # Pure-vision mode: NEVER cite unprovided numeric measurements!
        physics_line = (
            "Visual cross-check across the multi-stretch RGB, MGE residual, and blue-excess panels "
            "indicates consistent spatial coincidence of the candidate signal relative to the foreground center."
            if (vi_grade == "A" and mbin == "modeled_lens")
            else "Cross-checking RGB color, MGE residual structure, and blue-excess contrast highlights "
            "the balance between plausible lensing curvature and foreground or interloper ambiguity."
        )

    # Calibrated confidence from continuous expert_score (strictly bounded in [0.55, 0.95])
    conf = round(max(0.55, min(0.95, 0.55 + 0.13 * exp_score)), 2)

    if task == "vi_3class":
        decision = (
            f"Taken together, the morphological coherence and multi-band residual contrast align with "
            f"official Euclid visual inspection Grade {vi_grade}."
        )
        answer_obj = {"grade": vi_grade, "confidence": conf}
    elif task == "modeling_4class":
        if m4 == "unsuccess":
            decision = (
                "Because the lensed signal is faint, single-sided, or confounded by foreground/companion complexity, "
                "this system falls into the modeling-unsuccessful (`unsuccess`) class."
            )
            conf = round(max(0.60, min(0.90, 0.92 - 0.10 * exp_score)), 2)
        else:
            decision = (
                f"The clean lensing geometry and multi-band contrast support successful parametric modeling "
                f"as a Grade {m4} lens system."
            )
        answer_obj = {"label": m4, "confidence": conf}
    elif task == "modeling_binary":
        if mbin == "unsuccess":
            decision = (
                "The combination of low-contrast or ambiguous arc features and foreground/environment complexity "
                "places this candidate in the `unsuccess` (modeling-unsuccessful) category."
            )
            conf = round(max(0.60, min(0.90, 0.92 - 0.10 * exp_score)), 2)
        else:
            decision = (
                "The well-defined lensed geometry and clean foreground subtraction indicate that this candidate "
                "belongs to the successfully modeled strong-lens (`modeled_lens`) population."
            )
        answer_obj = {"modeling_status": mbin, "confidence": conf}
    elif task == "sl_p3m_2turn":
        reg = vetting_record.get("candidate_registry") or {}
        vetted = {k: str(v.get("status", "AMBIGUOUS")) for k, v in sorted(reg.items())}
        decision = (
            f"Integrating candidate vetting with the multi-band residual readout yields VI Grade {vi_grade} "
            f"and modeling status `{mbin}`."
        )
        answer_obj = {
            "grade": vi_grade,
            "modeling_status": mbin,
            "vetted_candidates": vetted,
            "confidence": conf,
        }
    else:
        raise ValueError(f"Unknown task: {task!r}")

    return (
        "<analysis>\n"
        f"- Morphology: {morph}\n"
        f"- Residual & Color: {res_color}\n"
        f"- Physics Grounding: {physics_line}\n"
        f"- Decision: {decision}\n"
        "</analysis>\n"
        f"<answer>{json.dumps(answer_obj, ensure_ascii=True)}</answer>"
    )


def build_chat_messages(
    task: str,
    input_mode: str,
    sample_row: dict[str, Any],
    physics_features: dict[str, float | None],
    physics_summary_text: str,
    vetting_record: dict[str, Any],
    include_target: bool = True,
    include_core_zoom: bool = False,
) -> list[dict[str, Any]]:
    """Build standard Qwen-VL chat message list (supporting Form 1 single-turn & Form 2 SL-p3m 2-turn)."""
    user_text = build_user_prompt(
        task=task,
        input_mode=input_mode,
        sample_id=sample_row["sample_id"],
        physics_summary_text=physics_summary_text,
        include_core_zoom=include_core_zoom,
    )

    # Count images attached in Turn 1
    if input_mode == "vision_official_rgb":
        n_t1_imgs = 2
    elif input_mode in ("vision_raw2x2", "vision_plus_physics"):
        n_t1_imgs = 2 if include_core_zoom else 1
    elif input_mode == "vision_outline_plus_physics":
        n_t1_imgs = 2
    elif input_mode == "sl_p3m_2turn":
        n_t1_imgs = 1
    else:
        raise ValueError(f"Unsupported input_mode: {input_mode!r}")

    t1_content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_t1_imgs)]
    t1_content.append({"type": "text", "text": user_text})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": t1_content},
    ]

    if input_mode == "sl_p3m_2turn":
        tool_call = build_p3m_parallel_tool_call(sample_row["sample_id"])
        tool_resp = execute_p3m_parallel_inspect(physics_features, vetting_record)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": tool_call}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image"},  # Turn-2 outline 2x2 image
                    {"type": "text", "text": tool_resp},
                ],
            }
        )

    if include_target:
        target_text = synthesize_grounded_target(
            task=task,
            input_mode=input_mode,
            sample_row=sample_row,
            physics_features=physics_features,
            vetting_record=vetting_record,
        )
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})

    return messages
