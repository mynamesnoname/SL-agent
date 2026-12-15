"""SOTA Verifiable Rewards & 4-Layer Output Distribution / Readability Guardrails.

Combines:
  1. Primary Accuracy Reward (`r_acc`): Exact match on target label.
  2. Smooth Ordinal Calibration & Severe-Flip Guard (`r_ordinal`, `r_severe_flip`):
     Prevents catastrophic A <-> C inversions while keeping Accuracy primary.
  3. Form-2 Candidate Vetting Reward (`r_vetting`): Verifies candidate IDs & statuses
     against the `SL-Graph Lite` candidate registry without fabricating R# labels.
  4. Strict Format Gate (`r_format`): Requires `<analysis>...</analysis>` + valid
     `<answer>{...}</answer>` JSON matching the task label space.
  5. Monolingual English Consistency (`r_lang`, DeepSeek-R1 style): Enforces
     >= 98% ASCII ratio and zero CJK / code-switching leakage.
  6. Anti-Repetition Penalty (`r_norepeat`): Penalizes 4-gram repetition loops.
  7. Soft Length Window (`r_length`, DAPO Soft Overlong + anti-shorthand guard):
     Rewards concise human-readable reports in [target_min_words, target_max_words].
"""
from __future__ import annotations

from collections import Counter
import json
import re
from typing import Any

from .config import OutputConstraintsCfg
from .prompts import TASK_DESCRIPTIONS

_ANALYSIS_RE = re.compile(r"<analysis>(.*?)</analysis>", re.S | re.I)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9_.\-/]+")

_GRADE_TO_ORD = {"C": 0.0, "B": 1.0, "A": 2.0}


def parse_structured_output(text: str) -> dict[str, Any]:
    """Parse `<analysis>` and `<answer>` blocks deterministically."""
    raw = text or ""
    m_ana = _ANALYSIS_RE.search(raw)
    m_ans = _ANSWER_RE.search(raw)

    analysis_text = m_ana.group(1).strip() if m_ana else ""
    answer_raw = m_ans.group(1).strip() if m_ans else ""
    answer_obj: dict[str, Any] | None = None

    if answer_raw:
        # Strip optional markdown code fences inside <answer>
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer_raw.strip(), flags=re.S)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                answer_obj = parsed
        except Exception:
            answer_obj = None

    low_ana = analysis_text.lower()
    section_hits = sum(
        1
        for kw in ("morphology", "residual", "physics", "decision")
        if kw in low_ana
    )
    return {
        "has_analysis": bool(m_ana and analysis_text),
        "has_answer": bool(m_ans and answer_obj is not None),
        "analysis_text": analysis_text,
        "answer_obj": answer_obj,
        "section_hits": section_hits,
    }


def compute_readability_metrics(
    analysis_text: str,
    constraints: OutputConstraintsCfg,
) -> dict[str, Any]:
    """Deterministic readability, language-purity, repetition, and length audit."""
    words = _WORD_RE.findall(analysis_text)
    n_words = len(words)
    non_ws = [ch for ch in analysis_text if not ch.isspace()]
    n_chars = max(len(non_ws), 1)
    ascii_chars = sum(1 for ch in non_ws if ord(ch) < 128)
    ascii_ratio = ascii_chars / n_chars if non_ws else 0.0
    cjk_count = len(_CJK_RE.findall(analysis_text))

    # 4-gram repetition ratio
    low_words = [w.lower() for w in words]
    if len(low_words) >= 8:
        ngrams = [tuple(low_words[i : i + 4]) for i in range(len(low_words) - 3)]
        counts = Counter(ngrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        repeat_ratio = repeated / max(len(ngrams), 1)
    else:
        repeat_ratio = 0.0

    english_ok = (ascii_ratio >= constraints.min_ascii_ratio) and (cjk_count == 0) and (n_words >= 15)
    no_repeat_ok = repeat_ratio <= constraints.max_4gram_repeat_ratio

    # Soft length reward (DAPO soft overlong + anti-shorthand guard)
    if constraints.target_min_words <= n_words <= constraints.target_max_words:
        r_length = 0.10
    elif n_words < constraints.min_words:
        # Anti-shorthand penalty
        frac = max(0.0, (constraints.min_words - n_words) / max(constraints.min_words, 1))
        r_length = -0.25 * frac
    elif n_words < constraints.target_min_words:
        r_length = 0.03
    elif n_words <= constraints.hard_max_words:
        frac = (n_words - constraints.target_max_words) / max(
            constraints.hard_max_words - constraints.target_max_words, 1
        )
        r_length = 0.05 * (1.0 - frac)
    else:
        over = min(1.0, (n_words - constraints.hard_max_words) / 120.0)
        r_length = -0.25 * over

    return {
        "n_words": n_words,
        "ascii_ratio": round(ascii_ratio, 4),
        "cjk_count": cjk_count,
        "repeat_4gram_ratio": round(repeat_ratio, 4),
        "english_ok": english_ok,
        "no_repeat_ok": no_repeat_ok,
        "r_length": round(r_length, 4),
    }


def _extract_pred_label(answer_obj: dict[str, Any] | None, task: str) -> str | None:
    if not answer_obj:
        return None
    spec = TASK_DESCRIPTIONS[task]
    key = spec["answer_key"]
    valid = set(spec["label_space"])
    for cand_key in (key, "label", "grade", "modeling_status"):
        val = answer_obj.get(cand_key)
        if isinstance(val, str):
            norm = val.strip()
            if norm in valid:
                return norm
            if norm.upper() in valid:
                return norm.upper()
            if norm.lower() in valid:
                return norm.lower()
    return None


def compute_verifiable_reward(
    completion: str,
    task: str,
    gt_label: str,
    expert_score: float,
    constraints: OutputConstraintsCfg,
    modeling_binary: str | None = None,
    gt_vetting: dict[str, str] | None = None,
    known_candidate_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compute composite verifiable reward for Dr.GRPO + DAPO training."""
    parsed = parse_structured_output(completion)
    read = compute_readability_metrics(parsed["analysis_text"], constraints)
    ans = parsed["answer_obj"]
    pred_label = _extract_pred_label(ans, task)

    pred_conf = None
    if ans and isinstance(ans.get("confidence"), (int, float)):
        c = float(ans["confidence"])
        if 0.0 <= c <= 1.0:
            pred_conf = c

    # 1. Strict Format Gate
    format_ok = bool(parsed["has_analysis"] and parsed["has_answer"] and pred_label is not None)
    if format_ok:
        r_format = 0.15 + 0.025 * min(parsed["section_hits"], 4)  # up to +0.25
    elif parsed["has_answer"] and pred_label is not None:
        r_format = -0.10
    else:
        r_format = -0.50

    # 2. Primary Exact Accuracy Reward
    r_acc = 1.0 if (pred_label is not None and pred_label == gt_label) else 0.0

    # 3. Ordinal Alignment & Severe-Flip Guard (for VI A/B/C tasks)
    r_ordinal = 0.0
    r_severe_flip = 0.0
    if pred_label in _GRADE_TO_ORD and gt_label in _GRADE_TO_ORD:
        # Smooth continuous alignment with Zenodo expert_score in [0, 3]
        norm_gt = max(0.0, min(2.0, expert_score * (2.0 / 3.0)))
        dist = abs(_GRADE_TO_ORD[pred_label] - norm_gt)
        r_ordinal = round(0.15 * max(0.0, 1.0 - dist), 4)
        if {pred_label, gt_label} == {"A", "C"}:
            r_severe_flip = -0.35

    # 4. Form-2 Candidate Vetting & Auxiliary Modeling Status Reward
    r_vetting = 0.0
    if task == "sl_p3m_2turn" and ans:
        if modeling_binary and ans.get("modeling_status") == modeling_binary:
            r_vetting += 0.25
        pred_vet = ans.get("vetted_candidates")
        if isinstance(pred_vet, dict):
            known_set = set(known_candidate_ids or [])
            if known_set:
                hallucinated = [k for k in pred_vet.keys() if k not in known_set]
                if hallucinated:
                    r_vetting -= 0.25
                if gt_vetting:
                    matches = sum(1 for k, v in gt_vetting.items() if pred_vet.get(k) == v)
                    r_vetting += 0.25 * (matches / max(len(gt_vetting), 1))

    # 5. Monolingual English Consistency (`R_lang`) & Anti-Repetition (`R_norepeat`)
    if read["english_ok"]:
        r_lang = 0.10
    else:
        r_lang = -0.35 if read["cjk_count"] > 0 else -0.20

    r_norepeat = 0.05 if read["no_repeat_ok"] else -0.30
    r_length = read["r_length"]

    total = r_acc + r_ordinal + r_severe_flip + r_vetting + r_format + r_lang + r_norepeat + r_length
    return {
        "total_reward": round(float(total), 4),
        "r_acc": r_acc,
        "r_ordinal": r_ordinal,
        "r_severe_flip": r_severe_flip,
        "r_vetting": round(r_vetting, 4),
        "r_format": round(r_format, 4),
        "r_lang": r_lang,
        "r_norepeat": r_norepeat,
        "r_length": r_length,
        "format_ok": format_ok,
        "english_ok": read["english_ok"],
        "no_repeat_ok": read["no_repeat_ok"],
        "n_words": read["n_words"],
        "pred_label": pred_label,
        "pred_conf": pred_conf,
    }
