"""Zero-leakage loader for the Zenodo `euclid_q1_sl_vi_v1` dataset package.

Enforces SPEC-001 hard invariants:
  - `train_core` is the ONLY split permitted to receive D4 8x augmentation.
  - `val` is strictly unaugmented and disjoint from `train_core` and `test`.
  - `test` (Frozen Test, N=92) can ONLY be loaded when `allow_frozen_test=True`
    (explicitly passed by `evaluate.py --split test`, NEVER by SFT or GRPO trainers!).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .augment import D4_OPS, load_images_for_mode
from .prompts import TASK_DESCRIPTIONS, build_chat_messages


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class EuclidVIDatasetBundle:
    """In-memory index of `euclid_q1_sl_vi_v1` metadata with zero-leakage assertions."""

    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.splits = json.loads((self.dataset_dir / "metadata" / "splits.json").read_text(encoding="utf-8"))
        self.samples_by_id = {
            r["sample_id"]: r for r in _read_jsonl(self.dataset_dir / "metadata" / "samples.jsonl")
        }
        self.physics_by_id = {
            r["sample_id"]: r for r in _read_jsonl(self.dataset_dir / "metadata" / "physics_features.jsonl")
        }
        self.vetting_by_id = {
            r["sample_id"]: r for r in _read_jsonl(self.dataset_dir / "metadata" / "vetting_and_audit.jsonl")
        }
        self._assert_zero_leakage()

    def _assert_zero_leakage(self) -> None:
        tr = set(self.splits["train_core_ids"])
        va = set(self.splits["val_ids"])
        te = set(self.splits["test_ids"])
        assert tr and va and te, "Empty split detected in splits.json"
        assert not (tr & va), "SPEC-001 violation: train_core overlaps val"
        assert not (tr & te), "SPEC-001 violation: train_core overlaps frozen test"
        assert not (va & te), "SPEC-001 violation: val overlaps frozen test"

    def get_split_records(
        self,
        split: str,
        task: str,
        input_mode: str,
        use_d4_aug: bool = False,
        include_core_zoom: bool = False,
        include_target: bool = True,
        allow_frozen_test: bool = False,
        max_samples: int | None = None,
    ) -> list[dict[str, Any]]:
        if split == "test" and not allow_frozen_test:
            raise PermissionError(
                "SPEC-001 guard: Frozen `test` split cannot be loaded during training. "
                "Use `evaluate.py --split test` only for final blind evaluation."
            )
        if split != "train_core" and use_d4_aug:
            raise ValueError("SPEC-001 guard: D4 augmentation is strictly restricted to `train_core`.")
        if task not in TASK_DESCRIPTIONS:
            raise ValueError(f"Unsupported task: {task!r}")

        id_key = f"{split}_ids"
        sids = list(self.splits[id_key])
        if max_samples is not None:
            sids = sids[:max_samples]

        # Outline panels contain upright R# text labels -> keep D4 = ("id",) on outline modes
        can_d4 = use_d4_aug and input_mode in ("vision_official_rgb", "vision_raw2x2", "vision_plus_physics")
        ops = D4_OPS if can_d4 else ("id",)

        out: list[dict[str, Any]] = []
        for sid in sids:
            srow = self.samples_by_id[sid]
            prow = self.physics_by_id[sid]
            vrow = self.vetting_by_id[sid]

            if task == "vi_3class" or task == "sl_p3m_2turn":
                gt_label = srow["vi_grade"]
            elif task == "modeling_4class":
                gt_label = srow["modeling_4class"]
            elif task == "modeling_binary":
                gt_label = srow["modeling_binary"]
            else:
                raise ValueError(task)

            for op in ops:
                messages = build_chat_messages(
                    task=task,
                    input_mode=input_mode,
                    sample_row=srow,
                    physics_features=prow["physics_features"],
                    physics_summary_text=prow["physics_summary_text"],
                    vetting_record=vrow,
                    include_target=include_target,
                    include_core_zoom=include_core_zoom,
                )
                out.append(
                    {
                        "example_id": f"{sid}__{op}",
                        "sample_id": sid,
                        "split": split,
                        "task": task,
                        "input_mode": input_mode,
                        "d4_op": op,
                        "include_core_zoom": include_core_zoom,
                        "gt_label": gt_label,
                        "vi_grade": srow["vi_grade"],
                        "modeling_4class": srow["modeling_4class"],
                        "modeling_binary": srow["modeling_binary"],
                        "expert_score": float(srow["expert_score"]),
                        "known_candidate_ids": sorted((vrow.get("candidate_registry") or {}).keys()),
                        "gt_vetting": {
                            k: str(v.get("status", "AMBIGUOUS"))
                            for k, v in (vrow.get("candidate_registry") or {}).items()
                        },
                        "image_rel_paths": srow["images"],
                        "messages": messages,
                    }
                )
        return out

    def load_example_images(self, record: dict[str, Any]) -> list[Any]:
        return load_images_for_mode(
            dataset_dir=self.dataset_dir,
            image_rel_paths=record["image_rel_paths"],
            input_mode=record["input_mode"],
            d4_op=record["d4_op"],
            include_core_zoom=bool(record.get("include_core_zoom", False)),
        )
