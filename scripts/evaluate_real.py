#!/usr/bin/env python
"""Score real-model runs on nuScenes-mini and write ``results/summary.json`` and ``.md``.

Reads ``results/runs/<run>/<prompt>/{predictions.jsonl,run_meta.json}``. Labels are
``results/reference_labels.jsonl`` (from nuScenes annotations) and, once it exists,
``results/hand_labels.jsonl`` (from ``scripts/label_page.py``).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import fields
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vsm.datasets import Frame  # noqa: E402
from vsm.nuscenes_data import SCORED_CLASSES  # noqa: E402
from vsm.prompts import load_prompt, render  # noqa: E402
from vsm.real_eval import agreement, compare, copied_evidence, score  # noqa: E402
from vsm.taxonomy import HAZARD_CLASSES  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
COMPARED = ("construction_zone", "occluded_pedestrian")
META = (
    "model",
    "n_frames_processed",
    "schema_failure_rate",
    "schema_failures",
    "schema_failures_unrecovered",
    "total_prompt_tokens",
    "total_completion_tokens",
    "model_p50_latency_ms",
    "inference_s",
    "inference_fps",
    "est_cost_usd",
)


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def describe(run: Path, reference: list, hand: list | None) -> tuple[dict[str, Any], dict]:
    prompts = {p.parent.name: read(p) for p in sorted(run.glob("*/predictions.jsonl"))}
    out: dict[str, Any] = {"prompts": {}, "comparisons": {}, "agreement": {}}
    for name, predictions in prompts.items():
        meta = json.loads((run / name / "run_meta.json").read_text(encoding="utf-8"))
        fired = Counter(
            item["class_name"]
            for p in predictions
            for item in p["labels"]
            if item["confidence"] >= 0.5
        )
        out["prompts"][name] = {
            "meta": {key: meta[key] for key in META},
            "frames_flagged": {c: fired[c] for c in HAZARD_CLASSES},
            "reference": score(predictions, reference, SCORED_CLASSES),
        }
        frame = Frame(**{f.name: predictions[0].get(f.name) for f in fields(Frame)})
        out["prompts"][name]["evidence_copied_from_prompt"] = {
            c: copied_evidence(predictions, " ".join(render(load_prompt(name), frame)), c)
            for c in COMPARED
        }
        if hand:
            out["prompts"][name]["hand"] = score(predictions, hand, HAZARD_CLASSES)
    for a, b in combinations(prompts, 2):
        out["agreement"][f"{a}-{b}"] = round(agreement(prompts[a], prompts[b]), 4)
        out["comparisons"][f"{a}-{b}"] = {
            c: compare(prompts[a], prompts[b], reference, c) for c in COMPARED
        }
        if hand:
            out["comparisons"][f"{a}-{b}"]["construction_zone_hand"] = compare(
                prompts[a], prompts[b], hand, "construction_zone"
            )
    return out, prompts


def cell(entry: dict[str, Any], metric: str) -> str:
    if entry[metric] is None:
        return "n/a"
    low, high = entry[f"{metric}_ci"] or (float("nan"), float("nan"))
    return f"{entry[metric]:.2f} [{low:.2f}, {high:.2f}]"


def markdown(summary: dict[str, Any]) -> str:
    lines = ["| Run | Prompt | Class | Precision | Recall | F1 | TP / FP / FN |", "|" + "---|" * 7]
    for run, data in summary["runs"].items():
        for prompt, entry in data["prompts"].items():
            for name in COMPARED:
                s = entry["reference"][name]
                lines.append(
                    f"| {run} | {prompt} | {name} | {cell(s, 'precision')} | {cell(s, 'recall')} "
                    f"| {cell(s, 'f1')} | {s['tp']} / {s['fp']} / {s['fn']} |"
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    reference = read(RESULTS / "reference_labels.jsonl")
    hand_path = RESULTS / "hand_labels.jsonl"
    hand = read(hand_path) if hand_path.exists() else None
    summary: dict[str, Any] = {
        "frames": len(reference),
        "scenes": len({r["scene_id"] for r in reference}),
        "hand_labelled": len(hand) if hand else 0,
        "runs": {},
    }
    for run in sorted(p for p in (RESULTS / "runs").iterdir() if p.is_dir()):
        summary["runs"][run.name], _ = describe(run, reference, hand)
    if hand:
        as_answers = [
            {**h, "labels": [{"class_name": c, "confidence": 1.0} for c in h["classes"]]}
            for h in hand
        ]
        ids = {h["frame_id"] for h in hand}
        subset = [r for r in reference if r["frame_id"] in ids]
        summary["hand_against_reference"] = score(as_answers, subset, SCORED_CLASSES)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    table = markdown(summary)
    (RESULTS / "summary.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
