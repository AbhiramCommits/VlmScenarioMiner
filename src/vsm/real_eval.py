"""Scoring on real frames, with intervals that respect how the frames were collected.

Frames from one drive look alike, so 404 frames are not 404 independent tests. Every
interval here resamples whole scenes, which makes it honest about having only ten.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

Record = dict[str, Any]


def tallies(
    predictions: Sequence[Record],
    labels: Sequence[Record],
    classes: Sequence[str],
    threshold: float,
) -> dict[str, dict[str, np.ndarray]]:
    """TP/FP/FN/TN per class and scene. Frames uncertain for a class are skipped."""
    answer = {str(p["frame_id"]): p for p in predictions}
    out: dict[str, dict[str, np.ndarray]] = {
        name: defaultdict(lambda: np.zeros(4, dtype=int)) for name in classes
    }
    for label in labels:
        prediction = answer.get(str(label["frame_id"]))
        if prediction is None:
            raise ValueError(f"no prediction for frame {label['frame_id']}")
        found = {
            item["class_name"] for item in prediction["labels"] if item["confidence"] >= threshold
        }
        for name in classes:
            if name in label.get("uncertain", []):
                continue
            truth, said = name in label["classes"], name in found
            cell = 0 if truth and said else 1 if said else 2 if truth else 3
            out[name][label["scene_id"]][cell] += 1
    return out


def rates(cells: np.ndarray) -> dict[str, float | None]:
    """Precision, recall and F1. ``None`` where the ratio is undefined."""
    tp, fp, fn, _ = (int(v) for v in cells)
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
    }


def _interval(values: list[float]) -> list[float] | None:
    if len(values) < 100:
        return None
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def score(
    predictions: Sequence[Record],
    labels: Sequence[Record],
    classes: Sequence[str],
    threshold: float = 0.5,
    samples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-class scores with 95% scene-bootstrap intervals."""
    scenes = sorted({label["scene_id"] for label in labels})
    draws = np.random.default_rng(seed).integers(0, len(scenes), size=(samples, len(scenes)))
    result = {}
    for name, by_scene in tallies(predictions, labels, classes, threshold).items():
        table = np.array([by_scene[s] for s in scenes])
        total = table.sum(axis=0)
        resampled = [rates(cells) for cells in table[draws].sum(axis=1)]
        entry: dict[str, Any] = dict(zip(("tp", "fp", "fn", "tn"), map(int, total), strict=True))
        for metric, value in rates(total).items():
            entry[metric] = None if value is None else round(value, 4)
            entry[f"{metric}_ci"] = _interval(
                [r[metric] for r in resampled if r[metric] is not None]
            )
        result[name] = entry
    return result


def compare(
    first: Sequence[Record],
    second: Sequence[Record],
    labels: Sequence[Record],
    name: str,
    threshold: float = 0.5,
    samples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """F1 of ``second`` minus ``first`` on one class, resampling the same scenes for both."""
    scenes = sorted({label["scene_id"] for label in labels})
    tables = [
        np.array([tallies(p, labels, [name], threshold)[name][s] for s in scenes])
        for p in (first, second)
    ]
    draws = np.random.default_rng(seed).integers(0, len(scenes), size=(samples, len(scenes)))

    def difference(index: np.ndarray) -> float | None:
        a, b = (rates(t[index].sum(axis=0))["f1"] for t in tables)
        return None if a is None or b is None else b - a

    deltas = [d for d in map(difference, draws) if d is not None]
    whole = difference(np.arange(len(scenes)))
    return {"delta_f1": None if whole is None else round(whole, 4), "ci": _interval(deltas)}


def agreement(first: Sequence[Record], second: Sequence[Record], threshold: float = 0.5) -> float:
    """Share of frames on which two runs give exactly the same set of classes."""

    def answers(records: Sequence[Record]) -> dict[str, frozenset[str]]:
        return {
            r["frame_id"]: frozenset(
                x["class_name"]
                for x in r["labels"]
                if x["confidence"] >= threshold and x["class_name"] != "nominal"
            )
            for r in records
        }

    a, b = answers(first), answers(second)
    shared = a.keys() & b.keys()
    return sum(a[k] == b[k] for k in shared) / len(shared)


def copied_evidence(
    predictions: Sequence[Record], prompt_text: str, name: str, threshold: float = 0.5
) -> dict[str, int]:
    """How many labels of one class give a sentence from the prompt as what the model "saw"."""
    prompt = " ".join(prompt_text.lower().split())
    texts = [
        " ".join(item["evidence"].lower().split()).strip(" .")
        for p in predictions
        for item in p["labels"]
        if item["class_name"] == name and item["confidence"] >= threshold
    ]
    # Short texts such as "cones" can match the prompt by accident.
    return {"labels": len(texts), "copied": sum(len(t) > 15 and t in prompt for t in texts)}
