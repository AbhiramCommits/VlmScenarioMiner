"""Scoring on real frames."""

from __future__ import annotations

import pytest

from vsm.real_eval import agreement, compare, copied_evidence, rates, score

CLASS = "construction_zone"


def said(frame: str, *classes: str, confidence: float = 0.9) -> dict:
    return {
        "frame_id": frame,
        "labels": [{"class_name": c, "confidence": confidence} for c in classes],
    }


def truth(frame: str, scene: str, *classes: str, uncertain: tuple[str, ...] = ()) -> dict:
    return {
        "frame_id": frame,
        "scene_id": scene,
        "classes": list(classes),
        "uncertain": list(uncertain),
    }


LABELS = [
    truth("a", "s1", CLASS),
    truth("b", "s1", CLASS),
    truth("c", "s2"),
    truth("d", "s2"),
    truth("e", "s3", uncertain=(CLASS,)),
]
PREDICTIONS = [said("a", CLASS), said("b"), said("c", CLASS), said("d"), said("e", CLASS)]


def test_counts_skip_uncertain_frames() -> None:
    result = score(PREDICTIONS, LABELS, [CLASS], samples=200)[CLASS]
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 1)
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


def test_a_class_without_positives_has_no_recall() -> None:
    result = score(PREDICTIONS, LABELS, ["emergency_vehicle"], samples=200)["emergency_vehicle"]
    assert result["recall"] is None
    assert result["f1"] is None
    assert result["recall_ci"] is None


def test_low_confidence_answers_do_not_count() -> None:
    quiet = [said(p["frame_id"], CLASS, confidence=0.3) for p in PREDICTIONS]
    assert score(quiet, LABELS, [CLASS], samples=100)[CLASS]["tp"] == 0


def test_a_missing_prediction_is_an_error() -> None:
    with pytest.raises(ValueError, match="no prediction"):
        score(PREDICTIONS[1:], LABELS, [CLASS], samples=10)


def test_comparison_of_a_run_with_itself_is_zero() -> None:
    result = compare(PREDICTIONS, PREDICTIONS, LABELS, CLASS, samples=200)
    assert result == {"delta_f1": 0.0, "ci": [0.0, 0.0]}


def test_undefined_ratios_are_none() -> None:
    assert rates([0, 0, 0, 5]) == {"precision": None, "recall": None, "f1": None}


def test_agreement_treats_nominal_as_no_label() -> None:
    assert agreement([said("a", "nominal")], [said("a")]) == 1.0
    assert agreement(PREDICTIONS, [said(p["frame_id"]) for p in PREDICTIONS]) == 0.4


def test_copied_evidence_finds_prompt_sentences_only() -> None:
    def label(evidence: str, confidence: float = 0.9) -> dict:
        return {"class_name": "construction_zone", "confidence": confidence, "evidence": evidence}

    predictions = [
        {"labels": [label("Row of orange cones  blocking the right lane.")]},
        {"labels": [label("two workers beside a digger"), label("cones")]},
        {"labels": [label("row of orange cones blocking the right lane", confidence=0.2)]},
    ]
    prompt = 'name the cue (for example "row of orange cones\n  blocking the right lane").'
    assert copied_evidence(predictions, prompt, "construction_zone") == {
        "labels": 3,
        "copied": 1,
    }
