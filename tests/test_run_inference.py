"""The command line must not report success when the model's answers were unusable."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from vsm.vlm import MockVLM, VLMResult

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_inference.py"
spec = importlib.util.spec_from_file_location("run_inference", SCRIPT)
run_inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_inference)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VLM_BACKEND", "mock")
    monkeypatch.setenv("FRAME_SOURCE", "synthetic")
    for name in ("DATA_DIR", "OUT_DIR", "CACHE_DIR"):
        monkeypatch.setenv(name, str(tmp_path / name))


ARGS = ["--prompt-version", "v1", "--max-frames", "6", "--no-dedup", "--quiet"]


def test_usable_answers_exit_zero() -> None:
    assert run_inference.main(ARGS) == 0


def test_garbage_answers_exit_one(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def garbage(self, system: str, user: str, image_b64: str) -> VLMResult:
        return VLMResult("addCriterion", 1, 1, 0.0, "m", "mock")

    monkeypatch.setattr(MockVLM, "complete", garbage)
    assert run_inference.main(ARGS) == 1
    assert "6 of 6 answers could not be read" in capsys.readouterr().err
