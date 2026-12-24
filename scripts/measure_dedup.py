#!/usr/bin/env python
"""How many real frames each duplicate threshold drops, and how often that loses a label.

A dropped frame reuses the answer of the frame it matched. That is wrong whenever the two
have different reference labels, so this counts both. Writes ``results/dedup.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vsm.config import load_settings  # noqa: E402
from vsm.datasets import load_nuscenes_mini  # noqa: E402
from vsm.dedup import ImageEmbedder  # noqa: E402

THRESHOLDS = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99)


def matches(embeddings: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """``(dropped, kept)`` index pairs, with the pipeline's greedy rule."""
    kept: list[int] = []
    pairs = []
    for i, vector in enumerate(embeddings):
        if kept:
            similarity = embeddings[kept] @ vector
            best = int(similarity.argmax())
            if similarity[best] >= threshold:
                pairs.append((i, kept[best]))
                continue
        kept.append(i)
    return pairs


def main() -> int:
    settings = load_settings()
    frames = load_nuscenes_mini(settings.nuscenes_dir)
    labels = {
        r["frame_id"]: r["classes"]
        for r in map(json.loads, (ROOT / "results/reference_labels.jsonl").open(encoding="utf-8"))
    }
    embedder = ImageEmbedder(cache_dir=settings.cache_dir / "embeddings")
    embeddings = embedder.embed_paths([f.image_path for f in frames])
    truth = [labels[f.frame_id] for f in frames]
    rows = []
    for threshold in THRESHOLDS:
        pairs = matches(embeddings, threshold)
        wrong = sum(truth[a] != truth[b] for a, b in pairs)
        rows.append({"threshold": threshold, "dropped": len(pairs), "different_labels": wrong})
        print(rows[-1])
    out = {"frames": len(frames), "pretrained": embedder.pretrained_weights, "thresholds": rows}
    (ROOT / "results/dedup.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
