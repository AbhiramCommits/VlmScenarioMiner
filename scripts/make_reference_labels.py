#!/usr/bin/env python
"""Write reference labels for nuScenes-mini, taken from its human 3D annotations."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vsm.config import load_settings  # noqa: E402
from vsm.nuscenes_data import SCORED_CLASSES, reference_labels  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "reference_labels.jsonl"


def main() -> int:
    records = reference_labels(load_settings().nuscenes_dir)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    clear = Counter(c for r in records for c in r["classes"])
    uncertain = Counter(c for r in records for c in r["uncertain"])
    print(f"{len(records)} frames, {len({r['scene_id'] for r in records})} scenes -> {OUT}")
    for name in SCORED_CLASSES:
        scenes = {r["scene_id"] for r in records if name in r["classes"]}
        print(
            f"{name:20s} clear {clear[name]:3d} ({len(scenes)} scenes)  uncertain {uncertain[name]:3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
