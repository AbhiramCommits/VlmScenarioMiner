"""nuScenes frames and reference labels, read straight from the JSON tables.

Reference labels come from nuScenes' own human 3D annotations, not from any model:

* ``construction_zone``: a cone, barrier, construction vehicle or construction worker.
* ``occluded_pedestrian``: a pedestrian that nuScenes marks as 0-60% visible.
* ``emergency_vehicle``: a police car or ambulance (nuScenes-mini has none).
* ``road_change``: nuScenes does not annotate this, so it is never scored here.

An object counts only when it is near and large enough to see. A frame whose only
evidence is far, tiny or almost hidden is marked *uncertain* for that class and is left
out of that class's score, because neither answer would be clearly wrong.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vsm.datasets import Frame

MAX_DISTANCE_M = 40.0
MIN_CONSTRUCTION_PX = 20
MIN_PEDESTRIAN_PX = 30
MIN_PEDESTRIAN_LIDAR = 5
MIN_INSIDE_FRACTION = 0.5

CONSTRUCTION = (
    "movable_object.barrier",
    "movable_object.trafficcone",
    "vehicle.construction",
    "human.pedestrian.construction_worker",
)
SCORED_CLASSES = ("construction_zone", "emergency_vehicle", "occluded_pedestrian")


@dataclass(frozen=True, slots=True)
class VisibleObject:
    """One annotated object that projects into the camera image."""

    category: str
    visibility: int  # nuScenes level: 1 = 0-40%, 2 = 40-60%, 3 = 60-80%, 4 = 80-100%
    distance_m: float
    height_px: float
    inside: float
    lidar_points: int


def rotation(quaternion: list[float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class NuScenesTables:
    """The few nuScenes tables this project needs."""

    def __init__(self, root: Path, version: str = "v1.0-mini", camera: str = "CAM_FRONT") -> None:
        self.root = Path(root)
        self.camera = camera
        self._dir = self.root / version
        if not self._dir.is_dir():
            raise FileNotFoundError(f"no {version} under {root}")
        channels = {s["token"]: s["channel"] for s in self._read("sensor")}
        self.calibration = {c["token"]: c for c in self._read("calibrated_sensor")}
        self.poses = {p["token"]: p for p in self._read("ego_pose")}
        self.scenes = {s["token"]: s for s in self._read("scene")}
        self.logs = {entry["token"]: entry for entry in self._read("log")}
        self.samples = {s["token"]: s for s in self._read("sample")}
        self.camera_data = {
            d["sample_token"]: d
            for d in self._read("sample_data")
            if d["is_key_frame"]
            and channels[self.calibration[d["calibrated_sensor_token"]]["sensor_token"]] == camera
        }

    def _read(self, table: str) -> list[dict[str, Any]]:
        return json.loads((self._dir / f"{table}.json").read_text(encoding="utf-8"))

    def _position(self, sample_token: str) -> tuple[np.ndarray, float]:
        data = self.camera_data[sample_token]
        pose = self.poses[data["ego_pose_token"]]
        return np.array(pose["translation"][:2]), data["timestamp"] / 1e6

    def speed(self, sample_token: str) -> float:
        """Ego speed from the positions at the neighbouring keyframes."""
        sample = self.samples[sample_token]
        before = sample["prev"] or sample_token
        after = sample["next"] or sample_token
        (p0, t0), (p1, t1) = self._position(before), self._position(after)
        return float(np.linalg.norm(p1 - p0) / (t1 - t0)) if t1 > t0 else 0.0

    def frames(self) -> list[Frame]:
        frames = []
        for token, data in self.camera_data.items():
            scene = self.scenes[self.samples[token]["scene_token"]]
            frames.append(
                Frame(
                    frame_id=token,
                    camera=self.camera,
                    image_path=self.root / data["filename"],
                    timestamp=data["timestamp"] / 1e6,
                    scene_id=scene["name"],
                    ego_speed_mps=round(self.speed(token), 2),
                    location=self.logs[scene["log_token"]]["location"],
                    width=data["width"],
                    height=data["height"],
                    metadata={"nuscenes": True},
                )
            )
        return sorted(frames, key=lambda f: (f.scene_id, f.timestamp))

    def visible_objects(self) -> dict[str, list[VisibleObject]]:
        """Annotated objects whose box falls inside the camera image, per frame."""
        categories = {c["token"]: c["name"] for c in self._read("category")}
        instances = {i["token"]: categories[i["category_token"]] for i in self._read("instance")}
        out: dict[str, list[VisibleObject]] = defaultdict(list)
        for ann in self._read("sample_annotation"):
            data = self.camera_data.get(ann["sample_token"])
            if data is None:
                continue
            seen = self._project(ann, data, instances[ann["instance_token"]])
            if seen is not None:
                out[ann["sample_token"]].append(seen)
        return out

    def _project(self, ann: dict, data: dict, category: str) -> VisibleObject | None:
        pose = self.poses[data["ego_pose_token"]]
        cam = self.calibration[data["calibrated_sensor_token"]]
        w, length, h = ann["size"]
        signs = np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)])
        points = signs * np.array([length, w, h]) / 2
        points = points @ rotation(ann["rotation"]).T + ann["translation"]
        points = (points - pose["translation"]) @ rotation(pose["rotation"])
        points = (points - cam["translation"]) @ rotation(cam["rotation"])
        if (points[:, 2] < 0.5).any():
            return None
        uv = points @ np.array(cam["camera_intrinsic"]).T
        uv = uv[:, :2] / uv[:, 2:]
        low, high = uv.min(axis=0), uv.max(axis=0)
        clipped = np.minimum(high, [data["width"], data["height"]]) - np.maximum(low, 0)
        if (clipped <= 0).any():
            return None
        return VisibleObject(
            category=category,
            visibility=int(ann["visibility_token"]),
            distance_m=float(points[:, 2].mean()),
            height_px=float(high[1] - low[1]),
            inside=float(clipped.prod() / (high - low).prod()),
            lidar_points=int(ann["num_lidar_pts"]),
        )


def reference_label(objects: list[VisibleObject]) -> tuple[list[str], list[str]]:
    """``(classes, uncertain)`` for one frame."""
    clear: set[str] = set()
    possible: set[str] = set()
    for obj in objects:
        near = obj.distance_m < MAX_DISTANCE_M and obj.inside >= MIN_INSIDE_FRACTION
        if obj.category in CONSTRUCTION:
            possible.add("construction_zone")
            if near and obj.height_px >= MIN_CONSTRUCTION_PX and obj.visibility >= 2:
                clear.add("construction_zone")
        if obj.category.startswith("vehicle.emergency"):
            possible.add("emergency_vehicle")
            if near and obj.visibility >= 2:
                clear.add("emergency_vehicle")
        if obj.category.startswith("human.pedestrian") and obj.visibility <= 3:
            possible.add("occluded_pedestrian")
            if (
                near
                and obj.visibility <= 2
                and obj.height_px >= MIN_PEDESTRIAN_PX
                and obj.lidar_points >= MIN_PEDESTRIAN_LIDAR
            ):
                clear.add("occluded_pedestrian")
    return sorted(clear), sorted(possible - clear)


def reference_labels(root: Path) -> list[dict[str, Any]]:
    """One record per front-camera keyframe, in scene order."""
    tables = NuScenesTables(root)
    objects = tables.visible_objects()
    records = []
    for frame in tables.frames():
        classes, uncertain = reference_label(objects.get(frame.frame_id, []))
        records.append(
            {
                "frame_id": frame.frame_id,
                "scene_id": frame.scene_id,
                "classes": classes,
                "uncertain": uncertain,
            }
        )
    return records
