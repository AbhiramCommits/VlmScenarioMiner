"""The nuScenes reader, on a tiny hand-made copy of the tables."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from vsm.nuscenes_data import NuScenesTables, VisibleObject, reference_label, reference_labels

LOOK_FORWARD = [0.5, -0.5, 0.5, -0.5]  # camera z along the car's x axis


def write_tables(root: Path, annotations: list[dict]) -> Path:
    """Two keyframes one second apart; the car drives 5 m along x."""
    tables = {
        "sensor": [{"token": "cam", "channel": "CAM_FRONT"}],
        "calibrated_sensor": [
            {
                "token": "cal",
                "sensor_token": "cam",
                "translation": [0, 0, 1.5],
                "rotation": LOOK_FORWARD,
                "camera_intrinsic": [[1000, 0, 800], [0, 1000, 450], [0, 0, 1]],
            }
        ],
        "ego_pose": [
            {"token": "p0", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
            {"token": "p1", "translation": [5, 0, 0], "rotation": [1, 0, 0, 0]},
        ],
        "scene": [{"token": "scene", "name": "scene-0001", "log_token": "log"}],
        "log": [{"token": "log", "location": "boston-seaport"}],
        "sample": [
            {"token": "s0", "scene_token": "scene", "prev": "", "next": "s1"},
            {"token": "s1", "scene_token": "scene", "prev": "s0", "next": ""},
        ],
        "sample_data": [
            {
                "sample_token": f"s{i}",
                "calibrated_sensor_token": "cal",
                "ego_pose_token": f"p{i}",
                "is_key_frame": True,
                "timestamp": i * 1_000_000,
                "filename": f"samples/CAM_FRONT/{i}.jpg",
                "width": 1600,
                "height": 900,
            }
            for i in range(2)
        ],
        "category": [
            {"token": "cone", "name": "movable_object.trafficcone"},
            {"token": "adult", "name": "human.pedestrian.adult"},
        ],
        "instance": [
            {"token": "a-cone", "category_token": "cone"},
            {"token": "a-person", "category_token": "adult"},
        ],
        "sample_annotation": annotations,
    }
    folder = root / "v1.0-mini"
    folder.mkdir(parents=True)
    for name, rows in tables.items():
        (folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    return root


def annotation(instance: str, x: float, visibility: str = "4", sample: str = "s0") -> dict:
    return {
        "sample_token": sample,
        "instance_token": instance,
        "translation": [x, 0, 1.0],
        "rotation": [1, 0, 0, 0],
        "size": [0.6, 0.6, 1.8],
        "visibility_token": visibility,
        "num_lidar_pts": 20,
    }


def test_frames_carry_speed_from_ego_poses(tmp_path: Path) -> None:
    frames = NuScenesTables(write_tables(tmp_path, [])).frames()
    assert [f.frame_id for f in frames] == ["s0", "s1"]
    assert frames[0].ego_speed_mps == 5.0
    assert frames[0].location == "boston-seaport"


def test_projection_matches_the_pinhole_model(tmp_path: Path) -> None:
    root = write_tables(tmp_path, [annotation("a-cone", 20.0)])
    [cone] = NuScenesTables(root).visible_objects()["s0"]
    assert cone.distance_m == pytest.approx(20.0)
    # 1.8 m tall; its near face is 19.7 m away.
    assert cone.height_px == pytest.approx(1000 * 1.8 / 19.7, rel=0.02)
    assert cone.inside == pytest.approx(1.0)


def test_objects_behind_the_car_are_not_visible(tmp_path: Path) -> None:
    root = write_tables(tmp_path, [annotation("a-cone", -20.0)])
    assert NuScenesTables(root).visible_objects() == {}


def test_reference_labels_end_to_end(tmp_path: Path) -> None:
    root = write_tables(
        tmp_path, [annotation("a-cone", 20.0), annotation("a-person", 15.0, "1", "s1")]
    )
    records = reference_labels(root)
    assert [r["classes"] for r in records] == [["construction_zone"], ["occluded_pedestrian"]]


NEAR_CONE = VisibleObject("movable_object.trafficcone", 4, 10.0, 60.0, 1.0, 20)
HIDDEN_PERSON = VisibleObject("human.pedestrian.adult", 1, 10.0, 90.0, 1.0, 20)


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (NEAR_CONE, (["construction_zone"], [])),
        (dataclasses.replace(NEAR_CONE, distance_m=55.0), ([], ["construction_zone"])),
        (dataclasses.replace(NEAR_CONE, visibility=1), ([], ["construction_zone"])),
        (HIDDEN_PERSON, (["occluded_pedestrian"], [])),
        (dataclasses.replace(HIDDEN_PERSON, visibility=3), ([], ["occluded_pedestrian"])),
        (dataclasses.replace(HIDDEN_PERSON, visibility=4), ([], [])),
        (dataclasses.replace(HIDDEN_PERSON, lidar_points=1), ([], ["occluded_pedestrian"])),
        (dataclasses.replace(NEAR_CONE, category="vehicle.car"), ([], [])),
    ],
)
def test_reference_rule(obj: VisibleObject, expected: tuple[list[str], list[str]]) -> None:
    assert reference_label([obj]) == expected


def test_one_clear_object_beats_an_uncertain_one() -> None:
    far = dataclasses.replace(NEAR_CONE, distance_m=55.0)
    assert reference_label([far, NEAR_CONE]) == (["construction_zone"], [])


def test_missing_tables_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        NuScenesTables(tmp_path)
