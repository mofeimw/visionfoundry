import json

import pytest
from pydantic import ValidationError

from app.media import ProcessingError
from app.metadata import Camera, GeneratedView, Pose, ViewManifest, atomic_json, contained_file


def view() -> GeneratedView:
    return GeneratedView(
        id="fixture",
        image_path="image.png",
        camera=Camera(model="PINHOLE", width=100, height=80, params=[80, 80, 50, 40]),
        pose=Pose(quaternion_wxyz=(1, 0, 0, 0), translation=(1, 2, 3)),
        annotations=[{
            "class_label": "fixture_object",
            "bbox_xywh": [10, 10, 20, 30],
            "source": "test fixture only",
        }],
    )


def test_manifest_survives_a_round_trip_through_json(tmp_path):
    record = view()
    assert record.pose.camera_center() == [-1, -2, -3]
    assert record.camera_center_world == (-1, -2, -3)

    path = tmp_path / "manifest.json"
    manifest = ViewManifest(run_id="fixture", views=[record])
    atomic_json(path, manifest.model_dump(mode="json"))

    assert ViewManifest.model_validate_json(path.read_text()) == manifest
    assert not list(tmp_path.rglob("*.tmp"))

    # NaN is not JSON, and a failed write leaves the old file alone.
    with pytest.raises(ValueError):
        atomic_json(path, {"value": float("nan")})

    assert json.loads(path.read_text())["run_id"] == "fixture"


def test_views_reject_impossible_labels_and_paths():
    record = view().model_dump()
    annotation = record["annotations"][0]

    # Past the edge, a negative origin, no width.
    for box in ([90, 0, 20, 10], [-1, 0, 20, 10], [0, 0, 0, 10]):
        relabelled = annotation | {"bbox_xywh": box}
        with pytest.raises(ValidationError):
            GeneratedView.model_validate(record | {"annotations": [relabelled]})

    for path in ("../escape.png", "/absolute.png", ""):
        with pytest.raises(ValidationError):
            GeneratedView.model_validate(record | {"image_path": path})

    unlabelled = {"class_label": "object", "source": "fixture"}
    with pytest.raises(ValidationError, match="real box"):
        GeneratedView.model_validate(record | {"annotations": [unlabelled]})

    with pytest.raises(ValidationError, match="disagrees"):
        GeneratedView.model_validate(record | {"camera_center_world": [9, 9, 9]})

    with pytest.raises(ValidationError, match="unique"):
        ViewManifest(run_id="fixture", views=[view(), view()])

    with pytest.raises(ValidationError):
        Pose(quaternion_wxyz=(0, 0, 0, 0), translation=(0, 0, 0))

    with pytest.raises(ValidationError):
        Camera(model="PINHOLE", width=100, height=80, params=[float("nan"), 20, 10, 10])


def test_files_are_only_served_from_inside_their_folder(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "inside.txt").write_text("ok")
    (tmp_path / "outside.txt").write_text("secret")
    (run / "link.txt").symlink_to(tmp_path / "outside.txt")

    assert contained_file(run, "inside.txt").read_text() == "ok"

    for path in ("link.txt", "missing.txt", "../outside.txt"):
        with pytest.raises(ProcessingError):
            contained_file(run, path)
