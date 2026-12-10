import json
import time
from pathlib import Path

import pytest

from app import colmap, pipeline, scene, splatting
from app.media import ProcessingError
from app.pipeline import Run, fail_interrupted_runs, frontend_record
from app.splatting import train as real_train

STAGES = [
    "VALIDATE_INPUTS",
    "PREPARE_FRAMES",
    "CAMERA_ESTIMATION",
    "PREPARE_SPLATTING_INPUT",
    "LOCATE_OBJECT",
    "TRAIN_SPLAT",
    "ISOLATE_OBJECT",
]

LONG_AGO = "2026-01-01T00:00:00+00:00"


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS_DIR", tmp_path)


def test_stages_run_in_order_and_runs_stay_apart(fake_tools, photos):
    first = Run.create()
    second = Run.create()

    assert frontend_record(first)["status"] == "QUEUED"
    assert frontend_record(first)["progress"] == 0

    result = first.execute(photos, "IMAGES", steps=50)

    assert result["status"] == "COMPLETED"
    assert [stage["name"] for stage in result["stages"]] == STAGES
    assert all(stage["status"] == "COMPLETED" for stage in result["stages"])
    assert result["training"] == {"step": 50, "total_steps": 50}
    assert result["object"]["object_gaussians"] == 5
    assert Run.load(first.data["id"]).data == result

    assert second.data["status"] == "PENDING"
    assert not list((second.root / "frames").iterdir())

    record = frontend_record(first)
    assert record["status"] == "READY"
    assert record["stage"] == "ISOLATION"
    assert record["progress"] == 1
    assert record["model_url"] == f"/media/runs/{first.data['id']}/reconstruction/model/object.ply"
    assert record["scene_url"].endswith("/scene.ply")
    assert record["gaussian_count"] == 5
    assert record["review"] == "PENDING"
    assert record["error_message"] is None


def test_partial_orbit_is_reported(fake_tools, photos, monkeypatch):
    def half_orbit(points, centers, forwards):
        return {"coverage_degrees": 140.0}

    monkeypatch.setattr(scene, "locate_object", half_orbit)
    warnings = Run.create().execute(photos, "IMAGES")["warnings"]

    assert any("140°" in warning for warning in warnings)


def test_missing_object_fails_before_training(fake_tools, photos, monkeypatch):
    def nothing_there(points, centers, forwards):
        raise ProcessingError("No object was found standing on the surface.")

    def must_not_train(*args, **kwargs):
        pytest.fail("training must not start")

    monkeypatch.setattr(scene, "locate_object", nothing_there)
    monkeypatch.setattr(splatting, "train", must_not_train)
    result = Run.create().execute(photos, "IMAGES")

    assert result["status"] == "FAILED"
    assert result["stage"] == "LOCATE_OBJECT"
    assert "No object" in result["error"]


def test_training_failures_fail_the_training_stage(tmp_path, fake_tools, photos, monkeypatch):
    def missing_trainer(*args, **kwargs):
        return real_train(*args, executable=str(tmp_path / "missing_trainer"), **kwargs)

    monkeypatch.setattr(splatting, "train", missing_trainer)
    run = Run.create()
    result = run.execute(photos, "IMAGES")

    assert result["status"] == "FAILED"
    assert result["stage"] == "TRAIN_SPLAT"
    assert "trainer not found" in result["error"]

    record = frontend_record(run)
    assert record["status"] == "FAILED"
    assert record["stage"] == "SPLATTING"
    assert record["model_url"] is None

    run = Run.create()
    assert "positive" in run.execute(photos, "IMAGES", steps=0)["error"]
    assert frontend_record(run)["status"] == "FAILED"


def test_run_from_an_earlier_version_is_not_ready():
    run = Run.create()
    run.data.update(status="COMPLETED", stage="TRAIN_SPLAT", splat={"gaussian_count": 9})
    del run.data["object"]

    record = frontend_record(run)

    assert record["status"] == "FAILED"
    assert "earlier version" in record["error_message"]


def test_runs_cut_off_by_a_service_stop_are_marked_failed(fake_tools, photos):
    finished = Run.create()
    interrupted = Run.create()
    queued = Run.create()

    finished.execute(photos, "IMAGES")
    training = {"name": "TRAIN_SPLAT", "status": "RUNNING", "started_at": "then"}
    interrupted.data.update(status="RUNNING", stage="TRAIN_SPLAT", stages=[training])
    interrupted.save()

    fail_interrupted_runs()

    def reloaded(run):
        return Run.load(run.data["id"])

    assert reloaded(finished).data["status"] == "COMPLETED"
    assert reloaded(queued).data["status"] == "FAILED"
    assert frontend_record(reloaded(queued))["status"] == "FAILED"

    after = reloaded(interrupted).data
    assert after["status"] == "FAILED"
    assert after["stages"][0]["status"] == "FAILED"
    assert "service stopped" in after["error"]


def test_a_working_run_reports_its_time_so_far():
    run = Run.create()
    assert frontend_record(run)["processing_seconds"] == 0

    validating = {"name": "VALIDATE_INPUTS", "status": "COMPLETED", "started_at": LONG_AGO}
    run.data.update(status="RUNNING", stages=[validating])
    assert frontend_record(run)["processing_seconds"] > 60

    run.data.update(status="FAILED", elapsed_seconds=12.5)
    assert frontend_record(run)["processing_seconds"] == 12.5


def test_frames_of_one_size_share_a_lens(fake_tools, photos, monkeypatch):
    asked = []

    def estimate(images, output, log, single_camera, min_registered):
        asked.append(single_camera)
        return {"registered_frames": 3, "sparse_model": "colmap/sparse/0", "matcher": "default"}

    monkeypatch.setattr(colmap, "estimate", estimate)
    Run.create().execute(photos, "IMAGES")

    mixed = Run.create()
    mixed_sizes = [{"width": 4, "height": 3}, {"width": 3, "height": 4}]

    def prepare_frames(*args):
        mixed.data["frames"] = mixed_sizes

    monkeypatch.setattr(mixed, "prepare_frames", prepare_frames)
    mixed.execute(photos, "IMAGES")

    assert asked == [True, False]


def test_frames_keep_their_names_through_the_run(fake_tools, photos):
    result = Run.create().execute([photos[2], photos[0], photos[1]], "IMAGES")

    assert [item["source_name"] for item in result["inputs"]] == [
        "frame_00003.jpg",
        "frame_00001.jpg",
        "frame_00002.jpg",
    ]
    assert [frame["path"] for frame in result["frames"]] == [
        "frames/frame_00003.jpg",
        "frames/frame_00001.jpg",
        "frames/frame_00002.jpg",
    ]

    twice = Run.create().execute([photos[0], photos[0]], "IMAGES")

    assert twice["status"] == "FAILED"
    assert "both named frame_00001.jpg" in twice["error"]


def test_failure_preserves_intermediates(fake_tools, photos, monkeypatch):
    def fail(images, output, log, single_camera, min_registered):
        (output / "database.db").write_bytes(b"partial")
        raise ProcessingError("Camera registration failed; add overlap.")

    monkeypatch.setattr(colmap, "estimate", fail)
    run = Run.create()
    result = run.execute(photos, "IMAGES")

    assert result["status"] == "FAILED"
    assert result["stages"][-1]["status"] == "FAILED"
    assert result["error"] == "Camera registration failed; add overlap."

    assert len(list((run.root / "frames").glob("*.jpg"))) == 3
    assert (run.root / "colmap/database.db").read_bytes() == b"partial"

    log = (run.root / "pipeline.log").read_text().splitlines()
    last = json.loads(log[-1])
    assert last["event"] == "run_finished"
    assert last["error"] == "Camera registration failed; add overlap."


@pytest.mark.parametrize("paths,message", [
    ([], "Provide a video"),
    ([Path("/missing.jpg")], "missing or empty"),
])
def test_invalid_inputs(paths, message):
    run = Run.create()
    result = run.execute(paths, "IMAGES")

    assert result["status"] == "FAILED"
    assert message in result["error"]
    assert run.data["stage"] == "VALIDATE_INPUTS"
    assert Run.load(run.data["id"]).data == result


def test_a_run_executes_only_once(fake_tools, photos):
    run = Run.create()
    run.execute(photos, "IMAGES")

    with pytest.raises(ProcessingError, match="only once"):
        run.execute(photos, "IMAGES")


def test_an_unexpected_error_is_not_shown_to_the_user(fake_tools, photos, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(colmap, "estimate", broken)
    result = Run.create().execute(photos, "IMAGES")

    assert result["status"] == "FAILED"
    assert "internal detail" not in result["error"]


def test_progress_weighs_training_most():
    quick_stages = []
    for name in STAGES[:3]:
        quick_stages.append({"name": name, "status": "COMPLETED", "started_at": LONG_AGO})

    run = Run.create()
    run.data.update(
        status="RUNNING",
        stage="TRAIN_SPLAT",
        stages=quick_stages,
        training={"step": 50, "total_steps": 100},
    )

    # Three quick stages at 5% each, and half of training's 70%.
    assert frontend_record(run)["progress"] == pytest.approx(0.5)


def test_submitted_runs_execute_one_at_a_time_in_order():
    events = []

    class Recorder:
        def __init__(self, name):
            self.data = {"id": name}

        def execute(self, frames, input_type):
            events.append(("start", self.data["id"]))
            time.sleep(0.05)
            events.append(("end", self.data["id"]))

    pipeline.submit(Recorder("first"), [])
    pipeline.submit(Recorder("second"), [])
    pipeline.waiting.join()

    assert events == [
        ("start", "first"),
        ("end", "first"),
        ("start", "second"),
        ("end", "second"),
    ]
