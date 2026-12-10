import io
import json
import shutil
import zipfile

import pytest
from fastapi.testclient import TestClient

from app import db, main, pipeline
from app.services import capture_service as captures
from conftest import PHOTOS, rendered

RECONSTRUCTION_FIELDS = {
    "id",
    "capture_id",
    "created_at",
    "status",
    "stage",
    "progress",
    "review",
    "input_frames",
    "registered_frames",
    "gaussian_count",
    "processing_seconds",
    "warnings",
    "error_message",
    "model_url",
    "scene_url",
}


@pytest.fixture
def client(tmp_path, monkeypatch, fake_tools):
    (tmp_path / "captures").mkdir()
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "captures.db")
    monkeypatch.setattr(captures, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(pipeline, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")

    with TestClient(main.app) as session:
        yield session


def upload(client, count=3):
    files = []
    for path in PHOTOS[:count]:
        files.append(("files", (path.name, path.read_bytes(), "image/jpeg")))

    form = {"name": "Object", "class_name": "widget", "input_type": "IMAGES"}
    return client.post("/api/captures", data=form, files=files)


def reconstruct(client) -> dict:
    """Upload a capture and wait for the worker to finish its stand-in reconstruction."""
    capture = upload(client).json()
    reconstructions = f"/api/captures/{capture['id']}/reconstructions"

    assert client.post(reconstructions).json()["status"] == "QUEUED"
    pipeline.waiting.join()

    return client.get(reconstructions).json()[0]


def test_capture_to_reviewed_reconstruction(client):
    assert client.get("/api/health").json() == {"status": "ok"}

    capture = upload(client).json()
    names = [frame["name"] for frame in capture["frames"]]

    assert capture["status"] == "READY"
    assert capture["frame_count"] == 3
    assert names == ["frame_00001.jpg", "frame_00002.jpg", "frame_00003.jpg"]
    assert client.get(f"/api/captures/{capture['id']}/reconstructions").json() == []

    run = reconstruct(client)
    media = f"/media/runs/{run['id']}"

    assert set(run) == RECONSTRUCTION_FIELDS
    assert run["status"] == "READY"
    assert run["review"] == "PENDING"
    assert client.get(run["model_url"]).content == b"object"
    assert client.get(run["scene_url"]).content == b"scene"

    # A regenerated file reuses its name, so it must never be shown stale.
    assert client.get(run["model_url"]).headers["cache-control"] == "no-cache"

    # Only models and dataset files are served from a run's folder.
    assert client.get(f"{media}/metadata.json").status_code == 404
    assert client.get(f"{media}/reconstruction/model/../../metadata.json").status_code == 404

    assert client.get(f"/api/runs/{run['id']}").json()["stage"] == "ISOLATE_OBJECT"
    assert client.get("/api/runs/not-a-uuid").status_code == 404

    review = f"/api/reconstructions/{run['id']}/review"
    assert client.post(review, json={"decision": "MAYBE"}).status_code == 422
    assert client.post(review, json={"decision": "ACCEPTED"}).json()["review"] == "ACCEPTED"
    assert client.post(review, json={"decision": "REJECTED"}).status_code == 409


def test_deleting_captures_and_runs(client):
    run = reconstruct(client)
    capture = f"/api/captures/{run['capture_id']}"

    # httpx would normalise "/api/captures/.." away, so the guard is checked on the service itself.
    captures.delete_capture("..")
    assert (captures.CAPTURES_DIR / run["capture_id"]).is_dir()

    queued = pipeline.Run.create(run["capture_id"])
    assert client.delete(capture).status_code == 409

    queued.data["status"] = "FAILED"
    queued.save()
    assert client.delete(capture).status_code == 204
    assert client.get(capture).status_code == 404

    # Deleting a capture keeps its finished runs.
    assert client.get(f"/api/runs/{run['id']}").status_code == 200

    working = pipeline.Run.create()
    working.data["status"] = "RUNNING"
    working.save()
    assert client.delete(f"/api/reconstructions/{working.data['id']}").status_code == 409

    assert client.delete(f"/api/reconstructions/{run['id']}").status_code == 204
    assert client.get(f"/api/runs/{run['id']}").status_code == 404
    assert not (pipeline.RUNS_DIR / run["id"]).exists()


def test_excluded_frames_are_left_out_of_reconstruction(client, monkeypatch):
    capture = upload(client, count=5).json()
    frames = f"/api/captures/{capture['id']}/frames"
    reconstructions = f"/api/captures/{capture['id']}/reconstructions"

    for frame in capture["frames"]:
        assert frame["included"]
        assert frame["url"].endswith(frame["name"])

    updated = client.put(f"{frames}/frame_00002.jpg", json={"included": False}).json()
    assert [frame["included"] for frame in updated["frames"]] == [True, False, True, True, True]
    assert client.put(f"{frames}/missing.jpg", json={"included": False}).status_code == 404

    used = []

    def copy_inputs(self, sources, *rest):
        for source in sources:
            used.append(source.name)

    monkeypatch.setattr(pipeline.Run, "copy_inputs", copy_inputs)
    client.post(reconstructions)
    pipeline.waiting.join()

    assert used == ["frame_00001.jpg", "frame_00003.jpg", "frame_00004.jpg", "frame_00005.jpg"]

    for name in ("frame_00003.jpg", "frame_00004.jpg"):
        client.put(f"{frames}/{name}", json={"included": False})

    too_few = client.post(reconstructions)
    assert too_few.status_code == 409
    assert "at least 3 frames" in too_few.json()["detail"]

    restored = client.put(f"{frames}/frame_00003.jpg", json={"included": True}).json()
    assert restored["frames"][2]["included"]


def test_failed_reconstruction_reports_the_error(client, monkeypatch):
    def unavailable(*args, **kwargs):
        raise pipeline.ProcessingError("COLMAP missing for API fixture")

    monkeypatch.setattr(pipeline.colmap, "estimate", unavailable)
    run = reconstruct(client)

    assert run["status"] == "FAILED"
    assert "COLMAP missing" in run["error_message"]
    assert run["model_url"] is None

    review = f"/api/reconstructions/{run['id']}/review"
    assert client.post(review, json={"decision": "ACCEPTED"}).status_code == 409


def test_a_stray_run_folder_does_not_break_the_run_list(client):
    run = reconstruct(client)

    strays = {
        "not-a-run": "{}",
        "00000000-0000-4000-8000-000000000000": "half written",
    }
    for name, contents in strays.items():
        (pipeline.RUNS_DIR / name).mkdir()
        (pipeline.RUNS_DIR / name / "metadata.json").write_text(contents)

    listed = client.get(f"/api/captures/{run['capture_id']}/reconstructions")

    assert listed.status_code == 200
    assert [record["id"] for record in listed.json()] == [run["id"]]


def test_dataset_generation_and_export(client):
    run = reconstruct(client)
    base = f"/api/reconstructions/{run['id']}/dataset"
    settings = {"count": 3, "width": 64, "height": 64, "seed": 7}

    # Nothing can be generated before the reconstruction is accepted.
    assert client.get(base).json() is None
    assert client.post(base, json=settings).status_code == 409
    client.post(f"/api/reconstructions/{run['id']}/review", json={"decision": "ACCEPTED"})

    too_many = client.post(base, json={**settings, "count": 5000})
    backwards = client.post(base, json={**settings, "distance_min": 5, "distance_max": 2})
    under_the_table = client.post(base, json={**settings, "elevation_min": -5})
    assert too_many.status_code == 422
    assert "count" in json.dumps(too_many.json())
    assert backwards.status_code == 422
    assert under_the_table.status_code == 422

    # Nothing has been rendered yet.
    assert client.get(f"{base}/export").status_code == 409

    created = client.post(base, json=settings)
    planned = created.json()["planned"]
    assert created.status_code == 201
    assert created.json()["class_label"] == "widget"
    assert [view["id"] for view in planned] == ["view_0001", "view_0002", "view_0003"]

    # The same seed gives the same plan.
    assert client.post(base, json=settings).json()["planned"] == planned

    def render(view_id, box):
        image, mask = rendered(height=64, box=box)
        files = {"image": ("i.jpg", image, "image/jpeg"), "mask": ("m.png", mask, "image/png")}
        return client.put(f"{base}/views/{view_id}", files=files)

    assert render("view_0001", (20, 10, 40, 30)).json() == {"id": "view_0001", "flags": []}
    assert render("view_0002", (0, 10, 40, 30)).json()["flags"] == ["truncated"]
    assert render("view_0003", None).json()["flags"] == ["object_not_visible"]
    assert render("view_9999", None).status_code == 400

    image, mask = rendered(width=32, height=32)
    wrong_size = client.put(f"{base}/views/view_0001", files={"image": image, "mask": mask})
    assert wrong_size.status_code == 400

    views = client.get(base).json()["views"]
    assert views[0]["bbox"] == [20, 10, 20, 20]
    assert views[2]["bbox"] is None
    assert views[2]["mask_url"] is None
    assert client.get(views[0]["image_url"]).status_code == 200
    assert client.get(views[0]["mask_url"]).status_code == 200

    assert client.delete(f"{base}/views/view_0002").status_code == 204
    assert client.delete(f"{base}/views/view_0002").status_code == 404

    remaining = client.get(base).json()["planned"]
    assert [view["id"] for view in remaining] == ["view_0001", "view_0003"]

    exported = client.get(f"{base}/export")
    assert exported.status_code == 200
    assert "widget_dataset.zip" in exported.headers["content-disposition"]

    with zipfile.ZipFile(io.BytesIO(exported.content)) as bundle:
        names = sorted(bundle.namelist())
        annotations = json.loads(bundle.read("annotations.json"))
        generation = json.loads(bundle.read("generation.json"))

    # Only the view with a visible, labelled object is exported.
    assert names == [
        "annotations.json",
        "generation.json",
        "images/view_0001.jpg",
        "masks/view_0001.png",
    ]
    assert annotations["images"] == [
        {"id": 1, "file_name": "images/view_0001.jpg", "width": 64, "height": 64},
    ]
    assert annotations["annotations"][0]["bbox"] == [20, 10, 20, 20]
    assert annotations["annotations"][0]["area"] == 400
    assert annotations["categories"] == [{"id": 1, "name": "widget"}]
    assert generation["config"]["seed"] == 7
    assert generation["views"][0]["generation_parameters"]["background"].startswith("#")


def test_an_export_that_cannot_be_written_reports_507(client, monkeypatch):
    run = reconstruct(client)

    def disk_full(root):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(main.dataset, "export", disk_full)
    response = client.get(f"/api/reconstructions/{run['id']}/dataset/export")

    assert response.status_code == 507
    assert "No space left on device" in response.json()["detail"]


def test_uploads_cut_off_by_a_service_stop_are_marked_failed(client):
    capture = upload(client).json()
    url = f"/api/captures/{capture['id']}"

    with db.connection() as conn:
        conn.execute("UPDATE captures SET status = 'PROCESSING' WHERE id = ?", (capture["id"],))

    # A capture cannot be deleted while it is being processed.
    assert client.delete(url).status_code == 409

    captures.fail_interrupted_captures()
    stopped = client.get(url).json()

    assert stopped["status"] == "FAILED"
    assert "service stopped" in stopped["error_message"]


def test_corrupt_upload(client):
    form = {"name": "bad", "class_name": "bad", "input_type": "IMAGES"}
    corrupt = ("bad.jpg", b"corrupt", "image/jpeg")

    result = client.post("/api/captures", data=form, files=[("files", corrupt)])

    assert result.status_code == 400
    assert "could not be read" in result.json()["detail"]
    assert client.get("/api/captures").json()[0]["status"] == "FAILED"


@pytest.mark.integration
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe not installed")
def test_video_capture(client, video):
    form = {"name": "video", "class_name": "fixture", "input_type": "VIDEO"}
    orbit = ("orbit.mp4", video.read_bytes(), "video/mp4")
    broken = ("bad.mp4", b"broken", "video/mp4")

    result = client.post("/api/captures", data=form, files=[("files", orbit)])

    # Six seconds of video, capped at ten frames a second.
    assert result.status_code == 201, result.text
    assert result.json()["frame_count"] == 60
    assert result.json()["width"] == 1000

    bad = client.post("/api/captures", data=form, files=[("files", broken)])

    assert bad.status_code == 400
    assert "not a readable video" in bad.json()["detail"]
