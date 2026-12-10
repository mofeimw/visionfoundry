import shutil

import pytest

from app import pipeline
from app.config import BRUSH_EXECUTABLE, COLMAP_EXECUTABLE
from app.pipeline import Run, frontend_record
from app.splatting import inspect_ply
from conftest import PHOTOS


@pytest.mark.integration
@pytest.mark.skipif(not shutil.which(COLMAP_EXECUTABLE), reason="COLMAP CLI not installed")
@pytest.mark.skipif(not shutil.which(BRUSH_EXECUTABLE), reason="Brush trainer not installed")
def test_real_reconstruction_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS_DIR", tmp_path)
    run = Run.create()

    data = run.execute(PHOTOS, "IMAGES", steps=300)

    assert data["status"] == "COMPLETED", data["error"]
    assert data["camera_estimation"]["registered_frames"] == len(PHOTOS)
    assert data["camera_estimation"]["point_count"] > 0

    prepared = run.root / data["splatting_input"]["input_directory"]
    cameras = data["splatting_input"]["camera_validation"]["cameras"]
    assert (prepared / "sparse/0/cameras.bin").is_file()
    assert all(camera["model"] == "PINHOLE" for camera in cameras.values())

    model = run.root / "reconstruction/model"
    scene_gaussians = data["object"]["scene_gaussians"]
    object_gaussians = data["object"]["object_gaussians"]
    assert sorted(path.name for path in model.iterdir()) == ["object.ply", "scene.ply", "splat.ply"]
    assert inspect_ply(model / "splat.ply")["gaussian_count"] == scene_gaussians
    assert inspect_ply(model / "object.ply")["gaussian_count"] == object_gaussians
    assert data["splat"]["gaussian_count"] == scene_gaussians
    assert 0 < object_gaussians < scene_gaussians

    assert frontend_record(run)["status"] == "READY"
