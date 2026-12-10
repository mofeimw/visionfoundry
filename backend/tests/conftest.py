import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import colmap, scene, splatting

PHOTOS = sorted((Path(__file__).parent / "fixtures/south_building/images").glob("*.jpg"))


def ignore(*args, **kwargs):
    pass


@pytest.fixture
def photos():
    return PHOTOS[:3]


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    """A six-second video of the fixture photos, two a second."""
    path = tmp_path_factory.mktemp("video") / "orbit.mp4"
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel", "error",
        "-framerate", "2",
        "-i", str(PHOTOS[0].parent / "frame_%05d.jpg"),
        "-r", "30",
        "-pix_fmt", "yuv420p",
        str(path),
    ]
    subprocess.run(args, check=True)
    return path


@pytest.fixture
def fake_tools(monkeypatch):
    """Replace COLMAP, the trainer, and object isolation with instant stand-ins."""

    def estimate(images, output, log, single_camera, min_registered):
        return {
            "registered_frames": len(list(images.glob("*.jpg"))),
            "sparse_model": "colmap/sparse/0",
            "matcher": "default",
        }

    def prepare_splatting(images, root, model, log):
        return {"input_directory": "reconstruction/input", "camera_validation": {"images": []}}

    def point_positions(path):
        return np.zeros((0, 3))

    def locate_object(points, centers, forwards):
        return {
            "origin": [0.0, 0.0, 0.0],
            "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "scale": 1.0,
            "radius": 0.9,
            "half_height": 0.4,
            "table_clearance": 0.03,
            "coverage_degrees": 360.0,
            "object_points": 50,
        }

    def train(dataset, output, log, *, steps, on_progress):
        output.mkdir(parents=True)
        (output / "splat.ply").write_bytes(b"fixture")
        on_progress(steps, steps)

        return {
            "model": "splat.ply",
            "steps": steps,
            "trainer": "fixture",
            "gaussian_count": 7,
            "bytes": 7,
            "training_seconds": 0.0,
        }

    def isolate(model, frame, scene_path, object_path):
        scene_path.write_bytes(b"scene")
        object_path.write_bytes(b"object")
        return {"scene_gaussians": 7, "object_gaussians": 5}

    monkeypatch.setattr(colmap, "estimate", estimate)
    monkeypatch.setattr(colmap, "prepare_splatting", prepare_splatting)
    monkeypatch.setattr(colmap, "point_positions", point_positions)
    monkeypatch.setattr(scene, "locate_object", locate_object)
    monkeypatch.setattr(splatting, "train", train)
    monkeypatch.setattr(scene, "isolate", isolate)


def rendered(width=64, height=48, box=(20, 10, 40, 30)) -> tuple[bytes, bytes]:
    """A stand-in for one browser render: a JPEG image, and a PNG mask with a white box."""
    image = io.BytesIO()
    Image.new("RGB", (width, height), "#336699").save(image, "JPEG")

    picture = Image.new("L", (width, height))
    if box:
        left, top, right, bottom = box
        ImageDraw.Draw(picture).rectangle((left, top, right - 1, bottom - 1), fill=255)

    mask = io.BytesIO()
    picture.save(mask, "PNG")

    return image.getvalue(), mask.getvalue()
