import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from app import dataset, geometry
from app.dataset import DatasetConfig
from app.media import ProcessingError
from conftest import rendered

ARCHIVE = [
    "annotations.json",
    "generation.json",
    "images/view_0001.jpg",
    "masks/view_0001.png",
]


def test_plan_is_reproducible_and_within_the_configured_ranges():
    config = DatasetConfig(
        count=40,
        distance_min=2,
        distance_max=3,
        elevation_min=20,
        elevation_max=40,
        backgrounds=["#ffffff", "#000000"],
        seed=5,
    )
    views = dataset.plan_views(config)

    assert views == dataset.plan_views(config)
    assert views != dataset.plan_views(config.model_copy(update={"seed": 6}))

    for view in views:
        assert 2 <= view["distance"] <= 3
        assert 20 <= view["elevation_degrees"] <= 40
        assert 0.85 <= view["brightness"] <= 1.15
        assert view["background"] in config.backgrounds

        position = np.array(view["position"])
        rotation = view["rotation_wxyz"]
        assert np.linalg.norm(position) == pytest.approx(view["distance"])

        # The camera is above the table (up is -y), looks at the object, and holds the image level.
        assert position[1] < 0
        assert geometry.rotate(rotation, [0, 0, 1]) == pytest.approx(-geometry.unit(position))
        assert geometry.rotate(rotation, [1, 0, 0])[1] == pytest.approx(0, abs=1e-9)
        assert geometry.rotate(rotation, [0, 1, 0])[1] > 0

    random_colours = {view["background"] for view in dataset.plan_views(DatasetConfig(count=5))}
    assert len(random_colours) == 5


def test_views_cover_every_side():
    views = dataset.plan_views(DatasetConfig(count=36, seed=2))
    slices = [int(view["azimuth_degrees"] // 10) for view in views]

    # One view in every 10 degree slice.
    assert slices == list(range(36))


@pytest.mark.parametrize("settings", [
    {"count": 0},
    {"width": 4096},
    {"fov_degrees": 170},
    {"distance_min": 0.5},
    {"elevation_min": 50, "elevation_max": 20},
    {"brightness_max": 3},
    {"backgrounds": ["blue"]},
    {"backgrounds": ["#12345g"]},
    {"unknown": 1},
])
def test_out_of_range_settings_are_rejected(settings):
    with pytest.raises(ValidationError):
        DatasetConfig(**settings)


@pytest.fixture
def started(tmp_path):
    """A run folder with a two-view dataset planned and nothing rendered yet."""
    for folder in ("images", "masks"):
        (tmp_path / "generated_views" / folder).mkdir(parents=True)

    dataset.start(tmp_path, "run", DatasetConfig(count=2, width=64, height=64), "mug")
    return tmp_path


def test_labels_come_from_the_mask(started):
    view = dataset.label_view(started, "view_0001", *rendered(height=64, box=(8, 16, 24, 48)))

    assert view.annotations[0].bbox_xywh == (8, 16, 16, 32)
    assert view.annotations[0].class_label == "mug"
    assert view.flags == []

    # The stored pose puts the camera where it was planned, in COLMAP's world-to-camera convention.
    planned = dataset.load_plan(started)["views"][0]
    assert view.pose.camera_center() == pytest.approx(planned["position"])

    truncated = dataset.label_view(started, "view_0002", *rendered(height=64, box=(8, 16, 24, 64)))
    assert truncated.flags == ["truncated"]

    hidden = dataset.label_view(started, "view_0002", *rendered(height=64, box=(8, 16, 9, 17)))
    assert hidden.flags == ["object_not_visible"]

    stored = dataset.load_manifest(started).views
    assert [view.id for view in stored] == ["view_0001", "view_0002"]

    with pytest.raises(ProcessingError, match="not a readable image"):
        dataset.label_view(started, "view_0001", b"junk", b"junk")

    # A bad upload leaves the stored view alone.
    assert dataset.load_manifest(started).views[0].annotations


def test_run_length_encoding_matches_the_mask():
    _, mask = rendered(width=6, height=4, box=(1, 1, 3, 3))
    encoded = dataset.run_length_mask(Image.open(io.BytesIO(mask)))

    # Counted down each column, starting with background.
    assert encoded == {"size": [4, 6], "counts": [5, 2, 2, 2, 13]}

    full = Image.new("L", (2, 2), 255)
    assert dataset.run_length_mask(full)["counts"] == [0, 4]


def test_every_exported_box_encloses_its_mask(started):
    dataset.label_view(started, "view_0001", *rendered(height=64, box=(8, 16, 24, 48)))

    labels = dataset.coco(started, dataset.load_manifest(started), "mug")
    annotation = labels["annotations"][0]
    _, _, width, height = annotation["bbox"]

    assert annotation["area"] == 16 * 32
    assert annotation["area"] == width * height
    assert sum(annotation["segmentation"]["counts"]) == 64 * 64
    assert labels["images"][0]["file_name"] == "images/view_0001.jpg"
    assert json.dumps(labels)


def test_nothing_labelled_cannot_be_exported(started):
    dataset.label_view(started, "view_0001", *rendered(height=64, box=(8, 16, 9, 17)))

    with pytest.raises(ProcessingError, match="no labelled images"):
        dataset.export(started)


def test_a_view_replanned_or_removed_while_uploading_is_not_stored(started, monkeypatch):
    clean = dataset.clean_mask

    def replan_meanwhile(picture):
        dataset.start(started, "run", DatasetConfig(count=2, width=64, height=64, seed=1), "mug")
        return clean(picture)

    def remove_meanwhile(picture):
        dataset.remove_view(started, "view_0002")
        return clean(picture)

    monkeypatch.setattr(dataset, "clean_mask", replan_meanwhile)
    with pytest.raises(ProcessingError, match="changed while it was uploading"):
        dataset.label_view(started, "view_0001", *rendered(height=64))

    monkeypatch.setattr(dataset, "clean_mask", remove_meanwhile)
    with pytest.raises(ProcessingError, match="changed while it was uploading"):
        dataset.label_view(started, "view_0002", *rendered(height=64))

    assert dataset.load_manifest(started).views == []
    assert not list((started / "generated_views" / "images").iterdir())


def test_uploads_must_be_the_planned_format_and_size(started, monkeypatch):
    image, mask = rendered(height=64)

    with pytest.raises(ProcessingError, match="Image for view_0001 must be a JPEG"):
        dataset.label_view(started, "view_0001", mask, mask)

    with pytest.raises(ProcessingError, match="Mask for view_0001 must be a PNG"):
        dataset.label_view(started, "view_0001", image, image)

    # 64x64 is now far over Pillow's limit.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(ProcessingError, match="not a readable image"):
        dataset.label_view(started, "view_0001", image, mask)


def test_specks_stay_out_of_the_box():
    picture = Image.new("L", (64, 64))
    picture.paste(255, (8, 16, 24, 48))
    picture.paste(255, (60, 2, 62, 4))  # a stray 2x2 speck far from the object

    annotations, flags = dataset.labels_from(dataset.clean_mask(picture), "mug", "mask.png")

    assert annotations[0]["bbox_xywh"] == [8, 16, 16, 32]
    assert flags == []


def test_a_tiny_object_is_not_labelled():
    # 100 pixels: under 0.2% of the image, but wider than a speck.
    picture = Image.new("L", (640, 480))
    picture.paste(255, (300, 200, 310, 210))

    cleaned = dataset.clean_mask(picture)

    assert cleaned.getbbox() is not None
    assert dataset.labels_from(cleaned, "mug", "mask.png") == ([], ["object_not_visible"])


def test_export_replaces_the_zip_in_one_step(started):
    dataset.label_view(started, "view_0001", *rendered(height=64, box=(8, 16, 24, 48)))
    first = dataset.export(started)

    # A download is still reading the first zip while the dataset is exported again.
    with first.open("rb") as earlier:
        assert dataset.export(started) == first

        with zipfile.ZipFile(earlier) as bundle:
            assert bundle.testzip() is None
            assert sorted(bundle.namelist()) == ARCHIVE
