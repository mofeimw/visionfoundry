"""Plan, label and export a synthetic dataset.

The backend plans every view from a seed. The browser renders each one and uploads the image
with the object's mask, and the backend takes the labels from that mask.
"""
import io
import json
import math
import random
import re
import threading
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from pydantic import Field, model_validator

from . import geometry
from .media import ProcessingError
from .metadata import Camera, GeneratedView, Pose, Record, ViewManifest, atomic_json, contained_file

FOLDER = Path("generated_views")
SPECK_PIXELS = 7
MIN_VISIBLE_FRACTION = 0.002

one_change_at_a_time = threading.Lock()


class DatasetConfig(Record):
    """Distances are in object radii, angles in degrees."""
    count: int = Field(50, ge=1, le=500)
    width: int = Field(640, ge=64, le=2048)
    height: int = Field(480, ge=64, le=2048)
    fov_degrees: float = Field(50, ge=20, le=100)
    distance_min: float = Field(2.5, ge=1.2, le=20)
    distance_max: float = Field(4.0, ge=1.2, le=20)
    elevation_min: float = Field(10, ge=0, le=85)
    elevation_max: float = Field(60, ge=0, le=85)
    brightness_min: float = Field(0.85, ge=0.5, le=1.5)
    brightness_max: float = Field(1.15, ge=0.5, le=1.5)
    backgrounds: list[str] = Field(default_factory=list, max_length=32)
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def ordered_ranges(self):
        if self.distance_min > self.distance_max:
            raise ValueError("distance_min must not exceed distance_max")
        if self.elevation_min > self.elevation_max:
            raise ValueError("elevation_min must not exceed elevation_max")
        if self.brightness_min > self.brightness_max:
            raise ValueError("brightness_min must not exceed brightness_max")

        for colour in self.backgrounds:
            if not re.fullmatch("#[0-9a-fA-F]{6}", colour):
                raise ValueError(f"background {colour!r} is not a #rrggbb colour")

        return self


def camera_rotation(azimuth: float, elevation: float) -> np.ndarray:
    """The camera-to-world rotation of a level camera that circles the origin and looks at it."""
    turn = geometry.axis_angle([0, 1, 0], -azimuth)
    tilt = geometry.axis_angle([1, 0, 0], -elevation)
    return geometry.multiply(turn, tilt)


def plan_views(config: DatasetConfig) -> list[dict]:
    """The camera pose, brightness and background of every image."""
    rng = random.Random(config.seed)
    focal = config.height / 2 / math.tan(math.radians(config.fov_degrees) / 2)
    views = []

    for index in range(1, config.count + 1):
        # One view in each equal slice of the circle, so every side is covered.
        azimuth = 360 * (index - rng.random()) / config.count
        elevation = rng.uniform(config.elevation_min, config.elevation_max)
        distance = rng.uniform(config.distance_min, config.distance_max)
        rotation = camera_rotation(azimuth, elevation)
        brightness = rng.uniform(config.brightness_min, config.brightness_max)

        if config.backgrounds:
            background = rng.choice(config.backgrounds)
        else:
            background = f"#{rng.randrange(1 << 24):06x}"

        forward = geometry.rotate(rotation, [0, 0, 1])
        position = -distance * forward

        views.append({
            "id": f"view_{index:04d}",
            "position": position.tolist(),
            "rotation_wxyz": rotation.tolist(),
            "focal_pixels": focal,
            "width": config.width,
            "height": config.height,
            "azimuth_degrees": azimuth,
            "elevation_degrees": elevation,
            "distance": distance,
            "brightness": brightness,
            "background": background,
        })

    return views


def load_plan(root: Path) -> dict | None:
    path = root / FOLDER / "plan.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def load_manifest(root: Path) -> ViewManifest:
    path = root / FOLDER / "metadata.json"
    return ViewManifest.model_validate_json(path.read_text())


def save_manifest(root: Path, manifest: ViewManifest) -> None:
    atomic_json(root / FOLDER / "metadata.json", manifest.model_dump(mode="json"))


def start(root: Path, run_id: str, config: DatasetConfig, class_label: str) -> None:
    """Begin a new dataset for a run, replacing any earlier one."""
    plan = {
        "config": config.model_dump(),
        "class_label": class_label,
        "views": plan_views(config),
    }

    with one_change_at_a_time:
        for old in (root / FOLDER / "images").glob("*"):
            old.unlink()
        for old in (root / FOLDER / "masks").glob("*"):
            old.unlink()

        atomic_json(root / FOLDER / "plan.json", plan)
        save_manifest(root, ViewManifest(run_id=run_id))


def planned_view(plan: dict | None, view_id: str) -> dict | None:
    if plan is None:
        return None

    for view in plan["views"]:
        if view["id"] == view_id:
            return view

    return None


def decode(data: bytes, what: str, size: tuple[int, int], expected_format: str) -> Image.Image:
    """Open an uploaded picture, insisting on the planned format and size."""
    try:
        picture = Image.open(io.BytesIO(data))
        picture.load()
    except (OSError, Image.DecompressionBombError):
        raise ProcessingError(f"{what} is not a readable image.")

    if picture.format != expected_format:
        raise ProcessingError(f"{what} must be a {expected_format} image.")
    if picture.size != size:
        raise ProcessingError(f"{what} must be {size[0]}x{size[1]} pixels.")

    return picture


def clean_mask(picture: Image.Image) -> Image.Image:
    """Black and white, without the specks stray splats leave around the object."""
    binary = picture.convert("L").point(lambda value: 255 if value > 127 else 0)
    eroded = binary.filter(ImageFilter.MinFilter(SPECK_PIXELS))
    return eroded.filter(ImageFilter.MaxFilter(SPECK_PIXELS))


def labels_from(
    mask: Image.Image,
    class_label: str,
    mask_path: str,
) -> tuple[list[dict], list[str]]:
    """The annotation and flags for a cleaned mask. The box is exactly the mask's extent."""
    width, height = mask.size
    object_pixels = mask.histogram()[255]

    if object_pixels < MIN_VISIBLE_FRACTION * width * height:
        return [], ["object_not_visible"]

    left, top, right, bottom = mask.getbbox()
    annotation = {
        "class_label": class_label,
        "bbox_xywh": [left, top, right - left, bottom - top],
        "mask_path": mask_path,
        "source": "rendered object mask",
    }

    touches_edge = left == 0 or top == 0 or right == width or bottom == height
    if touches_edge:
        return [annotation], ["truncated"]
    return [annotation], []


def label_view(root: Path, view_id: str, image: bytes, mask: bytes) -> GeneratedView:
    """Store one rendered view and label it from its mask, where white is the object."""
    plan = load_plan(root)
    planned = planned_view(plan, view_id)
    if planned is None:
        raise ProcessingError(f"View {view_id} is not part of this dataset.")

    width = planned["width"]
    height = planned["height"]
    focal = planned["focal_pixels"]
    image_path = FOLDER / "images" / f"{view_id}.jpg"
    mask_path = FOLDER / "masks" / f"{view_id}.png"

    cleaned = clean_mask(decode(mask, f"Mask for {view_id}", (width, height), "PNG"))
    decode(image, f"Image for {view_id}", (width, height), "JPEG")
    annotations, flags = labels_from(cleaned, plan["class_label"], mask_path.as_posix())

    # Poses are stored world-to-camera, as COLMAP stores them.
    to_camera = geometry.conjugate(planned["rotation_wxyz"])
    translation = -geometry.rotate(to_camera, planned["position"])
    pose = Pose(quaternion_wxyz=tuple(to_camera), translation=tuple(translation))

    view = GeneratedView(
        id=view_id,
        image_path=image_path.as_posix(),
        camera=Camera(model="PINHOLE", width=width, height=height,
                      params=[focal, focal, width / 2, height / 2]),
        pose=pose,
        camera_center_world=pose.camera_center(),
        annotations=annotations,
        flags=flags,
        generation_parameters={
            "azimuth_degrees": planned["azimuth_degrees"],
            "elevation_degrees": planned["elevation_degrees"],
            "distance": planned["distance"],
            "brightness": planned["brightness"],
            "background": planned["background"],
        },
    )

    with one_change_at_a_time:
        # The dataset may have been replanned while this upload was being checked.
        if planned_view(load_plan(root), view_id) != planned:
            raise ProcessingError(f"View {view_id} changed while it was uploading.")

        (root / image_path).write_bytes(image)
        cleaned.save(root / mask_path)

        manifest = load_manifest(root)
        manifest.views = [old for old in manifest.views if old.id != view_id]
        manifest.views.append(view)
        save_manifest(root, manifest)

    return view


def remove_view(root: Path, view_id: str) -> bool:
    """Drop one view from the dataset and its plan. Returns whether it existed."""
    with one_change_at_a_time:
        plan = load_plan(root)
        if planned_view(plan, view_id) is None:
            return False

        plan["views"] = [view for view in plan["views"] if view["id"] != view_id]
        atomic_json(root / FOLDER / "plan.json", plan)

        manifest = load_manifest(root)
        manifest.views = [view for view in manifest.views if view.id != view_id]
        save_manifest(root, manifest)

        (root / FOLDER / "images" / f"{view_id}.jpg").unlink(missing_ok=True)
        (root / FOLDER / "masks" / f"{view_id}.png").unlink(missing_ok=True)

    return True


def run_length_mask(mask: Image.Image) -> dict:
    """COCO's uncompressed RLE: run lengths down each column, starting with background."""
    pixels = np.asarray(mask.convert("L")) > 127
    column_by_column = pixels.T.ravel()

    changes = np.flatnonzero(np.diff(column_by_column)) + 1
    edges = np.concatenate([[0], changes, [column_by_column.size]])
    counts = np.diff(edges).tolist()

    if column_by_column[0]:
        counts = [0] + counts

    return {"size": [mask.height, mask.width], "counts": counts}


def archive_names(view: GeneratedView) -> tuple[str, str]:
    """Where a view's image and mask go inside the exported zip."""
    return f"images/{view.id}.jpg", f"masks/{view.id}.png"


def coco(root: Path, manifest: ViewManifest, class_label: str) -> dict:
    """COCO detection and segmentation annotations for every view whose object is visible."""
    images = []
    annotations = []

    for view in manifest.views:
        if not view.annotations:
            continue

        annotation = view.annotations[0]
        image_id = len(images) + 1
        image_name, _ = archive_names(view)

        with Image.open(contained_file(root, annotation.mask_path)) as mask:
            segmentation = run_length_mask(mask)

        images.append({
            "id": image_id,
            "file_name": image_name,
            "width": view.camera.width,
            "height": view.camera.height,
        })
        annotations.append({
            "id": image_id,
            "image_id": image_id,
            "category_id": 1,
            "bbox": list(annotation.bbox_xywh),
            "segmentation": segmentation,
            "area": sum(segmentation["counts"][1::2]),
            "iscrowd": 0,
        })

    return {
        "info": {"description": "VisionFoundry synthetic dataset", "run_id": manifest.run_id},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": class_label}],
    }


def export(root: Path) -> Path:
    """Zip the labelled images and masks, their COCO annotations and the generation settings."""
    with one_change_at_a_time:
        plan = load_plan(root)
        manifest = load_manifest(root)
        labelled = [view for view in manifest.views if view.annotations]

        if plan is None or not labelled:
            raise ProcessingError("There are no labelled images to export yet.")

        generation = {
            "run_id": manifest.run_id,
            "class_label": plan["class_label"],
            "config": plan["config"],
            "views": [view.model_dump(mode="json") for view in labelled],
        }

        # Written aside, then swapped in, so a download of the previous zip is not cut short.
        destination = root / FOLDER / "dataset.zip"
        temporary = destination.with_suffix(".tmp")

        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as bundle:
                for view in labelled:
                    image_name, mask_name = archive_names(view)
                    bundle.write(contained_file(root, view.image_path), image_name)
                    bundle.write(contained_file(root, view.annotations[0].mask_path), mask_name)

                annotations = coco(root, manifest, plan["class_label"])
                bundle.writestr("annotations.json", json.dumps(annotations))
                bundle.writestr("generation.json", json.dumps(generation, indent=2))

            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    return destination
