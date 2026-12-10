"""The records of a generated dataset as stored on disk, and helpers for its files."""
import json
import os
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import geometry
from .media import ProcessingError

PARAMETER_COUNTS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "FULL_OPENCV": 12,
    "OPENCV_FISHEYE": 8,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "FOV": 5,
    "THIN_PRISM_FISHEYE": 12,
}
TWO_FOCAL_MODELS = (
    "PINHOLE",
    "OPENCV",
    "FULL_OPENCV",
    "OPENCV_FISHEYE",
    "FOV",
    "THIN_PRISM_FISHEYE",
)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Camera(Record):
    """A COLMAP camera: its model name, image size and that model's parameters."""
    model: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    params: list[float]

    @model_validator(mode="after")
    def intrinsics(self):
        if self.model not in PARAMETER_COUNTS:
            raise ValueError(f"Unknown camera model {self.model}")
        if len(self.params) != PARAMETER_COUNTS[self.model]:
            raise ValueError("Wrong number of camera parameters")
        if self.params[0] <= 0:
            raise ValueError("Focal lengths must be positive")
        if self.model in TWO_FOCAL_MODELS and self.params[1] <= 0:
            raise ValueError("Focal lengths must be positive")
        return self


class Pose(Record):
    convention: Literal["COLMAP_WORLD_TO_CAMERA"] = "COLMAP_WORLD_TO_CAMERA"
    quaternion_wxyz: tuple[float, float, float, float]
    translation: tuple[float, float, float]

    @field_validator("quaternion_wxyz")
    @classmethod
    def unit_quaternion(cls, value):
        length_squared = sum(part * part for part in value)
        if abs(length_squared - 1) > 1e-3:
            raise ValueError("Quaternion must have unit norm")
        return value

    def camera_center(self) -> list[float]:
        """Where the camera is, in world coordinates."""
        to_world = geometry.conjugate(self.quaternion_wxyz)
        return (-geometry.rotate(to_world, self.translation)).tolist()

    def forward(self) -> list[float]:
        """Viewing direction in world coordinates."""
        to_world = geometry.conjugate(self.quaternion_wxyz)
        return geometry.rotate(to_world, [0, 0, 1]).tolist()


def relative_path(value: str) -> str:
    """Insist on a path relative to the run folder."""
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("Paths must be relative to the run directory")
    return value


class Annotation(Record):
    class_label: str = Field(min_length=1)
    bbox_xywh: tuple[float, float, float, float] | None = None
    mask_path: str | None = None
    source: str = Field(min_length=1)

    @field_validator("mask_path")
    @classmethod
    def paths(cls, value):
        if value is None:
            return None
        return relative_path(value)

    @model_validator(mode="after")
    def content(self):
        if self.bbox_xywh is None and self.mask_path is None:
            raise ValueError("Annotation needs a real box or mask")

        if self.bbox_xywh is not None:
            x, y, width, height = self.bbox_xywh
            if min(x, y) < 0 or min(width, height) <= 0:
                raise ValueError("Bounding box needs a nonnegative origin and a positive size")

        return self


class GeneratedView(Record):
    id: str = Field(min_length=1)
    image_path: str
    camera: Camera
    pose: Pose
    camera_center_world: tuple[float, float, float] | None = None
    annotations: list[Annotation] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    generation_parameters: dict = Field(default_factory=dict)

    _path = field_validator("image_path")(relative_path)

    @model_validator(mode="after")
    def bounds(self):
        derived = self.pose.camera_center()

        if self.camera_center_world is not None:
            for stored, own in zip(self.camera_center_world, derived):
                if abs(stored - own) > 1e-6:
                    raise ValueError("Camera center disagrees with pose")
        self.camera_center_world = tuple(derived)

        for annotation in self.annotations:
            if annotation.bbox_xywh is None:
                continue
            x, y, width, height = annotation.bbox_xywh
            if x + width > self.camera.width or y + height > self.camera.height:
                raise ValueError("Bounding box exceeds image dimensions")

        return self


class ViewManifest(Record):
    schema_version: Literal[1] = 1
    run_id: str
    views: list[GeneratedView] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique(self):
        ids = {view.id for view in self.views}
        paths = {view.image_path for view in self.views}
        if len(ids) != len(self.views) or len(paths) != len(self.views):
            raise ValueError("View IDs and image paths must be unique")
        return self


def contained_file(root: Path, relative: str) -> Path:
    """The file at `relative` inside `root`, refusing a path that leads outside it."""
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise ProcessingError(f"Missing file or path outside run: {relative}")
    return target


def atomic_json(path: Path, payload: dict) -> None:
    """Write JSON through a temporary file, so a crash never leaves a half-written one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
