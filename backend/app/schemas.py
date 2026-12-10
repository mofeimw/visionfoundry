"""The capture as the API returns it."""
from enum import Enum

from pydantic import BaseModel


class InputType(str, Enum):
    VIDEO = "VIDEO"
    IMAGES = "IMAGES"


class CaptureStatus(str, Enum):
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class Frame(BaseModel):
    """One frame of a capture. An excluded frame stays on disk but is left out of reconstruction."""
    name: str
    url: str
    warnings: list[str]
    included: bool


class Capture(BaseModel):
    id: str
    name: str
    class_name: str
    input_type: InputType
    status: CaptureStatus
    created_at: str
    source_filename: str | None
    frame_count: int
    width: int | None
    height: int | None
    duration_seconds: float | None
    error_message: str | None
    frames: list[Frame]
