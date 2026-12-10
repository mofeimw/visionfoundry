"""Captures: an uploaded video or set of photos, and the frames taken from it."""
import json
import shutil
import threading
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from ..config import CAPTURES_DIR, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from ..db import connection, now_iso
from ..media import ProcessingError, choose_interval, extract_video, inspect_image, probe_video
from ..metadata import atomic_json
from ..schemas import Capture, Frame, InputType

frames_lock = threading.Lock()


def frames_file(capture_id: str) -> Path:
    return CAPTURES_DIR / capture_id / "frames_metadata.json"


def read_frames(capture_id: str) -> list[Frame]:
    path = frames_file(capture_id)
    if not path.is_file():
        return []

    frames = []

    for record in json.loads(path.read_text())["frames"]:
        name = record["path"]
        frames.append(Frame(
            name=name,
            url=f"/media/captures/{capture_id}/frames/{name}",
            warnings=record["warnings"],
            included=record.get("included", True),
        ))

    return frames


def to_capture(row) -> Capture:
    return Capture(**dict(row), frames=read_frames(row["id"]))


def get_capture(capture_id: str) -> Capture | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()

    if row is None:
        return None
    return to_capture(row)


def list_captures() -> list[Capture]:
    with connection() as conn:
        rows = conn.execute("SELECT * FROM captures ORDER BY created_at DESC").fetchall()

    return [to_capture(row) for row in rows]


def delete_capture(capture_id: str) -> bool:
    """Delete a capture's row and folder. Returns whether the capture existed."""
    with connection() as conn:
        deleted = conn.execute("DELETE FROM captures WHERE id = ?", (capture_id,)).rowcount

    # Only ever remove the folder of a capture that existed.
    if deleted:
        shutil.rmtree(CAPTURES_DIR / capture_id, ignore_errors=True)

    return bool(deleted)


def included_frames(capture_id: str) -> list[Path]:
    """The frame files a reconstruction of this capture should use, in order."""
    folder = CAPTURES_DIR / capture_id / "frames"
    return [folder / frame.name for frame in read_frames(capture_id) if frame.included]


def set_frame_included(capture_id: str, name: str, included: bool) -> Capture | None:
    """Include or exclude one frame. Returns None when there is no such frame."""
    path = frames_file(capture_id)
    if not path.is_file():
        return None

    with frames_lock:
        contents = json.loads(path.read_text())

        for record in contents["frames"]:
            if record["path"] == name:
                record["included"] = included
                atomic_json(path, contents)
                return get_capture(capture_id)

    return None


def fail_interrupted_captures() -> None:
    message = "The service stopped while this upload was being processed. Upload it again."

    with connection() as conn:
        conn.execute(
            "UPDATE captures SET status = 'FAILED', error_message = ? WHERE status = 'PROCESSING'",
            (message,),
        )


def update(capture_id: str, **columns) -> None:
    assignments = ", ".join(f"{column} = ?" for column in columns)

    with connection() as conn:
        conn.execute(
            f"UPDATE captures SET {assignments} WHERE id = ?",
            (*columns.values(), capture_id),
        )


def save_upload(upload: UploadFile, folder: Path, extensions: set[str]) -> Path:
    name = Path(upload.filename or "").name
    if Path(name).suffix.lower() not in extensions:
        supported = ", ".join(sorted(extensions))
        raise ProcessingError(f"{name or 'The upload'} is not a supported format ({supported}).")

    path = folder / name
    if path.exists():
        raise ProcessingError(f"Two files are both named {name}.")

    with path.open("wb") as stream:
        shutil.copyfileobj(upload.file, stream)

    return path


def ingest_video(upload: UploadFile, folder: Path, log) -> dict:
    video = save_upload(upload, folder / "original", VIDEO_EXTENSIONS)

    try:
        probed = probe_video(video, log)
    except ProcessingError:
        raise ProcessingError(f"{video.name} is not a readable video.")

    interval = choose_interval(probed["duration"])
    frames = extract_video(video, folder / "frames", interval, log)

    atomic_json(folder / "frames_metadata.json", {"interval_seconds": interval, "frames": frames})

    return {
        "source_filename": video.name,
        "frame_count": len(frames),
        "width": probed["width"],
        "height": probed["height"],
        "duration_seconds": probed["duration"],
    }


def ingest_photos(uploads: list[UploadFile], folder: Path) -> dict:
    frames = []

    for number, upload in enumerate(uploads, start=1):
        original = save_upload(upload, folder / "original", IMAGE_EXTENSIONS)
        frame = inspect_image(original)
        frame["path"] = f"frame_{number:05d}{original.suffix.lower()}"
        shutil.copy2(original, folder / "frames" / frame["path"])
        frames.append(frame)

    atomic_json(folder / "frames_metadata.json", {"frames": frames})

    return {
        "source_filename": Path(uploads[0].filename or "").name,
        "frame_count": len(frames),
    }


def create_capture(
    name: str,
    class_name: str,
    input_type: InputType,
    files: list[UploadFile],
) -> Capture:
    name = name.strip()
    class_name = class_name.strip()

    if not name or not class_name:
        raise ProcessingError("A name and a class label are required.")
    if input_type == InputType.VIDEO and len(files) != 1:
        raise ProcessingError("Upload exactly one video.")

    capture_id = str(uuid4())
    folder = CAPTURES_DIR / capture_id
    (folder / "original").mkdir(parents=True)
    (folder / "frames").mkdir()

    def log(event, **fields):
        entry = {"time": now_iso(), "event": event, **fields}
        with (folder / "pipeline.log").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")

    with connection() as conn:
        conn.execute(
            "INSERT INTO captures (id, name, class_name, input_type, status, created_at) "
            "VALUES (?, ?, ?, ?, 'PROCESSING', ?)",
            (capture_id, name, class_name, input_type.value, now_iso()),
        )

    try:
        if input_type == InputType.VIDEO:
            details = ingest_video(files[0], folder, log)
        else:
            details = ingest_photos(files, folder)
    except Exception as error:
        update(capture_id, status="FAILED", error_message=str(error))
        raise

    update(capture_id, status="READY", **details)
    return get_capture(capture_id)
