"""A reconstruction run: the stages from a capture's frames to an isolated object model."""
import json
import logging
import math
import queue
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np

from . import colmap, scene, splatting
from .config import (
    FRAME_INTERVAL_SECONDS,
    IMAGE_EXTENSIONS,
    RUNS_DIR,
    TRAIN_STEPS,
    VIDEO_EXTENSIONS,
)
from .db import now_iso
from .media import (
    ProcessingError,
    choose_interval,
    extract_video,
    prepare_images,
    probe_video,
    validate_file,
)
from .metadata import Pose, ViewManifest, atomic_json

logger = logging.getLogger(__name__)

MIN_FRAMES = 3
FULL_ORBIT_DEGREES = 270


class Run:
    """One reconstruction. Its state lives in metadata.json inside its own folder."""

    def __init__(self, root: Path, data: dict):
        self.root = root
        self.data = data

    @classmethod
    def create(cls, capture_id: str | None = None, runs_dir: Path | None = None) -> "Run":
        run_id = str(uuid4())
        root = (runs_dir or RUNS_DIR) / run_id

        for folder in ("inputs", "frames", "colmap", "reconstruction"):
            (root / folder).mkdir(parents=True)
        for folder in ("images", "masks"):
            (root / "generated_views" / folder).mkdir(parents=True)

        run = cls(root, {
            "schema_version": 1,
            "id": run_id,
            "capture_id": capture_id,
            "created_at": now_iso(),
            "status": "PENDING",
            "stage": None,
            "stages": [],
            "error": None,
            "warnings": [],
            "elapsed_seconds": 0,
            "inputs": [],
            "frames": [],
            "frame_interval_seconds": None,
            "camera_estimation": None,
            "splatting_input": None,
            "object": None,
            "training": None,
            "splat": None,
            "reconstruction_artifacts": [],
            "review": "PENDING",
        })
        run.save()

        manifest = ViewManifest(run_id=run_id)
        atomic_json(root / "generated_views" / "metadata.json", manifest.model_dump(mode="json"))

        return run

    @classmethod
    def load(cls, run_id: str, runs_dir: Path | None = None) -> "Run":
        if str(UUID(run_id)) != run_id:
            raise ValueError("Invalid run ID")

        root = (runs_dir or RUNS_DIR) / run_id
        data = json.loads((root / "metadata.json").read_text())
        return cls(root, data)

    def save(self) -> None:
        atomic_json(self.root / "metadata.json", self.data)

    def log(self, event: str, **fields) -> None:
        record = {
            "time": now_iso(),
            "run_id": self.data["id"],
            "stage": self.data["stage"],
            "event": event,
            **fields,
        }

        with (self.root / "pipeline.log").open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    def warn(self, message: str) -> None:
        self.data["warnings"].append(message)

    def stage(self, name: str, action) -> None:
        """Run one stage, recording when it started and how it ended."""
        entry = {"name": name, "status": "RUNNING", "started_at": now_iso()}
        self.data["stage"] = name
        self.data["stages"].append(entry)
        self.save()
        self.log("stage_started")

        try:
            action()
            entry["status"] = "COMPLETED"
        except Exception:
            entry["status"] = "FAILED"
            raise
        finally:
            entry["finished_at"] = now_iso()
            self.save()
            self.log("stage_finished", status=entry["status"])

    def execute(
        self,
        sources: list[Path],
        input_type: str,
        *,
        interval: float | None = FRAME_INTERVAL_SECONDS,
        steps: int = TRAIN_STEPS,
    ) -> dict:
        """Run every stage in order. A failure is recorded in the run, not raised."""
        if self.data["status"] != "PENDING":
            raise ProcessingError("A run executes only once. Start a new run to retry.")

        started = time.monotonic()
        self.data["status"] = "RUNNING"
        self.save()

        try:
            self.stage("VALIDATE_INPUTS", lambda: self.copy_inputs(sources, input_type, interval))
            self.stage("PREPARE_FRAMES", lambda: self.prepare_frames(input_type, interval))
            self.stage("CAMERA_ESTIMATION", lambda: self.estimate_cameras(self.frames_share_a_size()))
            self.stage("PREPARE_SPLATTING_INPUT", self.undistort)
            # Before training, so a capture with no findable object fails in seconds.
            self.stage("LOCATE_OBJECT", self.locate_object)
            self.stage("TRAIN_SPLAT", lambda: self.train(steps))
            self.stage("ISOLATE_OBJECT", self.isolate_object)
            self.data["status"] = "COMPLETED"

        except ProcessingError as error:
            self.data["status"] = "FAILED"
            self.data["error"] = str(error)

        except Exception:
            logger.exception("Run %s failed", self.data["id"])
            self.data["status"] = "FAILED"
            self.data["error"] = "Something went wrong. See the server log and pipeline.log."

        self.data["elapsed_seconds"] = time.monotonic() - started
        self.save()
        self.log("run_finished", status=self.data["status"], error=self.data["error"])

        return self.data

    def frames_share_a_size(self) -> bool:
        """Frames of one size are taken to share one lens, as a video's always do."""
        sizes = {(frame["width"], frame["height"]) for frame in self.data["frames"]}
        return len(sizes) == 1

    def copy_inputs(self, sources: list[Path], input_type: str, interval: float | None) -> None:
        if interval is not None and (not math.isfinite(interval) or interval <= 0):
            raise ProcessingError("The frame interval must be greater than zero seconds.")
        if not sources:
            raise ProcessingError("Provide a video or at least one JPG or PNG image.")
        if input_type == "VIDEO" and len(sources) != 1:
            raise ProcessingError("A video run needs exactly one video.")

        extensions = VIDEO_EXTENSIONS if input_type == "VIDEO" else IMAGE_EXTENSIONS

        for source in sources:
            validate_file(source, extensions)
            target = self.root / "inputs" / source.name

            if target.exists():
                raise ProcessingError(f"Two inputs are both named {source.name}.")

            shutil.copy2(source, target)
            self.data["inputs"].append({
                "path": f"inputs/{source.name}",
                "source_name": source.name,
                "bytes": target.stat().st_size,
            })

    def prepare_frames(self, input_type: str, interval: float | None) -> None:
        inputs = [self.root / item["path"] for item in self.data["inputs"]]

        if input_type == "VIDEO":
            duration = probe_video(inputs[0], self.log)["duration"]
            interval = choose_interval(duration, interval)
            self.data["frame_interval_seconds"] = interval
            frames = extract_video(inputs[0], self.root / "frames", interval, self.log)
        else:
            frames = prepare_images(inputs, self.root / "frames")

        for frame in frames:
            frame["path"] = "frames/" + frame["path"]
            for warning in frame["warnings"]:
                self.warn(f"{frame['path']}: {warning}")

        self.data["frames"] = frames

        if len(frames) < MIN_FRAMES:
            raise ProcessingError(f"At least {MIN_FRAMES} frames are needed.")

    def estimate_cameras(self, single_camera: bool) -> None:
        cameras = colmap.estimate(
            self.root / "frames", self.root / "colmap", self.log,
            single_camera=single_camera, min_registered=MIN_FRAMES)
        self.data["camera_estimation"] = cameras

        if cameras["matcher"] == "brute_force_fallback":
            self.warn("COLMAP's default feature matcher crashed on this machine; "
                      "a slower fallback with fewer features per image was used.")

        registered = cameras["registered_frames"]
        total = len(self.data["frames"])
        if registered < total:
            self.warn(f"Only {registered} of {total} frames could be placed.")

    def undistort(self) -> None:
        self.data["splatting_input"] = colmap.prepare_splatting(
            self.root / "frames", self.root, self.data["camera_estimation"], self.log)

    def locate_object(self) -> None:
        images = self.data["splatting_input"]["camera_validation"]["images"]
        text_model = self.root / "reconstruction" / "camera_text"
        points = colmap.point_positions(text_model / "points3D.txt")

        centers = []
        forwards = []
        for image in images:
            centers.append(image["camera_center"])
            forwards.append(Pose(**image["pose"]).forward())

        found = scene.locate_object(points, np.array(centers), np.array(forwards))
        self.data["object"] = found

        if found["coverage_degrees"] < FULL_ORBIT_DEGREES:
            degrees = round(found["coverage_degrees"])
            self.warn(f"The camera covered only about {degrees}° of the circle around the object; "
                      "sides it never saw will be missing or distorted.")

    def train(self, steps: int) -> None:
        def on_progress(step: int, total: int) -> None:
            self.data["training"] = {"step": step, "total_steps": total}
            self.save()

        dataset = self.root / self.data["splatting_input"]["input_directory"]
        output = self.root / "reconstruction" / "model"

        result = splatting.train(dataset, output, self.log, steps=steps, on_progress=on_progress)
        result["model"] = "reconstruction/model/" + result["model"]
        self.data["splat"] = result
        self.data["reconstruction_artifacts"] = [result["model"]]

    def isolate_object(self) -> None:
        model = self.root / "reconstruction" / "model"
        counts = scene.isolate(
            model / "splat.ply", self.data["object"], model / "scene.ply", model / "object.ply")
        self.data["object"].update(counts)
        self.data["reconstruction_artifacts"] += [
            "reconstruction/model/scene.ply",
            "reconstruction/model/object.ply",
        ]


# Reconstruction is heavy on the GPU, so runs take turns on one worker thread.
waiting: queue.Queue = queue.Queue()


def submit(run: Run, frames: list[Path]) -> None:
    waiting.put((run, frames))


def work() -> None:
    while True:
        run, frames = waiting.get()
        try:
            run.execute(frames, "IMAGES")
        except Exception:
            logger.exception("Run %s could not execute", run.data["id"])
        finally:
            waiting.task_done()


threading.Thread(target=work, daemon=True).start()


def fail_interrupted_runs(runs_dir: Path | None = None) -> None:
    """Nothing can still be running when the service starts."""
    for path in (runs_dir or RUNS_DIR).glob("*/metadata.json"):
        try:
            run = Run.load(path.parent.name, runs_dir)
        except (ValueError, FileNotFoundError):
            continue

        if run.data["status"] not in ("PENDING", "RUNNING"):
            continue

        for stage in run.data["stages"]:
            if stage["status"] == "RUNNING":
                stage["status"] = "FAILED"
                stage["finished_at"] = now_iso()

        run.data["status"] = "FAILED"
        run.data["error"] = "The service stopped while this run was in progress. Start a new one."
        run.save()
        run.log("run_interrupted")


def is_ready(data: dict) -> bool:
    """A run can be reviewed once its object has been isolated."""
    found = data.get("object") or {}
    return data["status"] == "COMPLETED" and "object_gaussians" in found


def seconds_running(data: dict) -> float:
    if not data["stages"]:
        return 0.0

    started = datetime.fromisoformat(data["stages"][0]["started_at"])
    return (datetime.now(timezone.utc) - started).total_seconds()


# The UI names three stages; everything before training counts as pose estimation.
UI_STAGE = {"TRAIN_SPLAT": "SPLATTING", "ISOLATE_OBJECT": "ISOLATION"}


def frontend_record(run: Run) -> dict:
    """The run as the UI's Reconstruction type (frontend/src/types.ts)."""
    data = run.data
    cameras = data["camera_estimation"] or {}

    # Training fills 70% of the bar, and the six quick stages share the rest.
    training = data.get("training") or {"step": 0, "total_steps": 1}
    quick_stages_done = 0
    for stage in data["stages"]:
        if stage["status"] == "COMPLETED" and stage["name"] != "TRAIN_SPLAT":
            quick_stages_done += 1
    progress = 0.05 * quick_stages_done + 0.7 * training["step"] / training["total_steps"]

    record = {
        "id": data["id"],
        "capture_id": data["capture_id"],
        "created_at": data["created_at"],
        "status": "FAILED",
        "stage": UI_STAGE.get(data["stage"], "POSE_ESTIMATION"),
        "progress": min(progress, 0.99),
        "review": "PENDING",
        "input_frames": len(data["frames"]),
        "registered_frames": cameras.get("registered_frames", 0),
        "gaussian_count": None,
        "processing_seconds": data["elapsed_seconds"],
        "warnings": data["warnings"],
        "error_message": data["error"],
        "model_url": None,
        "scene_url": None,
    }

    if is_ready(data):
        models = f"/media/runs/{data['id']}/reconstruction/model"
        record["status"] = "READY"
        record["progress"] = 1
        record["review"] = data["review"]
        record["gaussian_count"] = data["object"]["object_gaussians"]
        record["model_url"] = f"{models}/object.ply"
        record["scene_url"] = f"{models}/scene.ply"

    elif data["status"] == "COMPLETED":
        record["error_message"] = "This run was made by an earlier version. Start a new one."

    elif data["status"] == "PENDING":
        record["status"] = "QUEUED"
        record["progress"] = 0

    elif data["status"] == "RUNNING":
        record["status"] = "PROCESSING"
        record["processing_seconds"] = seconds_running(data)

    return record
