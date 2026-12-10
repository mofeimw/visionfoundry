"""The HTTP API: captures, reconstructions and datasets."""
import shutil
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import dataset
from .config import CAPTURES_DIR, RUNS_DIR
from .db import init_db
from .media import ProcessingError
from .metadata import contained_file
from .pipeline import MIN_FRAMES, Run, fail_interrupted_runs, frontend_record, is_ready, submit
from .schemas import Capture, InputType
from .services.capture_service import (
    create_capture,
    delete_capture,
    fail_interrupted_captures,
    get_capture,
    included_frames,
    list_captures,
    set_frame_included,
)

ALLOWED_ORIGIN = "http://localhost:5173"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    fail_interrupted_captures()
    fail_interrupted_runs()
    yield


app = FastAPI(title="VisionFoundry API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[ALLOWED_ORIGIN],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media/captures", StaticFiles(directory=CAPTURES_DIR), name="capture-media")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/captures")
def captures_index() -> list[Capture]:
    return list_captures()


@app.get("/api/captures/{capture_id}")
def captures_show(capture_id: str) -> Capture:
    capture = get_capture(capture_id)
    if capture is None:
        raise HTTPException(404, "Capture not found.")
    return capture


@app.post("/api/captures", status_code=201)
def captures_create(
    name: Annotated[str, Form()],
    class_name: Annotated[str, Form()],
    input_type: Annotated[InputType, Form()],
    files: Annotated[list[UploadFile], File()],
) -> Capture:
    try:
        return create_capture(name, class_name, input_type, files)
    except ProcessingError as error:
        raise HTTPException(400, str(error))


@app.delete("/api/captures/{capture_id}", status_code=204)
def captures_delete(capture_id: str) -> None:
    capture = captures_show(capture_id)
    if capture.status == "PROCESSING":
        raise HTTPException(409, "This capture is still being processed.")

    for run in all_runs():
        if run.data["capture_id"] == capture_id and run.data["status"] in ("PENDING", "RUNNING"):
            raise HTTPException(409, "A reconstruction of this capture is queued or running.")

    if not delete_capture(capture_id):
        raise HTTPException(404, "Capture not found.")


class FrameChoice(BaseModel):
    included: bool


@app.put("/api/captures/{capture_id}/frames/{name}")
def frame_choose(capture_id: str, name: str, choice: FrameChoice) -> Capture:
    captures_show(capture_id)

    capture = set_frame_included(capture_id, name, choice.included)
    if capture is None:
        raise HTTPException(404, "Frame not found.")
    return capture


def all_runs() -> list[Run]:
    runs = []

    for path in RUNS_DIR.glob("*/metadata.json"):
        try:
            run = Run.load(path.parent.name)
        except (ValueError, FileNotFoundError):
            continue  # not a run, or one being deleted

        runs.append(run)

    return runs


def run_or_404(run_id: str) -> Run:
    try:
        return Run.load(run_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Run not found.")


@app.post("/api/captures/{capture_id}/reconstructions", status_code=201)
def reconstruction_create(capture_id: str):
    capture = captures_show(capture_id)
    if capture.status != "READY":
        raise HTTPException(409, "The capture is not ready.")

    frames = included_frames(capture_id)
    if len(frames) < MIN_FRAMES:
        raise HTTPException(409, f"Include at least {MIN_FRAMES} frames before reconstructing.")

    run = Run.create(capture_id)
    record = frontend_record(run)  # before submitting: after that the worker owns the run
    submit(run, frames)
    return record


@app.get("/api/captures/{capture_id}/reconstructions")
def reconstructions_index(capture_id: str):
    captures_show(capture_id)
    records = []

    for run in all_runs():
        if run.data["capture_id"] == capture_id:
            records.append(frontend_record(run))

    records.sort(key=lambda record: record["created_at"], reverse=True)
    return records


class ReviewRequest(BaseModel):
    decision: Literal["ACCEPTED", "REJECTED"]


@app.post("/api/reconstructions/{run_id}/review")
def reconstruction_review(run_id: str, request: ReviewRequest):
    run = run_or_404(run_id)
    if not is_ready(run.data):
        raise HTTPException(409, "This run has no finished reconstruction to review.")
    if run.data["review"] != "PENDING":
        raise HTTPException(409, "This reconstruction has already been reviewed.")

    run.data["review"] = request.decision
    run.save()
    run.log("reviewed", decision=request.decision)
    return frontend_record(run)


@app.delete("/api/reconstructions/{run_id}", status_code=204)
def reconstruction_delete(run_id: str) -> None:
    run = run_or_404(run_id)
    if run.data["status"] in ("PENDING", "RUNNING"):
        raise HTTPException(409, "This reconstruction is still in progress.")

    shutil.rmtree(run.root)


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str):
    return run_or_404(run_id).data


@app.get("/media/runs/{run_id}/{path:path}")
def run_media(run_id: str, path: str):
    """Serve a run's models and dataset files, and nothing else from its folder."""
    run = run_or_404(run_id)
    if not path.startswith(("reconstruction/model/", "generated_views/")):
        raise HTTPException(404, "File not found.")

    try:
        file = contained_file(run.root, path)
    except ProcessingError:
        raise HTTPException(404, "File not found.")

    # A regenerated dataset reuses its file names, so the browser must not reuse old copies.
    return FileResponse(file, headers={"Cache-Control": "no-cache"})


def dataset_record(run: Run) -> dict | None:
    """The dataset as the UI sees it: settings, planned views and labelled views."""
    plan = dataset.load_plan(run.root)
    if plan is None:
        return None

    media = f"/media/runs/{run.data['id']}"
    manifest = dataset.load_manifest(run.root)
    views = []

    for view in sorted(manifest.views, key=lambda view: view.id):
        record = {
            "id": view.id,
            "image_url": f"{media}/{view.image_path}",
            "mask_url": None,
            "bbox": None,
            "width": view.camera.width,
            "height": view.camera.height,
            "flags": view.flags,
        }
        record.update(view.generation_parameters)

        if view.annotations:
            annotation = view.annotations[0]
            record["mask_url"] = f"{media}/{annotation.mask_path}"
            record["bbox"] = annotation.bbox_xywh

        views.append(record)

    return {
        "run_id": run.data["id"],
        "class_label": plan["class_label"],
        "config": plan["config"],
        "planned": plan["views"],
        "views": views,
    }


@app.get("/api/reconstructions/{run_id}/dataset")
def dataset_show(run_id: str):
    return dataset_record(run_or_404(run_id))


@app.post("/api/reconstructions/{run_id}/dataset", status_code=201)
def dataset_create(run_id: str, config: dataset.DatasetConfig):
    run = run_or_404(run_id)
    if not is_ready(run.data) or run.data["review"] != "ACCEPTED":
        raise HTTPException(409, "Accept the reconstruction before generating a dataset.")

    capture = get_capture(run.data["capture_id"] or "")
    class_label = capture.class_name if capture else "object"

    dataset.start(run.root, run_id, config, class_label)
    run.log("dataset_planned", count=config.count, seed=config.seed)
    return dataset_record(run)


@app.put("/api/reconstructions/{run_id}/dataset/views/{view_id}")
def dataset_view_upload(
    run_id: str,
    view_id: str,
    image: Annotated[UploadFile, File()],
    mask: Annotated[UploadFile, File()],
):
    run = run_or_404(run_id)

    try:
        view = dataset.label_view(run.root, view_id, image.file.read(), mask.file.read())
    except ProcessingError as error:
        raise HTTPException(400, str(error))

    return {"id": view.id, "flags": view.flags}


@app.delete("/api/reconstructions/{run_id}/dataset/views/{view_id}", status_code=204)
def dataset_view_delete(run_id: str, view_id: str) -> None:
    if not dataset.remove_view(run_or_404(run_id).root, view_id):
        raise HTTPException(404, "View not found.")


@app.get("/api/reconstructions/{run_id}/dataset/export")
def dataset_export(run_id: str):
    run = run_or_404(run_id)

    try:
        archive = dataset.export(run.root)
    except ProcessingError as error:
        raise HTTPException(409, str(error))
    except OSError as error:
        reason = error.strerror or error
        raise HTTPException(507, f"The dataset could not be written to disk: {reason}.")

    run.log("dataset_exported", output=str(archive.relative_to(run.root)))

    class_label = dataset.load_plan(run.root)["class_label"]
    filename = f"{class_label}_dataset.zip"
    return FileResponse(archive, media_type="application/zip", filename=filename)
