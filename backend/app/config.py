"""Data locations, external tools and sampling and training defaults."""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
CAPTURES_DIR = DATA_DIR / "captures"
RUNS_DIR = DATA_DIR / "runs"
DB_PATH = BACKEND_DIR / "visionfoundry.db"

CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# A video is sampled to about TARGET_FRAMES frames, unless a fixed interval in seconds is set.
TARGET_FRAMES = 70
FRAME_INTERVAL_SECONDS = None
if os.environ.get("VISIONFOUNDRY_FRAME_INTERVAL"):
    FRAME_INTERVAL_SECONDS = float(os.environ["VISIONFOUNDRY_FRAME_INTERVAL"])

FFMPEG_EXECUTABLE = os.environ.get("VISIONFOUNDRY_FFMPEG", "ffmpeg")
FFPROBE_EXECUTABLE = os.environ.get("VISIONFOUNDRY_FFPROBE", "ffprobe")
COLMAP_EXECUTABLE = os.environ.get("VISIONFOUNDRY_COLMAP", "colmap")

BRUSH_EXECUTABLE = os.environ.get("VISIONFOUNDRY_BRUSH")
if not BRUSH_EXECUTABLE:
    bundled = sorted((PROJECT_DIR / "tools" / "brush").glob("*/brush_app*"))
    BRUSH_EXECUTABLE = str(bundled[0]) if bundled else "brush_app"

TRAIN_STEPS = int(os.environ.get("VISIONFOUNDRY_TRAIN_STEPS", "14000"))
