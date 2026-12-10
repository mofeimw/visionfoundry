"""Running external tools, and reading videos and photos."""
import json
import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

from .config import (
    FFMPEG_EXECUTABLE,
    FFPROBE_EXECUTABLE,
    FRAME_INTERVAL_SECONDS,
    IMAGE_EXTENSIONS,
    TARGET_FRAMES,
    VIDEO_EXTENSIONS,
)

CANDIDATES_PER_FRAME = 3
MIN_INTERVAL_SECONDS = 0.1
DARK_LUMINANCE = 30
BLURRED_EDGE_VARIANCE = 50


class ProcessingError(Exception):
    """A failure whose message can be shown to the user."""


class ToolTimeout(ProcessingError):
    """An external tool ran past its time limit."""


def command(args: list[str], log, timeout: int = 3600) -> str:
    """Run an external tool and return what it printed."""
    name = Path(args[0]).name
    log("command", argv=args)

    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise ProcessingError(f"{name} is not installed or not on PATH.")
    except subprocess.TimeoutExpired:
        raise ToolTimeout(f"{name} did not finish within {timeout} seconds.")

    log("command_result", exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    if result.returncode != 0:
        raise ProcessingError(f"{name} failed (exit {result.returncode}). See pipeline.log.")

    return result.stdout + result.stderr


def validate_file(path: Path, extensions: set[str]) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ProcessingError(f"{path.name} is missing or empty.")

    if path.suffix.lower() not in extensions:
        supported = ", ".join(sorted(extensions))
        raise ProcessingError(f"{path.name} is not a supported format ({supported}).")


def inspect_image(path: Path) -> dict:
    """Decode a photo and measure its size, brightness and sharpness."""
    validate_file(path, IMAGE_EXTENSIONS)

    try:
        with Image.open(path) as image:
            width, height = image.size
            gray = image.convert("L")
    except (OSError, Image.DecompressionBombError):
        raise ProcessingError(f"{path.name} could not be read as an image.")

    gray.thumbnail((256, 256))
    brightness = ImageStat.Stat(gray).mean[0]
    edge_variance = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0]

    warnings = []
    if brightness < DARK_LUMINANCE:
        warnings.append("This frame is dark.")
    if edge_variance < BLURRED_EDGE_VARIANCE:
        warnings.append("This frame is blurred or has little texture.")

    return {
        "path": path.name,
        "width": width,
        "height": height,
        "mean_luminance": brightness,
        "edge_variance": edge_variance,
        "warnings": warnings,
    }


def fresh_directory(path: Path) -> None:
    """Create an output directory, refusing one that already holds files."""
    if path.exists() and any(path.iterdir()):
        raise ProcessingError(f"Output directory is not empty: {path}")

    path.mkdir(parents=True, exist_ok=True)


def probe_video(path: Path, log) -> dict:
    """The width, height and duration in seconds of a video."""
    args = [
        FFPROBE_EXECUTABLE,
        "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json",
        str(path),
    ]
    output = command(args, log, timeout=60)

    try:
        probed = json.loads(output)
        stream = probed["streams"][0]
        duration = probed["format"].get("duration")
        return {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "duration": float(duration) if duration else None,
        }
    except (ValueError, KeyError, IndexError):
        raise ProcessingError(f"{path.name} contains no readable video.")


def choose_interval(
    duration: float | None,
    requested: float | None = FRAME_INTERVAL_SECONDS,
) -> float:
    """Seconds between frames: as requested, or so that any video gives about TARGET_FRAMES."""
    if requested is not None:
        return requested

    if not duration:
        return 0.5

    return max(duration / TARGET_FRAMES, MIN_INTERVAL_SECONDS)


def extract_video(path: Path, output: Path, interval_seconds: float, log) -> list[dict]:
    """Sample a video into frame_00001.jpg and so on, keeping the sharpest of every few frames."""
    validate_file(path, VIDEO_EXTENSIONS)

    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ProcessingError("The frame interval must be greater than zero seconds.")

    fresh_directory(output)
    frames = []

    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        scratch = Path(scratch)
        candidates_per_second = CANDIDATES_PER_FRAME / interval_seconds
        args = [
            FFMPEG_EXECUTABLE,
            "-nostdin",
            "-loglevel", "error",
            "-i", str(path),
            "-vf", f"fps={candidates_per_second:.12g}",
            "-q:v", "2",
            str(scratch / "candidate_%05d.jpg"),
        ]
        command(args, log)

        candidates = sorted(scratch.glob("candidate_*.jpg"))

        for start in range(0, len(candidates), CANDIDATES_PER_FRAME):
            sharpest = None
            for candidate in candidates[start:start + CANDIDATES_PER_FRAME]:
                record = inspect_image(candidate)
                if sharpest is None or record["edge_variance"] > sharpest["edge_variance"]:
                    sharpest = record
                    source = candidate

            sharpest["path"] = f"frame_{len(frames) + 1:05d}.jpg"
            source.rename(output / sharpest["path"])
            frames.append(sharpest)

    if not frames:
        raise ProcessingError(f"No frames could be taken from {path.name}.")

    return frames


def prepare_images(paths: list[Path], output: Path) -> list[dict]:
    """Convert photos to JPEG frames that keep their names."""
    fresh_directory(output)
    frames = []

    for source in paths:
        inspect_image(source)
        target = output / f"{source.stem}.jpg"

        if target.exists():
            raise ProcessingError(f"Two images are both named {source.stem}.")

        with Image.open(source) as image:
            image.convert("RGB").save(target, quality=95)

        frames.append(inspect_image(target))

    return frames
