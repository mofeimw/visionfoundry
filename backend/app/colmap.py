"""Camera estimation with the COLMAP command line, and validation of what it produces.

COLMAP's text model has three files (https://colmap.github.io/format.html):
cameras.txt   CAMERA_ID MODEL WIDTH HEIGHT PARAMS...
images.txt    IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, then a line of X Y POINT3D_ID triples
points3D.txt  POINT3D_ID X Y Z R G B ERROR, then (IMAGE_ID, POINT2D_INDEX) pairs: the point's track
"""
import math
import os
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from .config import COLMAP_EXECUTABLE
from .media import ProcessingError, ToolTimeout, command, inspect_image
from .metadata import Camera, Pose, contained_file

BRUTE_FORCE_MAX_FEATURES = int(os.environ.get("VISIONFOUNDRY_COLMAP_FALLBACK_FEATURES", "4096"))
CAPTURE_ADVICE = "Use sharp, overlapping views of a textured, stationary scene."


def data_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise ProcessingError(f"Incomplete COLMAP model: missing {path.name}.")

    lines = []
    for line in path.read_text().splitlines():
        if not line.lstrip().startswith("#"):
            lines.append(line)

    return lines


def parse_cameras(path: Path) -> dict[int, Camera]:
    cameras = {}

    for line in data_lines(path):
        if not line.strip():
            continue

        fields = line.split()
        camera_id = int(fields[0])
        if camera_id <= 0 or camera_id in cameras:
            raise ValueError("Duplicate or invalid camera ID")

        cameras[camera_id] = Camera(
            model=fields[1],
            width=int(fields[2]),
            height=int(fields[3]),
            params=[float(value) for value in fields[4:]],
        )

    return cameras


def parse_images(
    path: Path,
    cameras: dict[int, Camera],
    image_dir: Path,
) -> tuple[list[dict], dict[int, list[int]]]:
    """Registered images, and per image the 3D point each keypoint observes (-1 for none)."""
    images = []
    observations = {}
    names = set()
    lines = iter(data_lines(path))

    for line in lines:
        if not line.strip():
            continue

        fields = line.split(maxsplit=9)  # names may contain spaces
        keypoints = next(lines, None)
        if len(fields) != 10 or keypoints is None:
            raise ValueError("images.txt must contain a pose line and a keypoint line per image")

        image_id = int(fields[0])
        camera_id = int(fields[8])
        name = fields[9]
        if image_id <= 0 or image_id in observations or name in names or camera_id not in cameras:
            raise ValueError("Invalid image ID, duplicate image name, or unknown camera reference")

        pose = Pose(
            quaternion_wxyz=tuple(float(value) for value in fields[1:5]),
            translation=tuple(float(value) for value in fields[5:8]),
        )

        picture = inspect_image(contained_file(image_dir, name))
        camera = cameras[camera_id]
        if (picture["width"], picture["height"]) != (camera.width, camera.height):
            raise ValueError("Image dimensions disagree with camera")

        values = keypoints.split()
        if len(values) % 3:
            raise ValueError("Malformed image keypoints")
        for value in values[0::3] + values[1::3]:
            if not math.isfinite(float(value)):
                raise ValueError("Nonfinite keypoint")

        observations[image_id] = [int(value) for value in values[2::3]]
        names.add(name)
        images.append({
            "image_id": image_id,
            "camera_id": camera_id,
            "name": name,
            "pose": pose.model_dump(),
            "camera_center": pose.camera_center(),
        })

    return images, observations


def parse_points(path: Path, observations: dict[int, list[int]]) -> dict[int, set[tuple[int, int]]]:
    """Each 3D point's track, checked against the keypoints that claim to observe it."""
    tracks = {}

    for line in data_lines(path):
        if not line.strip():
            continue

        fields = line.split()
        if len(fields) < 10 or len(fields) % 2:
            raise ValueError("Malformed sparse point or missing track")

        point_id = int(fields[0])
        error = float(fields[7])
        new_id = point_id > 0 and point_id not in tracks
        finite_position = all(math.isfinite(float(value)) for value in fields[1:4])
        valid_error = not math.isnan(error) and error >= 0

        if not (new_id and finite_position and valid_error):
            raise ValueError("Invalid sparse point")

        for value in fields[4:7]:
            if not 0 <= int(value) <= 255:
                raise ValueError("Invalid sparse point color")

        image_ids = [int(value) for value in fields[8::2]]
        keypoint_indexes = [int(value) for value in fields[9::2]]
        track = set(zip(image_ids, keypoint_indexes))

        for image_id, keypoint in track:
            seen = observations.get(image_id, [])
            if not 0 <= keypoint < len(seen) or seen[keypoint] != point_id:
                raise ValueError("Sparse point track does not match image observations")

        if len(track) < 2:
            raise ValueError("Sparse point has fewer than two observations")

        tracks[point_id] = track

    return tracks


def point_positions(path: Path) -> np.ndarray:
    """The sparse 3D points, one per row, from a points3D.txt that parse_points has checked."""
    positions = []

    for line in data_lines(path):
        if line.strip():
            positions.append(line.split()[1:4])

    return np.array(positions, dtype=float).reshape(-1, 3)


def parse_model(directory: Path, image_dir: Path, min_registered: int = 3) -> dict:
    """Read and cross-check a COLMAP text model against the images it describes."""
    try:
        cameras = parse_cameras(directory / "cameras.txt")
        images, observations = parse_images(directory / "images.txt", cameras, image_dir)

        if len(images) < min_registered:
            raise ProcessingError(
                f"Only {len(images)} images registered; need at least {min_registered}. "
                f"{CAPTURE_ADVICE}")

        tracks = parse_points(directory / "points3D.txt", observations)

        for image_id, point_ids in observations.items():
            for keypoint, point_id in enumerate(point_ids):
                if point_id != -1 and (image_id, keypoint) not in tracks.get(point_id, ()):
                    raise ValueError("Image references a missing or inconsistent sparse point")

        if not tracks:
            raise ProcessingError("COLMAP produced no 3D points, so the cameras cannot be used.")

    except (ValueError, IndexError, KeyError, OSError, ValidationError) as error:
        raise ProcessingError(f"Invalid COLMAP camera model in {directory.name}: {error}")

    camera_records = {}
    for camera_id, camera in cameras.items():
        camera_records[str(camera_id)] = camera.model_dump()

    return {
        "cameras": camera_records,
        "images": images,
        "registered_frames": len(images),
        "point_count": len(tracks),
        "validated": True,
    }


def match_features(colmap: str, database: Path, images: Path, single_camera: bool, log) -> str:
    """Extract and match features on the CPU. Returns the matcher that was used."""
    # COLMAP 4 renamed its GPU switches, so ask the installed build which names it knows.
    extractor_help = command([colmap, "feature_extractor", "-h"], log)
    matcher_help = command([colmap, "exhaustive_matcher", "-h"], log)

    extract_gpu = "SiftExtraction.use_gpu"
    if "FeatureExtraction.use_gpu" in extractor_help:
        extract_gpu = "FeatureExtraction.use_gpu"

    match_gpu = "SiftMatching.use_gpu"
    if "FeatureMatching.use_gpu" in matcher_help:
        match_gpu = "FeatureMatching.use_gpu"

    extract = [
        colmap, "feature_extractor",
        "--database_path", str(database),
        "--image_path", str(images),
        "--ImageReader.camera_model", "SIMPLE_RADIAL",
        "--ImageReader.single_camera", "1" if single_camera else "0",
        "--" + extract_gpu, "0",
    ]
    match = [
        colmap, "exhaustive_matcher",
        "--database_path", str(database),
        "--" + match_gpu, "0",
    ]

    command(extract, log)

    try:
        command(match, log)
        return "default"
    except ToolTimeout:
        raise
    except ProcessingError:
        if "SiftMatching.cpu_brute_force_matcher" not in matcher_help:
            raise

    # Homebrew's COLMAP crashes in its default matcher. Brute force works, with fewer features.
    log("matcher_fallback", max_num_features=BRUTE_FORCE_MAX_FEATURES)
    for stale in database.parent.glob(database.name + "*"):
        stale.unlink()

    command(extract + ["--SiftExtraction.max_num_features", str(BRUTE_FORCE_MAX_FEATURES)], log)
    command(match + ["--SiftMatching.cpu_brute_force_matcher", "1"], log)
    return "brute_force_fallback"


def estimate(
    images: Path,
    output: Path,
    log,
    *,
    single_camera: bool = False,
    min_registered: int = 3,
    executable: str = COLMAP_EXECUTABLE,
) -> dict:
    """Estimate the camera poses of `images`. Returns the valid model that registered the most."""
    output.mkdir(parents=True, exist_ok=True)
    database = output / "database.db"
    sparse = output / "sparse"
    sparse.mkdir()

    matcher = match_features(executable, database, images, single_camera, log)

    mapper = [
        executable, "mapper",
        "--database_path", str(database),
        "--image_path", str(images),
        "--output_path", str(sparse),
    ]
    try:
        command(mapper, log)
    except ProcessingError as error:
        raise ProcessingError(f"Camera estimation failed. {CAPTURE_ADVICE} {error}")

    # The mapper can split a capture into several models. Validate each and keep the largest.
    best = None
    rejected = []

    for model in sorted(sparse.iterdir()):
        text = output / "text" / model.name
        text.mkdir(parents=True)
        convert = [
            executable, "model_converter",
            "--input_path", str(model),
            "--output_path", str(text),
            "--output_type", "TXT",
        ]

        try:
            command(convert, log)
            parsed = parse_model(text, images, min_registered)
        except ProcessingError as error:
            rejected.append(str(error))
            continue

        if best is None or parsed["registered_frames"] > best["registered_frames"]:
            best = parsed
            best["sparse_model"] = str(model.relative_to(output.parent))
            best["text_model"] = str(text.relative_to(output.parent))

    if best is None:
        reasons = "; ".join(rejected) or f"No sparse model created. {CAPTURE_ADVICE}"
        raise ProcessingError("No usable COLMAP reconstruction. " + reasons)

    best["database"] = str(database.relative_to(output.parent))
    best["rejected_models"] = rejected
    best["matcher"] = matcher
    return best


def prepare_splatting(
    images: Path,
    run: Path,
    model: dict,
    log,
    *,
    executable: str = COLMAP_EXECUTABLE,
) -> dict:
    """Undistort the images into the layout splat trainers read: images/ and sparse/0/."""
    target = run / "reconstruction" / "input"
    target.mkdir(parents=True)

    undistort = [
        executable, "image_undistorter",
        "--image_path", str(images),
        "--input_path", str(run / model["sparse_model"]),
        "--output_path", str(target),
        "--output_type", "COLMAP",
    ]
    command(undistort, log)

    # Trainers expect the model in sparse/0, but the undistorter writes it straight into sparse.
    sparse = target / "sparse" / "0"
    sparse.mkdir()
    for path in list(sparse.parent.iterdir()):
        if path.is_file():
            path.rename(sparse / path.name)

    text = run / "reconstruction" / "camera_text"
    text.mkdir()
    convert = [
        executable, "model_converter",
        "--input_path", str(sparse),
        "--output_path", str(text),
        "--output_type", "TXT",
    ]
    command(convert, log)

    checked = parse_model(text, target / "images")

    for camera in checked["cameras"].values():
        if camera["model"] != "PINHOLE":
            raise ProcessingError("The undistorted camera model is not one splat trainers read.")

    # A binary model file opens with an 8-byte record count, so 8 bytes means no records.
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (sparse / name).is_file() or (sparse / name).stat().st_size <= 8:
            raise ProcessingError(f"Missing or empty Gaussian Splatting input: {name}")

    return {
        "input_directory": str(target.relative_to(run)),
        "camera_validation": checked,
    }
