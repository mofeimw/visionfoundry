"""Gaussian Splatting training with the Brush command line."""
import re
import subprocess
import time
from pathlib import Path

from .config import BRUSH_EXECUTABLE, TRAIN_STEPS
from .media import ProcessingError, ToolTimeout

INSTALL_HINT = "Install Brush (see README.md) or set VISIONFOUNDRY_BRUSH to its executable."


def inspect_ply(path: Path) -> dict:
    """Check a splat PLY's header against its size. Returns the Gaussian count and bytes."""
    if not path.is_file():
        raise ProcessingError(f"Trainer did not produce a model file: {path.name}.")

    with path.open("rb") as stream:
        header = stream.read(65536)

    end = header.find(b"end_header\n")
    if not header.startswith(b"ply\n") or end < 0:
        raise ProcessingError(f"The trained model is not a valid PLY file: {path.name}.")

    count = 0
    properties = []
    lines = header[:end].decode("ascii", errors="replace").splitlines()

    for line in lines:
        if line.startswith("element vertex "):
            count = int(line.split()[2])
        if line.startswith("property "):
            properties.append(line.split())

    # scene.read_splats reads every column as a 32-bit float, so nothing else may pass.
    binary = "format binary_little_endian 1.0" in lines
    all_floats = all(len(fields) == 3 and fields[1] == "float" for fields in properties)

    if not binary or count <= 0 or not properties or not all_floats:
        raise ProcessingError("The trained model has no Gaussians or an unsupported PLY layout.")

    expected = end + len(b"end_header\n") + count * 4 * len(properties)
    if path.stat().st_size != expected:
        raise ProcessingError("The trained model file is truncated or does not match its header.")

    return {"gaussian_count": count, "bytes": expected}


def train(
    dataset: Path,
    output: Path,
    log,
    *,
    steps: int = TRAIN_STEPS,
    executable: str = BRUSH_EXECUTABLE,
    on_progress=None,
    timeout: int = 4 * 3600,
    poll_seconds: float = 1.0,
) -> dict:
    """Train a model on an undistorted COLMAP dataset and write it to output/splat.ply."""
    if steps <= 0:
        raise ProcessingError("Training steps must be a positive integer.")

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ProcessingError("Model output must be empty; start a new run instead.")

    # Brush prints no progress without a terminal, so progress is read from the models it
    # exports along the way: ten of them when the steps divide evenly.
    export_every = steps // 10 if steps % 10 == 0 else steps

    args = [
        executable, str(dataset.resolve()),
        "--total-steps", str(steps),
        "--export-every", str(export_every),
        "--eval-every", str(steps + 1),
        "--export-path", str(output.resolve()),
        "--export-name", "splat_{iter}.ply",
    ]
    log("command", argv=args)

    # Brush writes cache files into its working directory.
    workdir = output.parent / "trainer_work"
    workdir.mkdir(exist_ok=True)
    trainer_log = output.parent / "train.log"
    started = time.monotonic()

    try:
        with trainer_log.open("w") as stream:
            process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, cwd=workdir)
    except OSError:
        raise ProcessingError(
            f"Gaussian Splatting trainer not found or not executable: {executable}. {INSTALL_HINT}")

    def checkpoints() -> dict[int, Path]:
        """The models Brush has exported so far, by training step."""
        found = {}

        for path in output.glob("splat_*.ply"):
            step = int(re.search(r"\d+", path.name).group())
            found[step] = path

        return found

    reached = 0

    try:
        while process.poll() is None:
            if time.monotonic() - started > timeout:
                log("command_timeout", argv=args, timeout=timeout)
                raise ToolTimeout(f"Training did not finish within {timeout} seconds.")

            exported = checkpoints()
            if exported and max(exported) > reached:
                reached = max(exported)
                if on_progress:
                    on_progress(reached, steps)

            time.sleep(poll_seconds)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    log("command_result", exit_code=process.returncode)

    if process.returncode != 0:
        raise ProcessingError(
            f"Gaussian Splatting training failed (exit {process.returncode}). "
            "See train.log; the GPU may be unavailable or out of memory.")

    exported = checkpoints()
    if steps not in exported:
        raise ProcessingError("The trainer finished without exporting a final model.")

    model = output / "splat.ply"
    exported[steps].rename(model)
    for step, path in exported.items():
        if step != steps:
            path.unlink()

    info = inspect_ply(model)
    if on_progress:
        on_progress(steps, steps)

    return {
        "model": model.name,
        "steps": steps,
        "trainer": Path(executable).name,
        "gaussian_count": info["gaussian_count"],
        "bytes": info["bytes"],
        "training_seconds": time.monotonic() - started,
    }
