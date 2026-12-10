import struct
import sys

import pytest

from app.media import ProcessingError
from app.splatting import inspect_ply, train
from conftest import ignore

# A stand-in trainer that honours the part of the Brush command line app.splatting.train uses.
FAKE_TRAINER = '''#!{python}
import struct
import sys
import time
from pathlib import Path

HEADER = (
    b"ply\\n"
    b"format binary_little_endian 1.0\\n"
    b"element vertex 2\\n"
    b"property float x\\n"
    b"property float y\\n"
    b"property float z\\n"
    b"end_header\\n"
)


def option(name):
    return sys.argv[sys.argv.index(name) + 1]


total = int(option("--total-steps"))
every = int(option("--export-every"))
output = Path(option("--export-path"))

if "{mode}" == "fail":
    print("device lost")
    raise SystemExit(3)

for step in range(every, total + 1, every):
    if "{mode}" == "no_final" and step == total:
        break

    name = option("--export-name").replace("{{iter}}", str(step))
    (output / name).write_bytes(HEADER + struct.pack("<6f", *range(6)))
    time.sleep(0.03)
'''


def trainer(tmp_path, mode="ok"):
    path = tmp_path / f"trainer_{mode}"
    path.write_text(FAKE_TRAINER.format(python=sys.executable, mode=mode))
    path.chmod(0o755)
    return str(path)


def test_train_reports_progress_and_keeps_only_final_model(tmp_path):
    progress = []
    events = []

    def log(event, **fields):
        events.append(event)

    def on_progress(step, total):
        progress.append((step, total))

    result = train(
        tmp_path,
        tmp_path / "model",
        log,
        steps=100,
        executable=trainer(tmp_path),
        on_progress=on_progress,
        poll_seconds=0.01,
    )

    assert result["model"] == "splat.ply"
    assert result["gaussian_count"] == 2
    assert result["steps"] == 100
    assert [path.name for path in (tmp_path / "model").iterdir()] == ["splat.ply"]

    assert len(progress) > 1
    assert progress == sorted(progress)
    assert progress[-1] == (100, 100)
    assert events == ["command", "command_result"]

    with pytest.raises(ProcessingError, match="must be empty"):
        train(tmp_path, tmp_path / "model", ignore, steps=100, executable=trainer(tmp_path))


def test_train_failures(tmp_path):
    missing = str(tmp_path / "missing")
    with pytest.raises(ProcessingError, match="trainer not found"):
        train(tmp_path, tmp_path / "a", ignore, steps=10, executable=missing)

    failing = trainer(tmp_path, "fail")
    with pytest.raises(ProcessingError, match="exit 3"):
        train(tmp_path, tmp_path / "b", ignore, steps=10, executable=failing, poll_seconds=0.01)
    assert "device lost" in (tmp_path / "train.log").read_text()

    unfinished = trainer(tmp_path, "no_final")
    with pytest.raises(ProcessingError, match="without exporting"):
        train(tmp_path, tmp_path / "c", ignore, steps=100, executable=unfinished, poll_seconds=0.01)

    with pytest.raises(ProcessingError, match="positive"):
        train(tmp_path, tmp_path / "d", ignore, steps=0, executable=trainer(tmp_path))


def test_inspect_ply(tmp_path):
    header = (
        b"ply\n"
        b"format binary_little_endian 1.0\n"
        b"element vertex 2\n"
        b"property float x\n"
        b"property float y\n"
        b"end_header\n"
    )
    path = tmp_path / "model.ply"
    path.write_bytes(header + struct.pack("<4f", 1, 2, 3, 4))

    assert inspect_ply(path) == {"gaussian_count": 2, "bytes": len(header) + 16}

    truncated = header + b"\0" * 15
    empty = header.replace(b"vertex 2", b"vertex 0")
    # The right size, but not all floats.
    not_floats = header.replace(b"property float y", b"property uchar y") + b"\0" * 10

    for bad in (truncated, b"not a ply", empty, not_floats):
        path.write_bytes(bad)
        with pytest.raises(ProcessingError):
            inspect_ply(path)

    with pytest.raises(ProcessingError, match="did not produce"):
        inspect_ply(tmp_path / "missing.ply")
