import shutil
import subprocess
import sys

import pytest
from PIL import Image

from app.media import ProcessingError, command, extract_video, inspect_image, prepare_images
from conftest import ignore


def test_images(tmp_path, photos):
    result = prepare_images(photos, tmp_path / "frames")

    assert [record["path"] for record in result] == [photo.name for photo in photos]
    assert all(record["width"] == 1000 for record in result)

    with pytest.raises(ProcessingError, match="not empty"):
        prepare_images(photos, tmp_path / "frames")


def test_bad_images(tmp_path):
    with pytest.raises(ProcessingError, match="missing"):
        inspect_image(tmp_path / "missing.jpg")

    broken = tmp_path / "bad.png"
    broken.write_bytes(b"broken png")
    with pytest.raises(ProcessingError, match="could not be read"):
        inspect_image(broken)

    unsupported = tmp_path / "bad.txt"
    unsupported.write_text("test")
    with pytest.raises(ProcessingError, match="not a supported format"):
        inspect_image(unsupported)

    # A black image is both dark and textureless.
    dark = tmp_path / "dark.png"
    Image.new("RGB", (30, 30)).save(dark)
    assert len(inspect_image(dark)["warnings"]) == 2


@pytest.mark.integration
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_real_video(tmp_path, video):
    first = extract_video(video, tmp_path / "a", interval_seconds=0.5, log=ignore)
    second = extract_video(video, tmp_path / "b", interval_seconds=1, log=ignore)

    assert len(first) == 12
    assert len(second) == 6
    assert first[0]["path"] == "frame_00001.jpg"

    for frame in first:
        with Image.open(tmp_path / "a" / frame["path"]) as image:
            assert image.size == (1000, 750)

    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(ProcessingError, match="failed"):
        extract_video(broken, tmp_path / "bad", interval_seconds=0.5, log=ignore)


@pytest.mark.parametrize("interval", [0, float("nan")])
def test_invalid_interval(tmp_path, interval):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"never decoded")

    with pytest.raises(ProcessingError, match="interval"):
        extract_video(clip, tmp_path / "frames", interval_seconds=interval, log=ignore)


def test_command_errors(tmp_path):
    with pytest.raises(ProcessingError, match="not installed"):
        command([str(tmp_path / "missing")], ignore)

    results = []

    def log(event, **fields):
        results.append(fields)

    with pytest.raises(ProcessingError, match="exit 7"):
        command([sys.executable, "-c", "raise SystemExit(7)"], log)
    assert results[-1]["exit_code"] == 7

    with pytest.raises(ProcessingError, match="did not finish"):
        command([sys.executable, "-c", "import time; time.sleep(1)"], ignore, timeout=0.01)


def test_png_sequence(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGBA", (40, 30), (100, 150, 200, 255)).save(source)

    records = prepare_images([source], tmp_path / "frames")

    assert records[0]["path"] == "source.jpg"
    assert inspect_image(tmp_path / "frames/source.jpg")["width"] == 40

    twin = tmp_path / "source.jpg"
    Image.new("RGB", (40, 30)).save(twin)
    with pytest.raises(ProcessingError, match="both named source"):
        prepare_images([source, twin], tmp_path / "twins")


@pytest.mark.integration
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_mov_decode(tmp_path, video):
    mov = tmp_path / "sample.mov"
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video), "-c", "copy", str(mov)]
    subprocess.run(args, check=True)

    frames = extract_video(mov, tmp_path / "frames", interval_seconds=1, log=ignore)
    assert len(frames) == 6
