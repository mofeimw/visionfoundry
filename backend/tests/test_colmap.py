from pathlib import Path

import pytest
from PIL import Image

from app.colmap import estimate, match_features, parse_model, point_positions
from app.media import ProcessingError, ToolTimeout
from conftest import ignore


def model_fixture(root):
    """A COLMAP text model of three images that all observe one point."""
    text = root / "text"
    images = root / "images"
    text.mkdir()
    images.mkdir()

    lines = []
    for i in range(1, 4):
        Image.new("RGB", (100, 80)).save(images / f"image {i}.jpg")
        lines.append(f"{i} 1 0 0 0 {i} 0 0 1 image {i}.jpg")
        lines.append("50 40 1")

    (text / "cameras.txt").write_text("# Camera fixture\n1 PINHOLE 100 80 80 80 50 40\n")
    (text / "images.txt").write_text("# pose/keypoints\n" + "\n".join(lines) + "\n")
    (text / "points3D.txt").write_text("1 0 0 5 128 128 128 0.2 1 0 2 0 3 0\n")

    return text, images


def test_valid_model(tmp_path):
    text, images = model_fixture(tmp_path)
    result = parse_model(text, images)

    assert result["registered_frames"] == 3
    assert result["point_count"] == 1
    assert result["images"][0]["camera_center"] == [-1, 0, 0]
    assert point_positions(text / "points3D.txt").tolist() == [[0, 0, 5]]


@pytest.mark.parametrize("file,content,match", [
    ("cameras.txt", "1 PINHOLE 100 80 -1 80 50 40", "Invalid"),
    ("images.txt", "", "Only 0"),
    ("images.txt", "1 0 0 0 0 0 0 0 1 image 1.jpg\n\n", "Quaternion"),
    ("points3D.txt", "", "missing or inconsistent"),
    ("points3D.txt", "1 nan 0 5 128 128 128 0.2 1 0 2 0", "Invalid"),
    ("points3D.txt", "1 0 0 5 128 128 128 0.2 1 99 2 0", "track"),
])
def test_invalid_model(tmp_path, file, content, match):
    text, images = model_fixture(tmp_path)
    (text / file).write_text(content)

    with pytest.raises(ProcessingError, match=match):
        parse_model(text, images)


def test_missing_and_low_registration(tmp_path):
    text, images = model_fixture(tmp_path)

    with pytest.raises(ProcessingError, match="Only 3"):
        parse_model(text, images, min_registered=4)

    (text / "cameras.txt").unlink()
    with pytest.raises(ProcessingError, match="missing cameras"):
        parse_model(text, images)


def test_missing_executable(tmp_path):
    missing = str(tmp_path / "missing")

    with pytest.raises(ProcessingError, match="not installed"):
        estimate(tmp_path / "images", tmp_path / "colmap", ignore, executable=missing)


def test_empty_sparse_and_exit_failure(tmp_path, monkeypatch):
    def fake_command(args, log):
        return "FeatureExtraction.use_gpu FeatureMatching.use_gpu"

    def mapper_fails(args, log):
        if args[1] == "mapper":
            raise ProcessingError("mapper failed (exit 1)")
        return fake_command(args, log)

    monkeypatch.setattr("app.colmap.command", fake_command)
    with pytest.raises(ProcessingError, match="No sparse model"):
        estimate(tmp_path / "images", tmp_path / "colmap", ignore)

    monkeypatch.setattr("app.colmap.command", mapper_fails)
    with pytest.raises(ProcessingError, match=r"Camera estimation failed.*exit 1"):
        estimate(tmp_path / "images", tmp_path / "other", ignore)


class FakeColmap:
    """Stands in for app.colmap.command: answers -h with `usage` and fails the first match."""

    def __init__(self, usage, failure):
        self.usage = usage
        self.failure = failure
        self.calls = []
        self.matched = False

    def __call__(self, args, log):
        self.calls.append(args)

        if "-h" in args:
            return self.usage

        if args[1] == "exhaustive_matcher" and not self.matched:
            self.matched = True
            raise self.failure

        if args[1] == "feature_extractor":
            database = args[args.index("--database_path") + 1]
            Path(database).write_bytes(b"features")

        return ""


def test_a_crashing_matcher_falls_back_to_brute_force(tmp_path, monkeypatch):
    usage = "SiftMatching.cpu_brute_force_matcher FeatureExtraction.use_gpu"
    colmap = FakeColmap(usage, ProcessingError("matcher crashed"))
    monkeypatch.setattr("app.colmap.command", colmap)

    database = tmp_path / "database.db"
    stale = tmp_path / "database.db-wal"
    stale.write_bytes(b"stale")

    assert match_features("colmap", database, tmp_path, True, ignore) == "brute_force_fallback"

    # The half-matched database was thrown away before extracting again.
    assert not stale.exists()

    extracts = []
    for call in colmap.calls:
        if call[1] == "feature_extractor" and "-h" not in call:
            extracts.append(call)

    first, second = extracts
    assert "--FeatureExtraction.use_gpu" in first
    assert "--SiftExtraction.max_num_features" not in first
    assert "--SiftExtraction.max_num_features" in second

    rematch = colmap.calls[-1]
    assert "--SiftMatching.use_gpu" in rematch
    assert rematch[-2:] == ["--SiftMatching.cpu_brute_force_matcher", "1"]


@pytest.mark.parametrize("usage,failure", [
    # A timeout is never retried.
    ("SiftMatching.cpu_brute_force_matcher", ToolTimeout("exhaustive_matcher timed out")),
    # There is no brute-force matcher to fall back to.
    ("", ProcessingError("matcher crashed")),
])
def test_matcher_failures_without_a_fallback(tmp_path, monkeypatch, usage, failure):
    monkeypatch.setattr("app.colmap.command", FakeColmap(usage, failure))

    with pytest.raises(type(failure)) as raised:
        match_features("colmap", tmp_path / "database.db", tmp_path, True, ignore)

    assert raised.value is failure


def test_real_colmap_output_fixture():
    root = Path(__file__).parent / "fixtures/south_building"
    result = parse_model(root / "model", root / "images")

    assert result["registered_frames"] == 12
    assert result["point_count"] == 30
    assert result["cameras"]["1"]["model"] == "SIMPLE_RADIAL"

    for image in result["images"]:
        assert len(image["camera_center"]) == 3
