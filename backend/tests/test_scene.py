import numpy as np
import pytest

from app import geometry, harmonics, scene
from app.media import ProcessingError
from app.metadata import Pose

# A deliberately tilted table, as in a real reconstruction.
UP = geometry.unit([0.2, -0.9, 0.3])
EAST = geometry.unit(np.cross(UP, [1, 0, 0]))
NORTH = np.cross(UP, EAST)

# On the table, under the object.
CENTRE = np.array([3.0, 1.0, 7.0])

SHADING = [f"f_rest_{i}" for i in range(45)]


def place(east, north, height):
    """Points given by their position on the table and height above it, one per row."""
    across = np.multiply.outer(east, EAST) + np.multiply.outer(north, NORTH)
    return CENTRE + across + np.multiply.outer(height, UP)


def capture(arc_degrees=360, object_points=200):
    """A table with a 1-wide, 2-tall object on it, filmed by a ring of cameras looking at it."""
    rng = np.random.default_rng(1)

    table = place(
        rng.uniform(-8, 8, 1500),
        rng.uniform(-8, 8, 1500),
        rng.normal(0, 0.005, 1500),
    )
    thing = place(
        rng.uniform(-0.5, 0.5, object_points),
        rng.uniform(-0.5, 0.5, object_points),
        rng.uniform(0.3, 2, object_points),
    )

    angles = np.radians(arc_degrees * np.arange(24) / 24)
    centers = place(6 * np.cos(angles), 6 * np.sin(angles), 4)
    forwards = geometry.unit(place(0, 0, 1) - centers)

    return np.vstack([table, thing]), centers, forwards


def test_locates_the_object_on_a_tilted_table():
    frame = scene.locate_object(*capture())

    assert geometry.rotate(frame["rotation_wxyz"], UP) == pytest.approx([0, -1, 0], abs=0.02)

    # The origin is the middle of the object: above the table centre, half the object's height up.
    assert np.linalg.norm(frame["origin"] - place(0, 0, 1.1)) < 0.15
    assert np.hypot(frame["radius"], frame["half_height"]) == pytest.approx(1)

    assert frame["coverage_degrees"] == pytest.approx(345, abs=3)

    half_orbit = scene.locate_object(*capture(arc_degrees=180))
    assert half_orbit["coverage_degrees"] == pytest.approx(172.5, abs=3)


def test_reports_captures_without_a_table_or_an_object():
    points, centers, forwards = capture()

    scattered = np.random.default_rng(2).uniform(-5, 5, (1500, 3))
    with pytest.raises(ProcessingError, match="No flat surface"):
        scene.locate_object(scattered, centers, forwards)

    with pytest.raises(ProcessingError, match="No object"):
        scene.locate_object(*capture(object_points=0))

    looking_up = np.tile(UP, (len(centers), 1))
    with pytest.raises(ProcessingError, match="never looked down"):
        scene.locate_object(points, centers, looking_up)

    with pytest.raises(ProcessingError, match="Too few"):
        scene.locate_object(np.zeros((0, 3)), centers, forwards)


def splats(positions, size=0.05, opacity=0.5):
    """Trainer-style splats at the given positions, with full view-dependent colour."""
    count = len(positions)
    upright = np.tile([1.0, 0, 0, 0], (count, 1))
    shading = np.random.default_rng(4).normal(size=(45, count))

    values = dict(zip(scene.POSITION, positions.T))
    values.update(zip(scene.ROTATION, upright.T))
    values.update(zip(SHADING, shading))
    values["opacity"] = np.full(count, np.log(opacity / (1 - opacity)))

    for name in scene.SCALE:
        values[name] = np.full(count, np.log(size))
    for name in scene.FLAT_COLOUR:
        values[name] = np.full(count, 0.5)

    return values


def test_isolation_keeps_the_object_and_drops_table_haze_and_strays(tmp_path):
    frame = scene.locate_object(*capture())
    rng = np.random.default_rng(3)

    def inside(count):
        return place(
            rng.uniform(-0.4, 0.4, count),
            rng.uniform(-0.4, 0.4, count),
            rng.uniform(0.3, 1.9, count),
        )

    the_object = splats(inside(4000))
    the_table = splats(place(rng.uniform(-8, 8, 300), rng.uniform(-8, 8, 300), np.zeros(300)))
    huge_streak = splats(place([0], [0], [1]), size=5)
    faint_haze = splats(inside(200), opacity=0.01)
    floating_speck = splats(place([0.45, 0.46], [0.45, 0.46], [2.05, 2.06]))

    parts = [the_object, the_table, huge_streak, faint_haze, floating_speck]
    combined = {}
    for name in the_object:
        combined[name] = np.concatenate([part[name] for part in parts])

    model = tmp_path / "splat.ply"
    scene_path = tmp_path / "scene.ply"
    object_path = tmp_path / "object.ply"
    scene.write_splats(model, combined)

    counts = scene.isolate(model, frame, scene_path, object_path)

    assert counts["scene_gaussians"] == 4503
    # A few object points that happen to touch no neighbour count as specks too.
    assert 3980 <= counts["object_gaussians"] <= 4000

    alone = scene.read_splats(object_path)
    assert set(SHADING) <= set(alone)
    assert np.all(np.linalg.norm(scene.columns(alone, scene.POSITION), axis=1) <= 1)
    assert np.exp(alone["scale_0"]) == pytest.approx(0.05 * frame["scale"])

    elsewhere = {**frame, "origin": place(50, 50, 0)}
    with pytest.raises(ProcessingError, match="almost nothing"):
        scene.isolate(model, elsewhere, scene_path, object_path)


def test_the_base_is_kept_down_to_the_table_but_the_table_around_it_is_not():
    frame = {"half_height": 1.0, "table_clearance": 0.05}
    rng = np.random.default_rng(6)

    # The object, a ring of table around it, and the table underneath it.
    height = np.concatenate([
        rng.uniform(0.02, 1.9, 30000),
        rng.uniform(0.02, 0.09, 300),
        rng.uniform(0, 0.01, 50),
    ])
    reach = np.concatenate([
        rng.uniform(0, 0.2, 30000),
        rng.uniform(0.3, 0.4, 300),
        rng.uniform(0, 0.2, 50),
    ])
    around = rng.uniform(0, 2 * np.pi, len(height))

    positions = {
        "x": reach * np.cos(around),
        "y": 1.0 - height,
        "z": reach * np.sin(around),
    }
    everything = np.ones(len(height), dtype=bool)

    kept = scene.above_table(positions, frame, everything)

    assert kept[:30000].mean() > 0.999
    assert not kept[30000:].any()


def test_view_dependent_colour_turns_with_the_object():
    frame = scene.locate_object(*capture())
    turn = frame["rotation_wxyz"]

    original = splats(place(np.array([0.1, -0.2]), np.array([0.0, 0.3]), np.array([1.0, 1.5])))
    moved = scene.to_object_frame(original, frame)

    # Seen from the same physical direction, a splat's colour is unchanged by the change of frame.
    looking = geometry.unit(np.random.default_rng(5).normal(size=(50, 3)))
    red = SHADING[:15]
    before = harmonics.basis(looking)[:, 1:] @ scene.columns(original, red).T
    after = harmonics.basis(geometry.rotate(turn, looking))[:, 1:] @ scene.columns(moved, red).T

    assert after == pytest.approx(before)

    # A model with fewer than all 45 terms keeps none of them. One stray column shows it.
    partial = {}
    for name, values in original.items():
        if name not in SHADING:
            partial[name] = values
    partial["f_rest_0"] = original["x"]

    for name in scene.to_object_frame(partial, frame):
        assert not name.startswith("f_rest_")


def test_rotations():
    quarter_turn = geometry.axis_angle([0, 1, 0], 90)
    assert geometry.rotate(quarter_turn, [0, 0, 1]) == pytest.approx([1, 0, 0])

    half_turn = geometry.multiply(quarter_turn, quarter_turn)
    assert geometry.rotate(half_turn, [0, 0, 1]) == pytest.approx([0, 0, -1])

    flip = geometry.rotation_between([0, 1, 0], [0, -1, 0])
    assert geometry.rotate(flip, [0, 1, 0]) == pytest.approx([0, -1, 0])

    turned = geometry.rotate(quarter_turn, [1, 2, 3])
    back = geometry.conjugate(quarter_turn)
    assert geometry.rotate(back, turned) == pytest.approx([1, 2, 3])

    # A pose stores world-to-camera, so its viewing direction undoes that rotation.
    pose = Pose(quaternion_wxyz=tuple(back), translation=(0, 0, 0))
    assert pose.forward() == pytest.approx([1, 0, 0])
