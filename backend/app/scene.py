"""Find the captured object and move the trained model into a frame centred on it.

In the object frame the object sits at the origin and fits inside the unit sphere. Up is -y:
x right, y down, z forward, as COLMAP cameras and the splat viewer use.
"""
from pathlib import Path

import numpy as np

from . import geometry, harmonics
from .media import ProcessingError

CAPTURE_HINT = "Place one object on a flat, textured surface and film all the way around it."

MAX_SPLAT_SIZE = 0.2
MIN_OPACITY = 0.05
CLUSTER_CELL = 0.04

POSITION = ["x", "y", "z"]
SCALE = ["scale_0", "scale_1", "scale_2"]
ROTATION = ["rot_0", "rot_1", "rot_2", "rot_3"]
FLAT_COLOUR = ["f_dc_0", "f_dc_1", "f_dc_2"]


def find_table(
    points: np.ndarray,
    eye: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    """The plane most points lie on, as (unit normal towards `eye`, offset, thickness)."""
    thickness = 0.02 * np.median(np.linalg.norm(points - eye, axis=1))
    sample = points[rng.choice(len(points), min(len(points), 2000), replace=False)]

    # RANSAC: try the planes through 400 random triples of points.
    first, second, third = sample[rng.integers(len(sample), size=(3, 400))]
    normals = np.cross(second - first, third - first)
    proper = np.linalg.norm(normals, axis=1) > 1e-12
    normals = geometry.unit(normals[proper])
    offsets = np.sum(normals * first[proper], axis=1)

    distances = np.abs(sample @ normals.T - offsets)
    points_on_plane = (distances < thickness).sum(axis=0)
    best = points_on_plane.argmax()

    if points_on_plane[best] < 0.3 * len(sample):
        raise ProcessingError(f"No flat surface was found under the object. {CAPTURE_HINT}")

    normal = normals[best]
    offset = offsets[best]

    if normal @ eye < offset:
        normal = -normal
        offset = -offset

    return normal, offset, thickness


def locate_object(
    points: np.ndarray,
    centers: np.ndarray,
    forwards: np.ndarray,
    seed: int = 0,
) -> dict:
    """The object frame, from the sparse points and each camera's centre and viewing direction."""
    if len(points) < 3:
        raise ProcessingError(f"Too few 3D points were reconstructed. {CAPTURE_HINT}")

    rng = np.random.default_rng(seed)
    up, offset, thickness = find_table(points, np.median(centers, axis=0), rng)

    def height(positions):
        return positions @ up - offset

    def on_table(positions):
        return positions - np.multiply.outer(height(positions), up)

    def sideways(positions, origin):
        return np.linalg.norm(on_table(positions) - origin, axis=-1)

    # The object stands where the cameras were pointing.
    looking_down = forwards @ up < -0.05
    if not looking_down.any():
        raise ProcessingError(f"The camera never looked down at the surface. {CAPTURE_HINT}")

    eyes = centers[looking_down]
    gazes = forwards[looking_down]
    hits = eyes - gazes * (height(eyes) / (gazes @ up))[:, None]
    focus = np.median(hits, axis=0)
    reach = np.median(sideways(centers, focus))

    above = height(points) > 3 * thickness
    nearby = sideways(points, focus) < reach
    standing = points[above & nearby]

    if len(standing) < 20:
        raise ProcessingError(f"No object was found where the camera looked. {CAPTURE_HINT}")

    base = on_table(np.median(standing, axis=0))
    radius = 1.15 * np.percentile(sideways(standing, base), 98)
    tall = 1.1 * np.percentile(height(standing), 99)
    scale = 1 / np.hypot(radius, tall / 2)

    # Coverage is the full circle minus the widest gap between cameras. Cameras almost
    # directly overhead are left out, because they are on no particular side.
    around = on_table(centers) - base
    distance = np.linalg.norm(around, axis=1)
    around = around[distance > 0.25 * np.median(distance)]
    east = geometry.unit(around[0])
    north = np.cross(up, east)
    angles = np.sort(np.degrees(np.arctan2(around @ north, around @ east)))
    gaps = np.diff(np.append(angles, angles[0] + 360))

    return {
        "origin": (base + up * tall / 2).tolist(),
        "rotation_wxyz": geometry.rotation_between(up, [0, -1, 0]).tolist(),
        "scale": float(scale),
        "radius": float(radius * scale),
        "half_height": float(tall / 2 * scale),
        "table_clearance": float(thickness * scale),
        "coverage_degrees": float(360 - gaps.max()),
        "object_points": len(standing),
    }


def read_splats(path: Path) -> dict[str, np.ndarray]:
    """A Gaussian Splatting PLY as one array per property."""
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    names = []

    for line in data[:end].decode("ascii").splitlines():
        if line.startswith("property float "):
            names.append(line.split()[2])

    table = np.frombuffer(data, dtype="<f4", offset=end).reshape(-1, len(names))

    splats = {}
    for column, name in enumerate(names):
        splats[name] = table[:, column]

    return splats


def write_splats(path: Path, splats: dict[str, np.ndarray]) -> None:
    table = np.column_stack(list(splats.values())).astype("<f4")

    header = "ply\n"
    header += "format binary_little_endian 1.0\n"
    header += f"element vertex {len(table)}\n"
    for name in splats:
        header += f"property float {name}\n"
    header += "end_header\n"

    path.write_bytes(header.encode("ascii") + table.tobytes())


def columns(splats: dict, names: list[str]) -> np.ndarray:
    return np.column_stack([splats[name] for name in names])


def to_object_frame(splats: dict, frame: dict) -> dict[str, np.ndarray]:
    """Move splats from the reconstruction's coordinates into the object frame."""
    turn = frame["rotation_wxyz"]
    scale = frame["scale"]

    position = scale * geometry.rotate(turn, columns(splats, POSITION) - frame["origin"])
    rotation = geometry.multiply(turn, geometry.unit(columns(splats, ROTATION)))
    size = columns(splats, SCALE) + np.log(scale)  # sizes are stored as logarithms

    moved = dict(splats)
    moved.update(zip(POSITION, position.T))
    moved.update(zip(ROTATION, rotation.T))
    moved.update(zip(SCALE, size.T))

    # View-dependent colour is stored channel by channel: all of red, then green, then blue.
    shading = [name for name in splats if name.startswith("f_rest_")]
    shading.sort(key=lambda name: int(name.removeprefix("f_rest_")))

    if len(shading) == 45:
        coefficients = columns(splats, shading).reshape(-1, 3, 15)
        turned = harmonics.rotate(coefficients, turn)
        moved.update(zip(shading, turned.reshape(-1, 45).T))
    else:
        for name in shading:
            del moved[name]

    return moved


def largest_cluster(positions: np.ndarray) -> np.ndarray:
    """True for the points in the largest group of touching grid cells."""
    cells = [tuple(cell) for cell in np.floor(positions / CLUSTER_CELL).astype(int)]
    occupied = set(cells)
    group_of = {}
    group_count = 0

    for start in occupied:
        if start in group_of:
            continue

        group = group_count
        group_count += 1
        group_of[start] = group
        stack = [start]

        while stack:
            x, y, z = stack.pop()

            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    for k in (-1, 0, 1):
                        neighbour = (x + i, y + j, z + k)
                        if neighbour in occupied and neighbour not in group_of:
                            group_of[neighbour] = group
                            stack.append(neighbour)

    groups = np.array([group_of[cell] for cell in cells])
    return groups == np.bincount(groups).argmax()


def above_table(splats: dict, frame: dict, body: np.ndarray) -> np.ndarray:
    """True for splats clear of the table, or close to it but under the object.

    A flat cut at the table would either leave a ring of table around the base or slice
    the base off. So near the table, only splats under the outline of `body` are kept.
    """
    height = frame["half_height"] - splats["y"]
    zone = 2 * frame["table_clearance"]

    cells = np.floor(columns(splats, ["x", "z"]) / CLUSTER_CELL).astype(int)
    just_above = body & (height > zone) & (height < 3 * zone)
    outline = {tuple(cell) for cell in cells[just_above]}
    under_object = np.array([tuple(cell) in outline for cell in cells])

    clear = height > zone
    resting = (height > frame["table_clearance"] / 4) & under_object
    return clear | resting


def belongs_to_object(splats: dict, frame: dict) -> np.ndarray:
    """True for splats that are part of the object."""
    in_radius = np.hypot(splats["x"], splats["z"]) <= frame["radius"]
    below_top = splats["y"] >= -frame["half_height"]
    compact = columns(splats, SCALE).max(axis=1) < np.log(MAX_SPLAT_SIZE)
    visible = splats["opacity"] > np.log(MIN_OPACITY / (1 - MIN_OPACITY))  # stored as a logit

    solid = in_radius & below_top & compact & visible
    solid &= above_table(splats, frame, solid)

    if solid.any():
        solid[solid] = largest_cluster(columns(splats, POSITION)[solid])

    return solid


def isolate(model: Path, frame: dict, scene_path: Path, object_path: Path) -> dict:
    """Write the whole scene and the object alone, both in the object frame."""
    scene = to_object_frame(read_splats(model), frame)
    inside = belongs_to_object(scene, frame)

    if inside.sum() < 100:
        raise ProcessingError(
            f"The trained model has almost nothing where the object should be. {CAPTURE_HINT}")

    object_only = {}
    for name, values in scene.items():
        object_only[name] = values[inside]

    write_splats(scene_path, scene)
    write_splats(object_path, object_only)

    return {"scene_gaussians": len(inside), "object_gaussians": int(inside.sum())}
