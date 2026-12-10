"""Rotations as unit quaternions (w, x, y, z) on numpy arrays.

Every function accepts a single quaternion or vector, or an array of them (one per row).
"""
import numpy as np


def unit(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def axis_angle(axis, degrees: float) -> np.ndarray:
    half = np.radians(degrees) / 2
    return np.concatenate([[np.cos(half)], np.sin(half) * unit(axis)])


def rotation_between(source, target) -> np.ndarray:
    """Shortest rotation taking unit vector `source` onto unit vector `target`."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    cosine = np.dot(source, target)

    # Opposite vectors: half a turn about any axis perpendicular to them.
    if cosine < -1 + 1e-9:
        other = [1, 0, 0] if abs(source[0]) < 0.9 else [0, 1, 0]
        return axis_angle(np.cross(source, other), 180)

    return unit(np.concatenate([[1 + cosine], np.cross(source, target)]))


def conjugate(q) -> np.ndarray:
    return np.asarray(q, dtype=float) * [1, -1, -1, -1]


def multiply(p, q) -> np.ndarray:
    """The rotation that applies q first, then p."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    pw = p[..., :1]
    pv = p[..., 1:]
    qw = q[..., :1]
    qv = q[..., 1:]

    scalar = pw * qw - np.sum(pv * qv, axis=-1, keepdims=True)
    vector = pw * qv + qw * pv + np.cross(pv, qv)
    return np.concatenate([scalar, vector], axis=-1)


def rotate(q, vectors) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    w = q[..., :1]
    axis = q[..., 1:]
    return vectors + 2 * np.cross(axis, w * vectors + np.cross(axis, vectors))
