"""Spherical harmonics, the way Gaussian Splatting stores view-dependent colour.

Each splat's colour seen from direction d is 0.5 + sum(coefficient_k * basis_k(d)), one set of
coefficients per colour channel. Degree 0 is the flat colour; degrees 1 to 3 add the change with
viewing direction (highlights).
"""
import numpy as np

from . import geometry

BANDS = [slice(0, 3), slice(3, 8), slice(8, 15)]  # degrees 1 to 3 among the 15 stored terms


def basis(directions: np.ndarray) -> np.ndarray:
    """The 16 spherical harmonics of degree 0 to 3 for each unit direction, one per row.

    These are the standard formulas, in the order and sign Gaussian Splatting models use.
    """
    x, y, z = directions.T
    xx = x * x
    yy = y * y
    zz = z * z

    degree_0 = [
        np.full_like(x, 0.28209479177387814),
    ]
    degree_1 = [
        -0.4886025119029199 * y,
        0.4886025119029199 * z,
        -0.4886025119029199 * x,
    ]
    degree_2 = [
        1.0925484305920792 * (x * y),
        -1.0925484305920792 * (y * z),
        0.31539156525252005 * (2 * zz - xx - yy),
        -1.0925484305920792 * (x * z),
        0.5462742152960396 * (xx - yy),
    ]
    degree_3 = [
        -0.5900435899266435 * y * (3 * xx - yy),
        2.890611442640554 * (x * y) * z,
        -0.4570457994644658 * y * (4 * zz - xx - yy),
        0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
        -0.4570457994644658 * x * (4 * zz - xx - yy),
        1.445305721320277 * z * (xx - yy),
        -0.5900435899266435 * x * (xx - 3 * yy),
    ]

    return np.stack(degree_0 + degree_1 + degree_2 + degree_3, axis=1)


def rotate(coefficients: np.ndarray, turn) -> np.ndarray:
    """Turn the 15 view-dependent coefficients of each channel by the rotation `turn`."""
    # In each new direction the colour must equal the old colour in the direction it came
    # from. Each degree only mixes with itself, so sample directions solve one band at a time.
    samples = geometry.unit(np.random.default_rng(0).normal(size=(64, 3)))
    new = basis(samples)[:, 1:]
    old = basis(geometry.rotate(geometry.conjugate(turn), samples))[:, 1:]

    turned = np.empty_like(coefficients, dtype=float)

    for band in BANDS:
        matrix = np.linalg.pinv(new[:, band]) @ old[:, band]
        turned[..., band] = coefficients[..., band] @ matrix.T

    return turned
