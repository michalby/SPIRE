"""Port of ``VEC_MAT_MATH`` (src/vec_mat_math.hpp) on plain Python floats.

Every function keeps the C++ evaluation order so results are bit-identical (no NumPy, no FMA).
Vectors are 3-sequences; matrices are 3-tuples of rows (``Matrix.v, .w, .z``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

Vec = Sequence[float]
Mat = Sequence[Sequence[float]]


def dot(v: Vec, w: Vec) -> float:
    return v[0] * w[0] + v[1] * w[1] + v[2] * w[2]


def s_prod(s: float, w: Vec) -> list[float]:
    return [s * w[0], s * w[1], s * w[2]]


def mat_vec(m: Mat, v: Vec) -> list[float]:
    return [dot(m[0], v), dot(m[1], v), dot(m[2], v)]


def cross(a: Vec, b: Vec) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(v: Vec) -> list[float]:
    ll = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return [v[0] / ll, v[1] / ll, v[2] / ll]


def rot_y(ang: float) -> list[list[float]]:
    c, s = math.cos(ang), math.sin(ang)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def rot_z(ang: float) -> list[list[float]]:
    c, s = math.cos(ang), math.sin(ang)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def rot_n(n: Vec, ang: float) -> list[list[float]]:
    """Rodrigues rotation about the unit vector ``n`` (``get_rot_n``)."""
    cc = 1 - math.cos(ang)
    ss = math.sin(ang)
    c = math.cos(ang)
    return [
        [c + n[0] * n[0] * cc, n[0] * n[1] * cc - n[2] * ss, n[0] * n[2] * cc + n[1] * ss],
        [n[1] * n[0] * cc + n[2] * ss, c + n[1] * n[1] * cc, n[1] * n[2] * cc - n[0] * ss],
        [n[2] * n[0] * cc - n[1] * ss, n[2] * n[1] * cc + n[0] * ss, c + n[2] * n[2] * cc],
    ]
