"""Unit cell, orientation and in-plane lattice vectors (src/surface_projection.cpp 381-466, 975-1177).

All functions mirror the C++ evaluation order on Python floats (PORTING_PLAN.md §3.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import linalg as la

SURFACE_CHOICES = ("Gyroid", "Diamond", "Primitive", "Lonsdaleite", "I-WF", "Beta-M rods", "Sigma-P rods")
UNITCELL_DIM = (
    (1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0),
    (1.0, math.sqrt(3.0), 1.732692),
    (1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0),
)
TOLERANCE = 1e-5
PERIODICITY_CUTOFF = 2000.0


@dataclass(frozen=True)
class Cell:
    a: tuple[float, float, float]
    inv_a: tuple[float, float, float]
    A_dir: tuple[tuple[float, ...], ...]
    A_rec: tuple[tuple[float, ...], ...]


def update_a(type_: int, uc_scale_ab: float, uc_scale_c: float) -> Cell:
    """``surface_projection::update_a``."""
    dim = UNITCELL_DIM[type_]
    a = (uc_scale_ab * dim[0], uc_scale_ab * dim[1], uc_scale_c * dim[2])
    inv_a = (2 * math.pi / a[0], 2 * math.pi / a[1], 2 * math.pi / a[2])
    A_dir = ((a[0], 0.0, 0.0), (0.0, a[1], 0.0), (0.0, 0.0, a[2]))
    scale = 1.0 / la.dot(A_dir[0], la.cross(A_dir[1], A_dir[2]))
    a_star = la.s_prod(scale, la.cross(A_dir[1], A_dir[2]))
    b_star = la.s_prod(scale, la.cross(A_dir[2], A_dir[0]))
    c_star = la.s_prod(scale, la.cross(A_dir[0], A_dir[1]))
    return Cell(a, inv_a, A_dir, (tuple(a_star), tuple(b_star), tuple(c_star)))


def kernel_long(h: int, k: int, l: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The two in-plane lattice vectors IML's ``kernelLong(1, 3, [h k l], reduce=0)`` returns.

    Closed form (from tools-png ``_spire.spire_kernel``); checked against the real IML for every
    hkl in -12..12 and 5000 random triples up to +-500 (tests/parity/test_lattice.py).
    Returns ``(x, y)`` with x = kernel[0,2,4], y = kernel[1,3,5] as read in ``compute_smallest_uc``.
    """
    if h == 0 and k == 0 and l == 0:
        raise ValueError("At least one of hkl must be non-zero")
    if h == 0 and k == 0:
        return (0, -1, 0), (-1, 0, 0)
    g = math.gcd(abs(h), abs(k))
    x = [k // g, -h // g, 0]
    pivot = 1 if h != 0 else 0
    if x[pivot] > 0:
        x = [-c for c in x]
    y3 = -(g // math.gcd(g, abs(l)))
    if h != 0:
        for y1 in range(abs(h) // g):
            num = -l * y3 - k * y1
            if num % h == 0:
                return (x[0], x[1], x[2]), (num // h, y1, y3)
        raise AssertionError("no in-plane lattice vector")  # pragma: no cover
    return (x[0], x[1], x[2]), (0, -l * y3 // k, y3)


def c_acos(x: float) -> float:
    """C ``acos``: NaN outside [-1, 1] instead of raising."""
    return math.acos(x) if -1.0 <= x <= 1.0 else math.nan


def orientation_from_hkl(A_rec, h: int, k: int, l: int) -> tuple[float, float]:
    """``set_orientation_from_hkl``: returns ``(theta, phi)``."""
    n = la.unit(la.mat_vec(A_rec, (h, k, l)))
    n_xy = (n[0], n[1], 0.0)
    if n[0] == 0 and n[1] == 0:
        phi = 0.0
    else:
        phi = c_acos(la.dot(n_xy, (1.0, 0.0, 0.0)) / math.sqrt(n[0] * n[0] + n[1] * n[1]))
    if n[1] < 0:
        phi = 2 * math.pi - phi
    theta = c_acos(la.dot(n, (0.0, 0.0, 1.0)))
    return theta, phi


def c_round(x: float) -> float:
    """C ``round``: half away from zero (Python's ``round`` is half-to-even)."""
    r = float(math.trunc(x))
    if abs(x - r) >= 0.5:
        r += math.copysign(1.0, x)
    return r


def c_int(x: float) -> int:
    """C ``int(double)``: truncation toward zero."""
    return math.trunc(x)


def mod(lhs: float, rhs: float, tolerance: float = TOLERANCE) -> float:
    """``surface_projection::mod`` with its snap-to-integer rule."""
    divisor = lhs / rhs
    divisor_round = c_round(divisor)
    if abs(divisor_round - divisor) < tolerance:
        divisor_int = c_int(divisor_round)
    else:
        divisor_int = c_int(divisor)
    return lhs - (divisor_int * rhs)


def compute_periodicity(n, d_lattice: float, cutoff: float, a) -> list[int]:
    """``compute_periodicity``: closest lattice point along ``n`` (empty if none below ``cutoff``)."""
    n = la.unit(n)
    max_steps = c_int(cutoff / d_lattice) + 1
    step = 1
    while step < max_steps:
        xx = step * d_lattice * n[0]
        yy = step * d_lattice * n[1]
        zz = step * d_lattice * n[2]
        if abs(mod(xx, a[0])) < TOLERANCE and abs(mod(yy, a[1])) < TOLERANCE and abs(mod(zz, a[2])) < TOLERANCE:
            return [c_int(c_round(xx / a[0])), c_int(c_round(yy / a[1])), c_int(c_round(zz / a[2]))]
        step += 1
    return []


@dataclass(frozen=True)
class InPlane:
    b1: tuple[int, int, int]
    b2: tuple[int, int, int]
    len_b1: float
    len_b2: float
    alpha: float
    uc_dim_in_orientation: tuple[float, float, float]


def compute_smallest_uc(cell: Cell, h: int, k: int, l: int) -> InPlane:
    """``compute_smallest_uc(reduce=0)``."""
    x, y = kernel_long(h, k, l)
    true_x = la.mat_vec(cell.A_dir, x)
    true_y = la.mat_vec(cell.A_dir, y)
    true_n = la.mat_vec(cell.A_rec, (h, k, l))
    len_x = math.sqrt(la.dot(true_x, true_x))
    len_y = math.sqrt(la.dot(true_y, true_y))
    len_n = math.sqrt(la.dot(true_n, true_n))
    alpha = c_acos(la.dot(true_x, true_y) / (len_x * len_y))
    if len_x > len_y:
        b1, len_b1, b2, len_b2 = x, len_x, y, len_y
    else:
        b1, len_b1, b2, len_b2 = y, len_y, x, len_x
    true_n = la.unit(true_n)
    plane_dist = 1.0 / len_n
    pos = compute_periodicity(true_n, plane_dist, PERIODICITY_CUTOFF, cell.a)
    if pos:
        true_pos = la.mat_vec(cell.A_dir, pos)
        uc_z = math.sqrt(la.dot(true_pos, true_pos))
    else:
        uc_z = -1.0
    return InPlane(b1, b2, len_b1, len_b2, alpha, (len_b1, len_b2, uc_z))


def slice_frame(theta: float, phi: float, A_dir, b1) -> tuple[list[float], list[float], list[float]]:
    """The rotated slice axes ``(nx, ny, nz)`` from ``set_up_points``."""
    Ry, Rz = la.rot_y(theta), la.rot_z(phi)
    nx = la.mat_vec(Rz, la.mat_vec(Ry, (1.0, 0.0, 0.0)))
    ny = la.mat_vec(Rz, la.mat_vec(Ry, (0.0, 1.0, 0.0)))
    nz = la.mat_vec(Rz, la.mat_vec(Ry, (0.0, 0.0, 1.0)))
    true_b1 = la.mat_vec(A_dir, b1)
    quotient = la.dot(nx, true_b1) / math.sqrt(la.dot(true_b1, true_b1))
    if abs(1.0 - quotient) < 1e-15:
        quotient = 1.0
    ang = c_acos(quotient)
    rot = la.rot_n(nz, ang)
    nx, ny, nz = la.mat_vec(rot, nx), la.mat_vec(rot, ny), la.mat_vec(rot, nz)
    if abs(la.dot(nx, la.unit(true_b1)) - 1.0) > 1e-15:
        rot = la.rot_n(nz, -2 * ang)
        nx, ny, nz = la.mat_vec(rot, nx), la.mat_vec(rot, ny), la.mat_vec(rot, nz)
    return nx, ny, nz
