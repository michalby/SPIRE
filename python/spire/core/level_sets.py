"""The 7 level-set surfaces of SPIRE (src/level_sets.cpp).

Two evaluators with the same operand order:

* :func:`value_scalar` - plain ``math`` (glibc libm), exact reference for the ``exact`` engine;
* :func:`value` - NumPy arrays (fast; NumPy's SIMD ``sin``/``cos`` may differ from glibc by 1 ulp,
  PORTING_PLAN.md §3.2), used by the ``continuous`` engine and as a fallback.

The bit-exact bulk path is the Rust kernel ``spire._kernels.levels``.
"""
from __future__ import annotations

import math

import numpy as np

from . import _fourier_tables as ft

GYROID, DIAMOND, PRIMITIVE, LONSDALEITE, IWF, BETA_M, SIGMA_P = range(7)
SERIES = {LONSDALEITE: ft.LONSDALEITE, BETA_M: ft.BETA_M, SIGMA_P: ft.SIGMA_P}


def _series_scalar(series, xyz, inv_a) -> float:
    const_sign, const, terms = series
    s = -const if const_sign == "-" else const
    for sign, coef, factors in terms:
        p = coef
        for func, mult, axis in factors:
            arg = (mult * inv_a[axis]) * xyz[axis] if mult else inv_a[axis] * xyz[axis]
            p = p * (math.sin(arg) if func == 0 else math.cos(arg))
        s = s - p if sign == "-" else s + p
    return s


def value_scalar(type_: int, x: float, y: float, z: float, inv_a) -> float:
    """One level-set value, exactly as the C++ computes it (``x, y, z`` are the float32 positions)."""
    sin, cos = math.sin, math.cos
    if type_ == GYROID:
        return sin(inv_a[0] * x) * cos(inv_a[1] * y) + sin(inv_a[1] * y) * cos(inv_a[2] * z) + cos(
            inv_a[0] * x
        ) * sin(inv_a[2] * z)
    if type_ == DIAMOND:
        return cos(inv_a[0] * x) * cos(inv_a[1] * y) * cos(inv_a[2] * z) - sin(inv_a[0] * x) * sin(
            inv_a[1] * y
        ) * sin(inv_a[2] * z)
    if type_ == PRIMITIVE:
        return cos(inv_a[0] * x) + cos(inv_a[1] * y) + cos(inv_a[2] * z)
    if type_ == IWF:
        return 2 * (
            cos(inv_a[0] * x) * cos(inv_a[1] * y) + cos(inv_a[2] * z) * cos(inv_a[0] * x)
            + cos(inv_a[1] * y) * cos(inv_a[2] * z)
        ) - (cos(2 * inv_a[0] * x) + cos(2 * inv_a[1] * y) + cos(2 * inv_a[2] * z))
    if type_ in SERIES:
        return _series_scalar(SERIES[type_], (x, y, z), inv_a)
    raise ValueError("type not supported")


def _series_np(series, xyz, inv_a):
    const_sign, const, terms = series
    s = np.full(np.shape(xyz[0]), -const if const_sign == "-" else const, dtype=np.float64)
    cache: dict = {}
    for sign, coef, factors in terms:
        p = None
        for f in factors:
            if f not in cache:
                func, mult, axis = f
                arg = (mult * inv_a[axis]) * xyz[axis] if mult else inv_a[axis] * xyz[axis]
                cache[f] = np.sin(arg) if func == 0 else np.cos(arg)
            p = coef * cache[f] if p is None else p * cache[f]
        s = s - p if sign == "-" else s + p
    return s


def value(type_: int, x, y, z, inv_a) -> np.ndarray:
    """Vectorised level-set values (float64), same operand order as :func:`value_scalar`."""
    x, y, z = (np.asarray(c, dtype=np.float64) for c in (x, y, z))
    if type_ == GYROID:
        return np.sin(inv_a[0] * x) * np.cos(inv_a[1] * y) + np.sin(inv_a[1] * y) * np.cos(inv_a[2] * z) + np.cos(
            inv_a[0] * x
        ) * np.sin(inv_a[2] * z)
    if type_ == DIAMOND:
        cx, cy, cz = np.cos(inv_a[0] * x), np.cos(inv_a[1] * y), np.cos(inv_a[2] * z)
        sx, sy, sz = np.sin(inv_a[0] * x), np.sin(inv_a[1] * y), np.sin(inv_a[2] * z)
        return cx * cy * cz - sx * sy * sz
    if type_ == PRIMITIVE:
        return np.cos(inv_a[0] * x) + np.cos(inv_a[1] * y) + np.cos(inv_a[2] * z)
    if type_ == IWF:
        cx, cy, cz = np.cos(inv_a[0] * x), np.cos(inv_a[1] * y), np.cos(inv_a[2] * z)
        return 2 * (cx * cy + cz * cx + cy * cz) - (
            np.cos(2 * inv_a[0] * x) + np.cos(2 * inv_a[1] * y) + np.cos(2 * inv_a[2] * z)
        )
    if type_ in SERIES:
        return _series_np(SERIES[type_], (x, y, z), inv_a)
    raise ValueError("type not supported")


def lonsdaleite_topo(x: float, y: float, z: float, inv_a) -> float:
    """``level_set::lonsdaleite_topo`` (ported but not exposed, as in C++)."""
    x_ = inv_a[0] * (x + y / math.sqrt(3))
    y_ = inv_a[1] * (2.0 / math.sqrt(3)) * y
    z_ = inv_a[2] * z
    return -math.cos(2 * z_) + math.cos(x_) + math.cos(y_) + math.cos(x_ - y_) + math.sin(z_) * (
        -math.sin(x_) + math.sin(y_) + math.sin(x_ - y_)
    )
