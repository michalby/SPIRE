"""Level-set value and analytic gradient for all 7 SPIRE surfaces (PORTING_PLAN.md §5, B2).

Positions are Cartesian (the exact engine's voxel positions); ``inv_a`` is ``2π / a`` per axis, so
non-cubic cells (Lonsdaleite) need nothing special. The Fourier-series surfaces are differentiated
term by term from the generated tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core import level_sets as ls


def _series_grad(series, xyz, inv_a) -> np.ndarray:
    _, _, terms = series
    shape = np.shape(xyz[0])
    g = np.zeros((*shape, 3), dtype=np.float64)
    val: dict = {}
    der: dict = {}
    for _sign, _coef, factors in terms:
        for f in factors:
            if f not in val:
                func, mult, axis = f
                k = mult * inv_a[axis] if mult else inv_a[axis]
                arg = k * xyz[axis]
                s, c = np.sin(arg), np.cos(arg)
                val[f] = s if func == 0 else c
                der[f] = k * c if func == 0 else -k * s
    for sign, coef, factors in terms:
        sgn = -coef if sign == "-" else coef
        for i, fi in enumerate(factors):
            prod = sgn * der[fi]
            for j, fj in enumerate(factors):
                if j != i:
                    prod = prod * val[fj]
            g[..., fi[2]] += prod
    return g


def gradient(type_: int, x, y, z, inv_a) -> np.ndarray:
    """∇f at the given positions, shape ``(..., 3)``."""
    x, y, z = (np.asarray(c, dtype=np.float64) for c in (x, y, z))
    kx, ky, kz = inv_a
    if type_ in ls.SERIES:
        return _series_grad(ls.SERIES[type_], (x, y, z), inv_a)
    sx, cx, sy, cy, sz, cz = np.sin(kx * x), np.cos(kx * x), np.sin(ky * y), np.cos(ky * y), np.sin(kz * z), np.cos(
        kz * z)
    if type_ == ls.GYROID:  # sx*cy + sy*cz + cx*sz
        g = (kx * (cx * cy - sx * sz), ky * (-sx * sy + cy * cz), kz * (-sy * sz + cx * cz))
    elif type_ == ls.DIAMOND:  # cx*cy*cz - sx*sy*sz
        g = (kx * (-sx * cy * cz - cx * sy * sz),
             ky * (-cx * sy * cz - sx * cy * sz),
             kz * (-cx * cy * sz - sx * sy * cz))
    elif type_ == ls.PRIMITIVE:
        g = (-kx * sx, -ky * sy, -kz * sz)
    elif type_ == ls.IWF:  # 2(cx cy + cz cx + cy cz) - (cos 2kx x + cos 2ky y + cos 2kz z)
        g = (kx * (-2 * sx * (cy + cz) + 2 * np.sin(2 * kx * x)),
             ky * (-2 * sy * (cx + cz) + 2 * np.sin(2 * ky * y)),
             kz * (-2 * sz * (cx + cy) + 2 * np.sin(2 * kz * z)))
    else:
        raise ValueError("type not supported")
    return np.stack(g, axis=-1)


@dataclass(frozen=True)
class Surface:
    """``f(X) - c`` and its gradient for Cartesian points ``X`` of shape ``(..., 3)``."""

    type: int
    inv_a: tuple[float, float, float]
    level: float

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return ls.value(self.type, X[..., 0], X[..., 1], X[..., 2], self.inv_a) - self.level

    def grad(self, X: np.ndarray) -> np.ndarray:
        return gradient(self.type, X[..., 0], X[..., 1], X[..., 2], self.inv_a)
