"""The exact engine, one function per C++ step, same order (PORTING_PLAN.md §4).

Hot loops run in the Rust kernels when available (``backend="rust"``); ``backend="reference"`` uses
the pure-Python references (slow, for small grids and tests). Both are bit-identical to the C++.
"""
from __future__ import annotations

import sys

import numpy as np

from ... import _native
from ...config import GlobalSettings
from ...core import lattice
from ...params import Geometry, Params, derive
from ..base import ProjectionResult

DBL_MAX = sys.float_info.max


def _backend(backend: str) -> str:
    if backend == "auto":
        return "rust" if _native.have_kernels() else "reference"
    if backend == "rust" and not _native.have_kernels():
        raise RuntimeError("spire._kernels is not built")
    return backend


def slice_axes_frame(g: Geometry) -> tuple[list[float], list[float], list[float]]:
    return lattice.slice_frame(g.theta, g.phi, g.cell.A_dir, g.inplane.b1)


def _accumulate(start: float, step: float, n: int) -> np.ndarray:
    """``v = start; repeat: use v; v += step`` - the C++ accumulated coordinates (not cumsum)."""
    out = np.empty(n, dtype=np.float64)
    v = start
    for i in range(n):
        out[i] = v
        v += step
    return out


def axes(p: Params, g: Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three 1-D coordinate sequences of ``set_up_points`` (jx, iy, kz)."""
    jx = _accumulate(-g.L_2[0], g.dx, g.n_points_x)
    iy = _accumulate(-g.L_2[1], g.dy, g.n_points_y)
    kz = _accumulate(p.slice_position - 0.5 * g.L[2], g.dz, g.n_points_z)
    return jx, iy, kz


def voxel_points(p: Params, g: Geometry | None = None) -> np.ndarray:
    """Voxel positions as float32 ``(N, 3)`` (only for export; large)."""
    g = g or derive(p)
    jx, iy, kz = axes(p, g)
    nx, ny, nz = slice_axes_frame(g)
    pts = np.empty((len(iy), len(jx), len(kz), 3), dtype=np.float32)
    for c in range(3):
        pts[..., c] = (jx[None, :, None] * nx[c] + iy[:, None, None] * ny[c] + kz[None, None, :] * nz[c]).astype(
            np.float32
        )
    return pts.reshape(-1, 3)


def edt(grid: np.ndarray, g: Geometry, periodic: bool = False, backend: str = "auto") -> np.ndarray:
    """Squared EDT of a flat int16 grid (``distance_transform<short, float>``)."""
    dims = [g.n_points_x, g.n_points_y, g.n_points_z]
    spacing = [g.dx, g.dy, g.dz]
    if _backend(backend) == "rust":
        k = _native.kernels()
        assert k is not None
        return k.edt_sq(np.ascontiguousarray(grid, dtype=np.int16), dims, spacing, periodic)
    from ..._reference.edt import edt_3d

    return edt_3d(grid, dims, spacing, periodic)


def _classify(p: Params, g: Geometry, min_width: float, backend: str):
    jx, iy, kz = axes(p, g)
    frame = slice_axes_frame(g)
    if _backend(backend) == "rust":
        k = _native.kernels()
        assert k is not None
        flat = [c for row in frame for c in row]
        return k.classify(p.type, jx, iy, kz, flat, list(g.inv_a), p.surface_level, min_width)
    from ..._reference.voxels import classify

    return classify(p.type, jx, iy, kz, frame, g.inv_a, p.surface_level, min_width)


def membrane_positions(membranes: list[float]) -> np.ndarray:
    """``mem_pos``: sorted boundaries d +- w/2 plus +-DBL_MAX; duplicates are kept."""
    mem_pos = []
    for i in range(0, len(membranes), 2):
        mem_pos += [membranes[i] + membranes[i + 1] / 2.0, membranes[i] - membranes[i + 1] / 2.0]
    mem_pos += [-DBL_MAX, DBL_MAX]
    return np.array(sorted(mem_pos), dtype=np.float64)


def assign_channels(sign: np.ndarray, dmap: np.ndarray, membranes: list[float]) -> np.ndarray:
    """``channel = sign * (id + 1)``, id = first interval with mem_pos[id] <= sign*sqrt(d2) < mem_pos[id+1]."""
    mem_pos = membrane_positions(membranes)
    val = sign.astype(np.float64) * np.sqrt(dmap.astype(np.float64))
    idx = np.searchsorted(mem_pos, val, side="right") - 1
    # values outside [mem_pos[0], mem_pos[-1]) leave the C++ loop with id = len(mem_pos) - 1
    idx = np.where((val >= mem_pos[0]) & (val < mem_pos[-1]), idx, len(mem_pos) - 1)
    return ((idx + 1) * sign).astype(np.int16)


def mark_membranes(grid: np.ndarray, channel: np.ndarray, dmap: np.ndarray, membranes: list[float]) -> np.ndarray:
    """Second loop of ``set_grid``: main membrane and the secondary membranes (open intervals)."""
    real = np.sqrt(dmap.astype(np.float64))
    mark = real < 0.5 * membranes[1]
    for j in range(2, len(membranes), 2):
        d, w = membranes[j], membranes[j + 1]
        if d >= 0:
            mark |= (real > (d - w / 2.0)) & (real < (d + w / 2.0)) & (channel > 0)
        else:
            mark |= (real > (-d - w / 2.0)) & (real < (-d + w / 2.0)) & (channel < 0)
    out = grid.copy()
    out[mark] = 1
    return out


def apply_channel_colors(grid: np.ndarray, channel: np.ndarray, channel_filled: list[int]) -> np.ndarray:
    """The colouring loop of ``compute_projection`` (``set_channel_color``)."""
    out = grid.copy()
    absch = np.abs(channel.astype(np.int32))
    for ii, flag in enumerate(channel_filled):
        if ii % 2 == 0:
            if flag != 0:
                out[absch == ii + 1] = 1
        elif flag != 1:
            out[absch == ii + 1] = 0
    return out


def project_grid(grid: np.ndarray, g: Geometry) -> np.ndarray:
    return (grid.reshape(g.shape) == 1).sum(axis=2).astype(np.float32)


class ShellCache:
    """Keeps the membrane shell, channel signs and first distance map of the last projection.

    They depend on the surface, geometry and resolution only, so changing just the membranes or the
    filled channels reuses them and skips the level-set evaluation and the distance transform.
    """

    def __init__(self) -> None:
        self.key: tuple | None = None
        self.value: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @staticmethod
    def make_key(p: Params, min_width: float, backend: str) -> tuple:
        q = p.copy()
        q.membranes, q.channel_filled = [], []
        return (repr(q), min_width, backend)

    def clear(self) -> None:
        self.key = self.value = None


def compose(grid: np.ndarray, sign: np.ndarray, dmap: np.ndarray, p: Params, g: Geometry,
            backend: str = "auto") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Channels, membranes, colouring and the projection: ``(grid, channel, projection)``.

    The Rust kernel does all four in one pass without grid-sized f64 temporaries; the NumPy path is
    the step-by-step reference. Both give identical results.
    """
    k = _native.kernels() if _backend(backend) == "rust" else None
    if k is not None and hasattr(k, "compose"):
        dims = [g.n_points_x, g.n_points_y, g.n_points_z]
        out_grid, channel, proj = k.compose(
            np.ascontiguousarray(grid, dtype=np.int16), np.ascontiguousarray(sign, dtype=np.int16),
            np.ascontiguousarray(dmap, dtype=np.float32), [float(v) for v in p.membranes],
            [int(v) for v in p.channel_filled], dims)
        return out_grid, channel, proj.reshape(g.n_points_y, g.n_points_x)
    channel = assign_channels(sign, dmap, p.membranes)
    marked = mark_membranes(grid, channel, dmap, p.membranes)
    coloured = apply_channel_colors(marked, channel, p.channel_filled)
    return coloured, channel, project_grid(coloured, g)


def compute_projection(
    p: Params,
    gs: GlobalSettings | None = None,
    backend: str = "auto",
    geometry: Geometry | None = None,
    with_dist2: bool = False,
    cache: ShellCache | None = None,
) -> ProjectionResult:
    """``update_geometry`` + ``compute_projection``.

    ``dist2`` (EDT #2 of the membrane grid, before the colouring) is not needed for the image; SPIRE
    computes it anyway. It is filled only with ``with_dist2=True``. ``cache`` reuses the shell and the
    first distance map when only the membranes or the filled channels changed.
    """
    gs = gs or GlobalSettings()
    g = geometry or derive(p)
    key = ShellCache.make_key(p, gs.level_min_width, _backend(backend)) if cache is not None else None
    if cache is not None and cache.key == key and cache.value is not None:
        grid0, sign, dmap = cache.value
    else:
        grid0, sign = _classify(p, g, gs.level_min_width, backend)
        dmap = edt(grid0, g, False, backend)
        if cache is not None:
            cache.key, cache.value = key, (grid0, sign, dmap)
    dist2 = None
    if with_dist2:
        channel = assign_channels(sign, dmap, p.membranes)
        dist2 = edt(mark_membranes(grid0, channel, dmap, p.membranes), g, False, backend)
    grid, channel, projection = compose(grid0, sign, dmap, p, g, backend)
    return ProjectionResult(p.copy(), g, projection.astype(np.float32, copy=False), grid, channel, dist2)
