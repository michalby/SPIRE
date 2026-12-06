"""The ``continuous`` engine (PORTING_PLAN.md §5): true signed distance to the analytic surface.

Method of the MISTER PLIS *SPIRE 3D model* tool (``tools-png/_spire.py``), generalised to all 7 surfaces
and to SPIRE's own voxel grid:

1. sample ``f − c`` on the node grid padded by ``reach`` and take the marching-cubes vertices of
   ``f = c`` as seed points;
2. at each node, the distance to the nearest seed (k-d tree, capped at ``reach``), refined by
   foot-point iteration on the analytic ``f`` (3 × {2 Newton steps onto ``f = c``, tangent-plane step
   towards the node}, then 2 Newton steps); sign ``+`` where ``f ≤ c``, as in SPIRE;
3. the membranes and filled channels become one implicit solid
   ``φ = min_i max(lo_i − s, s − hi_i)`` over the filled ``[lo, hi]`` ranges of ``s``.

Channel labels use the exact engine's convention (``sign · (interval index + 1)``), so all measurements
of :mod:`spire.measure` run unchanged on the result.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ...config import GlobalSettings
from ...params import Geometry, Params, derive
from ..base import ProjectionResult
from ..exact.pipeline import axes as spire_axes
from ..exact.pipeline import slice_axes_frame
from .field import Surface

Progress = Callable[[float, str], None]


def _no_progress(f: float, msg: str) -> None:
    pass


@dataclass
class Options:
    """``grid``: ``"spire"`` (the exact engine's nodes, so the engines can be diffed pixel by pixel) or
    ``"centered"`` (cell centres ``−L/2 + (j + ½)h``, the tools-png behaviour).
    ``mode``: ``"count"`` (solid nodes per column, like SPIRE), ``"supersample"`` (``samples`` sub-nodes
    per voxel along the view, anti-aliased) or ``"ray"`` (path length through the solid per pixel ray,
    from ``samples`` sub-steps per voxel with linear root location; independent of ``n_z``).
    """

    grid: str = "spire"
    mode: str = "count"
    samples: int = 4
    refine_steps: int = 3
    reach: float | None = None  # distance cap; default: just past the outermost membrane (enough for images)


def surface_of(p: Params, g: Geometry) -> Surface:
    return Surface(p.type, tuple(float(v) for v in g.inv_a), float(p.surface_level))  # type: ignore[arg-type]


def edges_of(membranes: list[float]) -> list[float]:
    """Interval edges of the signed distance: ``[-inf, sorted(d ± w/2)..., +inf]`` (= SPIRE's ``mem_pos``)."""
    b = []
    for i in range(0, len(membranes), 2):
        b += [membranes[i] - membranes[i + 1] / 2.0, membranes[i] + membranes[i + 1] / 2.0]
    return [-math.inf, *sorted(b), math.inf]


def filled_intervals(membranes: list[float], filled: list[int]) -> list[tuple[float, float]]:
    """Filled ranges of ``s``: channels (even index) with flag ≠ 0 and membranes (odd index) with flag = 1,
    as SPIRE's colouring loop; merged where they touch."""
    e = edges_of(membranes)
    out: list[list[float]] = []
    for i, flag in enumerate(filled[: len(e) - 1]):
        solid = flag != 0 if i % 2 == 0 else flag == 1
        lo, hi = e[i], e[i + 1]
        if not solid or hi <= lo:
            continue
        if out and out[-1][1] >= lo:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def solid_phi(s: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    phi = np.full(s.shape, np.inf, dtype=np.float32)
    for lo, hi in intervals:
        phi = np.minimum(phi, np.maximum(np.float32(lo) - s, s - np.float32(hi)))
    return phi


# --------------------------------------------------------------------------- distance


def _crystal(frame: np.ndarray, u, v, w) -> np.ndarray:
    return u[..., None] * frame[0] + v[..., None] * frame[1] + w[..., None] * frame[2]


def refine(surf: Surface, X: np.ndarray, P: np.ndarray, steps: int = 3) -> np.ndarray:
    """Distance from points ``X`` to ``f = c`` starting at foot points ``P`` (tools-png ``_refine``)."""

    def newton(P):
        f, g = surf.value_grad(P)
        return P - (f / np.maximum((g * g).sum(1), 1e-30))[:, None] * g

    for _ in range(steps):
        P = newton(newton(P))
        g = surf.grad(P)
        nrm = g / np.maximum(np.linalg.norm(g, axis=1), 1e-30)[:, None]
        r = X - P
        P = P + r - (r * nrm).sum(1)[:, None] * nrm
    P = newton(newton(P))
    d = np.linalg.norm(X - P, axis=1)
    # a foot point must lie on f = c: where Newton did not converge, the distance is not valid
    f, g = surf.value_grad(P)
    off = np.abs(f) / np.maximum(np.linalg.norm(g, axis=1), 1e-30)
    ok = np.isfinite(d) & (off < 1e-6 * (2 * math.pi / max(surf.inv_a)))
    return np.where(ok, d, np.inf)


def signed_distance(
    surf: Surface,
    frame: np.ndarray,
    nodes: tuple[np.ndarray, np.ndarray, np.ndarray],
    reach: float,
    refine_steps: int = 3,
    progress: Progress = _no_progress,
    seed_spacing: float | None = None,
) -> np.ndarray:
    """Signed distance (``+`` where ``f ≤ c``, ``|s| ≤ reach``) on the grid ``nodes`` = (u, v, w) slice
    coordinates. Returns an array indexed ``[iu, iv, iw]``.

    Seeds come from marching cubes on their own grid (the node spacing, but at most ``seed_spacing``,
    default ``min(a)/48``), padded by ``reach``: coarse node grids would otherwise miss thin parts of the
    surface and refine towards a farther foot point.
    """
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    cap = seed_spacing or (2 * math.pi / max(surf.inv_a)) / 48
    seed_axes = []
    for c in nodes:
        h = float(c[1] - c[0]) if len(c) > 1 else cap
        h = min(h, cap)
        lo, hi = float(c.min()) - reach - 2 * h, float(c.max()) + reach + 2 * h
        seed_axes.append(lo + h * np.arange(int(math.ceil((hi - lo) / h)) + 1))
    hs = [float(a[1] - a[0]) for a in seed_axes]
    progress(0.05, "Sampling the surface")
    f = np.empty([len(a) for a in seed_axes], dtype=np.float32)
    V, W = np.meshgrid(seed_axes[1], seed_axes[2], indexing="ij")
    for i, u in enumerate(seed_axes[0]):
        f[i] = surf(_crystal(frame, np.full(V.shape, u), V, W))
    Vc, Wc = np.meshgrid(nodes[1], nodes[2], indexing="ij")
    shape = (len(nodes[0]), *Vc.shape)
    dist = np.full(shape, reach, dtype=np.float32)
    fin = np.empty(shape, dtype=np.float32)
    have = bool(float(np.min(f)) < 0 < float(np.max(f)))
    tree = verts = None
    if have:
        verts = marching_cubes(f, level=0.0, spacing=tuple(hs), allow_degenerate=False)[0]
        verts += [a[0] for a in seed_axes]
        tree = cKDTree(verts)
    del f
    rows = max(1, int(1.5e6 // max(Vc.size, 1)))
    n0 = len(nodes[0])
    for i0 in range(0, n0, rows):
        progress(0.1 + 0.85 * i0 / n0, "Measuring distances to the surface")
        U = nodes[0][i0:i0 + rows]
        local = np.stack(np.broadcast_arrays(U[:, None, None], Vc[None], Wc[None]), axis=-1).reshape(-1, 3)
        X = _crystal(frame, local[:, 0], local[:, 1], local[:, 2])
        fin[i0:i0 + rows] = surf(X).reshape(len(U), *Vc.shape)
        if tree is None or verts is None:
            continue
        d, idx = tree.query(local, distance_upper_bound=reach, workers=-1)
        near = np.isfinite(d)
        d = np.where(near, d, reach)
        if near.any():
            P = _crystal(frame, verts[idx[near], 0], verts[idx[near], 1], verts[idx[near], 2])
            d[near] = np.minimum(d[near], refine(surf, X[near], P, refine_steps))
        dist[i0:i0 + rows] = np.minimum(d, reach).reshape(len(U), *Vc.shape)
    return np.where(fin <= 0, dist, -dist)


# --------------------------------------------------------------------------- projection


def node_axes(p: Params, g: Geometry, grid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """In-plane node positions u (x), v (y) and the first z node of each voxel layer, w (incl. position)."""
    if grid == "spire":
        return spire_axes(p, g)
    if grid == "centered":
        n = (g.n_points_x, g.n_points_y, g.n_points_z)
        h = (g.dx, g.dy, g.dz)
        u, v, w = (-g.L_2[i] + (np.arange(n[i]) + 0.5) * h[i] for i in range(3))
        return u, v, w + p.slice_position
    raise ValueError(f"unknown grid {grid!r}")


def channels_from_s(s: np.ndarray, membranes: list[float]) -> np.ndarray:
    """``sign · (interval index + 1)`` with SPIRE's ``mem_pos`` intervals (half-open, ``[lo, hi)``)."""
    e = np.array(edges_of(membranes)[1:-1], dtype=np.float64)
    idx = np.searchsorted(e, s.astype(np.float64), side="right")
    sign = np.where(np.signbit(s), -1, 1)  # -0.0 (f > c on the surface) counts as negative, as in SPIRE
    return ((idx + 1) * sign).astype(np.int16)


def compute_projection(
    p: Params,
    gs: GlobalSettings | None = None,
    options: Options | None = None,
    geometry: Geometry | None = None,
    progress: Progress = _no_progress,
) -> ProjectionResult:
    """Projection with the continuous engine (distances capped at ``options.reach``).

    ``grid``/``channel`` use the C++ flat layout; ``extra`` holds
    ``s`` (signed distance, float32) and ``phi`` (implicit solid, < 0 inside) on the nodes."""
    opt = options or Options()
    g = geometry or derive(p)
    surf = surface_of(p, g)
    frame = np.array(slice_axes_frame(g), dtype=np.float64)
    u, v, w0 = node_axes(p, g, opt.grid)
    intervals = filled_intervals(p.membranes, p.channel_filled)
    bounds = [abs(b) for iv in intervals for b in iv if math.isfinite(b)]
    bounds += [abs(b) for b in edges_of(p.membranes)[1:-1]]
    k = max(1, int(opt.samples)) if opt.mode in ("supersample", "ray") else 1
    hz = g.dz / k
    reach = max(bounds, default=0.0) + 3 * max(g.dx, g.dy, hz)
    if opt.reach is not None:
        reach = max(reach, opt.reach)

    if opt.mode == "count":
        w = w0
    elif opt.mode == "supersample":
        w = (w0[:, None] + (np.arange(k)[None, :] + 0.5) * hz).reshape(-1)
    elif opt.mode == "ray":
        w = w0[0] + np.arange(len(w0) * k + 1) * hz
    else:
        raise ValueError(f"unknown mode {opt.mode!r}")

    s_xyz = signed_distance(surf, frame, (u, v, w), reach, opt.refine_steps, progress)
    s_all = np.ascontiguousarray(s_xyz.transpose(1, 0, 2))  # (ny, nx, nw)
    phi_all = solid_phi(s_all, intervals)
    ny, nx, nz = g.shape
    if opt.mode == "count":
        s, phi = s_all, phi_all
        projection = (phi < 0).sum(axis=2).astype(np.float32)
    elif opt.mode == "supersample":
        projection = ((phi_all < 0).reshape(ny, nx, nz, k).sum(axis=(2, 3)) / k).astype(np.float32)
        s = s_all.reshape(ny, nx, nz, k)[..., k // 2]
        phi = phi_all.reshape(ny, nx, nz, k)[..., k // 2]
    else:
        a, b = phi_all[..., :-1].astype(np.float64), phi_all[..., 1:].astype(np.float64)
        inside = np.where((a < 0) & (b < 0), 1.0, 0.0)
        cross = (a < 0) != (b < 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(a < 0, a, b) / (a - b)
            frac = np.abs(np.where(np.isfinite(frac), frac, 0.0))
        inside = np.where(cross, np.clip(frac, 0, 1), inside)
        projection = (inside.sum(axis=2) / k).astype(np.float32)
        s = s_all[..., : nz * k : k]
        phi = phi_all[..., : nz * k : k]
    grid = (phi < 0).astype(np.int16).reshape(-1)
    channel = channels_from_s(s, p.membranes).reshape(-1)
    progress(1.0, "Done")
    return ProjectionResult(p.copy(), g, projection, grid, channel, None,
                            {"engine": "continuous", "options": opt, "s": s.reshape(-1).astype(np.float32),
                             "phi": phi.reshape(-1).astype(np.float32)})
