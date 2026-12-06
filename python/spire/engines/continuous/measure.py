"""Measurements on the continuous distance field (PORTING_PLAN.md §5, B7).

* volumes: per channel interval ``[a, b)`` of ``s``, each node adds its voxel volume times the overlap
  of ``[s − h/2, s + h/2]`` with ``[a, b)`` divided by ``h`` (sub-voxel coverage; ``h`` = the geometric
  mean spacing). The channels add up to the box volume exactly;
* areas: the area of the marching-cubes isosurface ``s = lower edge of membrane j`` inside the node box —
  the side the voxel-face count of SPIRE measures (faces towards the lower channel id). Replaces CGAL;
* percolation and maximal pore radius: SPIRE's algorithm (:mod:`spire.measure`) on the true distance to
  the solid, ``max(φ, 0)``, instead of a voxel EDT.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from ... import measure as M
from ..base import ProjectionResult
from .engine import edges_of


def _s(res: ProjectionResult) -> np.ndarray:
    if "s" not in res.extra:
        raise ValueError("not a continuous-engine result")
    return res.extra["s"].astype(np.float64)


def volumes(res: ProjectionResult) -> list[float]:
    g = res.geometry
    s = _s(res)
    h = (g.dx * g.dy * g.dz) ** (1 / 3)
    vox = g.dx * g.dy * g.dz
    e = edges_of(res.params.membranes)
    lo_s, hi_s = s - h / 2, s + h / 2
    out = []
    for i in range(len(e) - 1):
        a, b = e[i], e[i + 1]
        ov = np.clip(np.minimum(hi_s, b) - np.maximum(lo_s, a), 0, None) / h
        out.append(float(ov.sum() * vox))
    return out


def surface_areas(res: ProjectionResult) -> list[float]:
    from skimage.measure import marching_cubes, mesh_surface_area

    g = res.geometry
    s = _s(res).reshape(g.shape).transpose(1, 0, 2)  # (x, y, z)
    e = edges_of(res.params.membranes)
    out = []
    for j in range(len(res.params.membranes) // 2):
        level = e[2 * j + 1]
        if not (s.min() < level < s.max()):
            out.append(0.0)
            continue
        verts, faces, _, _ = marching_cubes(s, level=level, spacing=(g.dx, g.dy, g.dz), allow_degenerate=False)
        out.append(float(mesh_surface_area(verts, faces)))
    return out


def distance_to_solid_sq(res: ProjectionResult) -> np.ndarray:
    phi = res.extra["phi"].astype(np.float64)
    return np.square(np.clip(phi, 0, None)).astype(np.float32)


def percolation(res: ProjectionResult) -> tuple[list[float], list[float]]:
    """``(percolation thresholds (diameters), maximal pore radii)`` for channels 1, 3, 5, …

    Distances are capped at the projection's ``Options.reach``; :func:`spire.measure_slice` raises it to
    ¾ of the cell for this measurement."""
    assert res.channel is not None
    g = res.geometry
    dmap = distance_to_solid_sq(res)
    ch_nr = len(res.params.membranes) // 2 + 1
    thr, rad = [0.0] * ch_nr, [0.0] * ch_nr
    for ii in range(ch_nr):
        if res.params.channel_filled[2 * ii] == 1:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = M.percolation_threshold(res.channel, dmap, g.shape, 2 * ii + 1)
        thr[ii] = 0.0 if t is None else t
        rad[ii] = M.max_dist_in_channel(dmap, res.channel, 2 * ii + 1)
    return thr, rad


def total_volume(res: ProjectionResult) -> float:
    g = res.geometry
    return math.prod(g.shape) * g.dx * g.dy * g.dz
