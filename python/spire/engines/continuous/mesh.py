"""Closed 3D meshes of a slice and open sheets of the surface (PORTING_PLAN.md §5, B9).

Moved from the MISTER PLIS *SPIRE 3D model* tool (``tools-png/_spire.py``: ``build_mesh``,
``build_surface``, ``finish_mesh``, ``finish_surface``) and generalised to every SPIRE surface and to
non-cubic cells. The mesh lives in slice coordinates (x = image right, y = image rows, z = view); the
``finish_*`` steps turn it into model axes (X right, Y up, Z towards the viewer), so the +Z top view is
the SPIRE image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...params import Params, derive
from ..exact.pipeline import slice_axes_frame
from .engine import Progress, _no_progress, filled_intervals, signed_distance, surface_of
from .field import Surface

FORMATS = {".stl": "stl", ".obj": "obj", ".ply": "ply", ".glb": "glb", ".off": "off"}


@dataclass
class MeshResult:
    vertices: np.ndarray  # (n, 3) slice coordinates
    faces: np.ndarray
    projection: np.ndarray  # solid cells summed along the view (rows = image y); empty for sheets
    spacing: tuple
    shape: tuple


def _setup(p: Params):
    g = derive(p)
    frame = np.array(slice_axes_frame(g), dtype=np.float64)
    return g, frame, surface_of(p, g), (g.L[0], g.L[1], g.L[2])


def check_solid(p: Params) -> list[tuple[float, float]]:
    iv = filled_intervals(p.membranes, p.channel_filled)
    if not iv:
        raise ValueError("Nothing is filled - the model would be empty")
    if iv == [(-math.inf, math.inf)]:
        raise ValueError("Everything is filled - the model would be a plain box")
    return iv


def auto_voxel(p: Params, budget: float = 12e6) -> float:
    """About 4 voxels across the thinnest filled layer, at most ``a/24``, within a voxel budget."""
    g = derive(p)
    finite = [p.membranes[i + 1] for i in range(0, len(p.membranes), 2)]
    for lo, hi in filled_intervals(p.membranes, p.channel_filled):
        if math.isfinite(lo) and math.isfinite(hi):
            finite.append(hi - lo)
    a = min(g.cell.a)
    fine = min(min(finite) / 4 if finite else a / 40, a / 24)
    floor = (g.L[0] * g.L[1] * g.L[2] / budget) ** (1 / 3)
    return max(fine, floor)


def _nodes(length: float, n: int, h: float, pad: int, offset: float = 0.0) -> np.ndarray:
    return -length / 2 + (np.arange(-pad, n + pad) + 0.5) * h + offset


def build_mesh(p: Params, voxel: float | None = None, progress: Progress = _no_progress) -> MeshResult:
    """Watertight solid of the filled channels and membranes, cut by the slice box."""
    from skimage.measure import marching_cubes

    intervals = check_solid(p)
    g, frame, surf, lengths = _setup(p)
    voxel = voxel or auto_voxel(p)
    n = [max(2, math.ceil(L / voxel)) for L in lengths]
    hs = [L / k for L, k in zip(lengths, n, strict=True)]
    bounds = [b for iv in intervals for b in iv if math.isfinite(b)]
    reach = max(abs(b) for b in bounds) + 3 * max(hs)
    centres = [_nodes(L, k, h, 0) for L, k, h in zip(lengths, n, hs, strict=True)]
    centres[2] = centres[2] + p.slice_position
    s = signed_distance(surf, frame, (centres[0], centres[1], centres[2]), reach, progress=progress)

    phi = np.full(s.shape, np.inf, dtype=np.float32)
    for lo, hi in intervals:
        phi = np.minimum(phi, np.maximum(np.float32(lo) - s, s - np.float32(hi)))
    grids = np.meshgrid(*[_nodes(L, k, h, 1) for L, k, h in zip(lengths, n, hs, strict=True)], indexing="ij",
                        sparse=True)
    box = np.maximum(np.maximum(abs(grids[0]) - lengths[0] / 2, abs(grids[1]) - lengths[1] / 2),
                     abs(grids[2]) - lengths[2] / 2).astype(np.float32)
    box[1:-1, 1:-1, 1:-1] = np.maximum(box[1:-1, 1:-1, 1:-1], phi)
    if not (box < 0).any():
        raise ValueError("Nothing of the filled region lies inside this slice")
    progress(0.75, "Building the mesh")
    verts, faces, _, _ = marching_cubes(box, level=0.0, spacing=tuple(hs), allow_degenerate=False)
    verts += [-L / 2 - 0.5 * h for L, h in zip(lengths, hs, strict=True)]
    tri = verts[faces]
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        faces = faces[:, ::-1]
    projection = (box[1:-1, 1:-1, 1:-1] < 0).sum(axis=2).T
    return MeshResult(verts, faces, projection, tuple(hs), tuple(n))


def project_to_surface(surf: Surface, frame: np.ndarray, position: float, v: np.ndarray, half: np.ndarray,
                       steps: int = 4, cap: float | None = None) -> np.ndarray:
    """Newton steps onto ``f = c``; points on a box face only move within that face."""
    v = np.array(v, dtype=float)
    on_face = np.abs(np.abs(v) - half) < 1e-6 * half.max()
    off = np.array([0.0, 0.0, position]) @ frame
    cap = cap if cap is not None else 0.05 * 2 * math.pi / max(surf.inv_a)
    for _ in range(steps):
        X = v @ frame + off
        fv = surf(X)
        gr = surf.grad(X) @ frame.T
        gr[on_face] = 0
        step = (fv / np.maximum((gr * gr).sum(1), 1e-30))[:, None] * gr
        length = np.linalg.norm(step, axis=1, keepdims=True)
        v -= step * np.minimum(1, cap / np.maximum(length, 1e-30))
    return np.clip(v, -half, half)


def build_surface(p: Params, voxel: float | None = None, offset: float = 0.0,
                  progress: Progress = _no_progress) -> MeshResult:
    """The surface (or the parallel surface at signed distance ``offset``) as an open sheet cut at the box."""
    from skimage.measure import marching_cubes

    g, frame, surf, lengths = _setup(p)
    voxel = voxel or auto_voxel(p)
    n = [max(2, math.ceil(L / voxel)) for L in lengths]
    hs = [L / k for L, k in zip(lengths, n, strict=True)]
    nodes = [np.linspace(-L / 2, L / 2, k + 1) for L, k in zip(lengths, n, strict=True)]
    if offset:
        s = signed_distance(surf, frame, (nodes[0], nodes[1], nodes[2] + p.slice_position),
                            abs(offset) + 3 * max(hs), progress=progress)
        field = s - np.float32(offset)
    else:
        progress(0.05, "Sampling the surface")
        U, V, W = np.meshgrid(nodes[0], nodes[1], nodes[2] + p.slice_position, indexing="ij")
        X = U[..., None] * frame[0] + V[..., None] * frame[1] + W[..., None] * frame[2]
        field = -surf(X).astype(np.float32)
    if not (field.min() < 0 < field.max()):
        raise ValueError("The surface does not cross this slice" + (" at this distance" if offset else ""))
    progress(0.75, "Building the mesh")
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=tuple(hs), allow_degenerate=False)
    half = np.array(lengths) / 2
    verts = np.clip(verts - half, -half, half)
    if not offset:
        verts = project_to_surface(surf, frame, p.slice_position, verts, half)
    return MeshResult(verts, faces, np.zeros((0, 0)), tuple(hs), tuple(n))


def edge_check(mesh) -> bool:
    return bool(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0)


def taubin_smooth(mesh, half: np.ndarray, iterations: int, lamb: float = 0.75, mu: float = -0.81) -> None:
    from trimesh.smoothing import laplacian_calculation

    lap = laplacian_calculation(mesh, equal_weight=True)
    v = mesh.vertices.copy()
    on_face = np.abs(np.abs(v) - half) < 1e-6 * half.max()
    fixed = v[on_face]
    for _ in range(iterations):
        for w in (lamb, mu):
            v += w * (lap @ v - v)
            v[on_face] = fixed
    mesh.vertices = v


def _half(r: MeshResult) -> np.ndarray:
    return np.multiply(r.shape, r.spacing) / 2


def finish_mesh(r: MeshResult, keep: float = 1.0, min_piece: float = 0.0, smooth: int = 0, lamb: float = 0.75,
                mu: float = -0.81, log=lambda msg: None):
    """Clean up, drop loose pieces, Taubin-smooth, decimate (only if it stays closed), to model axes."""
    import trimesh

    mesh = trimesh.Trimesh(r.vertices, r.faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    info = {"raw_faces": len(mesh.faces), "dropped": 0}
    if min_piece > 0 and mesh.body_count > 1:
        parts = mesh.split(only_watertight=False)
        vols = np.array([abs(part.volume) for part in parts])
        big = vols >= min_piece * vols.sum()
        info["dropped"] = int((~big).sum())
        mesh = trimesh.util.concatenate([part for part, k in zip(parts, big, strict=True) if k])  # type: ignore[assignment]
    half = _half(r)
    if smooth > 0:
        taubin_smooth(mesh, half, smooth, lamb, mu)
    if keep < 1:
        for attempt in (keep, keep * 1.15, keep * 1.4, min(1.0, keep * 2)):
            if attempt >= 1:
                break
            small = mesh.simplify_quadric_decimation(percent=1 - attempt)
            if edge_check(small):
                mesh = small
                break
            log(f"Reducing to {attempt:.0%} of the triangles left an open edge - trying a milder reduction")
        else:
            log("Kept all triangles: every reduction left an open edge")
    mesh.vertices = np.clip(mesh.vertices, -half, half) * [1, -1, -1]
    info["closed"] = edge_check(mesh)
    info["bodies"] = mesh.body_count
    return mesh, info


def finish_surface(r: MeshResult, p: Params | None = None, keep: float = 1.0, min_piece: float = 0.0,
                   smooth: int = 0, lamb: float = 0.75, mu: float = -0.81, log=lambda msg: None):
    """``finish_mesh`` for an open sheet; with ``p`` the vertices are snapped back onto ``f = c``."""
    import trimesh
    from trimesh.grouping import group_rows

    mesh = trimesh.Trimesh(r.vertices, r.faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    info = {"raw_faces": len(mesh.faces), "dropped": 0}
    half = _half(r)
    ctx = _setup(p) if p is not None else None

    def snap(m):
        if ctx is not None and p is not None:
            m.vertices = project_to_surface(ctx[2], ctx[1], p.slice_position, m.vertices, half)

    if min_piece > 0 and mesh.body_count > 1:
        parts = mesh.split(only_watertight=False)
        areas = np.array([part.area for part in parts])
        big = areas >= min_piece * areas.sum()
        info["dropped"] = int((~big).sum())
        mesh = trimesh.util.concatenate([part for part, k in zip(parts, big, strict=True) if k])  # type: ignore[assignment]
    if smooth > 0:
        taubin_smooth(mesh, half, smooth, lamb, mu)
        snap(mesh)

    def sheet_ok(m):
        return bool(m.is_winding_consistent and len(group_rows(m.edges_sorted, require_count=1))
                    + 2 * len(group_rows(m.edges_sorted, require_count=2)) == len(m.edges_sorted))

    if keep < 1:
        small = mesh.simplify_quadric_decimation(percent=1 - keep)
        if sheet_ok(small):
            mesh = small
            v = mesh.vertices.copy()
            rim = np.unique(mesh.edges_sorted[group_rows(mesh.edges_sorted, require_count=1)])
            gap = half - np.abs(v[rim])
            near = np.argmin(gap, axis=1)
            v[rim, near] = np.sign(v[rim, near]) * half[near]
            mesh.vertices = v
            snap(mesh)
        else:
            log("Reducing the triangles broke the sheet - kept all of them")
    mesh.vertices = np.clip(mesh.vertices, -half, half) * [1, -1, -1]
    info["sheet"] = sheet_ok(mesh)
    info["bodies"] = mesh.body_count
    info["boundary"] = len(group_rows(mesh.edges_sorted, require_count=1))
    return mesh, info


def export_mesh(mesh, path: str | Path) -> Path:
    """Write STL/OBJ/PLY/GLB/OFF by file extension."""
    path = Path(path)
    fmt = FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"unsupported mesh format {path.suffix!r} (use {', '.join(FORMATS)})")
    data = mesh.export(file_type=fmt)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path
