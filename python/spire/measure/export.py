"""Text exports of the Export tab and ``surface_projection::print_*`` (surface_projection.cpp:284-376).

The formats are byte-identical to the C++ ``std::ofstream`` output (``%g``, 6 significant digits).
Point order follows the C++: voxel order for the grid and surface points, ``unordered_set`` order for
networks (reproduced by the thinning kernel).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.cformat import ostream_double as g6
from ..engines.base import ProjectionResult
from ..engines.exact.pipeline import voxel_points
from . import Network, surface_points

__all__ = [
    "format_grid",
    "format_points",
    "format_channel_surface_points",
    "format_topological_network",
    "format_width_distribution",
    "format_max_rad_transform",
    "save_grid",
    "save_surface_points",
    "save_network",
]


def _points(res: ProjectionResult) -> np.ndarray:
    return voxel_points(res.params, res.geometry)


def _xyz(pts: np.ndarray, ids) -> list[str]:
    return [f"{g6(float(pts[i, 0]))} {g6(float(pts[i, 1]))} {g6(float(pts[i, 2]))}" for i in ids]


def format_grid(res: ProjectionResult) -> str:
    """``print_grid``: ``x y z color channel`` per voxel, channel as absolute value."""
    assert res.grid is not None and res.channel is not None
    pts = _points(res)
    ch = np.abs(res.channel.astype(np.int32))
    lines = ["#x y z color channel"]
    for i, xyz in enumerate(_xyz(pts, range(len(ch)))):
        lines.append(f"{xyz} {int(res.grid[i])} {int(ch[i])}")
    return "\n".join(lines) + "\n"


def format_points(pts: np.ndarray, ids, header: str) -> str:
    return "\n".join([header, *_xyz(pts, ids)]) + "\n"


def format_channel_surface_points(res: ProjectionResult, mem_id: int) -> str:
    """``print_channel_surface_points``: voxels of channel ``|mem_id|`` next to a higher channel id."""
    assert res.channel is not None
    ids = surface_points(res.channel, res.geometry.shape, mem_id, 6)
    return format_points(_points(res), ids, " # x y z")


def format_topological_network(net: Network, which: int) -> str:
    """``print_topological_network``: 0 = inner channel, 1 = outer channel."""
    ids = (net.inner, net.outer)[which]
    return format_points(_points(net.projection), ids, " # x y z ")


def format_width_distribution(net: Network) -> str:
    """``print_channel_width_distribution``: the squared distances (float) on both skeletons."""
    return "".join(g6(float(v)) + "\n" for v in net.width_distribution())


def format_max_rad_transform(mrct: np.ndarray) -> str:
    """``print_max_rad_transform_dist``."""
    return "".join(g6(float(v)) + "\n" for v in np.asarray(mrct, dtype=np.float32).reshape(-1))


def save_grid(res: ProjectionResult, prefix: str | Path) -> Path:
    """GUI "Save grid": ``<prefix>_grid.dat``."""
    fn = Path(f"{prefix}_grid.dat")
    fn.write_text(format_grid(res))
    return fn


def save_surface_points(res: ProjectionResult, prefix: str | Path) -> list[Path]:
    """GUI "Save membrane points": ``<prefix>_membrane_<i>.dat`` for each membrane row ``i``.

    As in ``GUI::save_surface_points`` (qt_gui.cpp:1860-1871) file ``i`` holds the surface of channel
    ``i + 1`` (not of membrane ``i``, whose channel id is ``2i + 2``).
    """
    out = []
    for i in range(len(res.params.membranes) // 2):
        fn = Path(f"{prefix}_membrane_{i}.dat")
        fn.write_text(format_channel_surface_points(res, i + 1))
        out.append(fn)
    return out


def save_network(net: Network, prefix: str | Path) -> list[Path]:
    """GUI "Save network": ``<prefix>_network_inner.dat`` and ``<prefix>_network_outer.dat``."""
    out = []
    for which, name in ((0, "inner"), (1, "outer")):
        fn = Path(f"{prefix}_network_{name}.dat")
        fn.write_text(format_topological_network(net, which))
        out.append(fn)
    return out
