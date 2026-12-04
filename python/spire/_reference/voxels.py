"""Pure-Python reference of the voxel classification (``set_up_points`` + first loop of ``set_grid``)."""
from __future__ import annotations

import numpy as np

from ..core.level_sets import value_scalar


def classify(surface: int, jx, iy, kz, frame, inv_a, level: float, min_width: float):
    nxv, nyv, nzv = frame
    nx, ny, nz = len(jx), len(iy), len(kz)
    grid = np.zeros(ny * nx * nz, dtype=np.int16)
    channel = np.zeros(ny * nx * nz, dtype=np.int16)
    i = 0
    for y in range(ny):
        for x in range(nx):
            for z in range(nz):
                pos = [float(np.float32(jx[x] * nxv[c] + iy[y] * nyv[c] + kz[z] * nzv[c])) for c in range(3)]
                lv = value_scalar(surface, pos[0], pos[1], pos[2], inv_a)
                if lv <= level + min_width and lv > level - min_width:
                    grid[i] = 1
                channel[i] = -1 if lv > level else 1
                i += 1
    return grid, channel
