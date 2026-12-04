"""Pure-Python reference of the max-radius-covering transform (see rust/spire-kernels/src/mrct.rs)."""
from __future__ import annotations

import math

import numpy as np


def _wrap(i: int, n: int) -> int:
    return i % n


def max_radius_covering(dmap: np.ndarray, dims: tuple[int, int, int], pix) -> np.ndarray:
    nx, ny, nz = dims
    d = np.asarray(dmap, dtype=np.float32).reshape(-1)
    out = np.zeros(d.size, dtype=np.float32)
    marked = np.zeros(d.size, dtype=bool)
    idx = [i for i in range(d.size) if abs(float(d[i])) > 1e-10]
    idx.sort(key=lambda i: -float(d[i]))
    for i in idx:
        r = math.sqrt(float(d[i]))
        val = np.float32(r)
        cz, cci = i % nz, i // nz
        cy, cx = cci // nx, cci % nx
        lz = int(r / pix[2])
        for zz in range(-lz, lz + 1):
            r_xy = math.sqrt(max(0.0, r * r - pix[2] * pix[2] * zz * zz))
            ly = int(r_xy / pix[1])
            for yy in range(-ly, ly + 1):
                r_x = math.sqrt(max(0.0, r_xy * r_xy - pix[1] * pix[1] * yy * yy))
                lx = int(r_x / pix[0])
                for xx in range(-lx, lx + 1):
                    ind = _wrap(cz + zz, nz) + _wrap(cx + xx, nx) * nz + _wrap(cy + yy, ny) * nz * nx
                    if not marked[ind]:
                        out[ind] = val
                        marked[ind] = True
    return out
