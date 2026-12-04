"""Pure-Python reference of the Felzenszwalb-Huttenlocher EDT (src/distance_transform.cpp).

Slow and literal: float32 values are NumPy ``float32`` scalars, doubles are Python floats, in the
C++ operand order. Used to test the Rust kernel ``spire._kernels.edt_sq``.
"""
from __future__ import annotations

import numpy as np

F32 = np.float32
FLT_MAX = F32(np.finfo(np.float32).max)


def edt_1d(grid, periodic: bool, pixsize: float) -> np.ndarray:
    n = len(grid)
    grid = [F32(g) for g in grid]
    if periodic:
        g = [F32(0)] * (2 * n)
        for ii in range(n):
            g[int(ii + 0.5 * n)] = grid[ii]
        shift = int(np.floor(0.5 * n + 0.5))  # C round for non-negative values
        for ii in range(int(n * 0.5)):
            g[ii] = grid[ii + shift]
        base = int(0.5 * n) + n
        ii = 0
        while ii < n * 0.5:
            g[ii + base] = grid[ii]
            ii += 1
        grid_ext = g
    else:
        grid_ext = list(grid)
    p = float(pixsize)
    pf = F32(p)
    with np.errstate(over="ignore"):
        z = [-pf * FLT_MAX, pf * FLT_MAX]
    v = [0]
    k = 0

    def inter(ii: int, ii_l, vk: int):
        a = grid_ext[ii] + ii_l * ii_l  # float32
        b = float(grid_ext[vk]) + ((vk * vk) * p) * p
        num = float(a) - b
        den = 2 * (float(ii_l) - (p * vk))
        return F32(num / den)

    for ii in range(1, len(grid_ext)):
        ii_l = F32(ii * p)
        s = inter(ii, ii_l, v[k])
        while s <= z[k]:
            k -= 1
            s = inter(ii, ii_l, v[k])
        k += 1
        if k < len(v):
            v[k] = ii
        else:
            v.append(ii)
        if k < len(z):
            z[k] = s
        else:
            z.append(s)
        if k + 1 < len(z):
            z[k + 1] = FLT_MAX
        else:
            z.append(FLT_MAX)

    out = np.zeros(len(grid_ext), dtype=np.float32)
    k = 0
    for ii in range(len(grid_ext)):
        while float(z[k + 1]) < ii * p:
            k += 1
        d = ii - v[k]
        out[ii] = F32(p * p * float(d * d) + float(grid_ext[v[k]]))
    if periodic:
        off = int(n * 0.5)
        return out[off:off + n].copy()
    return out


def edt_3d(img: np.ndarray, dims, spacing, periodic: bool) -> np.ndarray:
    """Squared EDT of ``img`` (flat, index ``z + x*nz + y*nz*nx``), passes z -> y -> x."""
    nx, ny, nz = (int(d) for d in dims)
    img = np.asarray(img).reshape(ny, nx, nz)
    mx = F32(float(max(nx, ny, nz)) * max(spacing) * 10)
    out = np.where(img == 0, mx, F32(0)).astype(np.float32)
    for y in range(ny):
        for x in range(nx):
            out[y, x, :] = edt_1d(out[y, x, :], periodic, spacing[2])
    for z in range(nz):
        for x in range(nx):
            out[:, x, z] = edt_1d(out[:, x, z], periodic, spacing[1])
    for z in range(nz):
        for y in range(ny):
            out[y, :, z] = edt_1d(out[y, :, z], periodic, spacing[0])
    return out.ravel()
