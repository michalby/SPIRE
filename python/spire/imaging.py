"""Post-processing of 8-bit images, ``image_manipulation`` (src/img_manip.cpp), with the C++ semantics.

Arithmetic, casts and accumulation order follow the C++ so that, given the same random seed, the output
is byte-identical. The C++ seeds every call from the system clock (so its runs cannot be repeated); here
``seed=None`` does the same and an integer seed makes a run reproducible.

Images are ``uint8`` arrays of shape ``(height, width)``.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from . import rng as R
from .core.image import _trunc_u8
from .core.image import write_png as _write_png

__all__ = ["gaussian_blur", "gaussian_noise", "add_grains", "create_grains", "add_images", "invert",
           "read_png", "write_png", "post_process"]


def _gen(seed: int | None) -> R.MT19937:
    return R.MT19937((R.clock_seed() if seed is None else seed) & 0xFFFFFFFF)


def _rescale_short(noisy: np.ndarray) -> np.ndarray:
    """``(unsigned char)(((float)v - min) / (max - min) * 255.0)`` with min/max starting at 0."""
    mn = min(0, int(noisy.min())) if noisy.size else 0
    mx = max(0, int(noisy.max())) if noisy.size else 0
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (noisy.astype(np.float32) - np.float32(mn)) / np.float32(mx - mn)
        v = v.astype(np.float64) * 255.0
    return _trunc_u8(v).reshape(noisy.shape)


def _to_short(x) -> np.ndarray:
    """double → short as GCC does it: truncate to int32, keep the low 16 bits."""
    a = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        i = np.where(np.isfinite(a) & (np.abs(a) < 2**31), np.trunc(a), -(2.0**31)).astype(np.int64)
    return (((i & 0xFFFF) ^ 0x8000) - 0x8000).astype(np.int16)


def gaussian_blur(img: np.ndarray, kernel_size: float) -> np.ndarray:
    """Periodic Gaussian blur, sigma = ``kernel_size`` (truncated to unsigned), 6σ(+1) square kernel."""
    k = int(kernel_size) & 0xFFFFFFFF
    src = np.asarray(img, dtype=np.uint8)
    h, w = src.shape
    cs = 6 * k
    if cs % 2 == 0:
        cs += 1
    cv2 = int(cs * 0.5)
    sigma = float(k)
    conv = np.zeros(cs * cs, dtype=np.float64)
    total = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        for ii in range(cs):
            for jj in range(cs):
                x, y = float(int(0.5 * cs) - ii), float(int(0.5 * cs) - jj)
                v = np.float64(1.0) / (2 * math.pi * sigma * sigma) * np.exp(-(x * x + y * y) / np.float64(
                    2 * sigma * sigma))
                conv[ii + cs * jj] = v
                total += v
        conv = conv / total
    pix = np.zeros((h, w), dtype=np.float64)
    f = src.astype(np.float64)
    ys, xs = np.arange(h), np.arange(w)
    for cx in range(cs):
        ix = (xs - cv2 + cx) % w
        for cy in range(cs):
            iy = (ys - cv2 + cy) % h
            pix += conv[cx * cs + cy] * f[np.ix_(iy, ix)]
    return _trunc_u8(pix).reshape(h, w)


def gaussian_noise(img: np.ndarray, magnitude: float, seed: int | None = None) -> np.ndarray:
    """Adds ``short(N(0, 1/6)·magnitude)`` per pixel, then rescales min..max (both starting at 0) to 0..255."""
    g = _gen(seed)
    d = R.NormalDistribution(0.0, 1.0 / 6.0)
    src = np.asarray(img, dtype=np.uint8)
    noise = np.array([d(g) * magnitude for _ in range(src.size)], dtype=np.float64)
    noisy = _to_short(src.reshape(-1).astype(np.int64) + _to_short(noise).astype(np.int64))
    return _rescale_short(noisy).reshape(src.shape)


def _grains(noisy: np.ndarray, w: int, h: int, size_c: int, size_w: int, num_c: int, num_w: int, magnitude: float,
            g: R.MT19937) -> None:
    dist = R.NormalDistribution(0.0, 1.0 / 6.0)
    number = R.NormalDistribution(float(num_c), float(num_w))
    size = R.NormalDistribution(float(size_c), float(size_w))
    nf = number(g)
    if nf < 0:
        warnings.warn("negative grain count: SPIRE converts it to a huge unsigned number; using 0", RuntimeWarning,
                      stacklevel=3)
    n = int(nf) if nf >= 0 else 0
    flat = noisy.reshape(-1)
    for _ in range(n):
        gs = int(abs(size(g)))
        cx = R.uniform_int(g, 0, w)
        cy = R.uniform_int(g, 0, h)
        intensity = magnitude * dist(g)
        idx = []
        for yy in range(-gs, gs + 1):
            xb = int(math.sqrt(gs * gs - yy * yy))
            for xx in range(-xb, xb + 1):
                idx.append(((cx + xx) % w) + ((cy + yy) % h) * w)
        ia = np.array(idx, dtype=np.int64)
        if len(np.unique(ia)) == len(ia):
            flat[ia] = _to_short(flat[ia].astype(np.float64) + intensity)
        else:  # the disc wraps onto itself: add one by one, as the C++
            for i in idx:
                flat[i] = _to_short(float(flat[i]) + intensity)


def add_grains(img: np.ndarray, grain_size_center: int, grain_size_width: int, grain_number_center: int,
               grain_number_width: int, magnitude: float, seed: int | None = None) -> np.ndarray:
    src = np.asarray(img, dtype=np.uint8)
    h, w = src.shape
    noisy = src.astype(np.int16)
    _grains(noisy, w, h, int(grain_size_center), int(grain_size_width), int(grain_number_center),
            int(grain_number_width), magnitude, _gen(seed))
    return _rescale_short(noisy)


def create_grains(width: int, height: int, grain_size_center: int, grain_size_width: int, grain_number_center: int,
                  grain_number_width: int, magnitude: float, seed: int | None = None) -> np.ndarray:
    noisy = np.zeros((height, width), dtype=np.int16)
    _grains(noisy, width, height, int(grain_size_center), int(grain_size_width), int(grain_number_center),
            int(grain_number_width), magnitude, _gen(seed))
    return _rescale_short(noisy)


def add_images(rhs: np.ndarray, lhs: np.ndarray, rhs_weight: float, lhs_weight: float) -> np.ndarray:
    """Weighted sum as ``unsigned short``, rescaled from (min starting at 255, max at 0) to 0..255."""
    a = np.asarray(rhs, dtype=np.uint8).astype(np.float64)
    b = np.asarray(lhs, dtype=np.uint8).astype(np.float64)
    tmp: np.ndarray = _to_short(rhs_weight * a + lhs_weight * b).astype(np.int64) & 0xFFFF
    mn = min(255, int(tmp.min())) if tmp.size else 255
    mx = max(0, int(tmp.max())) if tmp.size else 0
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (tmp.astype(np.float32) - np.float32(mn)) / np.float32(mx - mn)
        v = v.astype(np.float64) * 255.0
    return _trunc_u8(v).reshape(a.shape)


def invert(img: np.ndarray) -> np.ndarray:
    return (255 - np.asarray(img, dtype=np.uint8)).astype(np.uint8)


def read_png(path: str | Path) -> np.ndarray:
    """8-bit greyscale PNG → ``(height, width)`` uint8 (other formats are converted to greyscale)."""
    from PIL import Image

    with Image.open(path) as im:
        if im.mode != "L":
            warnings.warn(f"{path}: not 8-bit greyscale ({im.mode}); converting", RuntimeWarning, stacklevel=2)
            im = im.convert("L")
        return np.array(im, dtype=np.uint8)


def write_png(img: np.ndarray, path: str | Path) -> None:
    _write_png(img, path)


def post_process(img: np.ndarray, grains: list[float] | None = None, blur: float = -1, noise: float = -1,
                 seed: int | None = None) -> np.ndarray:
    """The batch tool's order: grains (create, optional blur, mix) → blur → noise.

    ``grains`` = (size_mu, size_sigma, number_mu, number_sigma, intensity, blur, mix). With a seed, each
    random step gets its own derived seed (the C++ reads the clock for each).
    """
    out = np.asarray(img, dtype=np.uint8)
    h, w = out.shape
    seeds = [None, None] if seed is None else [seed, seed + 1]
    if grains:
        if len(grains) != 7:
            raise ValueError("--add_grains: wrong number of parameters")
        noise_img = create_grains(w, h, int(grains[0]), int(grains[1]), int(grains[2]), int(grains[3]), grains[4],
                                  seeds[0])
        if grains[5] > 0:
            noise_img = gaussian_blur(noise_img, grains[5])
        out = add_images(out, noise_img, 1.0 - grains[6], grains[6])
    if blur > 0:
        out = gaussian_blur(out, blur)
    if noise > 0:
        out = gaussian_noise(out, noise, seeds[1])
    return out
