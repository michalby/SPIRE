"""8-bit image output (``get_image``, ``write_png``) and the ASCII PGM writer (src/img_out.cpp)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _trunc_u8(x: np.ndarray) -> np.ndarray:
    """``static_cast<unsigned char>(float)`` as GCC/x86-64 does it: cvttss2si, then keep the low byte.

    NaN and out-of-range values convert to INT_MIN (0x80000000), whose low byte is 0.
    """
    with np.errstate(invalid="ignore"):
        i = np.where(np.isfinite(x) & (np.abs(x) < 2**31), x, -(2.0**31)).astype(np.int64)
    return (i & 0xFF).astype(np.uint8)


def get_image(projection: np.ndarray, invert: bool = False, scaling: str = "LIN") -> np.ndarray:
    """``surface_projection::get_image``: rescale the float32 projection to uint8 (same shape)."""
    p = np.asarray(projection, dtype=np.float32)
    mx = np.float32(p.max())
    mn = np.float32(p.min())
    with np.errstate(divide="ignore", invalid="ignore"):
        if scaling == "LOG":
            # log(float) resolves to the double overload in the reference build; stored back to float
            mx = np.float32(np.log(np.float64(mx + np.float32(1))))
            mn = np.float32(np.log(np.float64(mn + np.float32(1))))
            pv = np.log((p + np.float32(1)).astype(np.float64)).astype(np.float32)
            pv = ((pv - mn) / (mx - mn)) * np.float32(255)
        elif scaling == "LIN":
            pv = (p - mn) / (mx - mn) * np.float32(255)
        else:
            raise ValueError(f"unknown scaling {scaling!r}")
    u = _trunc_u8(pv.astype(np.float32))
    if invert:
        u = (255 - u).astype(np.uint8)
    return u


def write_png(img: np.ndarray, path: str | Path) -> None:
    """8-bit greyscale PNG, rows top to bottom (``surface_projection::write_png``)."""
    from PIL import Image

    Image.fromarray(np.asarray(img, dtype=np.uint8), mode="L").save(str(path))


def write_pgm(img: np.ndarray, path: str | Path) -> None:
    """ASCII PGM (P2), byte-identical to ``write_image`` in src/img_out.cpp."""
    a = np.asarray(img)
    h, w = a.shape
    out = [f"P2 {w} {h} 255\n"]
    out += ["".join(f"{int(v)} " for v in row) + "\n" for row in a]
    Path(path).write_text("".join(out))
