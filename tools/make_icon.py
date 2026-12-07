"""Builds the app icon from the artwork: a macOS-style rounded tile (1024 px grid, 824 px body) with a soft
shadow. Writes python/spire/gui/resources/icon.png (window icon) and packaging/SPIRE.icns (needs iconutil).

    python tools/make_icon.py ARTWORK.png
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent


def artwork_rgba(path: Path) -> Image.Image:
    """The artwork on white, as RGBA with the white taken out (un-premultiplied), cropped to its extent."""
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float64) / 255
    alpha = np.clip((1.0 - rgb.min(axis=2)) / 0.9, 0.0, 1.0)  # the darkest channel tells coverage
    safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
    color = np.clip((rgb - (1.0 - alpha)[..., None]) / safe, 0.0, 1.0)
    out = np.dstack([color, alpha])
    img = Image.fromarray(np.round(out * 255).astype(np.uint8), "RGBA")
    return img.crop(img.getbbox())


def tile(art: Image.Image, size: int = 1024) -> Image.Image:
    s = size / 1024
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    body = (round(100 * s), round(100 * s), round(924 * s), round(924 * s))
    radius = round(185.4 * s)
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((body[0], body[1] + round(12 * s), body[2], body[3] + round(12 * s)),
                                             radius, fill=(0, 0, 0, 90))
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(max(1, round(14 * s)))))
    grad = np.linspace(1.0, 0.93, body[3] - body[1])[:, None]  # white to a cool light grey
    face = np.dstack([grad * 255, grad * 255, grad * 250 + 5, np.full_like(grad, 255)])
    face = np.broadcast_to(face, (body[3] - body[1], body[2] - body[0], 4)).astype(np.uint8)
    face_img = Image.fromarray(np.ascontiguousarray(face), "RGBA")
    mask = Image.new("L", face_img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, face_img.size[0] - 1, face_img.size[1] - 1), radius, fill=255)
    canvas.paste(face_img, body[:2], mask)
    inner = round(640 * s)
    a = art.copy()
    a.thumbnail((inner, inner), Image.Resampling.LANCZOS)
    canvas.alpha_composite(a, ((size - a.size[0]) // 2, (size - a.size[1]) // 2))
    return canvas


def main(src: str) -> None:
    art = artwork_rgba(Path(src))
    big = tile(art, 1024)
    res = ROOT / "python/spire/gui/resources"
    big.resize((512, 512), Image.Resampling.LANCZOS).save(res / "icon.png")
    big.save(ROOT / "packaging/icon_1024.png")
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "SPIRE.iconset"
        iconset.mkdir()
        for pt in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                px = pt * scale
                img = tile(art, px) if px < 256 else big.resize((px, px), Image.Resampling.LANCZOS)
                name = f"icon_{pt}x{pt}{'@2x' if scale == 2 else ''}.png"
                img.save(iconset / name)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(ROOT / "packaging/SPIRE.icns")], check=True)
    big.resize((256, 256), Image.Resampling.LANCZOS).save(res / "icon.ico", sizes=[(256, 256), (64, 64), (32, 32),
                                                                                  (16, 16)])


if __name__ == "__main__":
    main(sys.argv[1])
