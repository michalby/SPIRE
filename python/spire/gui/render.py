"""Image drawing of the GUI: the unit-cell outline (``GUI::draw_unitcell``) and the parameter legend in the
margin of saved PNGs (``sp_qt::save_png_legend``), with the C++ layout arithmetic.

Text rendering depends on the platform's default font, so legend images match the C++ layout but not
necessarily pixel for pixel (PORTING_PLAN.md §7, T2).
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPaintDevice, QPainter, QPen

from ..config import GlobalSettings
from ..core import linalg as la
from ..core.cformat import ostream_double
from ..core.lattice import SURFACE_CHOICES
from ..params import PARAMETER_NAMES, PARAMETER_NAMES_SHORT, Geometry, Params
from .orientation_svg import uc_base


def to_qimage(img: np.ndarray) -> QImage:
    """A deep copy of a ``(h, w)`` uint8 array as ``Format_Grayscale8``."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = a.shape
    return QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8).copy()


def from_qimage(q: QImage) -> np.ndarray:
    q = q.convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = q.width(), q.height(), q.bytesPerLine()
    buf = np.frombuffer(q.constBits(), dtype=np.uint8, count=bpl * h).reshape(h, bpl)
    return buf[:, :w].copy()


def unitcell_lines(p: Params, g: Geometry) -> list[tuple[int, int, int, int, int]]:
    """The four edges ``(x1, y1, x2, y2, colour index)`` of ``draw_unitcell`` (0 = b1 colour, 1 = b2)."""
    base = uc_base(p)
    a, b, c = base[0:3], base[3:6], base[6:9]
    x = la.unit(a)
    z = la.unit(c)
    y = la.cross(z, x)
    x_len = la.dot(a, x)
    yx = la.dot(b, x)
    yy = la.dot(b, y)
    mid_x = int(0.5 * g.n_points_x)
    mid_y = int(0.5 * g.n_points_y)
    ax = int(x_len / g.dx)
    bx = int(yx / g.dx)
    by = int(yy / g.dy)
    tl_x = mid_x - int(0.5 * ax) + int(0.5 * bx)
    tl_y = mid_y + int(0.5 * by)
    tr_x, tr_y = tl_x + ax, tl_y
    br_x, br_y = tr_x - bx, tr_y - by
    bl_x, bl_y = br_x - ax, br_y
    return [(tl_x, tl_y, tr_x, tr_y, 0), (br_x, br_y, bl_x, bl_y, 0), (tr_x, tr_y, br_x, br_y, 1),
            (bl_x, bl_y, tl_x, tl_y, 1)]


def draw_unitcell(device: QPaintDevice, p: Params, g: Geometry, gs: GlobalSettings | None = None) -> None:
    """Draws the outline of one unit cell, pen width ``int(width / 100)`` in the base-vector colours."""
    gs = gs or GlobalSettings()
    painter = QPainter(device)
    pen = QPen()
    pen.setWidth(int(g.n_points_x / 100.0))
    for x1, y1, x2, y2, ci in unitcell_lines(p, g):
        pen.setColor(QColor(gs.g_color_b1 if ci == 0 else gs.g_color_b2))
        painter.setPen(pen)
        painter.drawLine(x1, y1, x2, y2)
    painter.end()


def legend_words(p: Params, parameters: Sequence[str] = ()) -> list[str]:
    """``short name=value`` (3 significant digits; the surface by name), each ending in a newline as in C++."""
    names = list(parameters) or list(PARAMETER_NAMES)
    out = []
    for name in names:
        ind = PARAMETER_NAMES.index(name)
        if name == PARAMETER_NAMES[0]:
            val = SURFACE_CHOICES[int(p.get_parameter(name))]
        else:
            val = ostream_double(p.get_parameter(name), 3)
        out.append(f"{PARAMETER_NAMES_SHORT[ind]}={val}\n")
    return out


def render_legend(img: np.ndarray, p: Params, textcolor: str, backcolor: str,
                  parameters: Sequence[str] = ()) -> QImage:
    """``save_png_legend`` without the file: the image with the parameter rows added below."""
    img = np.asarray(img, dtype=np.uint8)
    img_y, img_x = img.shape
    pixsize_fractional, margin, min_pixsize = 0.045, 1.2, 25
    pixsize = max(1, int(pixsize_fractional * img_y))  # the C++ divides by zero below 23 rows
    scale = 1.0
    if pixsize < min_pixsize:
        scale = float(np.float32(min_pixsize) / np.float32(pixsize))
    font = QFont()
    font.setCapitalization(QFont.Capitalization.AllLowercase)
    font.setPixelSize(pixsize)
    fm = QFontMetrics(font)
    words = legend_words(p, parameters)
    max_width = max([fm.horizontalAdvance(w) for w in words] + [1])
    nr_cols = max(1, img_x // max_width)
    nr_rows = len(words) // nr_cols + 1
    new_img_y = img_y + int(margin * nr_rows * pixsize)
    full = np.zeros((new_img_y, img_x), dtype=np.uint8)
    full[:img_y] = img
    qimg = to_qimage(full).scaledToHeight(int(scale * new_img_y))
    font.setPixelSize(int(scale * pixsize))
    pen = QPen()
    pen.setColor(QColor(textcolor))
    poet = QPainter(qimg)
    poet.setFont(font)
    poet.setPen(pen)
    top = int(scale * img_y)
    poet.fillRect(0, top, qimg.width(), int(qimg.height() - scale * img_y), QColor(backcolor))
    fm = QFontMetrics(font)
    x, y, c = 0, top, 0
    row_h = scale * margin * pixsize
    for word in words:
        ww = fm.horizontalAdvance(word)
        if x + ww > qimg.width():
            x, c = 0, 0
            y = int(y + row_h)
        poet.drawText(x, y, ww, int(row_h), int(Qt.AlignmentFlag.AlignCenter), word)
        c += 1
        x = int(c * scale * max_width)
    poet.end()
    return qimg


def save_png_legend(img: np.ndarray, p: Params, textcolor: str, backcolor: str, fn: str | Path,
                    parameters: Sequence[str] = ()) -> None:
    render_legend(img, p, textcolor, backcolor, parameters).save(str(fn))
