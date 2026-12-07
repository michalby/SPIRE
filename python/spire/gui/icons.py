"""Toolbar symbols in the style of SF Symbols (outline, rounded joins), drawn in the palette's text colour
so they follow light and dark mode."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_STROKE = 'fill="none" stroke="{c}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
SYMBOLS = {
    # play.fill
    "compute": '<path d="M8 5.5v13l10.5-6.5z" fill="{c}" stroke="{c}" stroke-width="1.2" stroke-linejoin="round"/>',
    # arrow.triangle.2.circlepath
    "auto": f'<path d="M5.5 11a6.5 6.5 0 0 1 11.3-4.1M18.5 13a6.5 6.5 0 0 1-11.3 4.1" {_STROKE}/>'
            f'<path d="M17.6 3.6v3.8h-3.8M6.4 20.4v-3.8h3.8" {_STROKE}/>',
    # rectangle.on.rectangle
    "float": f'<rect x="3.5" y="8" width="12" height="10" rx="2" {_STROKE}/>'
             f'<path d="M8.5 5.5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2" {_STROKE}/>',
    # folder
    "open": f'<path d="M3.5 7a2 2 0 0 1 2-2h4l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z" {_STROKE}/>',
    # square.and.arrow.down
    "save": f'<path d="M8 10.5l4 4 4-4M12 3.5v11" {_STROKE}/>'
            f'<path d="M8 8H6.5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-8a2 2 0 0 0-2-2H16" {_STROKE}/>',
    # photo + doc
    "save-both": f'<rect x="3" y="5" width="12" height="11" rx="2" {_STROKE}/>'
                 f'<path d="M3.5 14l3.5-3.5 3 3 2-2 2.5 2.5" {_STROKE}/>'
                 f'<path d="M17 8.5h2.5a1.5 1.5 0 0 1 1.5 1.5v9a1.5 1.5 0 0 1-1.5 1.5h-8A1.5 1.5 0 0 1 10 19v-1"'
                 f' {_STROKE}/><path d="M13.5 13.5h4M13.5 16.5h4" {_STROKE}/>',
    # cube
    "model": f'<path d="M12 3.5l7.5 4.2v8.6L12 20.5l-7.5-4.2V7.7z" {_STROKE}/>'
             f'<path d="M4.5 7.7L12 12l7.5-4.3M12 12v8.5" {_STROKE}/>',
}


def symbol(name: str, color: QColor, size: int = 24) -> QIcon:
    """A crisp icon at 1× and 2× for ``name`` in ``color``."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{SYMBOLS[name].format(c=color.name())}</svg>'
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    icon = QIcon()
    for scale in (1, 2):
        img = QImage(size * scale, size * scale, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(p, QRectF(0, 0, size * scale, size * scale))
        p.end()
        pix = QPixmap.fromImage(img)
        pix.setDevicePixelRatio(scale)
        icon.addPixmap(pix)
    return icon


__all__ = ["SYMBOLS", "symbol"]
