"""The projection in its own window: placed anywhere on screen, over other apps, see-through or blended.

A window can only be composited with what lies behind it through its alpha channel, so the modes are the
ones alpha gives exactly for a greyscale image *I* over any background *B* (values 0–1, opacity *o*):

* **Normal:** ``o·I + (1−o)·B``;
* **Multiply:** ``B·(1 − o·(1−I))``: black drawn with alpha ``o·(1−I)``; at ``o = 1`` exactly ``I·B``;
* **Screen:** ``B + o·I·(1−B)``: white drawn with alpha ``o·I``; at ``o = 1`` exactly ``1 − (1−I)(1−B)``.

Multiply keeps the dark parts of the projection on top of, say, a micrograph in another app; Screen keeps
the bright parts.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QCursor, QGuiApplication, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QSlider,
    QToolButton,
    QWidget,
)

from .prefs import settings

MODES = ("Normal", "Multiply", "Screen")
EDGE = 8  # px: the band along the border that resizes


def blend_rgba(gray: np.ndarray, mode: str, opacity: float) -> np.ndarray:
    """Premultiplied RGBA (uint8, ``h×w×4``) that, composited by the window server, gives ``mode``."""
    g = gray.astype(np.float32) / 255.0
    o = float(np.clip(opacity, 0.0, 1.0))
    out = np.empty((*gray.shape, 4), dtype=np.float32)
    if mode == "Multiply":  # black with alpha o·(1−I)
        a = o * (1.0 - g)
        out[..., :3] = 0.0
    elif mode == "Screen":  # white with alpha o·I
        a = o * g
        out[..., :3] = a[..., None]
    else:  # normal: grey I with alpha o (premultiplied)
        a = np.full_like(g, o)
        out[..., :3] = (g * o)[..., None]
    out[..., 3] = a
    return np.round(out * 255.0).astype(np.uint8)


def gray_of(pix: QPixmap) -> np.ndarray:
    img = pix.toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), dtype=np.uint8, count=bpl * h).reshape(h, bpl)[:, :w].copy()


class FloatingProjection(QWidget):
    """Frameless, resizable, always-on-top window showing the projection.

    Drag anywhere to move, drag the border to resize (the image's aspect ratio is kept unless turned off),
    arrow keys nudge it by 1 px (⇧: 10 px). Hovering shows a small bar with the blend mode and opacity and a
    readout of the size on screen. Right-click for more. Closing it returns the image to the main window.
    """

    closed = Signal()
    geometry_text_changed = Signal(str)

    def __init__(self, parent_window: QWidget | None = None) -> None:
        flags = (Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint
                 | Qt.WindowType.WindowStaysOnTopHint)
        super().__init__(None, flags)
        self.parent_window = parent_window
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setWindowTitle("SPIRE Projection")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(40, 40)
        self.settings = settings()
        self.mode = str(self.settings.value("float/mode", "Normal"))
        if self.mode not in MODES:
            self.mode = "Normal"
        self.opacity = float(str(self.settings.value("float/opacity", 0.6)))
        self.keep_aspect = bool(self.settings.value("float/keep_aspect", True, bool))
        self.smooth = bool(self.settings.value("float/smooth", True, bool))
        self.pix = QPixmap()
        self._gray: np.ndarray | None = None
        self._layer: QImage | None = None
        self._layer_buf: np.ndarray | None = None
        self._drag: tuple[str, QPoint, QRect] | None = None
        self._hover = False

        # the hover bar
        self.bar = QWidget(self)
        self.bar.setAutoFillBackground(True)
        self.mode_box = QComboBox(self.bar)
        self.mode_box.addItems(MODES)
        self.mode_box.setCurrentText(self.mode)
        self.mode_box.setToolTip("Blend mode with whatever is behind the window")
        self.slider = QSlider(Qt.Orientation.Horizontal, self.bar)
        self.slider.setRange(0, 100)
        self.slider.setValue(round(self.opacity * 100))
        self.slider.setFixedWidth(110)
        self.slider.setToolTip("Opacity (strength of the blend)")
        self.pct = QLabel(self.bar)
        self.pct.setMinimumWidth(36)
        self.back_button = QToolButton(self.bar)
        self.back_button.setText("Return")
        self.back_button.setToolTip("Put the projection back into the main window")
        bl = QHBoxLayout(self.bar)
        bl.setContentsMargins(6, 3, 6, 3)
        bl.setSpacing(6)
        for w in (self.mode_box, self.slider, self.pct, self.back_button):
            bl.addWidget(w)
        self.size_label = QLabel(self)
        self.size_label.setAutoFillBackground(True)
        self.size_label.setContentsMargins(6, 2, 6, 2)
        self.mode_box.currentTextChanged.connect(self.set_mode)
        self.slider.valueChanged.connect(lambda v: self.set_opacity(v / 100.0))
        self.back_button.clicked.connect(self.close)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._update_overlays)
        self._update_pct()
        self._update_overlays()

    # ------------------------------------------------------------ content
    def set_pixmap(self, pix: QPixmap) -> None:
        old = self.pix.size() if not self.pix.isNull() else None
        self.pix = pix
        self._gray = None
        self._layer = None
        if old is not None and self.keep_aspect and pix.size() != old and pix.width() > 0:
            self.resize(self._fit_aspect(self.width(), self.height(), "r"))
        self.update()

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown blend mode {mode!r}")
        self.mode = mode
        self.settings.setValue("float/mode", mode)
        if self.mode_box.currentText() != mode:
            self.mode_box.setCurrentText(mode)
        self._layer = None
        self.update()

    def set_opacity(self, value: float) -> None:
        self.opacity = float(np.clip(value, 0.0, 1.0))
        self.settings.setValue("float/opacity", self.opacity)
        if self.slider.value() != round(self.opacity * 100):
            self.slider.setValue(round(self.opacity * 100))
        self._update_pct()
        self._layer = None
        self.update()

    def set_keep_aspect(self, on: bool) -> None:
        self.keep_aspect = on
        self.settings.setValue("float/keep_aspect", on)
        if on:
            self.resize(self._fit_aspect(self.width(), self.height(), "r"))

    def set_smooth(self, on: bool) -> None:
        self.smooth = on
        self.settings.setValue("float/smooth", on)
        self.update()

    def set_click_through(self, on: bool) -> None:
        """Mouse clicks go to the app behind (to work there); use the main window's menu to turn it off."""
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, on)
        if on:
            self._hover = False
            self._update_overlays()
        if was_visible:
            self.show()

    def click_through(self) -> bool:
        return bool(self.windowFlags() & Qt.WindowType.WindowTransparentForInput)

    def _update_pct(self) -> None:
        self.pct.setText(f"{round(self.opacity * 100)} %")

    def _blend_layer(self) -> QImage:
        if self._layer is None:
            if self._gray is None:
                self._gray = gray_of(self.pix)
            buf = np.ascontiguousarray(blend_rgba(self._gray, self.mode, self.opacity))
            h, w = buf.shape[:2]
            self._layer_buf = buf  # QImage does not own the memory
            self._layer = QImage(buf.data, w, h, 4 * w, QImage.Format.Format_RGBA8888_Premultiplied)
        return self._layer

    def image_rect(self) -> QRect:
        """Where the image is drawn: the whole window (its aspect follows the image when locked)."""
        return self.rect()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        p.fillRect(self.rect(), Qt.GlobalColor.transparent)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.smooth)
        if not self.pix.isNull():
            if self.mode == "Normal":
                p.setOpacity(self.opacity)  # keeps the colours of the unit-cell overlay
                p.drawPixmap(self.image_rect(), self.pix)
                p.setOpacity(1.0)
            else:
                p.drawImage(self.image_rect(), self._blend_layer())
        if self._hover or self._drag is not None:
            pen = QPen(self.palette().color(self.palette().ColorRole.Highlight), 1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()

    # ------------------------------------------------------------ size readout
    def size_text(self) -> str:
        dpr = self.devicePixelRatioF() if self.windowHandle() is None else self.windowHandle().devicePixelRatio()
        w, h = self.width(), self.height()
        text = f"{w} × {h} pt"
        if abs(dpr - 1.0) > 1e-6:
            text += f"  ({round(w * dpr)} × {round(h * dpr)} px)"
        if not self.pix.isNull() and self.pix.width() > 0:
            text += f"  ·  {w * dpr / self.pix.width():.3g} screen px per image px"
        return text

    def _update_overlays(self) -> None:
        show = (self._hover or self._drag is not None) and not self.click_through()
        bar_fits = self.width() >= self.bar.sizeHint().width() + 8
        self.bar.setVisible(show and bar_fits and self._drag is None)
        if self.bar.isVisible():
            self.bar.adjustSize()
            self.bar.move(max(4, (self.width() - self.bar.width()) // 2), 4)
        self.size_label.setText(self.size_text())
        self.size_label.adjustSize()
        self.size_label.setVisible(show)
        self.size_label.move(max(0, self.width() - self.size_label.width() - 4),
                             max(0, self.height() - self.size_label.height() - 4))
        self.geometry_text_changed.emit(self.size_text())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._update_overlays()

    def moveEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().moveEvent(event)
        self.settings.setValue("float/geometry", self.geometry())

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hover = True
        self._hide_timer.stop()
        self._update_overlays()
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hover = False
        self._hide_timer.start(150)  # the combo's popup briefly takes the pointer
        self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------ sizing
    def _fit_aspect(self, w: int, h: int, edge: str) -> QSize:
        if self.pix.isNull() or self.pix.width() == 0 or self.pix.height() == 0:
            return QSize(w, h)
        ar = self.pix.width() / self.pix.height()
        if edge in ("t", "b"):  # height leads
            return QSize(max(self.minimumWidth(), round(h * ar)), h)
        return QSize(w, max(self.minimumHeight(), round(w / ar)))

    def set_width(self, w: int) -> None:
        """Width in points; height follows the image when the aspect ratio is locked."""
        size = self._fit_aspect(w, self.height(), "r") if self.keep_aspect else QSize(w, self.height())
        self.resize(size)

    def actual_size(self) -> None:
        """One image pixel per physical screen pixel."""
        if self.pix.isNull():
            return
        dpr = self.windowHandle().devicePixelRatio() if self.windowHandle() else self.devicePixelRatioF()
        self.resize(max(1, round(self.pix.width() / dpr)), max(1, round(self.pix.height() / dpr)))

    def ask_size(self) -> None:
        w, ok = QInputDialog.getInt(self, "Projection Window Size", "Width (pt):", self.width(), 40, 20000)
        if ok:
            self.set_width(w)

    def _edge_at(self, pos: QPoint) -> str:
        e = ""
        if pos.y() < EDGE:
            e += "t"
        elif pos.y() > self.height() - EDGE:
            e += "b"
        if pos.x() < EDGE:
            e += "l"
        elif pos.x() > self.width() - EDGE:
            e += "r"
        return e

    _CURSORS = {"t": Qt.CursorShape.SizeVerCursor, "b": Qt.CursorShape.SizeVerCursor,
                "l": Qt.CursorShape.SizeHorCursor, "r": Qt.CursorShape.SizeHorCursor,
                "tl": Qt.CursorShape.SizeFDiagCursor, "br": Qt.CursorShape.SizeFDiagCursor,
                "tr": Qt.CursorShape.SizeBDiagCursor, "bl": Qt.CursorShape.SizeBDiagCursor}

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            edge = self._edge_at(event.position().toPoint())
            self._drag = (edge or "move", event.globalPosition().toPoint(), self.geometry())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag is None:
            edge = self._edge_at(event.position().toPoint())
            self.setCursor(QCursor(self._CURSORS.get(edge, Qt.CursorShape.OpenHandCursor)))
            return
        kind, start, g0 = self._drag
        d = event.globalPosition().toPoint() - start
        if kind == "move":
            self.move(g0.topLeft() + d)
        else:
            r = QRect(g0)
            if "l" in kind:
                r.setLeft(min(g0.left() + d.x(), g0.right() - self.minimumWidth()))
            if "r" in kind:
                r.setRight(max(g0.right() + d.x(), g0.left() + self.minimumWidth()))
            if "t" in kind:
                r.setTop(min(g0.top() + d.y(), g0.bottom() - self.minimumHeight()))
            if "b" in kind:
                r.setBottom(max(g0.bottom() + d.y(), g0.top() + self.minimumHeight()))
            if self.keep_aspect:
                lead = "t" if kind in ("t", "b") else "r"
                s = self._fit_aspect(r.width(), r.height(), lead)
                if "t" in kind and "l" not in kind and "r" not in kind:
                    r = QRect(r.left(), r.bottom() - s.height() + 1, s.width(), s.height())
                elif "t" in kind:  # corners on the top edge keep the bottom edge
                    left = r.right() - s.width() + 1 if "l" in kind else r.left()
                    r = QRect(left, r.bottom() - s.height() + 1, s.width(), s.height())
                else:
                    left = r.right() - s.width() + 1 if "l" in kind else r.left()
                    r = QRect(left, r.top(), s.width(), s.height())
            self.setGeometry(r)
        self._update_overlays()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag is not None:
            self._drag = None
            self.settings.setValue("float/geometry", self.geometry())
            self._update_overlays()
            self.update()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        moves = {Qt.Key.Key_Left: QPoint(-step, 0), Qt.Key.Key_Right: QPoint(step, 0),
                 Qt.Key.Key_Up: QPoint(0, -step), Qt.Key.Key_Down: QPoint(0, step)}
        if event.key() in moves:
            self.move(self.pos() + moves[event.key()])
            return
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.context_menu().exec(event.globalPos())

    def context_menu(self) -> QMenu:
        m = QMenu(self)
        group = QActionGroup(m)
        for mode in MODES:
            a = QAction(mode, m, checkable=True)
            a.setChecked(mode == self.mode)
            a.triggered.connect(lambda _=False, mode=mode: self.set_mode(mode))
            group.addAction(a)
            m.addAction(a)
        m.addSeparator()
        for pct in (25, 50, 75, 100):
            a = QAction(f"Opacity {pct} %", m)
            a.triggered.connect(lambda _=False, pct=pct: self.set_opacity(pct / 100))
            m.addAction(a)
        m.addSeparator()
        a = QAction("Actual Size (1 image px = 1 screen px)", m)
        a.triggered.connect(self.actual_size)
        m.addAction(a)
        a = QAction("Set Width…", m)
        a.triggered.connect(self.ask_size)
        m.addAction(a)
        a = QAction("Keep Aspect Ratio", m, checkable=True)
        a.setChecked(self.keep_aspect)
        a.toggled.connect(self.set_keep_aspect)
        m.addAction(a)
        a = QAction("Smooth Scaling", m, checkable=True)
        a.setChecked(self.smooth)
        a.toggled.connect(self.set_smooth)
        m.addAction(a)
        a = QAction("Click Through (turn off in the Projection menu)", m, checkable=True)
        a.toggled.connect(self.set_click_through)
        m.addAction(a)
        m.addSeparator()
        a = QAction("Return to Main Window", m)
        a.triggered.connect(self.close)
        m.addAction(a)
        return m

    # ------------------------------------------------------------ placement
    def place_initially(self, image_size: QSize, near: QRect) -> None:
        """The last position if it is still on a screen, else next to ``near`` at the image's aspect."""
        saved = self.settings.value("float/geometry")
        if isinstance(saved, QRect) and any(s.availableGeometry().intersects(saved)
                                            for s in QGuiApplication.screens()):
            self.setGeometry(saved)
            return
        side = 480
        if image_size.width() > 0 and image_size.height() > 0:
            ar = image_size.width() / image_size.height()
            size = QSize(side, round(side / ar)) if ar >= 1 else QSize(round(side * ar), side)
        else:
            size = QSize(side, side)
        self.resize(size)
        self.move(near.right() + 20, near.top() + 40)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.settings.setValue("float/geometry", self.geometry())
        super().closeEvent(event)
        self.closed.emit()


__all__ = ["MODES", "FloatingProjection", "blend_rgba", "gray_of"]
