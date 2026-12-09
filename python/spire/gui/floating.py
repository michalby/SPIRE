"""The projection in its own window: placed anywhere on screen, over other apps, see-through or blended.

A window can only be composited with what lies behind it through its alpha channel, so the modes are the
ones alpha gives exactly for a greyscale image *I* over any background *B* (values 0–1, opacity *o*):

* **Normal:** ``o·I + (1−o)·B``;
* **Multiply:** ``B·(1 − o·(1−I))``: black drawn with alpha ``o·(1−I)``; at ``o = 1`` exactly ``I·B``;
* **Screen:** ``B + o·I·(1−B)``: white drawn with alpha ``o·I``; at ``o = 1`` exactly ``1 − (1−I)(1−B)``.

Multiply keeps the dark parts of the projection on top of, say, a micrograph in another app; Screen keeps
the bright parts.

The image can be rotated (counter-clockwise positive). The window is then the bounding box of the rotated
image; its corners outside the image are fully transparent.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCursor,
    QGuiApplication,
    QImage,
    QNativeGestureEvent,
    QPainter,
    QPen,
    QPixmap,
)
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
SNAP = 15.0  # degrees: ⇧ while rotating snaps to this
KNOB = 10.0  # pt: radius of the rotate handle


def normalize_angle(deg: float) -> float:
    """``deg`` in (−180, 180]."""
    a = math.fmod(float(deg), 360.0)
    if a <= -180.0:
        a += 360.0
    elif a > 180.0:
        a -= 360.0
    return 0.0 if abs(a) < 1e-9 else a


def rotated_box(w: float, h: float, deg: float) -> tuple[float, float]:
    """Width and height of the bounding box of a ``w × h`` rectangle rotated by ``deg``."""
    r = math.radians(deg)
    c, s = abs(math.cos(r)), abs(math.sin(r))
    return w * c + h * s, w * s + h * c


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
    arrow keys nudge it by 1 px (⇧: 10 px). Drag the round handle (shown on hover), ⌥-drag anywhere, use the
    trackpad's rotate gesture or ⌥←/⌥→ (1°, ⇧: 10°) to rotate it. Hovering shows a small bar with the blend
    mode and opacity and a readout of the size on screen. Right-click for more. Closing it returns the image
    to the main window.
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
        self.angle = normalize_angle(float(str(self.settings.value("float/angle", 0.0))))
        self._ar: float | None = None  # drawn aspect of the image when it is not locked to the pixmap's
        self._img: QSizeF | None = None  # exact image size while only rotating (window sizes are whole points)
        self._centre: QPointF | None = None  # exact centre (global) while only rotating
        self._placing = False
        self._rot: tuple[float, float, QPointF] | None = None  # start angle, start pointer angle, centre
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
        if not on:
            sz = self.image_size()
            self._ar = sz.width() / sz.height() if sz.height() > 0 else None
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

    # ------------------------------------------------------------ rotation
    def set_angle(self, deg: float, center: QPointF | None = None) -> None:
        """Rotate to ``deg`` (counter-clockwise) about ``center`` (global; default: the window's centre),
        keeping the image's size."""
        new = normalize_angle(deg)
        if abs(new - self.angle) > 1e-9:
            sz = self.image_size()
            cen = center if center is not None else self._centre or QRectF(self.geometry()).center()
            self.angle = new
            self.settings.setValue("float/angle", new)
            self._place_image(sz.width(), sz.height(), center=cen)
            self.update()
        self._update_overlays()

    def rotate_by(self, deg: float) -> None:
        self.set_angle(self.angle + deg)

    def _axis_aligned(self) -> tuple[bool, bool]:
        """(at 0° or 180°, at ±90°)."""
        r = math.radians(self.angle)
        return abs(math.sin(r)) < 1e-9, abs(math.cos(r)) < 1e-9

    def _locked(self) -> bool:
        """Whether the window must keep the rotated image's bounding-box shape."""
        flat, upright = self._axis_aligned()
        return self.keep_aspect or not (flat or upright)

    def image_aspect(self) -> float:
        """Width / height of the drawn (unrotated) image."""
        if not self.keep_aspect and self._ar:
            return self._ar
        if self.pix.isNull() or self.pix.height() == 0:
            return 1.0
        return self.pix.width() / self.pix.height()

    def box_aspect(self) -> float:
        bw, bh = rotated_box(self.image_aspect(), 1.0, self.angle)
        return bw / bh

    def image_size(self) -> QSizeF:
        """The image's own size in points (before rotation), as drawn in this window."""
        if self._img is not None:
            return QSizeF(self._img)
        w, h = float(self.width()), float(self.height())
        if not self.keep_aspect:
            flat, upright = self._axis_aligned()
            if flat:  # stretched to the window
                return QSizeF(w, h)
            if upright:
                return QSizeF(h, w)
        ar = self.image_aspect()
        bw, bh = rotated_box(ar, 1.0, self.angle)
        ih = min(w / bw, h / bh)
        return QSizeF(ar * ih, ih)

    def _place_image(self, w: float, h: float, center: QPointF | None = None) -> None:
        """Size the window to the bounding box of a ``w × h`` image at the current angle, keeping the
        top-left corner, or ``center`` (global) when given."""
        w, h = max(1.0, w), max(1.0, h)
        bw, bh = rotated_box(w, h, self.angle)
        size = QSize(max(self.minimumWidth(), round(bw)), max(self.minimumHeight(), round(bh)))
        if center is None:
            r = QRect(self.geometry().topLeft(), size)
        else:
            r = QRect(round(center.x() - size.width() / 2), round(center.y() - size.height() / 2),
                      size.width(), size.height())
        self._placing = True
        try:
            self.setGeometry(r)
        finally:
            self._placing = False
        self._img = QSizeF(w, h)
        self._centre = QPointF(center) if center is not None else None
        if not self.keep_aspect:
            self._ar = w / h
        self._update_overlays()

    def image_polygon(self) -> list[QPointF]:
        """Corners of the drawn image in window coordinates."""
        sz = self.image_size()
        r = math.radians(-self.angle)  # screen y points down
        c, s = math.cos(r), math.sin(r)
        cx, cy = self.width() / 2, self.height() / 2
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        return [QPointF(cx + c * x * sz.width() / 2 - s * y * sz.height() / 2,
                        cy + s * x * sz.width() / 2 + c * y * sz.height() / 2) for x, y in corners]

    def handle_pos(self) -> QPointF:
        """Centre of the rotate handle (window coordinates): inside the image, below the middle of its top
        edge (and below the hover bar when the image is upright), turning with the image."""
        sz = self.image_size()
        inset = min(self.bar.sizeHint().height() + 4 + 2 * KNOB, sz.height() / 3)
        y = -sz.height() / 2 + inset  # on the image's vertical axis, measured from its centre
        r = math.radians(-self.angle)
        return QPointF(self.width() / 2 - math.sin(r) * y, self.height() / 2 + math.cos(r) * y)

    def _on_handle(self, pos: QPointF) -> bool:
        return self._handle_shown() and math.dist((pos.x(), pos.y()), (self.handle_pos().x(),
                                                                       self.handle_pos().y())) <= KNOB + 3

    def _handle_shown(self) -> bool:
        return (self._hover or self._drag is not None) and not self.click_through() and not self.pix.isNull()

    def _paint_handle(self, p: QPainter) -> None:
        c = self.handle_pos()
        hi = self.palette().color(self.palette().ColorRole.Highlight)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(hi, 1.5))
        p.setBrush(self.palette().color(self.palette().ColorRole.Base))
        p.drawEllipse(c, KNOB, KNOB)
        # a circular arrow: an arc of 270° and its head
        r = KNOB * 0.5
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(hi, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), 90 * 16, 270 * 16)
        tip = QPointF(c.x(), c.y() - r)
        p.drawLine(tip, tip + QPointF(-3.0, -2.5))
        p.drawLine(tip, tip + QPointF(-3.0, 2.5))

    def _start_rotate(self, g: QPointF) -> None:
        cen = self._centre or QRectF(self.geometry()).center()
        self._rot = (self.angle, math.degrees(math.atan2(g.y() - cen.y(), g.x() - cen.x())), cen)
        self._drag = ("rotate", g.toPoint(), self.geometry())
        self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        p.fillRect(self.rect(), Qt.GlobalColor.transparent)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.smooth)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, self.angle != 0.0)
        sz = self.image_size()
        target = QRectF(-sz.width() / 2, -sz.height() / 2, sz.width(), sz.height())
        p.save()
        p.translate(self.width() / 2, self.height() / 2)
        p.rotate(-self.angle)  # Qt turns clockwise on screen
        if not self.pix.isNull():
            if self.mode == "Normal":
                p.setOpacity(self.opacity)  # keeps the colours of the unit-cell overlay
                p.drawPixmap(target, self.pix, QRectF(self.pix.rect()))
                p.setOpacity(1.0)
            else:
                layer = self._blend_layer()
                p.drawImage(target, layer, QRectF(layer.rect()))
        p.restore()
        if self._hover or self._drag is not None:
            pen = QPen(self.palette().color(self.palette().ColorRole.Highlight), 1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            if self.angle == 0.0:
                p.drawRect(self.rect().adjusted(0, 0, -1, -1))
            else:
                p.drawPolygon(self.image_polygon())
        if self._handle_shown():
            self._paint_handle(p)
        p.end()

    # ------------------------------------------------------------ size readout
    def size_text(self) -> str:
        """The image's size on screen (before rotation), its scale and its angle."""
        dpr = self.devicePixelRatioF() if self.windowHandle() is None else self.windowHandle().devicePixelRatio()
        sz = self.image_size()
        w, h = sz.width(), sz.height()
        text = f"{round(w)} × {round(h)} pt"
        if abs(dpr - 1.0) > 1e-6:
            text += f"  ({round(w * dpr)} × {round(h * dpr)} px)"
        if not self.pix.isNull() and self.pix.width() > 0:
            text += f"  ·  {w * dpr / self.pix.width():.3g} screen px per image px"
        if self.angle != 0.0:
            text += f"  ·  {self.angle:.3g}°"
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
        if not self._placing:
            self._img = None  # the window leads again
            self._centre = None
        self._update_overlays()

    def moveEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().moveEvent(event)
        if not self._placing:
            self._centre = None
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
        ar = self.box_aspect()
        if edge in ("t", "b"):  # height leads
            return QSize(max(self.minimumWidth(), round(h * ar)), h)
        return QSize(w, max(self.minimumHeight(), round(w / ar)))

    def set_width(self, w: int) -> None:
        """The image's width in points; its height follows when the aspect ratio is locked."""
        h = w / self.image_aspect() if self.keep_aspect else self.image_size().height()
        self._place_image(float(w), h)

    def actual_size(self) -> None:
        """One image pixel per physical screen pixel."""
        if self.pix.isNull():
            return
        dpr = self.windowHandle().devicePixelRatio() if self.windowHandle() else self.devicePixelRatioF()
        self._place_image(self.pix.width() / dpr, self.pix.height() / dpr)

    def ask_size(self) -> None:
        w, ok = QInputDialog.getInt(self, "Projection Size", "Image width (pt):", round(self.image_size().width()),
                                    40, 20000)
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
        if event.button() == Qt.MouseButton.LeftButton and (
                event.modifiers() & Qt.KeyboardModifier.AltModifier or self._on_handle(event.position())):
            self._start_rotate(event.globalPosition())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            edge = self._edge_at(event.position().toPoint())
            self._drag = (edge or "move", event.globalPosition().toPoint(), self.geometry())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag is None:
            if self._on_handle(event.position()):
                self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                return
            edge = self._edge_at(event.position().toPoint())
            self.setCursor(QCursor(self._CURSORS.get(edge, Qt.CursorShape.OpenHandCursor)))
            return
        kind, start, g0 = self._drag
        d = event.globalPosition().toPoint() - start
        if kind == "rotate" and self._rot is not None:
            a0, p0, cen = self._rot
            g = event.globalPosition()
            turned = math.degrees(math.atan2(g.y() - cen.y(), g.x() - cen.x())) - p0  # clockwise on screen
            a = a0 - turned
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                a = round(a / SNAP) * SNAP
            self.set_angle(a, center=cen)
            return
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
            if self._locked():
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
            self._rot = None
            self.settings.setValue("float/geometry", self.geometry())
            self._update_overlays()
            self.update()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        turns = {Qt.Key.Key_Left: step, Qt.Key.Key_Right: -step}
        if event.modifiers() & Qt.KeyboardModifier.AltModifier and event.key() in turns:
            self.rotate_by(turns[event.key()])
            return
        moves = {Qt.Key.Key_Left: QPoint(-step, 0), Qt.Key.Key_Right: QPoint(step, 0),
                 Qt.Key.Key_Up: QPoint(0, -step), Qt.Key.Key_Down: QPoint(0, step)}
        if event.key() in moves:
            self.move(self.pos() + moves[event.key()])
            return
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def event(self, e: QEvent) -> bool:
        """The trackpad's two-finger rotate gesture (Qt reports it clockwise-positive)."""
        if isinstance(e, QNativeGestureEvent) and e.gestureType() == Qt.NativeGestureType.RotateNativeGesture:
            self.rotate_by(-e.value())
            return True
        return super().event(e)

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
        for text, slot in (("Rotate 90° Left", lambda: self.rotate_by(90)),
                           ("Rotate 90° Right", lambda: self.rotate_by(-90))):
            a = QAction(text, m)
            a.triggered.connect(slot)
            m.addAction(a)
        a = QAction("Reset Rotation", m)
        a.setEnabled(self.angle != 0.0)
        a.triggered.connect(lambda: self.set_angle(0.0))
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
            w, h = (side, side / ar) if ar >= 1 else (side * ar, side)
        else:
            w, h = side, side
        self.move(near.right() + 20, near.top() + 40)
        self._place_image(float(w), float(h))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.settings.setValue("float/geometry", self.geometry())
        super().closeEvent(event)
        self.closed.emit()


__all__ = ["MODES", "FloatingProjection", "blend_rgba", "gray_of", "normalize_angle", "rotated_box"]
