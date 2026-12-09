"""The floating projection window: blend maths, moving the image out and back, updates, sizes."""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from spire.gui.floating import blend_rgba  # noqa: E402

from .test_gui import app, wait, win  # noqa: E402, F401 - fixtures


def composite(rgba: np.ndarray, background: np.ndarray) -> np.ndarray:
    """What the window server does with a premultiplied layer: C + (1 - a)·B."""
    c = rgba[..., 0].astype(np.float64) / 255
    a = rgba[..., 3].astype(np.float64) / 255
    return c + (1 - a) * background


@pytest.mark.parametrize("opacity", [1.0, 0.4])
def test_blend_modes_are_exact(opacity):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (16, 16), dtype=np.uint8)
    bg = rng.random((16, 16))
    i = img / 255.0
    tol = 2.5 / 255
    np.testing.assert_allclose(composite(blend_rgba(img, "Multiply", opacity), bg), bg * (1 - opacity * (1 - i)),
                               atol=tol)
    np.testing.assert_allclose(composite(blend_rgba(img, "Screen", opacity), bg), bg + opacity * i * (1 - bg),
                               atol=tol)
    np.testing.assert_allclose(composite(blend_rgba(img, "Normal", opacity), bg), opacity * i + (1 - opacity) * bg,
                               atol=tol)
    if opacity == 1.0:  # the textbook formulas
        np.testing.assert_allclose(composite(blend_rgba(img, "Multiply", 1), bg), i * bg, atol=tol)
        np.testing.assert_allclose(composite(blend_rgba(img, "Screen", 1), bg), 1 - (1 - i) * (1 - bg), atol=tol)


def test_float_update_and_return(app, win):  # noqa: F811
    f = win.float_projection()
    assert win.floating is f and f.isVisible()
    assert win.draw_area.pixmap().isNull() and "own window" in win.draw_area.text()
    assert win.act_float.isChecked()
    before = f.pix.toImage()
    win.miller_h_control.object().setValue(1)  # (101): a different image
    win.compute_projection()  # "update" reaches the floating window
    wait(app, win.w_proj)
    assert f.pix.toImage() != before
    win.set_float_mode("Multiply")
    assert f.mode == "Multiply" and win.act_blend["Multiply"].isChecked()
    f.set_opacity(0.3)
    assert f.slider.value() == 30 and f.pct.text() == "30 %"
    f.grab()  # paints the blended layer
    f.close()
    app.processEvents()
    assert win.floating is None and not win.draw_area.pixmap().isNull()
    assert not win.act_float.isChecked()


def test_float_sizes(app, win):  # noqa: F811
    f = win.float_projection()
    iw, ih = f.pix.width(), f.pix.height()
    f.set_keep_aspect(True)
    f.set_width(300)
    assert f.width() == 300 and f.height() == round(300 * ih / iw)
    assert f.size_text().startswith(f"300 × {f.height()} pt")
    assert "screen px per image px" in f.size_text()
    assert win.float_info.text() == f.size_text()
    f.set_keep_aspect(False)
    f.resize(200, 120)
    assert (f.width(), f.height()) == (200, 120)
    dpr = f.windowHandle().devicePixelRatio()
    f.actual_size()
    assert f.width() == round(iw / dpr)
    f.set_click_through(True)
    assert f.click_through() and not f.bar.isVisible()
    f.set_click_through(False)
    pos = f.pos()
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.keyClick(f, Qt.Key.Key_Right)
    QTest.keyClick(f, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert f.pos() == pos + type(pos)(1, 10)
    win.toggle_floating()
    assert win.floating is None


def test_angle_helpers():
    from spire.gui.floating import normalize_angle, rotated_box

    assert [normalize_angle(a) for a in (0, 180, -180, 181, -181, 360, 540, -90)] == [0, 180, 180, -179, 179,
                                                                                       0, 180, -90]
    assert rotated_box(4, 2, 0) == pytest.approx((4, 2))
    assert rotated_box(4, 2, 90) == pytest.approx((2, 4))
    s = 2 ** -0.5
    assert rotated_box(4, 2, 45) == pytest.approx((6 * s, 6 * s))


def test_float_rotation(app, win):  # noqa: F811
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QNativeGestureEvent, QPointingDevice
    from PySide6.QtTest import QTest

    f = win.float_projection()
    f.set_keep_aspect(True)
    f.set_width(300)
    size0 = f.image_size()
    centre = f.geometry().center()
    f.set_angle(90)
    assert f.angle == 90
    assert abs(f.width() - round(size0.height())) <= 1 and abs(f.height() - 300) <= 1  # box of the turned image
    assert f.image_size().width() == pytest.approx(size0.width())
    assert (f.geometry().center() - centre).manhattanLength() <= 2
    assert "90°" in f.size_text() and f.size_text().startswith(f"300 × {round(size0.height())} pt")
    f.set_angle(45)
    bw = (size0.width() + size0.height()) * 2 ** -0.5
    assert abs(f.width() - bw) <= 1 and abs(f.height() - bw) <= 1
    for _ in range(360):  # many small turns: no creeping size or position
        f.rotate_by(1)
    assert f.angle == 45 and f.image_size().width() == pytest.approx(size0.width())
    assert (f.geometry().center() - centre).manhattanLength() <= 2
    f.set_angle(181)  # past the end: folds back
    assert f.angle == -179
    QTest.keyClick(f, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
    assert f.angle == -178
    QTest.keyClick(f, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ShiftModifier)
    assert f.angle == 172
    pos = f.pos()
    QTest.keyClick(f, Qt.Key.Key_Right)  # without ⌥ the arrows still move
    assert f.pos() == pos + type(pos)(1, 0)
    gesture = QNativeGestureEvent(Qt.NativeGestureType.RotateNativeGesture, QPointingDevice.primaryPointingDevice(),
                                  2, QPointF(10, 10), QPointF(10, 10), QPointF(10, 10), -2.0, QPointF(0, 0))
    app.sendEvent(f, gesture)  # Qt: negative is counter-clockwise
    assert f.angle == 174
    texts = [a.text() for a in f.context_menu().actions()]
    assert {"Rotate 90° Left", "Rotate 90° Right", "Reset Rotation"} <= set(texts)
    assert not any("Set Angle" in t for t in texts)
    f.set_angle(30)
    f.set_width(200)  # the image's width, not the window's
    assert f.image_size().width() == pytest.approx(200)
    f.set_mode("Multiply")
    f.grab()  # paints the rotated blended layer
    f.set_angle(0)
    assert f.width() == 200 and "°" not in f.size_text()


def test_float_rotation_unlocked(app, win):  # noqa: F811
    f = win.float_projection()
    f.set_angle(0)
    f.set_keep_aspect(False)
    f.resize(300, 100)  # stretched
    f.set_angle(90)
    assert abs(f.width() - 100) <= 1 and abs(f.height() - 300) <= 1
    f.set_angle(20)
    sz = f.image_size()
    assert sz.width() / sz.height() == pytest.approx(3, rel=0.02)  # keeps the stretched shape
    f.set_angle(0)
    assert abs(f.width() - 300) <= 1 and abs(f.height() - 100) <= 1
    f.set_keep_aspect(True)


def test_float_rotate_handle(app, win):  # noqa: F811
    """Grabbing the round handle and dragging it around the centre turns the image freely."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    f = win.float_projection()
    f.set_angle(0)
    f.set_keep_aspect(True)
    f.set_width(400)
    app.processEvents()
    f._hover = True  # the handle shows on hover
    h = f.handle_pos()
    assert abs(h.x() - f.width() / 2) < 1 and h.y() < f.height() / 2  # above the centre
    assert h.y() > f.bar.sizeHint().height()  # clear of the hover bar
    origin = QPointF(f.geometry().topLeft())
    centre = QPointF(f.width() / 2, f.height() / 2)

    def send(kind, local, buttons, mods=Qt.KeyboardModifier.NoModifier):
        btn = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
        app.sendEvent(f, QMouseEvent(kind, local, origin + local, btn, buttons, mods))

    size0 = f.image_size()
    send(QEvent.Type.MouseButtonPress, h, Qt.MouseButton.LeftButton)
    assert f._drag is not None and f._drag[0] == "rotate"
    left = QPointF(centre.x() - 100, centre.y())  # pointer from above the centre to its left: 90° anticlockwise
    send(QEvent.Type.MouseMove, left, Qt.MouseButton.LeftButton)
    assert f.angle == pytest.approx(90, abs=0.5)
    send(QEvent.Type.MouseMove, QPointF(centre.x() - 100, centre.y() - 6), Qt.MouseButton.LeftButton,
         Qt.KeyboardModifier.ShiftModifier)  # ⇧ snaps
    assert f.angle % 15 == pytest.approx(0)
    send(QEvent.Type.MouseButtonRelease, left, Qt.MouseButton.NoButton)
    assert f._drag is None
    assert f.image_size().width() == pytest.approx(size0.width())
    f.grab()  # paints the handle
    # elsewhere on the image a drag still moves the window
    pos = f.pos()
    send(QEvent.Type.MouseButtonPress, QPointF(5 + f.width() / 2, f.height() - 30), Qt.MouseButton.LeftButton)
    assert f._drag[0] == "move"
    send(QEvent.Type.MouseButtonRelease, QPointF(5 + f.width() / 2, f.height() - 30), Qt.MouseButton.NoButton)
    assert f.pos() == pos
    f.set_angle(0)
