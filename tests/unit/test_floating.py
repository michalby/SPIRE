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
