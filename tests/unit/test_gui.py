"""The PySide6 GUI, run offscreen."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from spire import imaging as I  # noqa: E402
from spire.params import Params  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    from spire.gui.window import MainWindow

    w = MainWindow(seed=1, interactive=False)
    w.resize(1200, 800)
    wait(app, w.w_proj)
    yield w
    w.shutdown()
    w.deleteLater()


def wait(app, worker, timeout=120.0):
    t0 = time.time()
    while worker.busy and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert not worker.busy


def test_defaults_and_first_projection(app, win):
    from spire.api import project

    assert win.p.n_points_x == 150 and win.p.n_points_z == 75
    assert win.invert_control.object().isChecked()
    assert win.x_points_control.object().maximum() == 600 and win.z_points_control.object().maximum() == 250
    assert win.channel_prop_control.object().maximum() == pytest.approx(99.99)  # until the combo changes
    assert win.uc_size_control_c.object().maximum() == pytest.approx(99.99)
    assert [win.controls.tabText(i) for i in range(win.controls.count())] == [
        "Parameters", "Measurements", "Batch creation", "Post Processing", "Export", "About", "License"]
    assert win.status_bar_status_p.text() == "Projection\n\nReady"
    ref = project(win.p).image(True, "LIN")
    np.testing.assert_array_equal(win.current_image(), ref)
    assert "Phi=    0" in win.status_bar_or.text()


def test_hkl_and_zero_hkl(app, win):
    win.miller_h_control.object().setValue(1)
    assert (win.p.h, win.p.k, win.p.l) == (1, 0, 1)
    win.miller_h_control.object().setValue(0)
    win.miller_l_control.object().setValue(0)  # (0,0,0) is refused and the spin box is reset
    assert (win.p.h, win.p.k, win.p.l) == (0, 0, 1)
    assert win.miller_l_control.object().value() == 1
    assert "non-zero" in win.status_bar.currentMessage()


def test_membranes_and_fills(app, win):
    t = win.membranes_control
    t.item(0, 1).setText("0.5")  # a wider main membrane is fine
    assert win.p.membranes == [0.0, 0.5]
    t.item(0, 1).setText("0.01")  # too thin: d and w are reset together
    assert win.p.membranes == [0.0, 0.02]
    assert "Innermost membrane" in win.status_bar.currentMessage()
    win.add_membrane(0.3, 0.05)
    assert win.p.membranes == [0.0, 0.02, 0.3, 0.05]
    assert [c.text() for c in win.fill_channels] == ["Channel 1", "Membrane 1", "Channel 2", "Membrane 2",
                                                     "Channel 3"]
    win.fill_channels[0].setChecked(True)
    assert win.p.channel_filled[0] == 1
    t.setCurrentCell(0, 0)
    win.rm_membrane()
    assert t.rowCount() == 2
    t.setCurrentCell(1, 0)
    win.rm_membrane()
    assert win.p.membranes == [0.0, 0.02]


def test_level_parameter_switch_rebuilds_batch_fields(app, win):
    labels = [b.label().text() for b in win.batch_values]
    assert "Volume Proportion" in labels and "Level Set" not in labels
    win.level_par_type.object().setCurrentIndex(1)
    labels = [b.label().text() for b in win.batch_values]
    assert "Level Set" in labels and "Volume Proportion" not in labels
    assert win.channel_prop_control.object().minimum() == -10


def test_measure_volume(app, win):
    win.measure_vol()
    wait(app, win.w_meas)
    vals = [float(win.measurements_uc.object().item(r, 0).text()) for r in range(3)]
    assert vals[0] == pytest.approx(vals[2]) and sum(vals) == pytest.approx(1.0, abs=1e-6)
    assert win.measurements_pixinfo_uc[1].text().startswith("(0.0132")
    assert win.button_measure_vol.isEnabled()


def test_post_processing_order(app, win):
    from spire.gui.window import display_image

    proj = win.result.projection
    a = display_image(proj, "LIN", True, blur=2)
    from spire.core.image import get_image

    np.testing.assert_array_equal(a, I.invert(I.gaussian_blur(get_image(proj, False, "LIN"), 2)))
    win.gaussian_blur_activate.setChecked(True)
    np.testing.assert_array_equal(win.current_image(), a)


def test_params_roundtrip_and_save_image(app, win, tmp_path):
    win.miller_k_control.object().setValue(1)
    wait(app, win.w_proj)
    win.write_parameters(str(tmp_path / "p.txt"))
    from spire.gui.window import MainWindow

    w2 = MainWindow(interactive=False)
    try:
        w2.read_parameters(str(tmp_path / "p.txt"))
        assert (w2.p.h, w2.p.k, w2.p.l) == (0, 1, 1)
        assert (w2.miller_k_control.object().value(), w2.miller_l_control.object().value()) == (1, 1)
    finally:
        wait(app, w2.w_proj)
        w2.shutdown()
    win.save_image_to_file(str(tmp_path / "plain"))
    img = I.read_png(tmp_path / "plain.png")
    assert img.shape == (150, 150)
    win.render_pars_to_img_control.setChecked(True)
    win.save_image_to_file(str(tmp_path / "legend.png"))
    leg = I.read_png(tmp_path / "legend.png")
    assert leg.shape[0] > 150


def test_batch(app, win, tmp_path):
    vals = {b.label().text(): b.object() for b in win.batch_values}
    vals["Structure Type"].setText("Gyroid,Diamond")
    vals["Orientation l"].setText("1:2:1")
    win.batch_output_name.object().setText(str(tmp_path / "b"))
    win.x_points_control.object().setValue(20)
    win.change_xy_points(20)
    win.batch_render_parameters.setChecked(True)
    win.start_batch_computing()
    wait(app, win.w_batch)
    files = sorted(p.name for p in tmp_path.glob("b_*.png"))
    assert files == ["b_0.png", "b_1.png"]  # (0,0,2) repeats (0,0,1) for each type
    lines = (tmp_path / "b_summary.txt").read_text().splitlines()
    assert len(lines) == 2 and "struct_types=1 " in lines[1]
    assert win.batch_compute_start.isEnabled() and win.p.type == 2  # the batch did not change the display
    vals["Structure Type"].setText("Nonsense")
    win.start_batch_computing()
    assert "background: rgb(255, 0, 0)" in vals["Structure Type"].styleSheet()


def test_exports(app, win, tmp_path):
    win.change_xy_points(16)
    win.change_z_points(8)
    win.path_prefix_control.object().setText(str(tmp_path / "x"))
    win.save_grid()
    win.save_surface_points()
    win.save_mrct()
    wait(app, win.w_export)
    assert (tmp_path / "x_grid.dat").exists() and (tmp_path / "x_membrane_0.dat").exists()
    assert (tmp_path / "x_max_rad_transform.dat").exists()


def test_legend_layout(app):
    from spire.gui.render import legend_words, render_legend

    p = Params()
    words = legend_words(p)
    assert words[0] == "Surface=Primitive\n" and words[9] == "h=0\n" and len(words) == 13
    q = render_legend(np.zeros((100, 100), np.uint8), p, "#000000", "#ffffff", ["miller_h", "slice_width"])
    # pixsize int(0.045*100) = 4 < 25, so the image is scaled by 25/4; one to three legend rows
    assert q.height() in [int(6.25 * (100 + int(1.2 * rows * 4))) for rows in (1, 2, 3)]
    assert 620 <= q.width() <= 630  # 100 px scaled by 6.25 (rounded by Qt)



def test_unitcell_lines():
    from spire.gui.render import unitcell_lines
    from spire.params import derive

    p = Params()
    p.set_n_points_x(100)
    lines = unitcell_lines(p, derive(p))
    assert lines[0][:4] == (0, 100, 100, 100) and lines[2][:4] == (100, 100, 100, 0)


def test_config_path_falls_back_to_bundle_when_frozen(tmp_path, monkeypatch):
    import sys

    from spire.gui import app

    monkeypatch.chdir(tmp_path)
    assert app.config_path("global_settings.conf") == "global_settings.conf"  # not frozen: as SPIRE
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "global_settings.conf").write_text("res_measure_perc = 76\n")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    assert app.config_path("global_settings.conf") == str(bundle / "global_settings.conf")
    (tmp_path / "global_settings.conf").write_text("")
    assert app.config_path("global_settings.conf") == "global_settings.conf"  # the local file wins
    assert app.config_path("other.conf") == "other.conf"
