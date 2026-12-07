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
    assert win.x_points_control.object().maximum() >= 4000 and win.z_points_control.object().maximum() >= 4000
    assert win.channel_prop_control.object().maximum() == 1.0  # volume proportion: 0..1 from the start
    assert win.uc_size_control_a.object().singleStep() == 1.0 and win.uc_size_control_c.object().singleStep() == 1.0
    assert [win.controls.tabText(i) for i in range(win.controls.count())] == [
        "Parameters", "Measure", "Batch", "Effects", "Export"]
    assert win.sp_state == 0 and win.status_bar_status_p.toolTip() == "Projection: Ready"
    assert win.slice_thickness_control.object().singleStep() == 1.0
    assert win.slice_position_control.object().singleStep() == 1.0
    assert not win.autoupdate_control.isChecked()  # scripted windows do not update on their own
    assert {a.iconText() for a in win.toolbar.actions()} >= {"Compute", "Auto Update", "Float", "Save Image"}
    ref = project(win.p).image(True, "LIN")
    np.testing.assert_array_equal(win.current_image(), ref)
    assert win.status_bar_or.text().startswith("φ 0°")


def test_hkl_and_zero_hkl(app, win):
    win.miller_h_control.object().setValue(1)
    assert (win.p.h, win.p.k, win.p.l) == (1, 0, 1)
    win.miller_h_control.object().setValue(0)
    win.miller_l_control.object().setValue(0)  # (0,0,0) is refused and the spin box is reset
    assert (win.p.h, win.p.k, win.p.l) == (0, 0, 1)
    assert win.miller_l_control.object().value() == 1
    assert "non-zero" in win.status_bar.currentMessage()


def test_layer_stack(app, win):
    ls = win.layer_stack
    assert [ls.table.item(r, 0).text() for r in range(ls.table.rowCount())] == [
        "Channel 1", "Main membrane", "Channel 2"]
    ls.add_membrane(1)  # outside, on the d > 0 side
    assert win.p.membranes[:2] == [0.0, 0.02] and len(win.p.membranes) == 4 and win.p.membranes[2] > 0
    assert win.p.channel_filled == [0, 1, 0, 1, 0]
    ls.add_membrane(-1)
    assert min(win.p.membranes[2::2]) < 0 and len(win.p.channel_filled) == 7
    names = [ls.table.item(r, 0).text() for r in range(ls.table.rowCount())]
    assert names == ["Channel 1", "Membrane 1", "Channel 2", "Main membrane", "Channel 3", "Membrane 2",
                     "Channel 4"]
    ls.table.cellWidget(0, 3).findChild(QtWidgets.QCheckBox).setChecked(True)  # fill channel 1
    assert win.p.channel_filled[0] == 1
    ls.table.cellWidget(3, 2).setValue(0.1)  # main membrane width
    assert win.p.membranes[:2] == [0.0, 0.1]
    assert not ls.table.cellWidget(3, 1).isEnabled()  # the main membrane stays at d = 0
    ls.table.selectRow(3)
    assert not ls.remove_selected()
    ls.table.selectRow(1)
    assert ls.remove_selected()
    assert len(win.p.membranes) == 4 and len(win.p.channel_filled) == 5
    ls.add_membrane(0)  # a pair at +-d
    d = sorted(win.p.membranes[2::2])
    assert d[0] == pytest.approx(-d[-1])


def test_layer_model_roundtrip():
    from spire.gui.layers import layers_from, overlaps, to_params

    mems, fills = [0.0, 0.05, 0.3, 0.02, -0.2, 0.04], [1, 0, 1, 1, 0, 0, 1]
    layers = layers_from(mems, fills)
    assert [ly.d for ly in layers if ly.kind == "membrane"] == [-0.2, 0.0, 0.3]
    assert [int(ly.fill) for ly in layers] == fills  # fills are already in space order
    m2, f2 = to_params(layers)
    assert m2[:2] == [0.0, 0.05] and sorted(m2[2::2]) == [-0.2, 0.3] and f2 == fills
    assert overlaps(layers_from([0.0, 0.3, 0.1, 0.1], [0, 1, 0, 1, 0])) == [(1, 2)]


def test_membrane_change_reuses_shell(app, win):
    win.compute_projection()
    wait(app, win.w_proj)
    first = win.shell_cache.value
    win.layer_stack.table.cellWidget(1, 2).setValue(0.08)
    win.compute_projection()
    wait(app, win.w_proj)
    assert win.shell_cache.value is first
    from spire.api import project

    np.testing.assert_array_equal(win.result.projection, project(win.p).projection)


def test_large_resolution_is_checked_not_capped(app, win, monkeypatch):
    import spire.gui.window as W

    win.x_points_control.object().setValue(3000)
    assert win.p.n_points_x == 3000
    monkeypatch.setattr(W, "physical_memory", lambda: 2**30)  # pretend 1 GB
    win.compute_projection()  # refused (non-interactive) instead of running out of memory
    assert "not computed" in win.status_bar.currentMessage()
    assert not win.w_proj.busy


def test_save_image_and_parameters(app, win, tmp_path):
    from spire.core.paramfile import read_parameters

    png, txt = win.save_image_and_parameters(str(tmp_path / "gyr.png"))
    assert png.endswith("gyr.png") and txt.endswith("gyr.txt")
    assert I.read_png(png).shape[0] > 0
    assert read_parameters(txt).membranes == win.p.membranes


def test_section_sketch():
    from spire.gui.orientation_svg import box_plane_section, section_visualization

    s3 = 1 / np.sqrt(3)
    assert len(box_plane_section([1, 1, 1], [s3, s3, s3], 0.0)) == 6  # (111): a hexagon
    assert len(box_plane_section([1, 1, 1], [0, 0, 1], 0.0)) == 4
    assert box_plane_section([1, 1, 1], [0, 0, 1], 2.0) == []
    svg = section_visualization(Params(h=1, k=1, l=1))
    assert svg.count("<polygon") == 7


def test_batch_progress_survives_rebuilt_fields(app, win):
    from PySide6.QtCore import QCoreApplication, QEvent

    win.level_par_type.object().setCurrentIndex(1)  # rebuilds the batch fields
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    win.batch_progress.setValue(0)  # was deleted with the old fields before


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
    loc = win.qloc  # the numbers follow the system's locale (e.g. decimal commas)
    vals = [loc.toDouble(win.measurements_uc.object().item(r, 0).text())[0] for r in range(3)]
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
    assert "#ff3b30" in vals["Structure Type"].styleSheet()  # marked invalid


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
