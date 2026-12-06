"""The SPIRE main window: a PySide6 rebuild of ``GUI`` (src/qt_gui.cpp) and ``sp_qt`` (src/qt_sp.cpp).

Tabs, widgets, ranges, defaults, tooltips and messages follow the C++ (PORTING_PLAN.md §7). New controls:
the engine selector and continuous projection mode, an engine-difference view, and in Export the network,
width distribution, max-radius-covering transform and 3D model. Deviations from the C++, all fixing races
or bugs, are listed in docs/ (and below where they happen):

* computations run on parameter snapshots, so the batch no longer changes the displayed parameters and
  changing a value during a computation cannot corrupt it;
* filling the controls from the parameters does not echo back (the C++ could reset k and l while
  reading a parameter file because each spin box sent its own hkl change);
* the unit-cell z scale is editable for Lonsdaleite (the C++ looks for a "Wurtzite" type that does not
  exist, so it was never editable and always followed xy).

Changes for macOS and usability (not in the C++): native file dialogs and menu bar with shortcuts, one
layer stack for membranes and fills, the true slice section in the orientation sketch, spin-box arrows
that apply at once (slice sizes step by 1), resolutions far beyond 600, and "Save Image + Parameters".
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QByteArray, QLocale, QSignalBlocker, QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QSpinBox,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import Engine
from .. import imaging as I
from ..config import GlobalSettings
from ..core.cformat import ostream_double
from ..core.lattice import SURFACE_CHOICES
from ..params import (
    IMG_SCALING_CHOICES,
    PARAMETER_NAMES,
    PARAMETER_NAMES_HR,
    Geometry,
    InvalidParameter,
    Params,
    derive,
)
from . import tooltips as T
from .floating import MODES as BLEND_MODES
from .floating import FloatingProjection
from .layers import LayerStack
from .orientation_svg import section_visualization
from .prefs import settings
from .render import draw_unitcell, save_png_legend, to_qimage
from .workers import Cancel, Progress, SerialWorker

if TYPE_CHECKING:
    from ..batch import GuiCallback


def _have_cgal() -> bool:
    from ..measure import have_cgal

    return have_cgal()

RESOURCES = Path(__file__).parent / "resources"
LICENSE_FILES = ("LICENSE_GPLv3.txt", "LICENSE_lGPLv3.txt", "LICENSE_mBSD.txt", "LICENSE_PNG.txt", "LICENSE_ZLIB.txt")
SPACE_BETWEEN_ITEMS = 20
CSL = re.compile(r"^([+-]?([0-9]+[.])?[0-9]+)+(,([+-]?([0-9]+[.])?[0-9]+))*$")
RANGE = re.compile(r"^(([+-]?([0-9]+[.])?[0-9]+):([+-]?([0-9]+[.])?[0-9]+):([+-]?([0-9]+[.])?[0-9]+))?$")
HEXAGONAL = (3,)  # types whose z scale is independent of xy
MAX_POINTS = 10000  # resolution limit of the spin boxes (SPIRE: 600 in x, 250 in z); memory is checked instead
BYTES_PER_VOXEL = 20  # exact engine: shell, signs, distances, output grid and channels, EDT work space


def physical_memory() -> int:
    import os

    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):  # pragma: no cover - platform dependent
        return 0


class Labeled:
    """``QT_labeled_obj``: a widget with a label in a vertical ("v") or horizontal ("h") box."""

    def __init__(self, orientation: str, text: str, widget: QWidget, parent: QWidget | None = None) -> None:
        self.obj = widget
        self.lbl = QLabel(text, parent)
        self.lyt: QBoxLayout = QVBoxLayout() if orientation[0] == "v" else QHBoxLayout()
        if orientation[1] == "l":
            self.lyt.addWidget(self.lbl)
            self.lyt.addWidget(self.obj)
        else:
            self.lyt.addWidget(self.obj)
            self.lyt.addWidget(self.lbl)

    def layout(self) -> QBoxLayout:
        return self.lyt

    def object(self):
        return self.obj

    def label(self) -> QLabel:
        return self.lbl


def _hline(parent: QWidget) -> QFrame:
    f = QFrame(parent)
    f.setFrameShape(QFrame.Shape.HLine)
    f.setFrameShadow(QFrame.Shadow.Sunken)
    return f


def _dspin(lo: float | None = None, hi: float | None = None, step: float | None = None,
           decimals: int | None = None) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    if lo is not None:
        s.setMinimum(lo)
    if hi is not None:
        s.setMaximum(hi)
    if step is not None:
        s.setSingleStep(step)
    if decimals is not None:
        s.setDecimals(decimals)
    return s


def _spin(lo: int, hi: int, value: int | None = None) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    if value is not None:
        s.setValue(value)
    return s


# ------------------------------------------------------------------ jobs (run in worker threads)
def _project_job(p: Params, engine: str, gs: GlobalSettings, mode: str, compare: bool, cache=None):
    from ..api import project
    from ..engines.continuous import Options

    opt = Options(mode=mode)
    res = project(p, engine, gs, options=opt, cache=cache)
    other = None
    if compare:
        other_engine = Engine.CONTINUOUS if Engine(engine) is Engine.EXACT else Engine.EXACT
        other = project(p, other_engine, gs, options=opt)
    return res, other


def _measure_job(p: Params, what: str, engine: str, gs: GlobalSettings, unit_cell: bool):
    from .. import measure as M
    from ..api import measure_slice

    q = M.setup_measurement(p, what, gs, unit_cell)
    m = measure_slice(p, what, engine, gs, unit_cell)
    return what, m, derive(q, check_n_points_y=False)


def display_image(projection: np.ndarray, scaling: str, invert: bool, blur: int | None = None,
                  grains: tuple | None = None, noise: int | None = None) -> np.ndarray:
    """``GUI::update_view``: image → blur → grains (create, blur, mix) → noise → invert."""
    from ..core.image import get_image

    img = get_image(projection, False, scaling)
    h, w = img.shape
    if blur is not None:
        img = I.gaussian_blur(img, blur)
    if grains is not None:
        gc, gsd, nc, ns, mag, k, mix = grains
        g = I.create_grains(w, h, gc, gsd, nc, ns, mag)
        if k > 0:
            g = I.gaussian_blur(g, k)
        img = I.add_images(img, g, 1.0 - mix, mix)
    if noise is not None:
        img = I.gaussian_noise(img, noise)
    if invert:
        img = I.invert(img)
    return img


# ------------------------------------------------------------------ the window
class MainWindow(QWidget):
    """The GUI. ``interactive=False`` skips modal dialogs (for tests and scripted use)."""

    parameter_changed = Signal()
    geometry_changed = Signal()
    projection_changed = Signal()
    updated_membranes = Signal()
    updated_channel_fill = Signal()

    def __init__(self, gs: GlobalSettings | None = None, seed: int | None = None, interactive: bool = True,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.gs = gs or GlobalSettings()
        self.seed = seed
        self.interactive = interactive
        self.qloc = QLocale()
        self.setWindowTitle("SPIRE")
        icon = RESOURCES / "icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        # the displayed structure (sp in the C++)
        self.p = Params()
        self.p.set_n_points_x(150)
        self.p.set_n_points_z(75)
        self.geometry_: Geometry = derive(self.p, check_n_points_y=False)
        self.result = None
        self.other = None
        self.sp_state = 0
        self.sp_stat_state = 0
        self.img_pix = QPixmap(100, 100)
        self.img_pix.fill(Qt.GlobalColor.white)
        from ..engines.exact.pipeline import ShellCache

        self.shell_cache = ShellCache()
        self.floating: FloatingProjection | None = None
        self.settings = settings()
        self.batch_values: list[Labeled] = []
        self.batch_cancel: Cancel | None = None
        self.batch_callback: GuiCallback | None = None
        self.last_error = ""
        self.w_proj = SerialWorker("projection", self)
        self.w_meas = SerialWorker("measurement", self)
        self.w_batch = SerialWorker("batch", self)
        self.w_export = SerialWorker("export", self)
        self.batch_progress_signal = Progress()
        self.set_up_ui()
        self.set_up_tooltips()
        self.update_geometry()
        self.update_gui_from_sp()
        self.read_membranes()
        self.update_measurements_structure()
        self.set_up_signals_and_slots()
        self.set_up_menus()
        self.set_state(0, 0)
        self.set_state(1, 0)
        self.compute_projection()

    # ---------------------------------------------------------------- UI
    def set_up_ui(self) -> None:  # noqa: PLR0915 - one long builder, as in C++
        self.controls = QTabWidget(self)
        self.controls.setDocumentMode(True)
        self.parameters_widget = QWidget(self.controls)
        self.measurement_widget = QWidget(self.controls)
        self.batch_widget = QWidget(self.controls)
        self.batch_scroll_area = QScrollArea(self.batch_widget)
        self.batch_scroll_subwidget = QWidget(self.batch_scroll_area)
        self.batch_scroll_subwidget.setMinimumWidth(350)
        self.batch_scroll_subwidget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.pp_widget = QWidget(self.controls)
        self.save_widget = QWidget(self.controls)
        self.about_widget = QWidget(self.controls)
        self.license_widget = QWidget(self.controls)
        for w, name in ((self.parameters_widget, "Parameters"), (self.measurement_widget, "Measurements"),
                        (self.batch_widget, "Batch creation"), (self.pp_widget, "Post Processing"),
                        (self.save_widget, "Export"), (self.about_widget, "About"),
                        (self.license_widget, "License")):
            self.controls.addTab(w, name)

        # measurements
        header = ["Volume", "Area", "Perc. threshold", "Max. pore dia."]
        self.measurements_slice = Labeled("vl", "Measurements of entire slice", QTableWidget(0, 4),
                                          self.measurement_widget)
        self.measurements_uc = Labeled("vl", "Measurements of a single, primitive unit cell in (001) orientation",
                                       QTableWidget(0, 4), self.measurement_widget)
        for t in (self.measurements_slice.object(), self.measurements_uc.object()):
            t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            t.setHorizontalHeaderLabels(header)
        self.measurements_pixinfo_slice: list[QLabel] = []
        self.measurements_pixinfo_uc: list[QLabel] = []
        for _ in range(4):
            for lst in (self.measurements_pixinfo_slice, self.measurements_pixinfo_uc):
                lab = QLabel(self.measurement_widget)
                lab.setWordWrap(True)
                lab.setAttribute(Qt.WidgetAttribute.WA_MacSmallSize)
                lst.append(lab)
        self.measurements_pixinfo_slice[0].setText("Voxel sizes (dx,dy,dz):")
        self.measurements_pixinfo_uc[0].setText("Voxel sizes (dx,dy,dz):")

        # export
        self.choose_path_prefix = QPushButton("Choose location and prefix", self.save_widget)
        self.save_grid_control = QPushButton("Save grid", self.save_widget)
        self.save_surface_points_control = QPushButton("Save membrane points", self.save_widget)
        self.path_prefix_control = Labeled("vl", "Path and prefix", QLineEdit(), self.save_widget)
        self.save_network_control = QPushButton("Save channel network", self.save_widget)
        self.save_width_control = QPushButton("Save channel width distribution", self.save_widget)
        self.save_mrct_control = QPushButton("Save max-radius-covering transform", self.save_widget)
        self.save_model_control = QPushButton("Save 3D model…", self.save_widget)
        self.model_voxel = Labeled("hl", "Voxel size (0 = automatic)", _dspin(0.0, 1.0, 0.005, 4), self.save_widget)
        self.model_smooth = Labeled("hl", "Smoothing iterations", _spin(0, 200, 0), self.save_widget)
        self.model_keep = Labeled("hl", "Keep triangles (fraction)", _dspin(0.01, 1.0, 0.05, 2), self.save_widget)
        self.model_keep.object().setValue(1.0)
        self.model_min_piece = Labeled("hl", "Drop pieces below (fraction)", _dspin(0.0, 0.5, 0.001, 3),
                                       self.save_widget)
        self.model_surface = QCheckBox("Surface only (open sheet, not the solid)", self.save_widget)

        # parameters: buttons
        self.button_save = QPushButton("Save Image…", self.parameters_widget)
        self.button_save_both = QPushButton("Save Image + Parameters…", self.parameters_widget)
        self.button_render = QPushButton("Compute Projection", self.parameters_widget)
        self.button_read_pars = QPushButton("Open Parameters…", self.parameters_widget)
        self.button_write_pars = QPushButton("Save Parameters…", self.parameters_widget)
        self.button_measure_vol = QPushButton("Measure Volume", self.measurement_widget)
        self.button_measure_area = QPushButton("Measure Area", self.measurement_widget)
        self.button_measure_percthres = QPushButton("Compute percolation threshold", self.measurement_widget)
        self.measurement_object = QComboBox(self.measurement_widget)
        self.measurement_object.insertItem(0, "UC")
        self.measurement_object.insertItem(1, "Slice")

        # structure
        self.uc_size_control_a = Labeled("vl", "Unit Cell Scale Factor (xy)", _dspin(0.001, 10000.0, 0.01, 3),
                                         self.parameters_widget)
        self.uc_size_control_c = Labeled("vl", "Unit Cell Scale Factor  (z)", _dspin(0.001, None, 0.01, 3),
                                         self.parameters_widget)  # maximum stays 99.99, as in C++
        self.channel_prop_control = Labeled("vl", "", _dspin(step=0.01), self.parameters_widget)  # 0–99.99 at first
        self.level_par_type = Labeled("vl", "Surface control parameter", QComboBox(), self.parameters_widget)
        self.level_par_type.object().insertItem(0, PARAMETER_NAMES_HR[4])
        self.level_par_type.object().insertItem(1, PARAMETER_NAMES_HR[3])
        self.surface_type_control = Labeled("vl", "Surface type", QComboBox(), self.parameters_widget)
        for i, name in enumerate(SURFACE_CHOICES):
            self.surface_type_control.object().insertItem(i, name)
        self.draw_area = QLabel(self)
        self.draw_area.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter)
        self.draw_area.setMinimumSize(500, 500)
        self.draw_area.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        self.draw_area.setWordWrap(True)
        self.button_float = QPushButton("Float in Own Window", self)
        self.button_float.setToolTip("Shows the projection in a separate window that you can place over other "
                                     "apps, resize, make see-through or blend (Multiply, Screen). It keeps "
                                     "updating with Compute Projection and Autoupdate.")
        self.float_info = QLabel(self)
        self.float_info.setAttribute(Qt.WidgetAttribute.WA_MacSmallSize)
        self.orientation_visualisation = QSvgWidget(self.parameters_widget)
        self.orientation_visualisation.setSizePolicy(QSizePolicy.Policy.MinimumExpanding,
                                                     QSizePolicy.Policy.MinimumExpanding)
        self.orientation_visualisation.setMinimumSize(120, 120)

        # slice
        self.slice_thickness_control = Labeled("hl", "Slice Thickness", _dspin(0.001, 10000, 1.0, 3),
                                               self.parameters_widget)
        self.slice_height_control = Labeled("hl", "Slice Height", _dspin(0.001, 10000, 1.0, 3),
                                            self.parameters_widget)
        self.slice_width_control = Labeled("hl", "Slice Width", _dspin(0.001, 10000, 1.0, 3), self.parameters_widget)
        self.slice_position_control = Labeled("hl", "Slice Position", _dspin(-1000, 1000, 1.0, 3),
                                              self.parameters_widget)
        self.button_set_to_uc_dim = QPushButton("Set to UC", self.parameters_widget)
        self.draw_uc_control = QCheckBox(self.parameters_widget)
        self.draw_uc_control.setText("Draw unitcell")
        self.miller_h_control = Labeled("hl", "h", _spin(-500, 500), self.parameters_widget)
        self.miller_k_control = Labeled("hl", "k", _spin(-500, 500), self.parameters_widget)
        self.miller_l_control = Labeled("hl", "l", _spin(-500, 500), self.parameters_widget)

        # membranes and fills: one layer stack
        self.layer_stack = LayerStack(self.parameters_widget)

        # resolution, image
        self.x_points_control = Labeled("vl", "X resolution", _spin(1, MAX_POINTS), self.parameters_widget)
        self.z_points_control = Labeled("vl", "Z resolution", _spin(1, MAX_POINTS), self.parameters_widget)
        self.image_scaling_control = Labeled("vl", "Scaling", QComboBox(), self.parameters_widget)
        for i, s in enumerate(IMG_SCALING_CHOICES):
            self.image_scaling_control.object().insertItem(i, s)
        self.invert_control = Labeled("vl", "", QCheckBox(), self.parameters_widget)
        self.invert_control.object().setText("Invert image")
        self.invert_control.object().setCheckState(Qt.CheckState.Checked)
        self.autoupdate_control = QCheckBox(self.parameters_widget)
        self.autoupdate_control.setText("Autoupdate")
        self.render_pars_to_img_control = QCheckBox(self.parameters_widget)
        self.render_pars_to_img_control.setText("Render Parameters")
        # new: engine
        self.engine_control = Labeled("vl", "Engine", QComboBox(), self.parameters_widget)
        self.engine_control.object().addItems([e.value for e in Engine])
        self.mode_control = Labeled("vl", "Continuous mode", QComboBox(), self.parameters_widget)
        self.mode_control.object().addItems(["count", "supersample", "ray"])
        self.mode_control.object().setEnabled(False)
        self.compare_control = QCheckBox("Show difference between engines", self.parameters_widget)

        # batch
        self.batch_instructions = QLabel(T.BATCH_CREATION_INSTRUCTIONS, self.batch_widget)
        self.batch_instructions.setWordWrap(True)
        self.batch_compute_start = QPushButton("Go!", self.batch_widget)
        self.batch_compute_stop = QPushButton("Stop", self.batch_widget)
        self.batch_render_parameters = QCheckBox(self.batch_widget)
        self.batch_render_parameters.setText("render parameters")
        self.batch_render_all_parameters = QCheckBox(self.batch_widget)
        self.batch_render_all_parameters.setText("render all parameters")
        self.batch_widget_parameters_layout = QVBoxLayout(self.batch_scroll_subwidget)
        self._fill_batch_values()
        self.batch_output_name = Labeled("vl", "Output folder and prefix", QLineEdit(), self.batch_widget)
        self.batch_choose_folder = Labeled("vl", "", QPushButton(), self.batch_widget)
        self.batch_choose_folder.object().setText("Open Folder")
        self.batch_progress = QProgressBar(self.batch_scroll_subwidget)

        # post processing
        self.gaussian_noise_magnitude = Labeled("hl", "Magnitude", _spin(1, 999, 50), self.pp_widget)
        self.gaussian_blur_kernelsize = Labeled("hl", "Kernel Size", _spin(1, 999, 2), self.pp_widget)
        self.grains_gsize_c = Labeled("vl", "Size Center", _spin(1, 999, 50))
        self.grains_gsize_s = Labeled("vl", "Size StdDev", _spin(1, 999, 10))
        self.grains_gnumber_c = Labeled("vl", "Number Center", _spin(1, 999, 50))
        self.grains_gnumber_s = Labeled("vl", "Number StdDev", _spin(1, 999, 1))
        self.grains_magnitude = Labeled("vl", "Magnitude", _spin(1, 999, 30))
        self.grains_kernelsize = Labeled("vl", "Blur", _spin(0, 999, 4))
        self.grains_mix = Labeled("vl", "Mix", _dspin(0.0, 1.0))
        self.grains_mix.object().setValue(0.5)
        self.gaussian_noise_activate = QCheckBox("Gaussian Noise", self.pp_widget)
        self.gaussian_blur_activate = QCheckBox("Gaussian Blur", self.pp_widget)
        self.grains_activate = QCheckBox("Grains", self.pp_widget)
        for c in (self.gaussian_noise_activate, self.gaussian_blur_activate, self.grains_activate):
            c.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)

        # status bar
        self.status_bar = QStatusBar(self)
        self.status_bar_status_m = QLabel(self.status_bar)
        self.status_bar_status_m.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_bar_status_p = QLabel(self.status_bar)
        self.status_bar_status_p.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_bar_or = QLabel(self.status_bar)
        self.status_bar_pixs = QLabel(self.status_bar)
        self.status_bar_uco = QLabel(self.status_bar)
        self.status_bar_uc = QLabel(self.status_bar)
        self.status_bar_uco.setTextFormat(Qt.TextFormat.RichText)
        for w in (self.status_bar_uc, self.status_bar_or, self.status_bar_pixs, self.status_bar_uco,
                  self.status_bar_status_m, self.status_bar_status_p):
            self.status_bar.addPermanentWidget(w)

        # about, license
        self.about_us = QLabel(self.about_widget)
        self.about_us.setText(
            "SPIRE - Structure Projection Image Recognition Environment<br/>"
            "Created by Tobias Hain (<a href=\"mailto:hain@uni-potsdam.de\">hain@uni-potsdam.de</a>)<br/>"
            "published under the <a href=\"https://www.gnu.org/licenses/gpl-3.0.html\">GPLv3 license</a><br/>"
            "based on the idea by Mark Mieczkowski<br/><br/>"
            "Python port with a second (continuous) projection engine")
        self.refs_ack = QLabel(self.about_widget)
        self.refs_ack.setText(
            "Using work from OTHER authors:<br/>============================<br/>"
            "Pedro F. Felzenszwalb and Daniel P. Huttenlocher<br/>"
            "<a href=\"http://dx.doi.org/10.4086/toc.2012.v008a019\"> DOI: 10.4086/toc.2012.v008a019 </a><br/>"
            "Chris Pudney<br/><a href=\"https://doi.org/10.1006/cviu.1998.0680\">"
            " DOI: https://doi.org/10.1006/cviu.1998.0680 </a><br/>"
            "J. Hoshen and R. Kopelman<br/><a href=\"https://doi.org/10.1103/PhysRevB.14.3438\">"
            " DOI: https://doi.org/10.1103/PhysRevB.14.3438 </a><br/>"
            "using <a href=\"https://numpy.org/\">NumPy</a> and <a href=\"https://scipy.org/\">SciPy</a>"
            " published under the 3-clause BSD license<br/>"
            "using <a href=\"https://scikit-image.org/\">scikit-image</a> (3-clause BSD) and"
            " <a href=\"https://trimesh.org/\">trimesh</a> (MIT)<br/>"
            "using <a href=\"https://python-pillow.org/\">Pillow</a> with"
            " <a href=\"http://www.libpng.org/pub/png/libpng.html\">libpng</a> (PNG License) and"
            " <a href=\"https://zlib.net/zlib.html\">zlib</a> (zlib License)<br/>"
            "using <a href=\"https://www.qt.io/\">Qt</a> through"
            " <a href=\"https://doc.qt.io/qtforpython-6/\">PySide6</a>"
            " published under <a href=\"https://www.gnu.org/licenses/lgpl-3.0.html\">GNU LGPL v3</a><br/>"
            + ("using <a href=\"https://www.cgal.org/index.html\">CGAL</a>"
               " published under <a href=\"https://www.gnu.org/licenses/gpl-3.0.html\">GPL v3</a><br/>"
               if _have_cgal() else ""))
        for lab in (self.about_us, self.refs_ack):
            lab.setTextFormat(Qt.TextFormat.RichText)
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            lab.setOpenExternalLinks(True)
        self.licenses = QTextEdit()
        self.licenses.setReadOnly(True)
        texts = []
        for fn in LICENSE_FILES:
            f = RESOURCES / fn
            if f.exists():
                texts.append(f.read_text(errors="replace") + "\n\n\n\n")
        self.licenses.setText("".join(texts))

        self._layout()

    def _layout(self) -> None:  # noqa: PLR0915
        v_spacer = [QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding) for _ in range(8)]
        h_spacer = [QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum) for _ in range(7)]
        main_layout = QHBoxLayout(self)
        draw_and_status = QVBoxLayout()
        draw_and_status.addWidget(self.draw_area)
        float_row = QHBoxLayout()
        float_row.addWidget(self.button_float)
        float_row.addWidget(self.float_info, 1)
        draw_and_status.addLayout(float_row)
        draw_and_status.addWidget(self.status_bar)
        main_layout.addWidget(self.controls)
        main_layout.addLayout(draw_and_status)

        # batch tab
        bw = QVBoxLayout(self.batch_widget)
        buttons = QHBoxLayout()
        for w in (self.batch_render_parameters, self.batch_render_all_parameters, self.batch_compute_stop,
                  self.batch_compute_start):
            buttons.addWidget(w)
        out = QHBoxLayout()
        out.addLayout(self.batch_output_name.layout())
        out.addLayout(self.batch_choose_folder.layout())
        self.batch_scroll_area.setWidget(self.batch_scroll_subwidget)
        self.batch_scroll_area.setWidgetResizable(True)
        bw.addWidget(self.batch_instructions)
        bw.addLayout(out)
        bw.addWidget(self.batch_scroll_area)
        bw.addLayout(buttons)
        bw.addWidget(self.batch_progress)

        # post processing tab
        pp = QVBoxLayout(self.pp_widget)
        for act, line_parent, items in (
                (self.gaussian_noise_activate, self.pp_widget, [self.gaussian_noise_magnitude]),
                (self.gaussian_blur_activate, self.pp_widget, [self.gaussian_blur_kernelsize]),
                (self.grains_activate, self.pp_widget,
                 [self.grains_gsize_c, self.grains_gsize_s, self.grains_gnumber_c, self.grains_gnumber_s,
                  self.grains_magnitude, self.grains_kernelsize, self.grains_mix])):
            lab = QHBoxLayout()
            lab.addWidget(act)
            lab.addWidget(_hline(line_parent))
            pp.addLayout(lab)
            row = QHBoxLayout()
            for it in items:
                row.addLayout(it.layout())
            pp.addLayout(row)
        pp.addItem(v_spacer[7])

        # measurement tab
        mw = QVBoxLayout(self.measurement_widget)
        mb = QHBoxLayout()
        for widget in (self.measurement_object, self.button_measure_vol, self.button_measure_area,
                       self.button_measure_percthres):
            mb.addWidget(widget)
        mw.addLayout(self.measurements_uc.layout())
        row = QHBoxLayout()
        for pix in self.measurements_pixinfo_uc:
            row.addWidget(pix)
        mw.addLayout(row)
        mw.addLayout(self.measurements_slice.layout())
        row = QHBoxLayout()
        for pix in self.measurements_pixinfo_slice:
            row.addWidget(pix)
        mw.addLayout(row)
        mw.addLayout(mb)

        # export tab
        sw = QVBoxLayout(self.save_widget)
        sw.addLayout(self.path_prefix_control.layout())
        sw.addWidget(self.choose_path_prefix)
        sw.addItem(v_spacer[0])
        for w in (self.save_grid_control, self.save_surface_points_control, self.save_network_control,
                  self.save_width_control, self.save_mrct_control):
            sw.addWidget(w)
        sw.addWidget(_hline(self.save_widget))
        for it in (self.model_voxel, self.model_smooth, self.model_keep, self.model_min_piece):
            sw.addLayout(it.layout())
        sw.addWidget(self.model_surface)
        sw.addWidget(self.save_model_control)

        # parameters tab
        structure = QHBoxLayout()
        for it in (self.surface_type_control, self.uc_size_control_a, self.uc_size_control_c):
            structure.addLayout(it.layout())
        level = QHBoxLayout()
        level.addLayout(self.level_par_type.layout())
        level.addLayout(self.channel_prop_control.layout())
        level.addItem(h_spacer[0])
        resolution = QHBoxLayout()
        for it in (self.x_points_control, self.z_points_control, self.image_scaling_control, self.invert_control):
            resolution.addLayout(it.layout())
        engine = QHBoxLayout()
        engine.addLayout(self.engine_control.layout())
        engine.addLayout(self.mode_control.layout())
        engine.addWidget(self.compare_control)
        slice_settings = QHBoxLayout()
        slice_settings.addItem(h_spacer[1])
        dims = QVBoxLayout()
        for it in (self.slice_thickness_control, self.slice_height_control, self.slice_width_control,
                   self.slice_position_control):
            dims.addLayout(it.layout())
        slice_settings.addLayout(dims)
        auto_uc = QVBoxLayout()
        auto_uc.addWidget(self.button_set_to_uc_dim)
        auto_uc.addWidget(self.draw_uc_control)
        slice_settings.addLayout(auto_uc)
        slice_settings.addItem(h_spacer[2])
        orient = QVBoxLayout()
        for it in (self.miller_h_control, self.miller_k_control, self.miller_l_control):
            orient.addLayout(it.layout())
        orient.addItem(v_spacer[1])
        slice_settings.addLayout(orient)
        slice_settings.addItem(h_spacer[3])
        slice_settings.addWidget(self.orientation_visualisation)
        slice_settings.addItem(h_spacer[4])
        pw = QVBoxLayout(self.parameters_widget)
        half = SPACE_BETWEEN_ITEMS // 2
        pw.addLayout(structure)
        pw.addLayout(level)
        pw.addItem(v_spacer[2])
        pw.insertSpacing(-1, half)
        pw.addWidget(_hline(self.parameters_widget))
        pw.insertSpacing(-1, half)
        pw.addLayout(slice_settings)
        pw.addItem(v_spacer[3])
        pw.insertSpacing(-1, half)
        pw.addWidget(_hline(self.parameters_widget))
        pw.insertSpacing(-1, half)
        pw.addWidget(self.layer_stack)
        pw.addItem(v_spacer[4])
        pw.insertSpacing(-1, half)
        pw.addWidget(_hline(self.parameters_widget))
        pw.insertSpacing(-1, half)
        pw.addLayout(resolution)
        pw.addLayout(engine)
        pw.addItem(v_spacer[5])
        pw.insertSpacing(-1, SPACE_BETWEEN_ITEMS)
        buttons_layout = QHBoxLayout()
        proj = QVBoxLayout()
        for w in (self.button_render, self.autoupdate_control, self.render_pars_to_img_control):
            proj.addWidget(w)
        savewrite = QVBoxLayout()
        for w in (self.button_read_pars, self.button_write_pars, self.button_save, self.button_save_both):
            savewrite.addWidget(w)
        buttons_layout.addLayout(savewrite)
        buttons_layout.addItem(h_spacer[6])
        buttons_layout.addLayout(proj)
        pw.addLayout(buttons_layout)

        aw = QVBoxLayout(self.about_widget)
        aw.addWidget(self.about_us)
        aw.addItem(v_spacer[6])
        aw.addWidget(self.refs_ack)
        lw = QVBoxLayout(self.license_widget)
        lw.addWidget(self.licenses)

    def _fill_batch_values(self) -> None:
        current = self.level_par_type.object().currentText()
        for name in PARAMETER_NAMES_HR:
            if name in (PARAMETER_NAMES_HR[3], PARAMETER_NAMES_HR[4]) and name != current:
                continue
            lab = Labeled("vl", name, QLineEdit(), self.batch_scroll_subwidget)
            self.batch_values.append(lab)
            self.batch_widget_parameters_layout.addLayout(lab.layout())

    def update_batch_parameters_gui(self) -> None:
        old = self.batch_scroll_area.takeWidget()
        if old is not None:
            old.deleteLater()
        self.batch_values = []
        self.batch_scroll_subwidget = QWidget()
        self.batch_scroll_subwidget.setMinimumWidth(350)
        self.batch_scroll_subwidget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.batch_widget_parameters_layout = QVBoxLayout(self.batch_scroll_subwidget)
        self._fill_batch_values()
        self.batch_scroll_area.setWidget(self.batch_scroll_subwidget)

    def set_up_tooltips(self) -> None:
        tips = [
            (self.uc_size_control_a.object(), T.AA_TOOLTIP), (self.uc_size_control_c.object(), T.AC_TOOLTIP),
            (self.channel_prop_control.object(), T.LEVEL_SET_TOOLTIP),
            (self.level_par_type.object(), T.LEVEL_PAR_TOOLTIP), (self.surface_type_control.object(), T.TYPE_TOOLTIP),
            (self.slice_thickness_control.object(), T.SLICEWIDTH_TOOLTIP),
            (self.slice_width_control.object(), T.SLICELENGTH_TOOLTIP),
            (self.slice_height_control.object(), T.SLICEHEIGHT_TOOLTIP),
            (self.slice_position_control.object(), T.SLICEPOSITION_TOOLTIP),
            (self.button_set_to_uc_dim, T.SET_TO_UC_DIM_TOOLTIP), (self.draw_uc_control, T.DRAW_UC_TOOLTIP),
            (self.miller_h_control.object(), T.HKL_TOOLTIP), (self.miller_k_control.object(), T.HKL_TOOLTIP),
            (self.miller_l_control.object(), T.HKL_TOOLTIP),
            (self.x_points_control.object(), T.NR_POINTS_XY_TOOLTIP),
            (self.z_points_control.object(), T.NR_POINTS_Z_TOOLTIP),
            (self.invert_control.object(), T.INVERT_TOOLTIP), (self.autoupdate_control, T.AUTOUPDATE_TOOLTIP),
            (self.render_pars_to_img_control, T.RENDER_PARS_TO_IMG_TOOLTIP),
            (self.image_scaling_control.object(), T.IMAGE_SCALING_TOOLTIP),
            (self.layer_stack.table, T.MEMBRANES_SETTINGS_TOOLTIP + "\n\n" + T.CHANNEL_FILL_TOOLTIP),
            (self.layer_stack.add_button, T.MEMBRANES_ADD_TOOLTIP),
            (self.layer_stack.remove_button, T.MEMBRANES_REMOVE_TOOLTIP),
            (self.button_save_both, "Saves the image as NAME.png and its parameters as NAME.txt"),
            (self.button_measure_vol, T.BUTTON_MEASURE_V), (self.button_measure_area, T.BUTTON_MEASURE_A),
            (self.button_measure_percthres, T.BUTTON_MEASURE_PERCTHRES), (self.button_render, T.BUTTON_RENDER),
            (self.button_save, T.BUTTON_SAVE), (self.button_read_pars, T.BUTTON_READ_PARS),
            (self.button_write_pars, T.BUTTON_WRITE_PARS), (self.save_grid_control, T.BUTTON_SAVE_GRID),
            (self.save_surface_points_control, T.BUTTON_SAVE_MEMBRANES),
            (self.path_prefix_control.object(), T.SAVE_PREFIX_TOOLTIP), (self.choose_path_prefix, T.CHOOSE_PREFIX_PATH),
            (self.batch_output_name.object(), T.BATCH_OUTPUT_NAME_TOOLTIP),
            (self.batch_choose_folder.object(), T.BATCH_CHOOSE_FOLDER_TOOLTIP),
            (self.batch_compute_start, T.BATCH_COMPUTE_START_TOOLTIP),
            (self.batch_compute_stop, T.BATCH_COMPUTE_STOP_TOOLTIP),
            (self.batch_render_parameters, T.BATCH_RENDER_PARAMETERS_TOOLTIP),
            (self.batch_render_all_parameters, T.BATCH_RENDER_ALL_PARAMETERS_TOOLTIP),
            (self.status_bar_uco, T.STATUS_UCO_TOOLTIP), (self.status_bar_or, T.STATUS_OR_TOOLTIP),
            (self.status_bar_pixs, T.STATUS_PIXS_TOOLTIP), (self.status_bar_uc, T.STATUS_UC_TOOLTIP),
            (self.engine_control.object(), "exact: SPIRE's voxel method (identical results to SPIRE). continuous: "
                                           "distances to the analytic surface (smoother, sub-voxel accurate)."),
            (self.mode_control.object(), "Continuous engine: count = solid nodes per column (like SPIRE), "
                                         "supersample = anti-aliased, ray = path length through the solid."),
            (self.compare_control, "Computes both engines and shows the absolute difference of the projections."),
            (self.save_model_control, "Writes a triangle mesh (STL, OBJ, PLY, GLB, OFF) of the filled parts of the "
                                      "slice, or of the surface, from the continuous engine."),
        ]
        for w, tip in tips:
            w.setToolTip(tip)

    def set_up_signals_and_slots(self) -> None:
        self.surface_type_control.object().currentIndexChanged.connect(self.change_surface_type)
        for sb in (self.x_points_control, self.z_points_control, self.uc_size_control_a, self.uc_size_control_c,
                   self.channel_prop_control, self.slice_thickness_control, self.slice_height_control,
                   self.slice_width_control, self.slice_position_control):
            # the arrows apply at once; typed values when Return is pressed or the field is left
            sb.object().setKeyboardTracking(False)
            sb.object().valueChanged.connect(self.set_parameter)
        self.level_par_type.object().currentIndexChanged.connect(self.change_surface_par_type)
        self.button_set_to_uc_dim.clicked.connect(self.set_slice_dim_to_uc)
        self.draw_uc_control.stateChanged.connect(self.update_view)
        for c in (self.miller_h_control, self.miller_k_control, self.miller_l_control):
            c.object().valueChanged.connect(self.change_orientation)
        for cb in (self.gaussian_noise_activate, self.gaussian_blur_activate, self.grains_activate):
            cb.stateChanged.connect(self.update_view)
        for sb in (self.gaussian_noise_magnitude, self.gaussian_blur_kernelsize, self.grains_gnumber_c,
                   self.grains_gnumber_s, self.grains_gsize_c, self.grains_gsize_s, self.grains_magnitude,
                   self.grains_mix, self.grains_kernelsize):
            sb.object().editingFinished.connect(self.update_view)
        self.button_render.clicked.connect(self.compute_projection)
        self.button_save.clicked.connect(lambda: self.save_image_to_file())
        self.button_save_both.clicked.connect(lambda: self.save_image_and_parameters())
        self.button_measure_vol.clicked.connect(self.measure_vol)
        self.button_measure_area.clicked.connect(self.measure_area)
        self.button_measure_percthres.clicked.connect(self.measure_percolation)
        self.button_read_pars.clicked.connect(lambda: self.read_parameters())
        self.button_write_pars.clicked.connect(lambda: self.write_parameters())
        self.layer_stack.changed.connect(self.change_layers)
        self.button_float.clicked.connect(self.toggle_floating)
        self.projection_changed.connect(self.update_view)
        self.parameter_changed.connect(self.update_gui_from_sp)
        self.geometry_changed.connect(self.update_geometry)
        self.updated_membranes.connect(self.read_membranes)
        self.updated_channel_fill.connect(self.update_measurements_structure)
        self.autoupdate_control.stateChanged.connect(self.change_autoupdate)
        self.invert_control.object().stateChanged.connect(self.update_view)
        self.image_scaling_control.object().currentIndexChanged.connect(self.update_view)
        self.engine_control.object().currentIndexChanged.connect(self.change_engine)
        self.mode_control.object().currentIndexChanged.connect(self.request_compute_projection)
        self.compare_control.stateChanged.connect(self.request_compute_projection)
        self.w_proj.busy_changed.connect(lambda b: self.set_state(0, int(b)))
        self.w_meas.busy_changed.connect(lambda b: self.set_state(1, int(b)))
        self.batch_choose_folder.object().clicked.connect(self.set_batch_output)
        self.batch_compute_start.clicked.connect(self.start_batch_computing)
        self.batch_compute_stop.clicked.connect(self.stop_batch_computing)
        self.batch_progress_signal.changed.connect(self.batch_progress.setValue)
        self.choose_path_prefix.clicked.connect(self.choose_export_prefix)
        self.save_grid_control.clicked.connect(self.save_grid)
        self.save_surface_points_control.clicked.connect(self.save_surface_points)
        self.save_network_control.clicked.connect(self.save_network)
        self.save_width_control.clicked.connect(self.save_width_distribution)
        self.save_mrct_control.clicked.connect(self.save_mrct)
        self.save_model_control.clicked.connect(self.save_model)

    def set_up_menus(self) -> None:
        """The macOS menu bar (a window menu bar on other systems), with the standard shortcuts."""
        self.menu_bar = QMenuBar(None)  # parentless: the global menu bar on macOS

        def act(menu, text, slot, shortcut=None, role=None, checkable=False):
            a = QAction(text, self)
            if shortcut is not None:
                a.setShortcut(QKeySequence(shortcut))
            if role is not None:
                a.setMenuRole(role)
            a.setCheckable(checkable)
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        std = QKeySequence.StandardKey
        file = self.menu_bar.addMenu("File")
        act(file, "Open Parameters…", lambda: self.read_parameters(), std.Open)
        file.addSeparator()
        act(file, "Save Image…", lambda: self.save_image_to_file(), std.Save)
        act(file, "Save Image + Parameters…", lambda: self.save_image_and_parameters(), "Ctrl+Shift+S")
        act(file, "Save Parameters…", lambda: self.write_parameters(), "Ctrl+Alt+S")
        act(file, "Export 3D Model…", lambda: self.save_model(), "Ctrl+E")
        file.addSeparator()
        act(file, "Close Window", self.close, std.Close)
        view = self.menu_bar.addMenu("Projection")
        act(view, "Compute Projection", self.compute_projection, "Ctrl+R")
        self.act_autoupdate = act(view, "Update Automatically", lambda on: self.autoupdate_control.setChecked(on),
                                  checkable=True)
        self.autoupdate_control.toggled.connect(self.act_autoupdate.setChecked)
        self.act_draw_uc = act(view, "Draw Unit Cell", lambda on: self.draw_uc_control.setChecked(on), checkable=True)
        self.draw_uc_control.toggled.connect(self.act_draw_uc.setChecked)
        view.addSeparator()
        act(view, "Set Slice to Unit Cell", self.set_slice_dim_to_uc)
        window = self.menu_bar.addMenu("Window")
        self.act_float = act(window, "Float Projection in Own Window", lambda _on: self.toggle_floating(),
                             "Ctrl+Shift+F", checkable=True)
        blend = window.addMenu("Projection Blend Mode")
        self.act_blend = {m: act(blend, m, lambda _on, m=m: self.set_float_mode(m), checkable=True)
                          for m in BLEND_MODES}
        self.act_click_through = act(window, "Click Through Projection Window", self.set_float_click_through,
                                     "Ctrl+Shift+T", checkable=True)
        self._sync_float_actions()
        help_ = self.menu_bar.addMenu("Help")
        act(help_, "About SPIRE", self.show_about, role=QAction.MenuRole.AboutRole)
        act(help_, "Licenses", lambda: self.controls.setCurrentWidget(self.license_widget))

    def show_about(self) -> None:
        if self.interactive:
            QMessageBox.about(self, "About SPIRE", self.about_us.text())
        else:
            self.controls.setCurrentWidget(self.about_widget)

    # ---------------------------------------------------------------- model (sp_qt)
    def output_message(self, msg: str, type_: int = 1) -> None:
        if type_ == 0:
            self.status_bar_status_p.setText(f"Projection\n\n{msg}")
        elif type_ == 1:
            self.status_bar.showMessage(msg)
        elif type_ == 3:
            self.status_bar_status_m.setText(f"Measurement\n\n{msg}")

    def update_geometry(self) -> None:
        """``update_geometry_``: report invalid parameters; keep the last valid geometry for the display."""
        try:
            self.geometry_ = derive(self.p)
        except InvalidParameter as e:
            self.output_message(str(e))
            self.geometry_ = derive(self.p, check_n_points_y=False)

    def _changed(self, geometry: bool = True) -> None:
        if geometry:
            self.geometry_changed.emit()
        self.parameter_changed.emit()

    def _try(self, fn, *args) -> None:
        try:
            fn(*args)
        except InvalidParameter as e:
            self.output_message(str(e))

    def change_surface_type(self, ind: int) -> None:
        vol = self.p.channel_vol_prop
        self.p.set_type(ind)
        self.p.set_channel_vol_prop(vol)
        self._changed()

    def change_z_points(self, val: int) -> None:
        self._try(self.p.set_n_points_z, val)
        self._changed()

    def change_xy_points(self, val: int) -> None:
        self._try(self.p.set_n_points_x, val)
        self._changed()

    def change_uc_scale_ab(self, ab: float) -> None:
        self.p.set_uc_scale_ab(ab)
        if self.p.type not in HEXAGONAL:
            self.p.set_uc_scale_c(ab)
        self._changed()

    def change_uc_scale_c(self, c: float) -> None:
        if self.p.type in HEXAGONAL:
            self.p.set_uc_scale_c(c)
            self._changed()

    def change_vol_prop(self, val: float) -> None:
        self.p.set_channel_vol_prop(val)
        self._changed(False)

    def change_lvl_set(self, val: float) -> None:
        self.p.set_surface_level(val)
        self._changed(False)

    def change_hkl(self, h: int, k: int, l: int) -> None:
        if (h, k, l) != (0, 0, 0):
            self.p.set_hkl(h, k, l)
            self._changed()
        else:
            self.output_message("At least one parameter of hkl must be non-zero", 1)
            self.parameter_changed.emit()

    def set_slice_dim_to_uc(self) -> None:
        self._try(self.p.set_slice_to_uc, 0.1)
        self._changed()

    def change_membranes(self, val: list[float]) -> None:
        self.p.set_membranes(val)
        self.updated_membranes.emit()

    def change_channel_color(self, id_: int, val: int) -> None:
        self.p.channel_filled[id_ - 1] = int(val)
        self.updated_channel_fill.emit()
        self.layer_stack.set_params(self.p.membranes, self.p.channel_filled)

    def change_layers(self, membranes: list[float], filled: list[int]) -> None:
        """From the layer stack: membranes and fills together. Only the cheap second half of the projection
        runs again (the shell and its distances are cached)."""
        self.p.membranes = list(membranes)
        self.p.set_channel_fill(list(filled))
        self.update_measurements_structure()
        self.parameter_changed.emit()

    # ---------------------------------------------------------------- projection
    def engine(self) -> str:
        return self.engine_control.object().currentText()

    def change_engine(self) -> None:
        self.mode_control.object().setEnabled(self.engine() == Engine.CONTINUOUS.value)
        self.request_compute_projection()

    def estimated_memory(self) -> int:
        g = self.geometry_
        return BYTES_PER_VOXEL * g.n_points_x * g.n_points_y * g.n_points_z

    def memory_ok(self) -> bool:
        """Asks before a projection that would need more than half of the computer's memory."""
        need, have = self.estimated_memory(), physical_memory()
        if not have or need <= have // 2:
            return True
        msg = (f"This projection needs about {need / 2**30:.1f} GB of memory; the computer has "
               f"{have / 2**30:.0f} GB. Compute it anyway?")
        if not self.interactive:
            self.output_message(msg.split(";")[0] + " – not computed")
            return False
        box = QMessageBox(QMessageBox.Icon.Warning, "Large projection", msg,
                          QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok, self)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return box.exec() == QMessageBox.StandardButton.Ok

    def compute_projection(self) -> None:
        if not self.memory_ok():
            return
        snap = self.p.copy()
        snap.validate_uc_scaling()
        self.w_proj.submit(_project_job, snap, self.engine(), self.gs, self.mode_control.object().currentText(),
                           self.compare_control.isChecked(), self.shell_cache, on_done=self._projection_done,
                           on_error=self._job_failed)

    def _projection_done(self, res) -> None:
        self.result, self.other = res
        self.projection_changed.emit()

    def _job_failed(self, msg: str, tb: str = "") -> None:
        self.last_error = tb or msg
        self.output_message(msg)

    def request_compute_projection(self, *_) -> None:
        if self.sp_state == 0:
            self.compute_projection()

    def change_autoupdate(self, state: int) -> None:
        if state:
            self.parameter_changed.connect(self.request_compute_projection)
            self.output_message("Actiavted autoupdate")
        else:
            self.parameter_changed.disconnect(self.request_compute_projection)
            self.output_message("Deactiavted autoupdate")

    def displayed_projection(self) -> np.ndarray | None:
        if self.result is None:
            return None
        if self.compare_control.isChecked() and self.other is not None:
            a = self.result.projection.astype(np.float64)
            b = self.other.projection.astype(np.float64)
            if a.shape == b.shape:
                return np.abs(a - b).astype(np.float32)
        return self.result.projection

    def current_image(self) -> np.ndarray | None:
        proj = self.displayed_projection()
        if proj is None:
            return None
        grains = None
        if self.grains_activate.isChecked():
            grains = (self.grains_gsize_c.object().value(), self.grains_gsize_s.object().value(),
                      self.grains_gnumber_c.object().value(), self.grains_gnumber_s.object().value(),
                      self.grains_magnitude.object().value(), self.grains_kernelsize.object().value(),
                      self.grains_mix.object().value())
        return display_image(
            proj, self.image_scaling_control.object().currentText(), self.invert_control.object().isChecked(),
            self.gaussian_blur_kernelsize.object().value() if self.gaussian_blur_activate.isChecked() else None,
            grains, self.gaussian_noise_magnitude.object().value() if self.gaussian_noise_activate.isChecked()
            else None)

    def update_view(self, *_) -> None:
        img = self.current_image()
        if img is None:
            return
        self.img_pix = QPixmap.fromImage(to_qimage(img))
        if self.draw_uc_control.isChecked() and self.result is not None:
            draw_unitcell(self.img_pix, self.result.params, self.result.geometry, self.gs)
        self._show_pixmap()

    def _show_pixmap(self) -> None:
        if self.floating is not None:
            self.floating.set_pixmap(self.img_pix)
            return
        w, h = self.draw_area.width(), self.draw_area.height()
        self.draw_area.setPixmap(self.img_pix.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio))

    # ---------------------------------------------------------------- floating projection window
    def toggle_floating(self) -> None:
        if self.floating is None:
            self.float_projection()
        else:
            self.floating.close()  # its closed signal brings the image back

    def float_projection(self) -> FloatingProjection:
        """Moves the projection into its own frameless window (see :mod:`spire.gui.floating`)."""
        if self.floating is None:
            f = FloatingProjection(self)
            f.closed.connect(self.return_projection)
            f.geometry_text_changed.connect(self.float_info.setText)
            f.set_pixmap(self.img_pix)
            f.place_initially(self.img_pix.size(), self.frameGeometry())
            self.floating = f
            self.draw_area.clear()
            self.draw_area.setText("The projection is in its own window.\n\nDrag it to move, drag its edges to "
                                   "resize, hover it for blending and opacity, right-click for more.")
            self.button_float.setText("Return to This Window")
            self._sync_float_actions()
            f.show()
            f.raise_()
        return self.floating

    def return_projection(self) -> None:
        f, self.floating = self.floating, None
        if f is not None:
            f.hide()
            f.deleteLater()
        self.button_float.setText("Float in Own Window")
        self.float_info.setText("")
        self.draw_area.setText("")
        self._sync_float_actions()
        self._show_pixmap()

    def set_float_mode(self, mode: str) -> None:
        self.float_projection().set_mode(mode)
        self._sync_float_actions()

    def set_float_click_through(self, on: bool) -> None:
        if self.floating is not None:
            self.floating.set_click_through(on)
        self._sync_float_actions()

    def _sync_float_actions(self) -> None:
        if not hasattr(self, "act_float"):
            return
        f = self.floating
        for a, on in ((self.act_float, f is not None), (self.act_click_through, bool(f and f.click_through()))):
            with QSignalBlocker(a):
                a.setChecked(on)
        self.act_click_through.setEnabled(f is not None)
        for mode, a in self.act_blend.items():
            with QSignalBlocker(a):
                a.setChecked(f is not None and f.mode == mode)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._show_pixmap()

    # ---------------------------------------------------------------- controls from parameters
    def update_gui_from_sp(self) -> None:
        widgets = [self.channel_prop_control.object(), self.surface_type_control.object(),
                   self.uc_size_control_a.object(), self.uc_size_control_c.object(), self.z_points_control.object(),
                   self.x_points_control.object(), self.slice_thickness_control.object(),
                   self.slice_height_control.object(), self.slice_width_control.object(),
                   self.slice_position_control.object(), self.miller_h_control.object(),
                   self.miller_k_control.object(), self.miller_l_control.object()]
        blockers = [QSignalBlocker(w) for w in widgets]
        p = self.p
        if self.level_par_type.object().currentIndex() == 0:
            self.channel_prop_control.object().setValue(p.channel_vol_prop)
        else:
            self.channel_prop_control.object().setValue(p.surface_level)
        self.surface_type_control.object().setCurrentIndex(p.type)
        self.uc_size_control_a.object().setValue(p.uc_scale_ab)
        self.uc_size_control_c.object().setValue(p.uc_scale_c)
        self.uc_size_control_c.object().setEnabled(p.type in HEXAGONAL)
        self.z_points_control.object().setValue(p.n_points_z)
        self.x_points_control.object().setValue(p.n_points_x)
        self.slice_thickness_control.object().setValue(p.L[2])
        self.slice_height_control.object().setValue(p.L[1])
        self.slice_width_control.object().setValue(p.L[0])
        self.slice_position_control.object().setValue(p.slice_position)
        self.miller_h_control.object().setValue(p.h)
        self.miller_k_control.object().setValue(p.k)
        self.miller_l_control.object().setValue(p.l)
        del blockers
        self.update_stats()
        self.orientation_visualisation.load(QByteArray(section_visualization(p, self.gs).encode()))

    def update_stats(self) -> None:
        g = self.geometry_
        uc = g.uc_dim_in_orientation
        d = ostream_double
        gs = self.gs
        self.status_bar_uco.setText(
            "UC in orientation<br/>"
            f"<font color=\"{gs.g_color_b1}\">v:  {d(uc[0])}</font><br/>"
            f"<font color=\"{gs.g_color_b2}\">w:  {d(uc[1])}</font><br/>"
            f"<font color=\"{gs.g_color_n}\">n:  {d(uc[2])}</font><br/>")
        self.status_bar_pixs.setText(
            "Resolution (pixel size)\n"
            f"X: {g.n_points_x:>5} ({d(g.dx, 2)})\n"
            f"Y: {g.n_points_y:>5} ({d(g.dy, 2)})\n"
            f"Z: {g.n_points_z:>5} ({d(g.dz, 2)})\n")
        a = g.cell.a
        self.status_bar_uc.setText(f"Unitcell [001]\nX: {d(a[0])}\nY: {d(a[1])}\nZ: {d(a[2])}\n")
        self.status_bar_or.setText(f"Orientation     \nPhi={d(g.phi):>5}\nTheta={d(g.theta):>5}\n")

    def set_state(self, what: int, state: int) -> None:
        if what == 0:
            text, display = "Projection\n\n", self.status_bar_status_p
            self.sp_state = state
        else:
            text, display = "Measurement:\n\n", self.status_bar_status_m
            self.sp_stat_state = state
        dot, word = ("#34c759", "Ready") if state == 0 else ("#ff9f0a", "Busy")  # macOS system green / orange
        display.setTextFormat(Qt.TextFormat.PlainText)
        display.setText(text + word)
        display.setToolTip(text.strip() + " " + word.lower())
        display.setStyleSheet(f"QLabel {{ border-left: 4px solid {dot}; padding-left: 6px; }}")

    def set_parameter(self) -> None:
        s = self.sender()
        dispatch = {
            self.uc_size_control_a.object(): self.change_uc_scale_ab,
            self.uc_size_control_c.object(): self.change_uc_scale_c,
            self.z_points_control.object(): self.change_z_points,
            self.x_points_control.object(): self.change_xy_points,
            self.slice_thickness_control.object(): lambda v: self._slice(self.p.set_slice_thickness, v),
            self.slice_height_control.object(): lambda v: self._slice(self.p.set_slice_height, v),
            self.slice_width_control.object(): lambda v: self._slice(self.p.set_slice_width, v),
            self.slice_position_control.object(): lambda v: self._slice(self.p.set_slice_position, v),
        }
        if s is self.channel_prop_control.object():
            v = s.value()
            if self.level_par_type.object().currentIndex() == 0:
                self.change_vol_prop(v)
            else:
                self.change_lvl_set(v)
        elif s in dispatch:
            dispatch[s](s.value())  # type: ignore[attr-defined]

    def _slice(self, setter, v: float) -> None:
        self._try(setter, v)
        self._changed()

    def change_orientation(self, _val: int = 0) -> None:
        self.change_hkl(self.miller_h_control.object().value(), self.miller_k_control.object().value(),
                        self.miller_l_control.object().value())

    def change_surface_par_type(self, index: int) -> None:
        sb = self.channel_prop_control.object()
        if index == 0:
            sb.setRange(0, 1)
            sb.setValue(self.p.channel_vol_prop)
        elif index == 1:
            sb.setRange(-10, 10)
            sb.setValue(self.p.surface_level)
        self.update_batch_parameters_gui()

    # ---------------------------------------------------------------- membranes, fills
    def read_membranes(self) -> None:
        self.layer_stack.set_params(self.p.membranes, self.p.channel_filled)

    # ---------------------------------------------------------------- measurements
    def update_measurements_structure(self) -> None:
        filled = self.p.channel_filled
        nr = 1 + sum(1 for i in range(1, len(filled)) if filled[i - 1] != filled[i])
        for display in (self.measurements_slice.object(), self.measurements_uc.object()):
            display.setRowCount(0)
            labels = []
            for ii in range(nr):
                display.insertRow(ii)
                if ii % 2 == 0:
                    labels.append("Channel " + self.qloc.toString((ii + 2) // 2))
                else:
                    labels.append("Membrane " + self.qloc.toString((ii + 1) // 2))
            for r in range(display.rowCount()):
                for c in range(display.columnCount()):
                    item = QTableWidgetItem()
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    display.setItem(r, c, item)
            display.setVerticalHeaderLabels(labels)

    def _measurement_buttons(self, on: bool) -> None:
        for b in (self.button_measure_vol, self.button_measure_area, self.button_measure_percthres):
            b.setEnabled(on)

    def _measure(self, what: str) -> None:
        self._measurement_buttons(False)
        unit_cell = self.measurement_object.currentIndex() == 0
        target = 0 if unit_cell else 1
        snap = self.p.copy()
        snap.validate_uc_scaling()
        self.output_message("Computing " + {"volume": "Volumes", "area": "Areas", "percolation": "Percolation",
                                            "network": "Networks"}[what], 1)
        self.w_meas.submit(_measure_job, snap, what, self.engine(), self.gs, unit_cell,
                           on_done=lambda r: self.update_measurements_values(r, target),
                           on_error=self._measurement_failed)

    def _measurement_failed(self, msg: str, tb: str = "") -> None:
        self._job_failed(msg, tb)
        self._measurement_buttons(True)

    def measure_vol(self) -> None:
        self._measure("volume")

    def measure_area(self) -> None:
        if self.engine() == Engine.EXACT.value and self.interactive and not _have_cgal():
            QMessageBox.warning(self, "Area mesaurement",
                                "You are not using CGAL to compute membrane surface area. Please note that the "
                                "implementation used instead is only a crude approximation and may vary "
                                "significantly from the real values!")
        self._measure("area")

    def measure_percolation(self) -> None:
        self._measure("percolation")

    def update_measurements_values(self, res, target: int) -> None:
        what, m, g = res
        if target == 0:
            display, pore = self.measurements_uc.object(), self.measurements_pixinfo_uc
        else:
            display, pore = self.measurements_slice.object(), self.measurements_pixinfo_slice
        loc = self.qloc

        def put(r: int, c: int, v: float) -> None:
            if r < display.rowCount():
                item = display.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    display.setItem(r, c, item)
                item.setText(loc.toString(float(v)))

        info = f"({ostream_double(g.dx, 3)},{ostream_double(g.dy, 3)},{ostream_double(g.dz, 3)})"
        if what == "volume":
            for ii, v in enumerate(m.volumes):
                put(ii, 0, v)
            pore[1].setText(info)
        elif what == "area":
            for ii, v in enumerate(m.surface_area):
                put(ii * 2 + 1, 1, v)
            pore[2].setText(info)
        elif what == "percolation":
            for ii, (t, r) in enumerate(zip(m.percolation_thresholds, m.max_pore_radius, strict=False)):
                put(2 * ii, 2, t)
                put(2 * ii, 3, 2 * r)
            pore[3].setText(info)
        self.output_message("Measurement Done")
        self._measurement_buttons(True)

    # ---------------------------------------------------------------- files
    def _start_dir(self, name: str = "") -> str:
        last = str(self.settings.value("last_dir", "", str) or "")
        base = last if last and Path(last).is_dir() else QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation)
        return str(Path(base) / name) if name else base

    def _remember(self, filename: str) -> None:
        if filename:
            self.settings.setValue("last_dir", str(Path(filename).parent))

    def _ask_save(self, title: str, flt: str = "", name: str = "") -> str:
        """The native save panel (confirms overwriting); remembers the folder."""
        if not self.interactive:
            return ""
        fn, _ = QFileDialog.getSaveFileName(self, title, self._start_dir(name), flt)
        self._remember(fn)
        return fn

    def _ask_open(self, title: str, flt: str = "") -> str:
        if not self.interactive:
            return ""
        fn, _ = QFileDialog.getOpenFileName(self, title, self._start_dir(), flt)
        self._remember(fn)
        return fn

    def save_image_and_parameters(self, filename: str | None = None) -> list[str]:
        """Writes NAME.png (as Save Image) and NAME.txt (the parameter file) from one save panel."""
        if filename is None:
            filename = self._ask_save("Save Image and Parameters", "PNG image (*.png)", "projection.png")
            if not filename:
                return []
        stem = str(Path(filename).with_suffix("")) if filename.lower().endswith(".png") else filename
        png, txt = stem + ".png", stem + ".txt"
        self.save_image_to_file(png)
        self.write_parameters(txt)
        self.output_message(f"Saved {Path(png).name} and {Path(txt).name}")
        return [png, txt]

    def save_image_to_file(self, filename: str | None = None) -> None:
        if filename is None:
            filename = self._ask_save("Save Image", "PNG image (*.png)", "projection.png")
            if not filename:
                return
        if not filename.lower().endswith(".png"):
            filename += ".png"
        if self.render_pars_to_img_control.isChecked() and self.result is not None:
            from ..core.image import get_image

            inv = self.invert_control.object().isChecked()
            img = get_image(self.result.projection, inv, self.image_scaling_control.object().currentText())
            if self.draw_uc_control.isChecked():
                from .render import from_qimage

                q = to_qimage(img)
                draw_unitcell(q, self.result.params, self.result.geometry, self.gs)
                img = from_qimage(q)
            save_png_legend(img, self.result.params, "#ffffff" if inv else "#000000", "#000000" if inv else "#ffffff",
                            filename)
        else:
            self.img_pix.save(filename)

    def write_parameters(self, filename: str | None = None) -> None:
        from ..core.paramfile import write_parameters

        filename = filename or self._ask_save("Save Parameters", "SPIRE parameters (*.txt);;All files (*)",
                                              "parameters.txt")
        if filename:
            write_parameters(self.p, filename)

    def read_parameters(self, filename: str | None = None) -> None:
        from ..core.paramfile import read_parameters

        if filename is None:
            if not self.interactive:
                return
            filename = self._ask_open("Open Parameters", "SPIRE parameters (*.txt);;All files (*)")
        if not filename:
            return
        try:
            self.p = read_parameters(filename, self.p.copy())
        except (OSError, ValueError) as e:
            self.output_message(f"Could not read {filename}: {e}")
            return
        self.shell_cache.clear()
        self.geometry_changed.emit()
        self.parameter_changed.emit()
        self.updated_membranes.emit()
        self.update_measurements_structure()

    def choose_export_prefix(self) -> None:
        self.path_prefix_control.object().setText(self._ask_save("Choose Location and Prefix", "", "structure"))

    def get_prefix(self) -> str:
        return self.path_prefix_control.object().text() or "structure"

    def _export(self, fn, *args, done: str) -> None:
        snap = self.p.copy()
        snap.validate_uc_scaling()
        self.output_message("Exporting…", 1)
        self.w_export.submit(fn, snap, self.gs, *args, on_done=lambda files: self.output_message(done, 1),
                             on_error=self._job_failed)

    def save_grid(self) -> None:
        self._export(_export_job, "grid", self.get_prefix(), done="Saved grid!")

    def save_surface_points(self) -> None:
        self._export(_export_job, "surface-points", self.get_prefix(), done="Saved membrane!")

    def save_network(self) -> None:
        self._export(_export_job, "network", self.get_prefix(), done="Saved network!")

    def save_width_distribution(self) -> None:
        self._export(_export_job, "width-dist", self.get_prefix(), done="Saved width distribution!")

    def save_mrct(self) -> None:
        self._export(_export_job, "mrct", self.get_prefix(), done="Saved max-radius-covering transform!")

    def save_model(self, filename: str | None = None) -> None:
        filename = filename or self._ask_save("Save 3D Model", "Meshes (*.stl *.obj *.ply *.glb *.off)", "model.stl")
        if not filename:
            return
        if Path(filename).suffix == "":
            filename += ".stl"
        voxel = self.model_voxel.object().value() or None
        self._export(_mesh_job, filename, voxel, self.model_smooth.object().value(), self.model_keep.object().value(),
                     self.model_min_piece.object().value(), self.model_surface.isChecked(),
                     done=f"Saved {filename}")

    # ---------------------------------------------------------------- batch
    def set_batch_output(self) -> None:
        self.batch_output_name.object().setText(self._ask_save("Batch Output Folder and Prefix", "", "projection"))

    @staticmethod
    def check_batch_string_consistency(inp: str) -> bool:
        return bool(CSL.match(inp)) or bool(RANGE.match(inp))

    @staticmethod
    def check_struct_type_string_consistency(inp: str) -> list[float]:
        out = []
        for part in inp.split(","):
            if part not in SURFACE_CHOICES:
                return []
            out.append(float(SURFACE_CHOICES.index(part)))
        return out

    def start_batch_computing(self) -> None:
        from .. import batch as B

        all_valid = True
        types: list[float] = []
        for lab in self.batch_values:
            ed = lab.object()
            ed.setStyleSheet("QLineEdit { background: rgb(255, 255, 255); }")
            if lab.label().text() == PARAMETER_NAMES_HR[0]:
                types = self.check_struct_type_string_consistency(ed.text())
                if ed.text() != "" and not types:
                    all_valid = False
                    ed.setStyleSheet("QLineEdit { background: rgb(255, 0, 0); }")
            elif not self.check_batch_string_consistency(ed.text()):
                all_valid = False
                ed.setStyleSheet("QLineEdit { background: rgb(255, 0, 0); }")
        if not all_valid:
            if self.interactive:
                QMessageBox.critical(self, "Invalid parameters", "Some parameter inputs are invalid\n"
                                     "Please provide a comma separated list or a range!")
            else:
                self.output_message("Some parameter inputs are invalid")
            return
        snap = self.p.copy()
        bc = B.BatchCreation(snap, self.seed)
        try:
            for lab in self.batch_values:
                text = lab.object().text()
                if text == "":
                    continue
                name = PARAMETER_NAMES[PARAMETER_NAMES_HR.index(lab.label().text())]
                if name == PARAMETER_NAMES[0]:
                    bc.add_parameter(name, types)
                else:
                    bc.add_parameter(name, text)
        except ValueError as e:
            self.output_message(str(e))
            return
        self.batch_compute_start.setEnabled(False)
        prefix = self.batch_output_name.object().text() or "./projection"
        inv = self.invert_control.object().isChecked()
        render = None
        if self.batch_render_parameters.isChecked():
            params = [] if self.batch_render_all_parameters.isChecked() else list(bc.parameters)

            def render(p, img, fn, params=params):
                save_png_legend(img, p, "#ffffff" if inv else "#000000", "#000000" if inv else "#ffffff", fn, params)

        cb = B.GuiCallback(prefix, inv, self.image_scaling_control.object().currentText(), self.engine(), self.gs,
                           render=render, progress=self.batch_progress_signal.changed.emit)
        self.batch_callback = cb
        self.batch_progress.setMaximum(bc.total_combinations())
        self.batch_progress.setValue(0)

        def run() -> int:
            cb.init()
            try:
                return bc.do_loop(cb)
            finally:
                cb.finalize()

        self.w_batch.submit(run, on_done=lambda n: self.finalize_batch_loop(n), on_error=self._batch_failed)

    def stop_batch_computing(self) -> None:
        self.batch_progress.setValue(0)
        if self.batch_callback is not None:
            self.batch_callback.keep_going = False

    def finalize_batch_loop(self, n: int | None = None) -> None:
        self.batch_progress.setMaximum(1)
        self.batch_progress.setValue(1)
        self.batch_compute_start.setEnabled(True)
        if n is not None:
            self.output_message(f"Batch done: {n} projections")

    def _batch_failed(self, msg: str, tb: str = "") -> None:
        self._job_failed(msg, tb)
        self.batch_compute_start.setEnabled(True)

    # ---------------------------------------------------------------- close
    def shutdown(self) -> None:
        if self.floating is not None:
            self.floating.closed.disconnect(self.return_projection)
            self.floating.close()
            self.floating = None
        if self.batch_callback is not None:
            self.batch_callback.keep_going = False
        for w in (self.w_proj, self.w_meas, self.w_batch, self.w_export):
            w.stop()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.shutdown()
        super().closeEvent(event)


def _export_job(p: Params, gs: GlobalSettings, what: str, prefix: str) -> list[Path]:
    from .. import measure as M
    from ..api import project
    from ..engines.exact import pipeline
    from ..measure import export as E

    if what in ("grid", "surface-points"):
        res = project(p, Engine.EXACT, gs)
        return [E.save_grid(res, prefix)] if what == "grid" else E.save_surface_points(res, prefix)
    if what in ("network", "width-dist"):
        net = M.update_measurements(p, "network", gs).network
        assert net is not None
        if what == "network":
            return E.save_network(net, prefix)
        fn = Path(f"{prefix}_width_distribution.dat")
        fn.write_text(E.format_width_distribution(net))
        return [fn]
    res = project(p, Engine.EXACT, gs)
    assert res.grid is not None
    g = res.geometry
    mrct = M.max_radius_covering(pipeline.edt(res.grid, g, True), g.shape, (g.dx, g.dy, g.dz))
    fn = Path(f"{prefix}_max_rad_transform.dat")
    fn.write_text(E.format_max_rad_transform(mrct))
    return [fn]


def _mesh_job(p: Params, gs: GlobalSettings, filename: str, voxel: float | None, smooth: int, keep: float,
              min_piece: float, surface: bool) -> list[Path]:
    from ..engines.continuous import mesh as MS

    if surface:
        r = MS.build_surface(p, voxel)
        m, _ = MS.finish_surface(r, p, keep=keep, min_piece=min_piece, smooth=smooth)
    else:
        r = MS.build_mesh(p, voxel)
        m, _ = MS.finish_mesh(r, keep=keep, min_piece=min_piece, smooth=smooth)
    return [MS.export_mesh(m, filename)]


__all__ = ["MainWindow", "display_image"]
