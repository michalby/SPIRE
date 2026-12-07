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
from PySide6.QtCore import QByteArray, QEvent, QLocale, QSignalBlocker, QSize, QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPalette, QPixmap
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QToolBar,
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
from .icons import symbol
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
INVALID_FIELD = "QLineEdit { border: 2px solid #ff3b30; border-radius: 4px; }"  # macOS system red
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
class MainWindow(QMainWindow):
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
        icon = RESOURCES / "icon.png"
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
        if self.interactive and self.settings.value("autoupdate", True, bool):
            self.autoupdate_control.setChecked(True)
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
        self.about_widget = QWidget()  # shown from the Help menu
        self.license_widget = QWidget()
        for w, name in ((self.parameters_widget, "Parameters"), (self.measurement_widget, "Measure"),
                        (self.batch_widget, "Batch"), (self.pp_widget, "Effects"), (self.save_widget, "Export")):
            self.controls.addTab(w, name)

        # measurements
        header = ["Volume", "Area", "Perc. threshold", "Max. pore dia."]
        self.measurements_slice = Labeled("vl", "Whole Slice", QTableWidget(0, 4),
                                          self.measurement_widget)
        self.measurements_uc = Labeled("vl", "Primitive Unit Cell, (001) Orientation",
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
        self.measurements_pixinfo_slice[0].setText("Voxel size (dx, dy, dz):")
        self.measurements_pixinfo_uc[0].setText("Voxel size (dx, dy, dz):")

        # export
        self.choose_path_prefix = QPushButton("Choose…", self.save_widget)
        self.save_grid_control = QPushButton("Voxel Grid", self.save_widget)
        self.save_surface_points_control = QPushButton("Membrane Points", self.save_widget)
        self.path_prefix_control = Labeled("vl", "Location and prefix", QLineEdit(), self.save_widget)
        self.save_network_control = QPushButton("Channel Network", self.save_widget)
        self.save_width_control = QPushButton("Channel Width Distribution", self.save_widget)
        self.save_mrct_control = QPushButton("Max-Radius-Covering Transform", self.save_widget)
        self.save_model_control = QPushButton("Save 3D Model…", self.save_widget)
        self.model_voxel = Labeled("hl", "Voxel size (0 = auto)", _dspin(0.0, 1.0, 0.005, 4), self.save_widget)
        self.model_smooth = Labeled("hl", "Smoothing iterations", _spin(0, 200, 0), self.save_widget)
        self.model_keep = Labeled("hl", "Keep triangles", _dspin(0.01, 1.0, 0.05, 2), self.save_widget)
        self.model_keep.object().setValue(1.0)
        self.model_min_piece = Labeled("hl", "Drop pieces below", _dspin(0.0, 0.5, 0.001, 3),
                                       self.save_widget)
        self.model_surface = QCheckBox("Surface only (an open sheet, not the solid)", self.save_widget)

        # parameters: buttons
        self.button_save = QPushButton("Save Image…", self.parameters_widget)
        self.button_save_both = QPushButton("Save Image + Parameters…", self.parameters_widget)
        self.button_render = QPushButton("Compute Projection", self.parameters_widget)
        self.button_read_pars = QPushButton("Open Parameters…", self.parameters_widget)
        self.button_write_pars = QPushButton("Save Parameters…", self.parameters_widget)
        self.button_measure_vol = QPushButton("Volume", self.measurement_widget)
        self.button_measure_area = QPushButton("Area", self.measurement_widget)
        self.button_measure_percthres = QPushButton("Percolation", self.measurement_widget)
        self.measurement_object = QComboBox(self.measurement_widget)
        self.measurement_object.insertItem(0, "Unit Cell")
        self.measurement_object.insertItem(1, "Whole Slice")

        # structure
        self.uc_size_control_a = Labeled("vl", "Unit Cell Scale Factor (xy)", _dspin(0.001, 10000.0, 1.0, 3),
                                         self.parameters_widget)
        self.uc_size_control_c = Labeled("vl", "Unit Cell Scale Factor (z)", _dspin(0.001, 10000.0, 1.0, 3),
                                         self.parameters_widget)
        self.channel_prop_control = Labeled("vl", "", _dspin(0.0, 1.0, 0.01, 3), self.parameters_widget)
        self.level_par_type = Labeled("vl", "Surface control parameter", QComboBox(), self.parameters_widget)
        self.level_par_type.object().insertItem(0, PARAMETER_NAMES_HR[4])
        self.level_par_type.object().insertItem(1, PARAMETER_NAMES_HR[3])
        self.surface_type_control = Labeled("vl", "Surface type", QComboBox(), self.parameters_widget)
        for i, name in enumerate(SURFACE_CHOICES):
            self.surface_type_control.object().insertItem(i, name)
        self.draw_area = QLabel(self)
        self.draw_area.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter)
        self.draw_area.setMinimumSize(320, 320)
        self.draw_area.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        self.draw_area.setWordWrap(True)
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
        self.button_set_to_uc_dim = QPushButton("Set to Unit Cell", self.parameters_widget)
        self.draw_uc_control = QCheckBox(self.parameters_widget)
        self.draw_uc_control.setText("Draw unit cell on the image")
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
        self.invert_control.object().setText("Invert")
        self.invert_control.object().setCheckState(Qt.CheckState.Checked)
        self.autoupdate_control = QCheckBox(self.parameters_widget)
        self.autoupdate_control.setText("Update automatically")
        self.render_pars_to_img_control = QCheckBox(self.parameters_widget)
        self.render_pars_to_img_control.setText("Print parameters on saved images")
        # new: engine
        self.engine_control = Labeled("vl", "Engine", QComboBox(), self.parameters_widget)
        self.engine_control.object().addItems([e.value for e in Engine])
        self.mode_control = Labeled("vl", "Continuous mode", QComboBox(), self.parameters_widget)
        self.mode_control.object().addItems(["count", "supersample", "ray"])
        self.mode_control.object().setEnabled(False)
        self.compare_control = QCheckBox("Show difference between the engines", self.parameters_widget)

        # batch
        self.batch_instructions = QLabel(
            "Makes a projection for every combination of the values below. Empty fields use the current "
            "parameters. Give a comma-separated list (1,2,3) or a range start:end:step.\n\n"
            "Images are saved as PREFIX_NUMBER.png, with a summary in PREFIX_summary.txt.", self.batch_widget)
        self.batch_instructions.setWordWrap(True)
        self.batch_compute_start = QPushButton("Start Batch", self.batch_widget)
        self.batch_compute_stop = QPushButton("Stop", self.batch_widget)
        self.batch_render_parameters = QCheckBox(self.batch_widget)
        self.batch_render_parameters.setText("Print parameters on images")
        self.batch_render_all_parameters = QCheckBox(self.batch_widget)
        self.batch_render_all_parameters.setText("All parameters, not only the varied ones")
        self.batch_widget_parameters_layout = self._form(self.batch_scroll_subwidget)
        self._fill_batch_values()
        self.batch_output_name = Labeled("vl", "Output", QLineEdit(), self.batch_widget)
        self.batch_choose_folder = Labeled("vl", "", QPushButton(), self.batch_widget)
        self.batch_choose_folder.object().setText("Choose…")
        self.batch_progress = QProgressBar(self.batch_widget)  # not in the scroll content, which is rebuilt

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
        self.status_bar.setSizeGripEnabled(False)
        self.status_bar_status_m = QLabel(self.status_bar)
        self.status_bar_status_p = QLabel(self.status_bar)
        self.status_bar_or = QLabel(self.status_bar)
        self.status_bar_pixs = QLabel(self.status_bar)
        self.status_bar_uco = QLabel(self.status_bar)
        self.status_bar_uc = QLabel(self.status_bar)
        self.status_bar_uco.setTextFormat(Qt.TextFormat.RichText)
        self.status_bar_uco.setToolTip("Unit cell in the slice orientation: base vectors v, w and the normal n")
        self.float_info = QLabel(self.status_bar)
        for w in (self.status_bar_uc, self.status_bar_or, self.status_bar_pixs, self.status_bar_uco, self.float_info,
                  self.status_bar_status_m, self.status_bar_status_p):
            w.setContentsMargins(8, 0, 8, 0)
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

    # ---------------------------------------------------------------- layout (macOS inspector style)
    @staticmethod
    def _form(parent: QWidget | None = None) -> QFormLayout:
        """Labels trailing-aligned beside their controls, as in macOS inspectors and settings."""
        f = QFormLayout(parent) if parent is not None else QFormLayout()
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        f.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        f.setHorizontalSpacing(8)
        f.setVerticalSpacing(6)
        return f

    @staticmethod
    def _header(text: str) -> QLabel:
        lab = QLabel(text)
        f = lab.font()
        f.setBold(True)
        lab.setFont(f)
        lab.setContentsMargins(0, 12, 0, 2)
        return lab

    @staticmethod
    def _row(form: QFormLayout, labeled: Labeled, text: str | None = None) -> None:
        lbl = labeled.label()
        lbl.setText((text if text is not None else lbl.text().strip()) + ":")
        form.addRow(lbl, labeled.object())

    @staticmethod
    def _hbox(*items, stretch: bool = True) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setSpacing(6)
        for it in items:
            if isinstance(it, str):
                h.addWidget(QLabel(it))
            else:
                h.addWidget(it)
        if stretch:
            h.addStretch(1)
        return h

    @staticmethod
    def _scrolled(content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidget(content)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return area

    def _layout(self) -> None:  # noqa: PLR0915
        # widgets that toolbar actions and menus replace, kept for scripting
        for w in (self.button_render, self.button_save, self.button_save_both, self.button_read_pars,
                  self.button_write_pars, self.autoupdate_control):
            w.hide()
        for lab in (self.channel_prop_control, self.x_points_control, self.z_points_control, self.invert_control,
                    self.batch_choose_folder, self.batch_output_name):
            lab.label().hide()
        for spin in (self.x_points_control, self.z_points_control):
            spin.object().setMinimumWidth(80)

        # ---- Parameters
        page = QWidget()
        pw = QVBoxLayout(page)
        pw.setContentsMargins(14, 4, 14, 14)
        pw.addWidget(self._header("Structure"))
        f = self._form()
        self._row(f, self.surface_type_control, "Surface")
        self._row(f, self.uc_size_control_a, "Cell scale (xy)")
        self._row(f, self.uc_size_control_c, "Cell scale (z)")
        self.level_par_type.label().setText("Control:")
        f.addRow(self.level_par_type.label(), self._hbox(self.level_par_type.object(),
                                                         self.channel_prop_control.object()))
        pw.addLayout(f)

        pw.addWidget(self._header("Slice"))
        top = QHBoxLayout()
        f = self._form()
        self._row(f, self.slice_thickness_control, "Thickness")
        self._row(f, self.slice_height_control, "Height")
        self._row(f, self.slice_width_control, "Width")
        self._row(f, self.slice_position_control, "Position")
        f.addRow("", self.button_set_to_uc_dim)
        top.addLayout(f)
        top.addStretch(1)
        orient = QVBoxLayout()
        hkl = QHBoxLayout()
        hkl.setSpacing(4)
        for c in (self.miller_h_control, self.miller_k_control, self.miller_l_control):
            c.label().setText(c.label().text().strip())
            c.object().setMinimumWidth(52)
            hkl.addWidget(c.label())
            hkl.addWidget(c.object())
        orient.addWidget(QLabel("Orientation (h k l):"))
        orient.addLayout(hkl)
        self.orientation_visualisation.setFixedSize(130, 130)
        orient.addWidget(self.orientation_visualisation, 0, Qt.AlignmentFlag.AlignHCenter)
        top.addLayout(orient)
        pw.addLayout(top)
        pw.addWidget(self.draw_uc_control)

        pw.addWidget(self._header("Membranes and Channels"))
        self.layer_stack.title.hide()  # the section header names it
        self.layer_stack.setToolTip(self.layer_stack.title.toolTip())
        pw.addWidget(self.layer_stack)

        pw.addWidget(self._header("Image"))
        f = self._form()
        f.addRow("Resolution (x × z):", self._hbox(self.x_points_control.object(), "×",
                                                   self.z_points_control.object()))
        self._row(f, self.image_scaling_control, "Scaling")
        f.addRow("", self.invert_control.object())
        f.addRow("", self.render_pars_to_img_control)
        pw.addLayout(f)

        pw.addWidget(self._header("Engine"))
        f = self._form()
        self._row(f, self.engine_control, "Engine")
        self._row(f, self.mode_control, "Continuous mode")
        f.addRow("", self.compare_control)
        pw.addLayout(f)
        pw.addStretch(1)
        self._replace_tab(self.parameters_widget, page)

        # ---- Measure
        mw = QVBoxLayout(self.measurement_widget)
        mw.setContentsMargins(14, 4, 14, 14)
        for labeled, pix in ((self.measurements_uc, self.measurements_pixinfo_uc),
                             (self.measurements_slice, self.measurements_pixinfo_slice)):
            labeled.label().setText(labeled.label().text())
            hfont = labeled.label().font()
            hfont.setBold(True)
            labeled.label().setFont(hfont)
            labeled.label().setContentsMargins(0, 12, 0, 2)
            mw.addWidget(labeled.label())
            t = labeled.object()
            t.setAlternatingRowColors(True)
            t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            mw.addWidget(t)
            row = QHBoxLayout()
            for info in pix:
                row.addWidget(info)
            row.addStretch(1)
            mw.addLayout(row)
        mw.addSpacing(10)
        f = self._form()
        f.addRow("Measure:", self.measurement_object)
        f.addRow("", self._hbox(self.button_measure_vol, self.button_measure_area, self.button_measure_percthres))
        mw.addLayout(f)
        mw.addStretch(1)

        # ---- Batch
        bw = QVBoxLayout(self.batch_widget)
        bw.setContentsMargins(14, 8, 14, 14)
        self.batch_instructions.setAttribute(Qt.WidgetAttribute.WA_MacSmallSize)
        self.batch_instructions.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        bw.addWidget(self.batch_instructions)
        f = self._form()
        self.batch_output_name.object().setPlaceholderText("folder/prefix")
        self.batch_output_name.object().setMinimumWidth(220)
        f.addRow("Output:", self._hbox(self.batch_output_name.object(), self.batch_choose_folder.object(),
                                       stretch=False))
        bw.addLayout(f)
        self.batch_scroll_area.setWidget(self.batch_scroll_subwidget)
        self.batch_scroll_area.setWidgetResizable(True)
        bw.addWidget(self.batch_scroll_area, 1)
        bw.addWidget(self.batch_render_parameters)
        bw.addWidget(self.batch_render_all_parameters)
        bw.addWidget(self.batch_progress)
        bw.addLayout(self._hbox(self.batch_compute_stop, self.batch_compute_start, stretch=False))
        self.batch_compute_start.setDefault(True)

        # ---- Effects (applied to the image, in this order)
        ew = QVBoxLayout(self.pp_widget)
        ew.setContentsMargins(14, 4, 14, 14)
        for act, items in ((self.gaussian_blur_activate, [self.gaussian_blur_kernelsize]),
                           (self.grains_activate, [self.grains_gsize_c, self.grains_gsize_s, self.grains_gnumber_c,
                                                   self.grains_gnumber_s, self.grains_magnitude,
                                                   self.grains_kernelsize, self.grains_mix]),
                           (self.gaussian_noise_activate, [self.gaussian_noise_magnitude])):
            fnt = act.font()
            fnt.setBold(True)
            act.setFont(fnt)
            act.setContentsMargins(0, 12, 0, 2)
            ew.addSpacing(8)
            ew.addWidget(act)
            f = self._form()
            for it in items:
                self._row(f, it)
                it.object().setMinimumWidth(80)
            ew.addLayout(f)
        ew.addStretch(1)

        # ---- Export
        xw = QVBoxLayout(self.save_widget)
        xw.setContentsMargins(14, 4, 14, 14)
        xw.addWidget(self._header("Text Files (exact engine)"))
        f = self._form()
        self.path_prefix_control.object().setMinimumWidth(220)
        self.path_prefix_control.object().setPlaceholderText("structure")
        f.addRow("Location and prefix:", self._hbox(self.path_prefix_control.object(), self.choose_path_prefix,
                                                    stretch=False))
        self.path_prefix_control.label().hide()
        for b in (self.save_grid_control, self.save_surface_points_control, self.save_network_control,
                  self.save_width_control, self.save_mrct_control):
            f.addRow("", b)
        xw.addLayout(f)
        xw.addWidget(self._header("3D Model (continuous engine)"))
        f = self._form()
        for it in (self.model_voxel, self.model_smooth, self.model_keep, self.model_min_piece):
            self._row(f, it)
        f.addRow("", self.model_surface)
        f.addRow("", self.save_model_control)
        xw.addLayout(f)
        xw.addStretch(1)

        # ---- About and licences (Help menu)
        aw = QVBoxLayout(self.about_widget)
        aw.addWidget(self.about_us)
        aw.addSpacing(12)
        aw.addWidget(self.refs_ack)
        lw = QVBoxLayout(self.license_widget)
        lw.addWidget(self.licenses)

        # ---- window: canvas | inspector, status bar
        self.canvas = QWidget()
        cl = QVBoxLayout(self.canvas)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.addWidget(self.draw_area)
        self.canvas.setAutoFillBackground(True)
        self.controls.setMinimumWidth(440)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.canvas)
        split.addWidget(self.controls)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        self.splitter = split
        self.setCentralWidget(split)
        self.setStatusBar(self.status_bar)
        for item in (self.status_bar_uc, self.status_bar_or, self.status_bar_pixs, self.status_bar_uco,
                     self.float_info, self.status_bar_status_m, self.status_bar_status_p):
            item.setAttribute(Qt.WidgetAttribute.WA_MacSmallSize)
        self._apply_canvas_colour()
        self.resize(1320, 860)

    @staticmethod
    def _fit_table(t: QTableWidget) -> None:
        """Tall enough for its rows, no empty area below them."""
        t.resizeRowsToContents()
        rows = sum(t.rowHeight(r) for r in range(t.rowCount()))
        t.setFixedHeight(rows + t.horizontalHeader().sizeHint().height() + 2 * t.frameWidth() + 2)

    def _replace_tab(self, old: QWidget, content: QWidget) -> None:
        """Puts ``content`` (in a scroll area) where ``old`` is; ``old`` stays as the tab's identity."""
        i = self.controls.indexOf(old)
        lay = QVBoxLayout(old)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._scrolled(content))
        self.controls.setCurrentIndex(max(i, 0))

    def _apply_canvas_colour(self) -> None:
        """A neutral backdrop for the image, a step darker than the window, as in Preview."""
        base = self.palette().color(QPalette.ColorRole.Window)
        dark = base.lightness() < 128
        canvas = base.darker(140) if dark else base.darker(108)
        pal = self.canvas.palette()
        pal.setColor(QPalette.ColorRole.Window, canvas)
        self.canvas.setPalette(pal)
        self.draw_area.setForegroundRole(QPalette.ColorRole.PlaceholderText)

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange) and hasattr(
                self, "canvas"):
            self._apply_canvas_colour()
            self._refresh_icons()

    def _fill_batch_values(self) -> None:
        current = self.level_par_type.object().currentText()
        for name in PARAMETER_NAMES_HR:
            if name in (PARAMETER_NAMES_HR[3], PARAMETER_NAMES_HR[4]) and name != current:
                continue
            lab = Labeled("vl", name, QLineEdit(), self.batch_scroll_subwidget)
            lab.object().setPlaceholderText("current value")
            self.batch_values.append(lab)
            self.batch_widget_parameters_layout.addRow(lab.label(), lab.object())

    def update_batch_parameters_gui(self) -> None:
        old = self.batch_scroll_area.takeWidget()
        if old is not None:
            old.deleteLater()
        self.batch_values = []
        self.batch_scroll_subwidget = QWidget()
        self.batch_scroll_subwidget.setMinimumWidth(350)
        self.batch_scroll_subwidget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.batch_widget_parameters_layout = self._form(self.batch_scroll_subwidget)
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
            sb.object().setKeyboardTracking(False)
            sb.object().valueChanged.connect(self.update_view)
        self.button_render.clicked.connect(self.compute_projection)
        self.button_save.clicked.connect(lambda: self.save_image_to_file())
        self.button_save_both.clicked.connect(lambda: self.save_image_and_parameters())
        self.button_measure_vol.clicked.connect(self.measure_vol)
        self.button_measure_area.clicked.connect(self.measure_area)
        self.button_measure_percthres.clicked.connect(self.measure_percolation)
        self.button_read_pars.clicked.connect(lambda: self.read_parameters())
        self.button_write_pars.clicked.connect(lambda: self.write_parameters())
        self.layer_stack.changed.connect(self.change_layers)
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
        self.act_open = act(file, "Open Parameters…", lambda: self.read_parameters(), std.Open)
        file.addSeparator()
        self.act_save = act(file, "Save Image…", lambda: self.save_image_to_file(), std.Save)
        self.act_save_both = act(file, "Save Image + Parameters…", lambda: self.save_image_and_parameters(),
                                 "Ctrl+Shift+S")
        act(file, "Save Parameters…", lambda: self.write_parameters(), "Ctrl+Alt+S")
        self.act_model = act(file, "Export 3D Model…", lambda: self.save_model(), "Ctrl+E")
        file.addSeparator()
        act(file, "Close Window", self.close, std.Close)
        view = self.menu_bar.addMenu("Projection")
        self.act_compute = act(view, "Compute Projection", self.compute_projection, "Ctrl+R")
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
        act(help_, "Licenses", self.show_licenses)
        self.set_up_toolbar()

    def set_up_toolbar(self) -> None:
        """The unified title bar and toolbar of a macOS document window."""
        tb = QToolBar("Toolbar", self)
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        tb.setIconSize(QSize(22, 22))
        self.toolbar = tb
        for a, text in ((self.act_open, "Open"), (self.act_save, "Save Image"),
                        (self.act_save_both, "Image + Params"), (self.act_model, "3D Model"),
                        (self.act_compute, "Compute"), (self.act_autoupdate, "Auto Update"),
                        (self.act_float, "Float")):
            a.setIconText(text)
        tb.addAction(self.act_open)
        tb.addAction(self.act_save)
        tb.addAction(self.act_save_both)
        tb.addAction(self.act_model)
        spacer = QWidget(tb)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        tb.addAction(self.act_compute)
        tb.addAction(self.act_autoupdate)
        tb.addAction(self.act_float)
        self.act_compute.setToolTip("Compute the projection (⌘R)")
        self.act_autoupdate.setToolTip("Recompute the projection whenever a parameter changes")
        self.act_float.setToolTip("Show the projection in its own window, to place over other apps (⇧⌘F)")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self.setUnifiedTitleAndToolBarOnMac(True)
        self._refresh_icons()

    def _refresh_icons(self) -> None:
        if not hasattr(self, "toolbar"):
            return
        c = self.palette().color(QPalette.ColorRole.WindowText)
        for a, name in ((self.act_open, "open"), (self.act_save, "save"), (self.act_save_both, "save-both"),
                        (self.act_model, "model"), (self.act_compute, "compute"), (self.act_autoupdate, "auto"),
                        (self.act_float, "float")):
            a.setIcon(symbol(name, QColor(c)))

    def show_about(self) -> None:
        if self.interactive:
            box = QMessageBox(self)
            box.setWindowTitle("About SPIRE")
            box.setIconPixmap(self.windowIcon().pixmap(96, 96))
            box.setTextFormat(Qt.TextFormat.RichText)
            box.setText(self.about_us.text() + "<br/><br/><small>" + self.refs_ack.text() + "</small>")
            box.exec()

    def show_licenses(self) -> None:
        if not hasattr(self, "licenses_dialog"):
            self.licenses_dialog = QDialog(self)
            self.licenses_dialog.setWindowTitle("Licenses")
            self.license_widget.setParent(self.licenses_dialog)
            QVBoxLayout(self.licenses_dialog).addWidget(self.license_widget)
            self.licenses_dialog.resize(720, 640)
        if self.interactive:
            self.licenses_dialog.show()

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
        if self.interactive:
            self.settings.setValue("autoupdate", bool(state))
        if state:
            self.parameter_changed.connect(self.request_compute_projection)
            self.output_message("Updates automatically")
        else:
            self.parameter_changed.disconnect(self.request_compute_projection)
            self.output_message("Automatic updates off")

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
            self._sync_float_actions()
            f.show()
            f.raise_()
        return self.floating

    def return_projection(self) -> None:
        f, self.floating = self.floating, None
        if f is not None:
            f.hide()
            f.deleteLater()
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
        import math

        g = self.geometry_
        uc = g.uc_dim_in_orientation
        d = ostream_double
        gs = self.gs
        a = g.cell.a
        self.status_bar_uc.setText(f"Cell {d(a[0])} × {d(a[1])} × {d(a[2])}")
        self.status_bar_or.setText(f"φ {math.degrees(g.phi):.4g}°   θ {math.degrees(g.theta):.4g}°")
        self.status_bar_pixs.setText(f"{g.n_points_x} × {g.n_points_y} × {g.n_points_z} voxels "
                                     f"({d(g.dx, 2)} × {d(g.dy, 2)} × {d(g.dz, 2)})")
        self.status_bar_uco.setText(
            f"<span style='color:{gs.g_color_b1}'>v {d(uc[0])}</span>&nbsp;&nbsp;"
            f"<span style='color:{gs.g_color_b2}'>w {d(uc[1])}</span>&nbsp;&nbsp;"
            f"<span style='color:{gs.g_color_n}'>n {d(uc[2])}</span>")

    def set_state(self, what: int, state: int) -> None:
        if what == 0:
            name, display = "Projection", self.status_bar_status_p
            self.sp_state = state
        else:
            name, display = "Measurement", self.status_bar_status_m
            self.sp_stat_state = state
        dot, word = ("#34c759", "Ready") if state == 0 else ("#ff9f0a", "Busy")  # macOS system green / orange
        display.setTextFormat(Qt.TextFormat.RichText)
        display.setText(f"<span style='color:{dot}'>●</span> {name}")
        display.setToolTip(f"{name}: {word}")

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
        with QSignalBlocker(sb):
            if index == 0:
                sb.setRange(0, 1)
                sb.setSingleStep(0.01)
                sb.setValue(self.p.channel_vol_prop)
            elif index == 1:
                sb.setRange(-10, 10)
                sb.setSingleStep(0.05)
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
            self._fit_table(display)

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
            QMessageBox.warning(self, "Area Measurement",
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
            ed.setStyleSheet("")
            if lab.label().text() == PARAMETER_NAMES_HR[0]:
                types = self.check_struct_type_string_consistency(ed.text())
                if ed.text() != "" and not types:
                    all_valid = False
                    ed.setStyleSheet(INVALID_FIELD)
            elif not self.check_batch_string_consistency(ed.text()):
                all_valid = False
                ed.setStyleSheet(INVALID_FIELD)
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
