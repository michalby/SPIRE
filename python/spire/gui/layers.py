"""The layer stack of the Parameters tab: channels and membranes in their order across the surface.

SPIRE keeps the membranes as ``(distance, width)`` pairs and the fill flags as a separate list in the order
of the intervals of the signed distance (channel, membrane, channel, …). This widget shows both as one
list, the way the layers lie in space, with a cross-section strip drawn to scale above it.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


@dataclass
class Layer:
    kind: str  # "channel" or "membrane"
    fill: bool
    d: float = 0.0
    w: float = 0.0
    main: bool = False


def layers_from(membranes: list[float], filled: list[int]) -> list[Layer]:
    """Membranes sorted by distance with the channels between them; fill flags in interval order."""
    pairs = [(membranes[i], membranes[i + 1], i == 0) for i in range(0, len(membranes), 2)]
    pairs.sort(key=lambda t: t[0])
    n = 2 * len(pairs) + 1
    flags = list(filled) if len(filled) == n else [1 if i % 2 else 0 for i in range(n)]
    out = [Layer("channel", bool(flags[0]))]
    for j, (d, w, main) in enumerate(pairs):
        out.append(Layer("membrane", bool(flags[2 * j + 1]), d, w, main))
        out.append(Layer("channel", bool(flags[2 * j + 2])))
    return out


def to_params(layers: list[Layer]) -> tuple[list[float], list[int]]:
    """``(membranes, channel_filled)``: the main membrane first (SPIRE needs it there), fills in space order."""
    mems = [ly for ly in layers if ly.kind == "membrane"]
    ordered = sorted(mems, key=lambda ly: not ly.main)
    membranes = [v for ly in ordered for v in (ly.d, ly.w)]
    return membranes, [int(ly.fill) for ly in layers]


def overlaps(layers: list[Layer]) -> list[tuple[int, int]]:
    """Pairs of membrane numbers (1-based, in space order) whose bands overlap."""
    mems = [ly for ly in layers if ly.kind == "membrane"]
    return [(i + 1, i + 2) for i in range(len(mems) - 1)
            if mems[i].d + mems[i].w / 2 > mems[i + 1].d - mems[i + 1].w / 2]


def layer_names(layers: list[Layer]) -> list[str]:
    names, ch, mem = [], 1, 1
    for ly in layers:
        if ly.kind == "channel":
            names.append(f"Channel {ch}")
            ch += 1
        else:
            if ly.main:
                names.append("Main membrane")
            else:
                names.append(f"Membrane {mem}")
                mem += 1
    return names


class CrossSection(QWidget):
    """The layers along the signed distance from the surface, to scale; channels run off both ends."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.layers: list[Layer] = []
        self.selected = -1
        self.setMinimumHeight(46)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_layers(self, layers: list[Layer], selected: int = -1) -> None:
        self.layers, self.selected = layers, selected
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        mems = [ly for ly in self.layers if ly.kind == "membrane"]
        if not mems:
            return
        lo = min(m.d - m.w / 2 for m in mems)
        hi = max(m.d + m.w / 2 for m in mems)
        span = max(hi - lo, 1e-6)
        pad = max(0.35 * span, 0.04)
        lo, hi = lo - pad, hi + pad
        pal = self.palette()
        text = pal.color(QPalette.ColorRole.WindowText)
        filled = QColor(text)
        filled.setAlphaF(0.72)
        empty = pal.color(QPalette.ColorRole.Base)
        accent = pal.color(QPalette.ColorRole.Highlight)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = QRectF(4, 4, self.width() - 8, self.height() - 22)

        def x(v: float) -> float:
            return bar.left() + (min(max(v, lo), hi) - lo) / (hi - lo) * bar.width()

        edges = [lo]
        for m in mems:
            edges += [m.d - m.w / 2, m.d + m.w / 2]
        edges.append(hi)
        for i, ly in enumerate(self.layers):
            a, b = x(edges[i]), x(edges[i + 1])
            r = QRectF(a, bar.top(), max(b - a, 1.0), bar.height())
            p.fillRect(r, filled if ly.fill else empty)
            if ly.kind == "membrane":
                p.setPen(QPen(text, 1))
                p.drawRect(r)
            if i == self.selected:
                p.setPen(QPen(accent, 2))
                p.drawRect(r.adjusted(1, 1, -1, -1))
        p.setPen(QPen(text, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(bar, 3, 3)
        p.setPen(QPen(text, 1, Qt.PenStyle.DashLine))
        p.drawLine(int(x(0.0)), int(bar.top()) - 2, int(x(0.0)), int(bar.bottom()) + 2)
        f = p.font()
        f.setPointSizeF(f.pointSizeF() * 0.85)
        p.setFont(f)
        p.setPen(text)
        y = int(bar.bottom()) + 14
        p.drawText(int(bar.left()), y, "◀ Channel 1")
        last = f"Channel {len(self.layers) // 2 + 1} ▶"
        p.drawText(int(bar.right() - p.fontMetrics().horizontalAdvance(last)), y, last)
        label = "surface"
        p.drawText(int(x(0.0) - p.fontMetrics().horizontalAdvance(label) / 2), y, label)
        p.end()


class LayerStack(QWidget):
    """Edits ``membranes`` and ``channel_filled`` together; emits ``changed(membranes, filled)``."""

    changed = Signal(list, list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.layers: list[Layer] = layers_from([0.0, 0.02], [0, 1, 0])
        self.strip = CrossSection(self)
        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["Layer", "Distance", "Width", "Fill"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)

        self.add_button = QToolButton(self)
        self.add_button.setText("+")
        self.add_button.setToolTip("Add a membrane")
        self.add_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.add_button)
        self.act_add_1 = QAction("Membrane on the Channel 1 side (d < 0)", self)
        self.act_add_2 = QAction("Membrane on the last channel's side (d > 0)", self)
        self.act_add_pair = QAction("Pair at ±d (both sides)", self)
        for act, fn in ((self.act_add_1, lambda: self.add_membrane(-1)), (self.act_add_2, lambda: self.add_membrane(1)),
                        (self.act_add_pair, lambda: self.add_membrane(0))):
            act.triggered.connect(fn)
            menu.addAction(act)
        self.add_button.setMenu(menu)
        self.remove_button = QToolButton(self)
        self.remove_button.setText("−")
        self.remove_button.setToolTip("Remove the selected membrane (the main membrane stays)")
        self.remove_button.clicked.connect(self.remove_selected)
        self.warning = QLabel(self)
        self.warning.setWordWrap(True)
        self.warning.setAttribute(Qt.WidgetAttribute.WA_MacSmallSize)

        self.title = title = QLabel("Layers across the surface", self)
        title.setToolTip("Channels and membranes in the order they lie along the distance from the surface. "
                         "Fill sets which layers are opaque in the projection.")
        buttons = QHBoxLayout()
        buttons.setSpacing(2)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.warning, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(title)
        lay.addWidget(self.strip)
        lay.addWidget(self.table)
        lay.addLayout(buttons)
        self._rebuild()

    # ------------------------------------------------------------ model
    def set_params(self, membranes: list[float], filled: list[int]) -> None:
        self.layers = layers_from(membranes, filled)
        self._rebuild()

    def params(self) -> tuple[list[float], list[int]]:
        return to_params(self.layers)

    def selected_row(self) -> int:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return rows[0].row() if rows else -1

    def add_membrane(self, side: int) -> None:
        """``side``: -1 (d < 0), 1 (d > 0) or 0 (a pair at ±d). New membranes sit just outside the outermost one."""
        mems = [ly for ly in self.layers if ly.kind == "membrane"]
        w = 0.03
        lo = min(m.d - m.w / 2 for m in mems)
        hi = max(m.d + m.w / 2 for m in mems)
        new = []
        if side <= 0:
            new.append(Layer("membrane", True, round(lo - 0.05 - w / 2, 6), w))
        if side >= 0:
            new.append(Layer("membrane", True, round(hi + 0.05 + w / 2, 6), w))
        if side == 0:  # symmetric about the surface
            dd = max(abs(new[0].d), abs(new[1].d))
            new[0].d, new[1].d = -dd, dd
        for m in new:
            self.layers += [m, Layer("channel", False)]
        self.layers = layers_from(*to_params(self.layers))
        self._rebuild()
        self.changed.emit(*to_params(self.layers))

    def remove_selected(self) -> bool:
        r = self.selected_row()
        if r < 0 or self.layers[r].kind != "membrane" or self.layers[r].main:
            self.warning.setText("Select a membrane to remove; the main membrane stays.")
            return False
        # drop the membrane and the channel after it (the channel before it keeps its fill)
        del self.layers[r:r + 2]
        self._rebuild()
        self.changed.emit(*to_params(self.layers))
        return True

    # ------------------------------------------------------------ view
    def _rebuild(self) -> None:
        t = self.table
        sel = self.selected_row()
        with QSignalBlocker(t):
            t.setRowCount(0)
            t.setRowCount(len(self.layers))
            for r, (ly, name) in enumerate(zip(self.layers, layer_names(self.layers), strict=True)):
                t.setItem(r, 0, QTableWidgetItem(name))
                if ly.kind == "membrane":
                    t.setCellWidget(r, 1, self._spin(ly, "d", -100.0, 100.0, enabled=not ly.main))
                    t.setCellWidget(r, 2, self._spin(ly, "w", 0.0, 100.0))
                else:
                    for c in (1, 2):
                        item = QTableWidgetItem("—")
                        item.setForeground(self.palette().color(QPalette.ColorRole.PlaceholderText))
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        t.setItem(r, c, item)
                box = QCheckBox(t)
                box.setChecked(ly.fill)
                box.toggled.connect(lambda on, layer=ly: self._set_fill(layer, on))
                holder = QWidget(t)
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(0, 0, 0, 0)
                hl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                hl.addWidget(box)
                t.setCellWidget(r, 3, holder)
            if 0 <= sel < t.rowCount():
                t.selectRow(sel)
        t.resizeRowsToContents()
        self._fit_height()
        self._refresh_view()

    def _fit_height(self, max_rows: int = 9) -> None:
        """Show every layer without scrolling (up to ``max_rows``; more scroll)."""
        t = self.table
        rows = sum(t.rowHeight(r) for r in range(min(t.rowCount(), max_rows)))
        t.setFixedHeight(rows + t.horizontalHeader().height() + 2 * t.frameWidth() + 2)

    def _refresh_view(self) -> None:
        names = layer_names(self.layers)
        for r, name in enumerate(names):
            item = self.table.item(r, 0)
            if item is not None and r < self.table.rowCount():
                item.setText(name)
        bad = overlaps(self.layers)
        self.warning.setText("⚠ Overlapping membranes: " + ", ".join(f"{a} and {b}" for a, b in bad) if bad else "")
        self.strip.set_layers(self.layers, self.selected_row())

    def _spin(self, ly: Layer, attr: str, lo: float, hi: float, enabled: bool = True) -> QDoubleSpinBox:
        s = QDoubleSpinBox(self.table)
        s.setRange(lo, hi)
        s.setDecimals(3)
        s.setSingleStep(0.01)
        s.setKeyboardTracking(False)
        s.setValue(getattr(ly, attr))
        s.setEnabled(enabled)
        s.setFrame(False)
        s.valueChanged.connect(lambda v, layer=ly, a=attr: self._set_value(layer, a, v))
        return s

    def _set_value(self, ly: Layer, attr: str, v: float) -> None:
        if getattr(ly, attr) == v:
            return
        setattr(ly, attr, v)
        mems = [x for x in self.layers if x.kind == "membrane"]
        resorted = sorted(mems, key=lambda x: x.d)
        if resorted != mems:  # keep the layer objects; channels keep their places (and fills)
            chans = [x for x in self.layers if x.kind == "channel"]
            self.layers = [chans[0]]
            for m, c in zip(resorted, chans[1:], strict=True):
                self.layers += [m, c]
            QTimer.singleShot(0, self._rebuild)  # not inside the spin box's own signal
        else:
            self._refresh_view()
        self.changed.emit(*to_params(self.layers))

    def _set_fill(self, ly: Layer, on: bool) -> None:
        ly.fill = on
        self._refresh_view()
        self.changed.emit(*to_params(self.layers))

    def _selection_changed(self) -> None:
        self.strip.set_layers(self.layers, self.selected_row())
        r = self.selected_row()
        self.remove_button.setEnabled(r >= 0 and self.layers[r].kind == "membrane" and not self.layers[r].main)


__all__ = ["CrossSection", "Layer", "LayerStack", "layer_names", "layers_from", "overlaps", "to_params"]
