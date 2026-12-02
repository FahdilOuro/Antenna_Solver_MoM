"""Dialogs of the main window: define a port, set up the study, export an image.

Lengths are typed in the display unit of the window (mm by default) and
stored in metres (interface/core/units.py); frequencies are typed in MHz and
stored in Hz. Every text goes through interface.gui.i18n.tr, so a dialog opens
in the language of the window.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from interface.core import PortDef, StudyDef
from interface.core.units import format_length, format_number, from_metres, to_metres
from interface.gui.i18n import tr

# Directions offered in the port dialog: label -> unit vector. The labels are
# the same in every language.
AXIS_DIRECTIONS = {
    "+x": (1.0, 0.0, 0.0), "−x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0), "−y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0), "−z": (0.0, 0.0, -1.0),
}
CUSTOM_DIRECTION = "Other…"     # English label of the free-vector choice (key "custom")

_COORDINATE_LIMIT = 1e9   # in the display unit: no practical limit


def _spin(minimum: float, maximum: float, decimals: int, value: float = 0.0,
          suffix: str = "") -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setValue(value)
    if suffix:
        box.setSuffix(f" {suffix}")
    box.setAlignment(Qt.AlignmentFlag.AlignRight)
    return box


def _row(*widgets: QWidget) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return row


def _ok_cancel(ok_text: str | None = None) -> QDialogButtonBox:
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
    if ok_text is not None:
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(ok_text)
    return buttons


def axis_label(direction) -> str | None:
    """The label of AXIS_DIRECTIONS that `direction` points along, or None."""
    v = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(v)
    if norm == 0:
        return None
    for label, axis in AXIS_DIRECTIONS.items():
        if np.allclose(v / norm, axis, atol=1e-12):
            return label
    return None


class PortDialog(QDialog):
    """Name, position and current direction of a delta-gap port, and its source.

    `locate(port)` places the port on the mesh with the solver's rule and
    returns an interface.core.simulation.PortPlacement, or raises with a
    message; it is called at every change, and the dialog shows the edge
    found. `preview(placement or None)` lets the window show that edge in the
    3-D view. OK stays disabled while the port finds no edge or the name is
    empty or taken.
    """

    def __init__(self, parent, *, locate: Callable, preview: Callable | None = None,
                 port: PortDef | None = None, taken_names=(), length_unit: str = "mm",
                 default_point=(0.0, 0.0, 0.0), default_name: str = "P1"):
        super().__init__(parent)
        self.setWindowTitle(tr("Edit port") if port else tr("Add port"))
        self._locate = locate
        self._preview = preview or (lambda placement: None)
        self._taken = set(taken_names)
        self._unit = length_unit
        self._placement = None

        self.name_edit = QLineEdit(port.name if port else default_name)
        point = port.point if port else default_point
        self.point_boxes = [_spin(-_COORDINATE_LIMIT, _COORDINATE_LIMIT, 4,
                                  from_metres(value, length_unit), length_unit)
                            for value in point]

        # Item data: the axis label, or "custom" for a free vector.
        self.direction_combo = QComboBox()
        for label in AXIS_DIRECTIONS:
            self.direction_combo.addItem(label, label)
        self.direction_combo.addItem(tr(CUSTOM_DIRECTION), "custom")
        direction = port.direction if port else (1.0, 0.0, 0.0)
        self.direction_boxes = [_spin(-1e6, 1e6, 4, value) for value in direction]
        self.direction_combo.setCurrentIndex(
            self.direction_combo.findData(axis_label(direction) or "custom"))
        self.custom_direction = _row(*self.direction_boxes)

        self.amplitude_box = _spin(1e-9, 1e9, 4, port.amplitude if port else 1.0, "V")
        self.phase_box = _spin(-360.0, 360.0, 2, port.phase_deg if port else 0.0, "°")

        self.placement_label = QLabel()
        self.placement_label.setWordWrap(True)
        self.placement_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.placement_label.setMinimumWidth(420)

        form = QFormLayout()
        form.addRow(tr("Name"), self.name_edit)
        form.addRow(tr("Point x, y, z ({unit})").format(unit=length_unit), _row(*self.point_boxes))
        form.addRow(tr("Current direction"), self.direction_combo)
        form.addRow("", self.custom_direction)
        form.addRow(tr("Voltage (peak)"), self.amplitude_box)
        form.addRow(tr("Phase"), self.phase_box)
        hint = QLabel(tr("The solver feeds the mesh edge nearest to the point among the edges "
                         "lying across the current direction (delta gap on one RWG edge)."))
        hint.setWordWrap(True)

        self.buttons = _ok_cancel()
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(self.placement_label)
        layout.addWidget(self.buttons)

        self.name_edit.textChanged.connect(self._update)
        self.direction_combo.currentIndexChanged.connect(self._on_direction_choice)
        for box in (*self.point_boxes, *self.direction_boxes):
            box.valueChanged.connect(self._update)
        self._on_direction_choice()

    # -- values ----------------------------------------------------------------

    def _direction(self) -> tuple[float, float, float]:
        choice = self.direction_combo.currentData()
        if choice in AXIS_DIRECTIONS:
            return AXIS_DIRECTIONS[choice]
        return tuple(box.value() for box in self.direction_boxes)

    def port(self) -> PortDef:
        """The port as typed (lengths converted to metres)."""
        return PortDef(
            name=self.name_edit.text().strip(),
            point=tuple(to_metres(box.value(), self._unit) for box in self.point_boxes),
            direction=self._direction(),
            amplitude=self.amplitude_box.value(),
            phase_deg=self.phase_box.value(),
        )

    @property
    def placement(self):
        """The edge found for the current values, or None."""
        return self._placement

    # -- updates ---------------------------------------------------------------

    def _on_direction_choice(self, *_):
        choice = self.direction_combo.currentData()
        custom = choice == "custom"
        if not custom:  # start "Other…" from the last axis chosen
            for box, value in zip(self.direction_boxes, AXIS_DIRECTIONS[choice]):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        self.custom_direction.setVisible(custom)
        self._update()

    def _update(self, *_):
        name = self.name_edit.text().strip()
        problems = []
        if not name:
            problems.append(tr("Give the port a name."))
        elif name in self._taken:
            problems.append(tr("Another port is already named '{name}'.").format(name=name))
        self._placement = None
        if not any(self._direction()):
            problems.append(tr("The current direction must not be the zero vector."))
        else:
            try:
                self._placement = self._locate(self.port())
            except Exception as error:  # the solver's message says what to change
                problems.append(tr("No feed edge: {reason}").format(reason=error))
        if self._placement is not None:
            p = self._placement
            mid = ", ".join(format_number(from_metres(x, self._unit)) for x in p.midpoint)
            found = tr("✓ Feed edge #{edge}: length {length}, middle ({middle}) {unit}.").format(
                edge=p.edge_index, length=format_length(p.length, self._unit), middle=mid,
                unit=self._unit)
            self.placement_label.setText("\n".join([found, *problems]))
        else:
            self.placement_label.setText("\n".join(f"✗ {text}" for text in problems))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not problems)
        self._preview(self._placement)


class StudyDialog(QDialog):
    """Frequency and reference impedance of the radiation study.

    `longest_edge` (m), if given, is used to show how the mesh compares with
    the wavelength: the usual rule for RWG meshes is edges shorter than λ/10.
    """

    SPEED_OF_LIGHT = 299_792_458.0  # m/s, only for the λ shown in the dialog

    def __init__(self, parent, *, study: StudyDef | None = None,
                 longest_edge: float | None = None, length_unit: str = "mm"):
        super().__init__(parent)
        self.setWindowTitle(tr("Study — radiation at one frequency"))
        self._longest_edge = longest_edge
        self._unit = length_unit

        frequency_mhz = (study.frequency if study else 1e9) / 1e6
        self.frequency_box = _spin(1e-6, 1e7, 6, frequency_mhz, "MHz")
        self.z0_box = _spin(1e-3, 1e6, 3, study.reference_impedance if study else 50.0, "Ω")
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setMinimumWidth(380)

        form = QFormLayout()
        form.addRow(tr("Frequency"), self.frequency_box)
        form.addRow(tr("Reference impedance Z0 (for S11)"), self.z0_box)
        buttons = _ok_cancel()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.hint)
        layout.addWidget(buttons)
        self.frequency_box.valueChanged.connect(self._update_hint)
        self._update_hint()

    def study(self) -> StudyDef:
        return StudyDef(frequency=self.frequency_box.value() * 1e6,
                        reference_impedance=self.z0_box.value())

    def _update_hint(self, *_):
        wavelength = self.SPEED_OF_LIGHT / (self.frequency_box.value() * 1e6)
        text = f"λ = {format_length(wavelength, 'm' if wavelength >= 1 else self._unit)}"
        if self._longest_edge:
            ratio = wavelength / self._longest_edge
            text += tr("; longest mesh edge = λ/{ratio}").format(ratio=format_number(ratio, 3))
            if ratio < 10:
                text += tr(" — coarser than λ/10: the result may be inaccurate, refine the mesh.")
            text += "."
        self.hint.setText(text)

    @staticmethod
    def wavelength_ratio(frequency: float, longest_edge: float) -> float:
        """λ / longest edge (the mesh is fine enough when it is >= 10)."""
        return StudyDialog.SPEED_OF_LIGHT / frequency / longest_edge if longest_edge else math.inf


# Image formats of File > Export image: extension -> label (English, shown
# through tr). PNG is a raster image (its size set by the scale); SVG, PDF and
# EPS keep text, colour bar and lines as vectors, with the 3-D surfaces
# embedded as a raster (VTK's GL2PS).
EXPORT_FORMATS = {
    ".png": "PNG image",
    ".svg": "SVG (vector text and lines)",
    ".pdf": "PDF (vector text and lines)",
    ".eps": "EPS (vector text and lines)",
}
# Backgrounds: key -> label. "white" and "transparent" also draw text and
# edges with the colours of the light theme, as a figure in a paper needs.
EXPORT_BACKGROUNDS = {
    "white": "White (for a paper)",
    "window": "As in the window",
    "transparent": "Transparent (PNG only)",
}


class ExportImageDialog(QDialog):
    """File, format, size, background and content of an image of the 3-D view.

    `view_size` is the size of the 3-D view in pixels (width, height): a PNG
    is that size times the scale. `options` pre-fills the fields (the window
    remembers the last choices).
    """

    def __init__(self, parent, *, view_size=(800, 600), options: dict | None = None,
                 has_colour_bar: bool = False):
        super().__init__(parent)
        self.setWindowTitle(tr("Export image"))
        options = options or {}
        self._view_size = view_size

        self.path_edit = QLineEdit(options.get("path", ""))
        browse = QPushButton(tr("Browse…"))
        browse.clicked.connect(self._browse)
        self.format_label = QLabel()

        self.scale_box = QSpinBox()
        self.scale_box.setRange(1, 6)
        self.scale_box.setValue(int(options.get("scale", 3)))
        self.scale_box.setSuffix(" ×")
        self.size_label = QLabel()

        self.background_combo = QComboBox()
        for key, label in EXPORT_BACKGROUNDS.items():
            self.background_combo.addItem(tr(label), key)
        index = self.background_combo.findData(options.get("background", "white"))
        self.background_combo.setCurrentIndex(max(index, 0))

        self.axes_box = QCheckBox(tr("Orientation axes"))
        self.axes_box.setChecked(bool(options.get("axes", False)))
        self.colour_bar_box = QCheckBox(tr("Colour bar of |J|"))
        self.colour_bar_box.setChecked(bool(options.get("colour_bar", True)))
        self.colour_bar_box.setEnabled(has_colour_bar)
        self.labels_box = QCheckBox(tr("Port names"))
        self.labels_box.setChecked(bool(options.get("labels", True)))

        self.problem_label = QLabel()
        self.problem_label.setWordWrap(True)

        form = QFormLayout()
        form.addRow(tr("File"), _row(self.path_edit, browse))
        form.addRow(tr("Format"), self.format_label)
        form.addRow(tr("Scale (PNG)"), _row(self.scale_box, self.size_label))
        form.addRow(tr("Background"), self.background_combo)
        form.addRow(tr("Show"), _row(self.axes_box, self.colour_bar_box, self.labels_box))
        self.buttons = _ok_cancel(tr("Export"))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.problem_label)
        layout.addWidget(self.buttons)
        self.setMinimumWidth(560)

        self.path_edit.textChanged.connect(self._update)
        self.scale_box.valueChanged.connect(self._update)
        self.background_combo.currentIndexChanged.connect(self._update)
        self._update()

    def _browse(self):
        filters = ";;".join(f"{tr(label)} (*{ext})" for ext, label in EXPORT_FORMATS.items())
        path, _ = QFileDialog.getSaveFileName(self, tr("Export image"), self.path_edit.text(),
                                              filters)
        if path:
            self.path_edit.setText(path)
            self._confirmed = Path(path)   # the file dialog already asked to replace it

    def accept(self):
        """Ask before replacing an existing file, unless Browse… just asked."""
        path = Path(self.options()["path"])
        if path.exists() and path != getattr(self, "_confirmed", None):
            answer = QMessageBox.question(
                self, tr("Export image"),
                tr("{file} already exists in {folder}.\nReplace it?").format(
                    file=path.name, folder=path.parent),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        super().accept()

    def options(self) -> dict:
        """The choices, as MainWindow.export_image takes them (plus "path")."""
        return {
            "path": self.path_edit.text().strip(),
            "scale": self.scale_box.value(),
            "background": self.background_combo.currentData(),
            "axes": self.axes_box.isChecked(),
            "colour_bar": self.colour_bar_box.isChecked(),
            "labels": self.labels_box.isChecked(),
        }

    def _update(self, *_):
        options = self.options()
        suffix = Path(options["path"]).suffix.lower() if options["path"] else ""
        raster = suffix in ("", ".png")
        self.format_label.setText(tr(EXPORT_FORMATS[suffix]) if suffix in EXPORT_FORMATS else "—")
        width, height = self._view_size
        scale = options["scale"]
        self.size_label.setText(f"{width * scale} × {height * scale} px" if raster
                                else tr("vector: size of the view"))
        self.scale_box.setEnabled(raster)
        problems = []
        if not options["path"]:
            problems.append(tr("Choose a file."))
        elif suffix not in EXPORT_FORMATS:
            problems.append(tr("The file must end with {suffixes}.").format(
                suffixes=", ".join(EXPORT_FORMATS)))
        if options["background"] == "transparent" and not raster:
            problems.append(tr("A transparent background is only possible in PNG."))
        self.problem_label.setText("\n".join(problems))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not problems)
