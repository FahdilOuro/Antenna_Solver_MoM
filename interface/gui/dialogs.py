"""Dialogs of the main window: define a port, set up the study.

Lengths are typed in the display unit of the window (mm by default) and
stored in metres (interface/core/units.py); frequencies are typed in MHz and
stored in Hz.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QVBoxLayout, QWidget,
)

from interface.core import PortDef, StudyDef
from interface.core.units import format_length, format_number, from_metres, to_metres

# Directions offered in the port dialog: label -> unit vector.
AXIS_DIRECTIONS = {
    "+x": (1.0, 0.0, 0.0), "−x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0), "−y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0), "−z": (0.0, 0.0, -1.0),
}
CUSTOM_DIRECTION = "Other…"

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
        self.setWindowTitle("Edit port" if port else "Add port")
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

        self.direction_combo = QComboBox()
        self.direction_combo.addItems([*AXIS_DIRECTIONS, CUSTOM_DIRECTION])
        direction = port.direction if port else (1.0, 0.0, 0.0)
        self.direction_boxes = [_spin(-1e6, 1e6, 4, value) for value in direction]
        label = axis_label(direction)
        self.direction_combo.setCurrentText(label or CUSTOM_DIRECTION)
        self.custom_direction = _row(*self.direction_boxes)

        self.amplitude_box = _spin(1e-9, 1e9, 4, port.amplitude if port else 1.0, "V")
        self.phase_box = _spin(-360.0, 360.0, 2, port.phase_deg if port else 0.0, "°")

        self.placement_label = QLabel()
        self.placement_label.setWordWrap(True)
        self.placement_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.placement_label.setMinimumWidth(420)

        form = QFormLayout()
        form.addRow("Name", self.name_edit)
        form.addRow(f"Point x, y, z ({length_unit})", _row(*self.point_boxes))
        form.addRow("Current direction", self.direction_combo)
        form.addRow("", self.custom_direction)
        form.addRow("Voltage (peak)", self.amplitude_box)
        form.addRow("Phase", self.phase_box)
        hint = QLabel("The solver feeds the mesh edge nearest to the point among the edges "
                      "lying across the current direction (delta gap on one RWG edge).")
        hint.setWordWrap(True)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(self.placement_label)
        layout.addWidget(self.buttons)

        self.name_edit.textChanged.connect(self._update)
        self.direction_combo.currentTextChanged.connect(self._on_direction_choice)
        for box in (*self.point_boxes, *self.direction_boxes):
            box.valueChanged.connect(self._update)
        self._on_direction_choice(self.direction_combo.currentText())

    # -- values ----------------------------------------------------------------

    def _direction(self) -> tuple[float, float, float]:
        choice = self.direction_combo.currentText()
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

    def _on_direction_choice(self, choice: str):
        custom = choice == CUSTOM_DIRECTION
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
            problems.append("Give the port a name.")
        elif name in self._taken:
            problems.append(f"Another port is already named '{name}'.")
        self._placement = None
        if not any(self._direction()):
            problems.append("The current direction must not be the zero vector.")
        else:
            try:
                self._placement = self._locate(self.port())
            except Exception as error:  # the solver's message says what to change
                problems.append(f"No feed edge: {error}")
        if self._placement is not None:
            p = self._placement
            mid = ", ".join(format_number(from_metres(x, self._unit)) for x in p.midpoint)
            found = (f"✓ Feed edge #{p.edge_index}: length {format_length(p.length, self._unit)}, "
                     f"middle ({mid}) {self._unit}.")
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
        self.setWindowTitle("Study — radiation at one frequency")
        self._longest_edge = longest_edge
        self._unit = length_unit

        frequency_mhz = (study.frequency if study else 1e9) / 1e6
        self.frequency_box = _spin(1e-6, 1e7, 6, frequency_mhz, "MHz")
        self.z0_box = _spin(1e-3, 1e6, 3, study.reference_impedance if study else 50.0, "Ω")
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setMinimumWidth(380)

        form = QFormLayout()
        form.addRow("Frequency", self.frequency_box)
        form.addRow("Reference impedance Z0 (for S11)", self.z0_box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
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
            text += f"; longest mesh edge = λ/{format_number(ratio, 3)}"
            if ratio < 10:
                text += (" — coarser than λ/10: the result may be inaccurate, "
                         "refine the mesh.")
            text += "."
        self.hint.setText(text)

    @staticmethod
    def wavelength_ratio(frequency: float, longest_edge: float) -> float:
        """λ / longest edge (the mesh is fine enough when it is >= 10)."""
        return StudyDialog.SPEED_OF_LIGHT / frequency / longest_edge if longest_edge else math.inf
