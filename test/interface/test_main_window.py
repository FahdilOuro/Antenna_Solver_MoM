"""Milestone 3 in the window: port and study dialogs, a run in the solver
process, the result in the tree, the properties and the 3-D view.

Runs offscreen (no window on screen); the solver process is real.
"""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")
pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pyvistaqt")
pytest.importorskip("gmsh")

from PySide6.QtCore import QEventLoop  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialogButtonBox  # noqa: E402

from interface.core import PortDef, StudyDef, load_msh  # noqa: E402
from interface.core.simulation import (  # noqa: E402
    COMPLETED, STOPPED, PortPlacementError, SolverMesh, list_runs, load_run, locate_port,
)
from interface.gui.dialogs import CUSTOM_DIRECTION, PortDialog, StudyDialog  # noqa: E402

FEED = PortDef("feed", point=(0.0, 0.0, 0.0), direction=(0.0, 1.0, 0.0))


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def locate(strip_msh):
    solver_mesh = SolverMesh(load_msh(strip_msh))
    return lambda port: locate_port(solver_mesh, port)


@pytest.fixture
def window(app, tmp_path, strip_msh):
    from interface.gui.main_window import MainWindow

    w = MainWindow()
    assert w.new_project(tmp_path / "strip", "Strip dipole")
    assert w.import_mesh(strip_msh)
    yield w
    w.close()


def wait_for_run(app, window, timeout=300):
    start = time.monotonic()
    while window.running and time.monotonic() - start < timeout:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.02)
    assert not window.running, "the run did not finish"


def properties(window) -> dict:
    table = window.properties
    return {table.item(r, 0).text(): table.item(r, 1).text() for r in range(table.rowCount())}


def ok_button(dialog):
    return dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)


# ---------------------------------------------------------------- dialogs

def test_port_dialog_values_in_mm(app, locate):
    previews = []
    dialog = PortDialog(None, locate=locate, preview=previews.append, length_unit="mm")
    dialog.point_boxes[1].setValue(300.0)   # mm
    dialog.direction_combo.setCurrentText("+y")
    port = dialog.port()
    assert port.point == (0.0, 0.3, 0.0) and port.direction == (0.0, 1.0, 0.0)
    assert ok_button(dialog).isEnabled()
    assert "Feed edge #" in dialog.placement_label.text()
    assert previews[-1] is not None and previews[-1].midpoint[1] == pytest.approx(0.3)


def test_port_dialog_refuses_taken_name_and_missing_edge(app, locate):
    dialog = PortDialog(None, locate=locate, taken_names={"feed"}, default_name="feed")
    dialog.direction_combo.setCurrentText("+y")
    assert not ok_button(dialog).isEnabled()
    assert "already named 'feed'" in dialog.placement_label.text()
    dialog.name_edit.setText("P2")
    assert ok_button(dialog).isEnabled()
    dialog.direction_combo.setCurrentText(CUSTOM_DIRECTION)
    for box, value in zip(dialog.direction_boxes, (1.0, 1.0, 0.0)):
        box.setValue(value)
    assert not ok_button(dialog).isEnabled()
    assert "No feed edge" in dialog.placement_label.text()
    for box in dialog.direction_boxes:
        box.setValue(0.0)
    assert "zero vector" in dialog.placement_label.text()


def test_port_dialog_edits_a_port(app, locate):
    port = PortDef("feed", (0.0, 0.1, 0.0), (0.0, -1.0, 0.0), 2.0, 30.0)
    dialog = PortDialog(None, locate=locate, port=port, taken_names=set())
    assert dialog.direction_combo.currentText() == "−y"
    assert dialog.port() == port


def test_study_dialog(app):
    dialog = StudyDialog(None, study=StudyDef(75e6, 75.0), longest_edge=0.1)
    assert dialog.study() == StudyDef(75e6, 75.0)
    assert "λ/40" in dialog.hint.text()
    dialog.frequency_box.setValue(600.0)   # MHz: λ = 0.5 m, edge 0.1 m = λ/5
    assert "coarser than λ/10" in dialog.hint.text()


# ---------------------------------------------------------------- window

def test_actions_follow_the_project(window):
    assert window.act_add_port.isEnabled()
    assert not window.act_run.isEnabled()              # no port, no study
    window.project.add_port(FEED)
    window.project.set_study(StudyDef(75e6))
    window._after_model_change(select=("port", "feed"))
    assert window.act_run.isEnabled() and window.act_edit_port.isEnabled()
    rows = properties(window)
    assert rows["Feed edge"] == "#20, length 20.0 mm"
    assert rows["Current direction"] == "+y"


def test_port_without_edge_is_shown(window):
    window.project.add_port(PortDef("bad", (0.0, 0.0, 0.0), (1.0, 1.0, 0.0)))
    window._after_model_change(select=("port", "bad"))
    assert properties(window)["Feed edge"].startswith("none: ")
    labels = [window.tree_items["Ports"].child(i).text(0)
              for i in range(window.tree_items["Ports"].childCount())]
    assert labels == ["bad (no feed edge)"]


def test_run_refused_when_a_port_has_no_edge(window, monkeypatch):
    errors = []
    monkeypatch.setattr(window, "_report_error", lambda title, error: errors.append(str(error)))
    window.project.add_port(PortDef("bad", (0.0, 0.0, 0.0), (1.0, 1.0, 0.0)))
    window.project.set_study(StudyDef(75e6))
    window._after_model_change()
    assert not window.run_simulation()
    assert "no RWG edge is perpendicular" in errors[0]
    assert list_runs(window.project) == []


def test_run_and_show_the_result(app, window):
    window.project.add_port(FEED)
    window.project.set_study(StudyDef(75e6))
    window._after_model_change()
    assert window.run_simulation()
    assert window.running and not window.act_run.isEnabled() and window.act_stop.isEnabled()
    wait_for_run(app, window)

    assert window.run is not None and window.run.status == COMPLETED
    rows = properties(window)                         # the result is selected
    assert rows["State"] == "completed"
    assert rows["Z_in"].endswith("Ω") and rows["RWG unknowns"] == "39"
    assert window.act_current.isChecked()             # the view shows |J|
    study = window.tree_items["Studies"].child(0)
    assert study.child(0).text(0).startswith("Result ")
    assert any("Z_in" in message for _, level, message in window._log_entries
               if level == "solver")

    # Changing the port makes the result outdated (shown, not hidden).
    window.project.replace_port("feed", PortDef("feed", (0.0, 0.1, 0.0), (0.0, 1.0, 0.0)))
    window._after_model_change(select=("result", None))
    assert properties(window)["State"].startswith("outdated")
    # The tree was rebuilt: read the new result item.
    result = window.tree_items["Studies"].child(0).child(0)
    assert result.text(0).endswith("(outdated)")


def test_reopened_project_shows_its_last_result(app, window, tmp_path):
    from interface.gui.main_window import MainWindow

    window.project.add_port(FEED)
    window.project.set_study(StudyDef(75e6))
    window._after_model_change()
    window.run_simulation()
    wait_for_run(app, window)
    run_id = window.run.id

    other = MainWindow()
    try:
        assert other.open_project(tmp_path / "strip")
        assert other.run is not None and other.run.id == run_id
        assert other.act_current.isEnabled()
    finally:
        other.close()


def test_stop_a_run(app, window):
    window.project.add_port(FEED)
    window.project.set_study(StudyDef(75e6))
    window._after_model_change()
    window.run_simulation()
    run_dir = window._run_dir
    window.stop_simulation()
    wait_for_run(app, window)
    assert load_run(run_dir).status == STOPPED
    assert window.run is None and window.act_run.isEnabled()


def test_locate_without_solver_mesh_raises(window):
    window.mesh = None
    window._solver_mesh = None
    with pytest.raises(PortPlacementError):
        window._locate(FEED)
