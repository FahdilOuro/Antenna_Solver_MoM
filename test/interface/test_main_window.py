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
def app(tmp_path_factory):
    # Preferences (theme, colour map, last export...) go to a temporary INI
    # file, not to the user's registry.
    from PySide6.QtCore import QSettings
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("settings")))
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
    # Results > Run <id> > Surface current |J|, selected and shown at once,
    # with its tool bar.
    run_item = window.tree_items["Results"].child(0)
    assert run_item.text(0) == f"Run {window.run.id}"
    assert run_item.child(0).text(0) == "Surface current |J|"
    assert window.shown_result == "surface_current"
    assert not window.result_toolbar.isHidden() and "colormap" in window.result_controls
    rows = properties(window)
    assert rows["Maximum"].endswith("A/m") and rows["Location of the maximum"].endswith("mm")
    assert any("Z_in" in message for _, level, message in window._log_entries
               if level == "solver")

    window._select(("run", None))                     # the run: values, view unchanged
    rows = properties(window)
    assert rows["State"] == "completed"
    assert rows["Z_in"].endswith("Ω") and rows["RWG unknowns"] == "39"
    assert window.shown_result == "surface_current" and window.result_toolbar.isHidden()
    window._select(("port", "feed"))                  # the model again
    assert window.shown_result is None

    # Changing the port makes the result outdated (shown, not hidden).
    window.project.replace_port("feed", PortDef("feed", (0.0, 0.1, 0.0), (0.0, 1.0, 0.0)))
    window._after_model_change(select=("run", None))
    assert properties(window)["State"].startswith("outdated")
    # The tree was rebuilt: read the new run item.
    assert window.tree_items["Results"].child(0).text(0).endswith("(outdated)")
    assert window.show_result("surface_current")      # same mesh: still shown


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
        assert other.shown_result is None                  # opens on the model
        assert other.show_result("surface_current")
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


# ---------------------------------------------------------------- views, images

def with_result(app, window):
    window.project.add_port(FEED)
    window.project.set_study(StudyDef(75e6))
    window._after_model_change()
    window.run_simulation()
    wait_for_run(app, window)


@pytest.mark.parametrize("key", ["isometric", "front", "top", "right", "rear", "bottom", "left"])
def test_standard_views(window, key):
    import numpy as np
    from interface.gui.mesh_view import STANDARD_VIEWS

    _, digit, direction, up = STANDARD_VIEWS[key]
    action = window.view_actions[key]
    assert action.shortcut().toString() == digit
    assert len(action.shortcuts()) == 2                     # main keyboard and keypad
    action.trigger()
    camera = window.plotter.camera
    to_camera = np.subtract(camera.position, camera.focal_point)
    np.testing.assert_allclose(to_camera / np.linalg.norm(to_camera),
                               np.array(direction) / np.linalg.norm(direction), atol=1e-9)
    np.testing.assert_allclose(camera.up, up, atol=1e-9)


def test_front_view_follows_freecad(window):
    """Front looks along +y with z up: x points to the right of the screen."""
    import numpy as np

    window.set_view("front")
    camera = window.plotter.camera
    forward = np.subtract(camera.focal_point, camera.position)
    right = np.cross(forward, camera.up)
    np.testing.assert_allclose(right / np.linalg.norm(right), [1, 0, 0], atol=1e-9)


def test_orthographic_projection(window):
    window.act_orthographic.setChecked(True)
    assert window.plotter.camera.parallel_projection
    window.act_orthographic.setChecked(False)
    assert not window.plotter.camera.parallel_projection


def test_result_toolbar_settings(app, window):
    """The tool bar of |J| changes the view at once, and is remembered."""
    from PySide6.QtCore import QSettings

    from interface.gui.mesh_view import COLORMAPS, colormap

    with_result(app, window)
    controls = window.result_controls
    combo = controls["colormap"]
    assert {combo.itemData(i) for i in range(combo.count())} == set(COLORMAPS)
    combo.setCurrentIndex(combo.findData("viridis"))
    assert window.result_settings["surface_current"]["colormap"] == "viridis"
    assert colormap("harmolab").name == "harmolab"
    with pytest.raises(ValueError):
        colormap("rainbow")

    # dB: the dynamic range applies, the fixed range does not.
    assert not controls["dynamic_range"].isEnabled() and controls["range"].isEnabled()
    controls["scale"].setCurrentIndex(controls["scale"].findData("db"))
    assert controls["dynamic_range"].isEnabled() and not controls["range"].isEnabled()
    assert window.plotter.scalar_bars.keys() == {"J (dB)"}
    controls["colour_bar"].setChecked(False)
    assert not window.plotter.scalar_bars
    controls["smooth"].setChecked(True)

    # Remembered for the next window, as JSON.
    stored = QSettings().value("results/surface_current", "", type=str)
    assert '"scale": "db"' in stored and '"colormap": "viridis"' in stored
    window.set_result_setting("surface_current", "scale", "nonsense")   # refused: default
    assert window.result_settings["surface_current"]["scale"] == "linear"
    for name, value in (("colormap", "harmolab"), ("colour_bar", True), ("smooth", False)):
        window.set_result_setting("surface_current", name, value)


def test_surface_current_scalars():
    import numpy as np

    from interface.gui.results import RESULT_VIEWS

    view = RESULT_VIEWS["surface_current"]
    density = np.array([0.0, 0.01, 0.1, 1.0])
    values = view.values({"scale": "db", "dynamic_range": 30.0})
    data, title, clim = view.scalars(density, values)
    np.testing.assert_allclose(data, [-30.0, -30.0, -20.0, 0.0])
    assert title == "J (dB)" and clim == (-30.0, 0.0)
    data, title, clim = view.scalars(density, view.values({"range": "fixed", "maximum": 0.5}))
    assert title == "J (A/m)" and clim == (0.0, 0.5)
    assert view.values({"dynamic_range": "x", "smooth": 1})["dynamic_range"] == 40.0


def test_export_png_scale_and_backgrounds(app, window, tmp_path):
    from PIL import Image

    with_result(app, window)
    camera = window.plotter.camera_position
    width, height = window._view_size()
    white = window.export_image(tmp_path / "white.png", scale=2, background="white")
    with Image.open(white) as image:
        assert image.size == (2 * width, 2 * height)
        assert image.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
    clear = window.export_image(tmp_path / "clear.png", scale=1, background="transparent")
    with Image.open(clear) as image:
        assert image.mode == "RGBA" and image.getpixel((2, 2))[3] == 0
    assert window.plotter.camera_position == camera       # the window is not changed


def test_export_vector_formats(app, window, tmp_path):
    for suffix in (".svg", ".pdf"):
        path = window.export_image(tmp_path / f"view{suffix}", background="white")
        assert path.stat().st_size > 0


@pytest.mark.parametrize("name, options, match", [
    ("view.jpg", {}, "Unknown image format"),
    ("view.pdf", {"background": "transparent"}, "only possible in PNG"),
    ("view.png", {"background": "pink"}, "Unknown background"),
    ("view.png", {"scale": 0}, "scale must be"),
])
def test_export_refusals(window, tmp_path, name, options, match):
    with pytest.raises(ValueError, match=match):
        window.export_image(tmp_path / name, **options)


def test_export_dialog(app, tmp_path):
    from interface.gui.dialogs import ExportImageDialog

    dialog = ExportImageDialog(None, view_size=(800, 500), options={"path": str(tmp_path / "a.png")})
    assert dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    assert dialog.size_label.text() == "2400 × 1500 px"     # default scale 3
    dialog.path_edit.setText(str(tmp_path / "a.pdf"))
    dialog.background_combo.setCurrentIndex(dialog.background_combo.findData("transparent"))
    assert not dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    dialog.path_edit.setText(str(tmp_path / "a.bmp"))
    assert "must end with" in dialog.problem_label.text()


def test_export_dialog_asks_before_replacing_a_file(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from interface.gui.dialogs import ExportImageDialog

    existing = tmp_path / "figure.png"
    existing.write_bytes(b"old")
    asked = []
    answer = QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *args, **kwargs: asked.append(args[2]) or answer)

    dialog = ExportImageDialog(None, options={"path": str(tmp_path / "new.png")})
    dialog.accept()                                   # a new file: no question
    assert dialog.result() == dialog.DialogCode.Accepted and not asked

    dialog = ExportImageDialog(None, options={"path": str(existing)})
    dialog.accept()                                   # "No": the dialog stays open
    assert dialog.result() == dialog.DialogCode.Rejected and "figure.png" in asked[0]
    answer = QMessageBox.StandardButton.Yes
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Accepted

    dialog = ExportImageDialog(None, options={"path": str(existing)})
    dialog._confirmed = existing                      # Browse… already asked
    asked.clear()
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Accepted and not asked


def test_export_from_the_menu_remembers_the_choices(window, tmp_path, monkeypatch):
    """File > Export image: dialog, export, choices kept for the next time
    (QSettings cannot read a dict back: the choices are a JSON string)."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QDialog

    from interface.gui import main_window
    from interface.gui.dialogs import ExportImageDialog

    seen = []

    def accept(dialog):
        seen.append(dialog.options())
        dialog.path_edit.setText(str(tmp_path / "menu.png"))
        dialog.scale_box.setValue(1)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExportImageDialog, "exec", accept)
    QSettings().remove(main_window._EXPORT_KEY)
    assert window.export_image_dialog()
    assert (tmp_path / "menu.png").stat().st_size > 0
    assert seen[0]["path"].endswith(".png")                  # proposed in the project folder
    assert window.export_image_dialog()
    assert seen[1]["path"] == str(tmp_path / "menu.png") and seen[1]["scale"] == 1

    QSettings().setValue(main_window._EXPORT_KEY, "not json")  # unreadable: start afresh
    assert main_window._load_export_options() == {}


# ---------------------------------------------------------------- far field

def test_far_field_results(app, window, tmp_path):
    """Results > Run > the 3-D pattern in the 3-D view, the polar cuts in place
    of it; their properties, settings and images."""
    with_result(app, window)
    run_item = window.tree_items["Results"].child(0)
    assert [run_item.child(i).text(0) for i in range(run_item.childCount())] == [
        "Surface current |J|", "Far-field pattern (3D)", "Far-field cuts (polar)"]

    assert window.show_result("far_field_3d")
    assert window.central.currentWidget() is window.plotter.interactor
    assert window.plotter.scalar_bars.keys() == {"D (dBi)"}
    rows = properties(window)
    assert rows["P_rad / P_in"].endswith("%")
    assert abs(float(rows["P_rad / P_in"].split()[0]) - 100) < 3      # a PEC strip: no loss
    assert rows["Maximum directivity"].startswith("2.")                  # half-wave: 2.15 dBi
    window.result_controls["quantity"].setCurrentIndex(
        window.result_controls["quantity"].findData("realized_gain"))
    assert window.plotter.scalar_bars.keys() == {"Gr (dBi)"}
    window.set_result_setting("far_field_3d", "quantity", "directivity")

    assert window.show_result("polar_cuts")
    assert window.central.currentWidget() is window.canvas
    assert not window.view_toolbar.isEnabled()                         # no camera on a plot
    assert len(window.figure.axes) == 1 and window.figure.axes[0].name == "polar"
    assert properties(window)["Cut"] == "φ = 0° (xz plane)"
    window.result_controls["cut"].setCurrentIndex(window.result_controls["cut"].findData("phi=90"))
    rows = properties(window)
    assert rows["Cut"] == "φ = 90° (yz plane)"
    width = float(rows["Angular width (-3 dB)"].rstrip("°"))
    assert 75 < width < 82                                               # half-wave: 78°
    window.result_controls["components"].setChecked(True)
    assert len(window.figure.axes[0].lines) == 3
    for suffix in (".png", ".svg", ".pdf"):
        assert window.export_image(tmp_path / f"cut{suffix}", scale=2).stat().st_size > 0
    assert window.copy_image()

    window._select(("mesh", None))                                     # the model again
    assert window.central.currentWidget() is window.plotter.interactor
    assert window.view_toolbar.isEnabled()
    window.set_result_setting("polar_cuts", "cut", "phi=0")
    window.set_result_setting("polar_cuts", "components", False)


def test_main_lobe():
    import numpy as np

    from interface.gui.results import main_lobe

    angles = np.arange(0, 360.5, 0.5)
    short_dipole = np.sin(np.radians(angles)) ** 2      # D ~ sin^2: -3 dB at 45 and 135 deg
    peak, angle, width = main_lobe(angles, short_dipole)
    assert peak == pytest.approx(1.0) and angle == pytest.approx(90.0)
    assert width == pytest.approx(90.0, abs=0.01)
    assert main_lobe(angles, np.ones_like(angles))[2] is None          # never at half power
