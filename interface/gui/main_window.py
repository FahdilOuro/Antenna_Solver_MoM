"""Main window: model tree, properties and console docked around a 3-D view.

Milestone 1: display a .msh file. Milestone 2: projects — create, open, and
import a mesh into the open project (interface/README.md). Milestone 3: define
delta-gap ports and the study (one frequency), run the solver, show Z_in, S11,
the input power and the surface current |J|.

Every action that changes the project saves it at once (Project.import_mesh,
add_port, ..., call Project.save), so there is no "unsaved changes" state and
no Save menu.

The solver runs in another process (interface/core/run_worker.py) started with
QProcess: the window stays responsive, prints the solver's messages in its
console as they come, and can stop the run.
"""

import html
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QFont, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QDockWidget, QFileDialog, QHeaderView,
    QInputDialog, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QTableWidget,
    QTableWidgetItem, QTreeWidget, QTreeWidgetItem,
)
from pyvistaqt import QtInteractor

import interface
from interface.core import Project, ProjectError, SurfaceMesh
from interface.core.simulation import (
    COMPLETED, PortPlacementError, SimulationError, SolverMesh, check_ports, latest_completed_run,
    load_run, locate_port, mark_stopped, prepare_run,
)
from interface.core.units import (
    format_complex, format_frequency, format_length, format_number, from_metres,
)
from interface.gui.dialogs import PortDialog, StudyDialog, axis_label
from interface.gui.mesh_view import (
    CURRENT_SCALARS, current_polydata, port_glyphs, to_polydata, view_scale,
)
from interface.gui.theme import THEMES, apply_theme, view3d_colours


APP_TITLE = "HarmoLab"

# Console message levels: the prefix keeps the level readable without colour.
_LOG_PREFIX = {"info": "", "solver": "", "warning": "Warning: ", "error": "Error: "}
_LOG_COLOUR_KEY = {"solver": "LogMuted", "warning": "LogWarning", "error": "LogError"}

# QSettings key of the folder shown by File > Import mesh (application
# preference, like the theme: not part of the project).
_IMPORT_MESH_DIR_KEY = "dialogs/import_mesh_dir"

# Data stored on the tree items (Qt.UserRole): what the item stands for.
_ROLE = Qt.ItemDataRole.UserRole
MESH, PORT, STUDY, RESULT = "mesh", "port", "study", "result"

# Root of the repository: the solver process imports `interface` from there.
_REPO_ROOT = Path(interface.__file__).resolve().parent.parent

# Colour map of |J|.
_CURRENT_CMAP = "turbo"


def _last_dir(key: str) -> str:
    """Folder remembered under `key`, or "" (Qt's default) if none or gone."""
    folder = QSettings().value(key, "", type=str)
    return folder if folder and Path(folder).is_dir() else ""


def _remember_dir(key: str, folder) -> None:
    QSettings().setValue(key, str(folder))


@contextmanager
def _busy():
    """Wait cursor for the duration of a block, restored even on error."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class MainWindow(QMainWindow):

    def __init__(self, view3d_theme: dict | None = None, theme_name: str = "Light",
                 console_font: QFont | None = None):
        """view3d_theme: colours of the 3-D view, as returned by
        interface.gui.theme.apply_theme.
        theme_name: name of the theme already applied (a key of THEMES),
        checked in View > Theme.
        console_font: fixed-width font of the console, as returned by
        interface.gui.fonts.apply_fonts (None: the application font)."""
        super().__init__()
        self._console_font = console_font
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 850)

        self.project: Project | None = None
        self.mesh: SurfaceMesh | None = None
        # The mesh as the solver sees it (RWG edges), built when first needed.
        self._solver_mesh: SolverMesh | None = None
        # Where each port is placed: name -> PortPlacement, or the error text.
        self._placements: dict = {}
        self._preview = None            # placement shown while a port dialog is open
        self.run = None                 # interface.core.simulation.Run shown, or None
        self._show_current = False      # 3-D view: |J| instead of the surface colours
        self._process: QProcess | None = None
        self._run_dir: Path | None = None
        self._stopping = False
        self._output_buffer = ""

        self._show_edges = True
        self.theme_name = theme_name
        self.view3d_theme = view3d_theme or view3d_colours(theme_name)
        # Unit used to *show* lengths (a key of interface.core.units.LENGTH_UNITS).
        # Values stay in metres everywhere else; this is the only place to change.
        self.length_unit = "mm"
        # Console history (time, level, message): kept so that the console can
        # be redrawn with the colours of a new theme.
        self._log_entries: list[tuple[datetime, str, str]] = []

        # Central widget: the 3-D view (a VTK render window inside Qt).
        self.plotter = QtInteractor(self)
        self._apply_view3d_background()
        self.plotter.add_axes()
        self.setCentralWidget(self.plotter.interactor)

        self._build_docks()
        self._build_menus()
        self.resizeDocks([self.dock_tree], [380], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_console], [170], Qt.Orientation.Vertical)
        self.statusBar().showMessage("No project — File > New project… or Open project…")
        self._update_actions()
        self.log("Ready.")

    # ------------------------------------------------------------------ layout

    def _build_docks(self):
        # Model tree (left, top). "Geometry" waits for a later milestone.
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_tree_menu)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        self.tree.itemDoubleClicked.connect(self._on_tree_double_click)
        self.tree_items = {}
        for name in ("Geometry", "Mesh", "Ports", "Studies"):
            item = QTreeWidgetItem([name])
            item.setDisabled(name == "Geometry")  # placeholder for a later milestone
            self.tree.addTopLevelItem(item)
            self.tree_items[name] = item
        self.tree_items["Ports"].setData(0, _ROLE, (PORT, None))
        self.tree_items["Studies"].setData(0, _ROLE, (STUDY, None))
        self.dock_tree = self._add_dock("Project", self.tree, Qt.DockWidgetArea.LeftDockWidgetArea)

        # Properties (left, below the tree): read-only two-column table.
        self.properties = QTableWidget(0, 2)
        self.properties.setHorizontalHeaderLabels(["Property", "Value"])
        self.properties.verticalHeader().setVisible(False)
        self.properties.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.properties.setAlternatingRowColors(True)  # AlternateBase of the theme
        header = self.properties.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.dock_properties = self._add_dock("Properties", self.properties, Qt.DockWidgetArea.LeftDockWidgetArea)

        # Console (bottom): messages of the application and of the solver.
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        if self._console_font is not None:
            self.console.setFont(self._console_font)
        self.dock_console = self._add_dock("Console", self.console, Qt.DockWidgetArea.BottomDockWidgetArea)

    def _add_dock(self, title, widget, area) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)  # needed later to save/restore the layout
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _action(self, text, slot, shortcut=None, **kwargs) -> QAction:
        action = QAction(text, self, **kwargs)
        if shortcut is not None:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        return action

    def _build_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        self.act_new = self._action("&New project…", self._on_new_project, QKeySequence.StandardKey.New)
        self.act_open = self._action("&Open project…", self._on_open_project, QKeySequence.StandardKey.Open)
        # A mesh always lives in a project: disabled until one is open.
        self.act_import = self._action("&Import mesh…", self._on_import_mesh, QKeySequence("Ctrl+I"))
        act_quit = self._action("&Quit", self.close, QKeySequence.StandardKey.Quit)
        for action in (self.act_new, self.act_open, None, self.act_import, None, act_quit):
            file_menu.addSeparator() if action is None else file_menu.addAction(action)

        sim_menu = self.menuBar().addMenu("&Simulation")
        self.act_add_port = self._action("&Add port…", self.add_port_dialog, QKeySequence("Ctrl+P"))
        self.act_edit_port = self._action("&Edit port…", self._on_edit_selected_port)
        self.act_remove_port = self._action("&Remove port", self._on_remove_selected_port)
        self.act_study = self._action("&Study settings…", self.study_dialog, QKeySequence("Ctrl+F"))
        self.act_run = self._action("&Run", self.run_simulation, QKeySequence("F5"))
        self.act_stop = self._action("S&top", self.stop_simulation, QKeySequence("Shift+F5"))
        for action in (self.act_add_port, self.act_edit_port, self.act_remove_port, None,
                       self.act_study, None, self.act_run, self.act_stop):
            sim_menu.addSeparator() if action is None else sim_menu.addAction(action)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self._action("&Fit to window", self.plotter.reset_camera, QKeySequence("F")))
        act_edges = QAction("Show mesh &edges", self, checkable=True, checked=True)
        act_edges.toggled.connect(self._on_toggle_edges)
        view_menu.addAction(act_edges)
        self.act_current = QAction("Show surface &current |J|", self, checkable=True)
        self.act_current.setShortcut(QKeySequence("J"))
        self.act_current.toggled.connect(self._on_toggle_current)
        view_menu.addAction(self.act_current)

        # Theme sub-menu: one checkable action per theme, only one checked at
        # a time (the group is exclusive). The group's `triggered` fires once
        # per click with the chosen action; `toggled` would fire twice.
        theme_menu = view_menu.addMenu("&Theme")
        self.theme_group = QActionGroup(self)  # parent keeps it alive
        for name in THEMES:
            action = QAction(name, self, checkable=True, checked=(name == self.theme_name))
            action.setData(name)  # the THEMES key, independent of the label
            self.theme_group.addAction(action)
            theme_menu.addAction(action)
        self.theme_group.triggered.connect(self._on_theme_selected)

        view_menu.addSeparator()
        for dock in (self.dock_tree, self.dock_properties, self.dock_console):
            view_menu.addAction(dock.toggleViewAction())  # show/hide each panel

    @property
    def running(self) -> bool:
        return self._process is not None

    def _update_actions(self):
        """Enable each action when it can be used."""
        has_project = self.project is not None
        has_mesh = has_project and self.mesh is not None
        idle = not self.running
        port = self._selected_port_name()
        self.act_new.setEnabled(idle)
        self.act_open.setEnabled(idle)
        self.act_import.setEnabled(has_project and idle)
        self.act_add_port.setEnabled(has_mesh and idle)
        self.act_edit_port.setEnabled(has_mesh and idle and port is not None)
        self.act_remove_port.setEnabled(has_project and idle and port is not None)
        self.act_study.setEnabled(has_project and idle)
        self.act_run.setEnabled(has_mesh and idle and bool(self.project.ports)
                                and self.project.study is not None)
        self.act_stop.setEnabled(self.running)
        can_show = self._result_fits_mesh()
        self.act_current.setEnabled(can_show)
        if not can_show and self.act_current.isChecked():
            self.act_current.setChecked(False)

    # ------------------------------------------------------------ project actions

    def _on_new_project(self):
        directory = QFileDialog.getExistingDirectory(
            self, "New project — choose an empty folder (or create one)")
        if not directory:
            return
        name, ok = QInputDialog.getText(
            self, "New project", "Project name:", text=Path(directory).name)
        if not ok:
            return
        self.new_project(directory, name)

    def new_project(self, directory, name) -> bool:
        """Create a project in `directory` and make it the open project."""
        try:
            with _busy():
                project = Project.create(directory, name)
        except ProjectError as error:
            self._report_error("New project failed", error)
            return False
        self.log(f"Created project '{project.name}' in {project.path}")
        self._set_project(project)
        return True

    def _on_open_project(self):
        directory = QFileDialog.getExistingDirectory(self, "Open project — choose its folder")
        if directory:
            self.open_project(directory)

    def open_project(self, directory) -> bool:
        """Open the project in `directory` and show its mesh, if it has one."""
        if self.running:
            self._report_error("Open project failed", "A simulation is running: stop it first.")
            return False
        self.log(f"Opening project {directory} …")
        try:
            with _busy():  # reads the mesh and computes its SHA-256
                project = Project.open(directory)
        except ProjectError as error:
            self._report_error("Open project failed", error)
            return False
        self._set_project(project)
        if project.migrated_from is not None:
            self.log(f"The project is in format {project.migrated_from}: it will be written "
                     f"in the current format at the next change.")
        for warning in project.warnings:
            self.log(warning, "warning")
        if project.warnings:
            self.statusBar().showMessage("Opened with warnings — see the console")
        return True

    def _on_import_mesh(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Import mesh", _last_dir(_IMPORT_MESH_DIR_KEY),
            "Gmsh mesh (*.msh);;All files (*)")
        if filename:
            # Remembered even if the import then fails: the user navigated there.
            _remember_dir(_IMPORT_MESH_DIR_KEY, Path(filename).parent)
            self.import_mesh(filename)

    def import_mesh(self, filename) -> bool:
        """Copy a .msh file into the open project and display it."""
        if self.project is None:  # the menu is disabled, but the method is public
            self._report_error("Import failed", "Open or create a project first.")
            return False
        self.log(f"Importing {filename} …")
        try:
            with _busy():
                mesh = self.project.import_mesh(filename)
        except ProjectError as error:
            self._report_error("Import failed", error)
            return False
        self.log(f"Mesh of the project: {self.project.data.mesh.path}")
        self._show_mesh(mesh)
        return True

    def _set_project(self, project: Project):
        """Make `project` the open one: title, menus, mesh, ports, last result."""
        self.project = project
        self.setWindowTitle(f"{project.name} — {APP_TITLE}")
        self.log(f"Project '{project.name}' ({project.path})")
        self.run = latest_completed_run(project)
        self._show_current = False
        if project.surface_mesh is not None:
            self._show_mesh(project.surface_mesh)
        else:
            self._clear_mesh()
        if self.run is not None:
            state = "" if self.run.matches(project) else " (outdated: the project changed since)"
            self.log(f"Last result: run {self.run.id}{state}.")

    def _report_error(self, title: str, error):
        self.log(str(error), "error")
        QMessageBox.critical(self, title, str(error))

    # -------------------------------------------------------------- ports, study

    def _ensure_solver_mesh(self) -> SolverMesh | None:
        """The RWG edges of the mesh, built once per mesh (None if impossible)."""
        if self._solver_mesh is None and self.mesh is not None:
            try:
                with _busy():
                    self._solver_mesh = SolverMesh(self.mesh)
            except Exception as error:  # the solver cannot build the RWG mesh
                self.log(f"The solver cannot build the RWG edges of this mesh: {error}", "error")
                return None
        return self._solver_mesh

    def _locate(self, port):
        solver_mesh = self._ensure_solver_mesh()
        if solver_mesh is None:
            raise PortPlacementError("the RWG edges of the mesh could not be built")
        return locate_port(solver_mesh, port)

    def _place_ports(self):
        """Place every port of the project (for the view and the properties)."""
        self._placements = {}
        if self.project is None or self.mesh is None:
            return
        for port in self.project.ports:
            try:
                self._placements[port.name] = self._locate(port)
            except PortPlacementError as error:
                self._placements[port.name] = str(error)

    def _port_dialog(self, port=None) -> bool:
        taken = {p.name for p in self.project.ports} - ({port.name} if port else set())
        lo, hi = self.mesh.bounding_box()
        n = 1
        while f"P{n}" in taken:
            n += 1
        dialog = PortDialog(self, locate=self._locate, preview=self._set_preview, port=port,
                            taken_names=taken, length_unit=self.length_unit,
                            default_point=tuple(0.5 * (lo + hi)), default_name=f"P{n}")
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._set_preview(None)
        if not accepted:
            return False
        new = dialog.port()
        try:
            if port is None:
                self.project.add_port(new)
            else:
                self.project.replace_port(port.name, new)
        except ProjectError as error:
            self._report_error("Port not saved", error)
            return False
        verb = "Added" if port is None else "Changed"
        self.log(f"{verb} port '{new.name}' (feed edge #{dialog.placement.edge_index}).")
        self._after_model_change(select=(PORT, new.name))
        return True

    def add_port_dialog(self) -> bool:
        if self.project is None or self.mesh is None:
            return False
        return self._port_dialog()

    def edit_port_dialog(self, name: str) -> bool:
        return self._port_dialog(self.project.port(name))

    def remove_port(self, name: str) -> bool:
        try:
            self.project.remove_port(name)
        except ProjectError as error:
            self._report_error("Port not removed", error)
            return False
        self.log(f"Removed port '{name}'.")
        self._after_model_change(select=(PORT, None))
        return True

    def _on_edit_selected_port(self):
        name = self._selected_port_name()
        if name is not None:
            self.edit_port_dialog(name)

    def _on_remove_selected_port(self):
        name = self._selected_port_name()
        if name is None:
            return
        answer = QMessageBox.question(self, "Remove port", f"Remove the port '{name}'?")
        if answer == QMessageBox.StandardButton.Yes:
            self.remove_port(name)

    def study_dialog(self) -> bool:
        if self.project is None:
            return False
        longest = self.mesh.edge_length_range()[1] if self.mesh is not None else None
        dialog = StudyDialog(self, study=self.project.study, longest_edge=longest,
                             length_unit=self.length_unit)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        study = dialog.study()
        try:
            self.project.set_study(study)
        except ProjectError as error:
            self._report_error("Study not saved", error)
            return False
        self.log(f"Study: radiation at {format_frequency(study.frequency)}, "
                 f"Z0 = {format_number(study.reference_impedance)} Ω.")
        self._after_model_change(select=(STUDY, None))
        return True

    def _after_model_change(self, select=None):
        """Ports or study changed: placements, view, tree, actions."""
        self._place_ports()
        self._redraw_scene(keep_camera=True)
        self._update_tree(select=select)
        self._update_actions()

    # ------------------------------------------------------------------- running

    def run_simulation(self) -> bool:
        """Start the solver on the project in another process."""
        if self.project is None or self.running:
            return False
        solver_mesh = self._ensure_solver_mesh()
        if solver_mesh is None:
            self._report_error("Run not started", "The RWG edges of the mesh could not be built.")
            return False
        try:
            check_ports(solver_mesh, self.project.ports)
            run_dir = prepare_run(self.project)
        except SimulationError as error:
            self._report_error("Run not started", error)
            return False

        study = self.project.study
        self.log(f"Run {run_dir.name}: radiation at {format_frequency(study.frequency)}, "
                 f"{len(self.project.ports)} port(s), {solver_mesh.n_unknowns} unknowns …")
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")       # messages arrive as they are printed
        env.insert("PYTHONIOENCODING", "utf-8")   # λ, Ω, ... whatever the console code page
        python_path = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", os.pathsep.join(filter(None, [str(_REPO_ROOT), python_path])))
        process.setProcessEnvironment(env)
        # Any file the solver writes in its current folder lands in the run folder.
        process.setWorkingDirectory(str(run_dir))
        process.readyReadStandardOutput.connect(self._on_run_output)
        process.finished.connect(self._on_run_finished)
        process.errorOccurred.connect(self._on_run_error)
        self._process, self._run_dir = process, run_dir
        self._stopping, self._output_buffer = False, ""
        process.start(sys.executable, ["-m", "interface.core.run_worker", str(run_dir)])
        self.statusBar().showMessage(f"Running {run_dir.name} … (Simulation > Stop to cancel)")
        self._update_actions()
        return True

    def stop_simulation(self):
        if self._process is not None:
            self._stopping = True
            self.log("Stopping the run …", "warning")
            self._process.kill()

    def _on_run_output(self):
        data = bytes(self._process.readAllStandardOutput()).decode("utf-8", "replace")
        self._output_buffer += data.replace("\r\n", "\n")
        *lines, self._output_buffer = self._output_buffer.split("\n")
        for line in lines:
            if line.strip():
                self.log(line, "solver")

    def _on_run_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            process, run_dir = self._process, self._run_dir
            self._process = None
            if run_dir is not None:
                try:
                    mark_stopped(run_dir, f"The solver process could not start: {sys.executable}")
                except SimulationError:
                    pass
            self._report_error("Run not started",
                               f"The solver process could not start ({sys.executable}).")
            if process is not None:
                process.deleteLater()
            self.statusBar().clearMessage()
            self._update_actions()

    def _on_run_finished(self, exit_code, exit_status):
        if self._process is None:  # already handled by _on_run_error
            return
        self._on_run_output()
        if self._output_buffer.strip():
            self.log(self._output_buffer, "solver")
        self._output_buffer = ""
        process, run_dir = self._process, self._run_dir
        self._process = None
        process.deleteLater()
        self.statusBar().clearMessage()

        if self._stopping:
            try:
                mark_stopped(run_dir)
            except SimulationError:
                pass
            self.log(f"Run {run_dir.name} stopped.", "warning")
            self._update_actions()
            return
        try:
            run = load_run(run_dir)
        except SimulationError as error:
            self._report_error("Run failed", error)
            self._update_actions()
            return
        if run.status != COMPLETED:
            message = run.error or f"the solver process ended with code {exit_code}"
            self._report_error("Run failed", f"Run {run.id}: {message} (see {run.path / 'solver.log'})")
            self._update_actions()
            return
        self.run = run
        for port in run.ports:
            self.log(f"Port '{port.name}': Z_in = {format_complex(port.impedance, 'Ω')}, "
                     f"S11 = {format_number(port.s11_db, 4)} dB, "
                     f"P_in = {format_number(port.power, 4)} W")
        self._update_tree(select=(RESULT, None))
        self._update_actions()
        if self.act_current.isChecked():
            self._redraw_scene(keep_camera=True)
        elif self.act_current.isEnabled():
            self.act_current.setChecked(True)  # redraws with |J|
        self.statusBar().showMessage(f"Run {run.id} completed")

    def _result_fits_mesh(self) -> bool:
        """True if the shown result was computed on the mesh now displayed."""
        if self.run is None or self.mesh is None or self.project is None:
            return False
        mesh = self.project.data.mesh
        inputs = self.run.inputs.get("mesh") or {}
        return (mesh is not None and inputs.get("sha256") == mesh.sha256
                and self.run.n_triangles == self.mesh.n_triangles)

    # ---------------------------------------------------------------- tree

    def _update_tree(self, select=None):
        """Rebuild the children of Mesh, Ports and Studies; select `select`."""
        if select is None:
            select = self._selected_key()
        self.tree.blockSignals(True)
        for name in ("Mesh", "Ports", "Studies"):
            self.tree_items[name].takeChildren()
        if self.mesh is not None:
            item = QTreeWidgetItem([self.mesh.source.name])
            item.setData(0, _ROLE, (MESH, None))
            self.tree_items["Mesh"].addChild(item)
        self.tree_items["Mesh"].setData(0, _ROLE, (MESH, None))
        if self.project is not None:
            for port in self.project.ports:
                placed = self._placements.get(port.name)
                label = port.name if not isinstance(placed, str) else f"{port.name} (no feed edge)"
                item = QTreeWidgetItem([label])
                item.setData(0, _ROLE, (PORT, port.name))
                if isinstance(placed, str):
                    item.setToolTip(0, placed)
                self.tree_items["Ports"].addChild(item)
            study = self.project.study
            if study is not None:
                study_item = QTreeWidgetItem([f"Radiation at {format_frequency(study.frequency)}"])
                study_item.setData(0, _ROLE, (STUDY, None))
                self.tree_items["Studies"].addChild(study_item)
                if self.run is not None:
                    outdated = "" if self.run.matches(self.project) else " (outdated)"
                    result = QTreeWidgetItem([f"Result {self.run.id}{outdated}"])
                    result.setData(0, _ROLE, (RESULT, None))
                    study_item.addChild(result)
        for item in self.tree_items.values():
            item.setExpanded(True)
        self.tree.blockSignals(False)
        self._select(select)

    def _iter_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop(0)
            yield item
            stack[0:0] = [item.child(i) for i in range(item.childCount())]

    @staticmethod
    def _key(item):
        """What a tree item stands for: (kind, name or None), or None."""
        data = item.data(0, _ROLE) if item is not None else None
        return tuple(data) if data else None  # Qt may give a list back

    def _select(self, key):
        """Select the item that stands for `key` (or nothing), and fill the properties.

        "Mesh" and its file, or "Studies" and the study, share a key: the
        child is chosen."""
        matches = [item for item in self._iter_items() if key and self._key(item) == tuple(key)]
        target = next((item for item in matches if item.parent() is not None),
                      matches[0] if matches else None)
        self.tree.blockSignals(True)
        self.tree.clearSelection()
        if target is not None:
            target.setSelected(True)
            self.tree.setCurrentItem(target)
        self.tree.blockSignals(False)
        self._on_tree_selection()

    def _selected_key(self):
        items = self.tree.selectedItems()
        return self._key(items[0]) if items else None

    def _selected_port_name(self):
        key = self._selected_key()
        return key[1] if key and key[0] == PORT else None

    def _on_tree_selection(self):
        key = self._selected_key()
        kind = key[0] if key else MESH
        if kind == PORT and key[1] is not None:
            rows = self._port_rows(key[1])
        elif kind == PORT:
            rows = [("Ports", str(len(self.project.ports)) if self.project else "0")]
        elif kind == STUDY:
            rows = self._study_rows()
        elif kind == RESULT:
            rows = self._result_rows()
        else:
            rows = self._mesh_rows()
        self._fill_properties(rows)
        self._update_actions()

    def _on_tree_double_click(self, item, _column):
        key = self._key(item)
        if not key or self.running or self.project is None:
            return
        if key[0] == PORT and key[1] is not None and self.mesh is not None:
            self.edit_port_dialog(key[1])
        elif key[0] == PORT and self.mesh is not None:
            self.add_port_dialog()
        elif key[0] == STUDY:
            self.study_dialog()

    def _on_tree_menu(self, position):
        item = self.tree.itemAt(position)
        key = self._key(item)
        if not key:
            return
        if item is not None:
            item.setSelected(True)
            self.tree.setCurrentItem(item)
        menu = QMenu(self)
        if key[0] == PORT:
            menu.addAction(self.act_add_port)
            if key[1] is not None:
                menu.addAction(self.act_edit_port)
                menu.addAction(self.act_remove_port)
        elif key[0] in (STUDY, RESULT):
            menu.addAction(self.act_study)
            menu.addAction(self.act_run)
            if key[0] == RESULT:
                menu.addAction(self.act_current)
        else:
            return
        menu.exec(self.tree.viewport().mapToGlobal(position))

    # ---------------------------------------------------------------- properties

    def _length(self, value_m: float) -> str:
        """A length in metres, shown in the display unit of the window."""
        return format_length(value_m, self.length_unit)

    def _point(self, point) -> str:
        values = ", ".join(format_number(from_metres(x, self.length_unit)) for x in point)
        return f"({values}) {self.length_unit}"

    def _fill_properties(self, rows):
        self.properties.setRowCount(len(rows))
        for row, (name, value) in enumerate(rows):
            self.properties.setItem(row, 0, QTableWidgetItem(name))
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            self.properties.setItem(row, 1, item)

    def _mesh_rows(self):
        m = self.mesh
        if m is None:
            return []
        lo, hi = m.bounding_box()
        size = hi - lo
        shortest, longest = m.edge_length_range()
        length = self._length
        unknowns = (f"{self._solver_mesh.n_unknowns}" if self._solver_mesh is not None
                    else f"≈ {m.n_shared_edges()}")
        return [
            ("File", m.source.name),
            ("Nodes", f"{m.n_points}"),
            ("Triangles", f"{m.n_triangles}"),
            ("Surfaces", f"{m.n_surfaces}"),
            ("RWG unknowns", unknowns),
            ("Size x × y × z", f"{length(size[0])} × {length(size[1])} × {length(size[2])}"),
            ("Edge length min / max", f"{length(shortest)} / {length(longest)}"),
        ]

    def _port_rows(self, name):
        try:
            port = self.project.port(name)
        except KeyError:
            return []
        direction = axis_label(port.direction) or ", ".join(format_number(x) for x in port.direction)
        rows = [
            ("Name", port.name),
            ("Type", "Delta gap on one RWG edge"),
            ("Point", self._point(port.point)),
            ("Current direction", direction),
            ("Voltage", f"{format_number(port.amplitude)} V ∠ {format_number(port.phase_deg)}°"),
        ]
        placed = self._placements.get(name)
        if isinstance(placed, str):
            rows.append(("Feed edge", f"none: {placed}"))
        elif placed is not None:
            rows.append(("Feed edge", f"#{placed.edge_index}, length {self._length(placed.length)}"))
            rows.append(("Edge middle", self._point(placed.midpoint)))
        return rows

    def _study_rows(self):
        study = self.project.study if self.project else None
        if study is None:
            return [("Study", "not set up — Simulation > Study settings…")]
        wavelength = StudyDialog.SPEED_OF_LIGHT / study.frequency
        rows = [
            ("Type", "Radiation, one frequency"),
            ("Frequency", format_frequency(study.frequency)),
            ("Wavelength λ", format_length(wavelength, "m" if wavelength >= 1 else self.length_unit)),
            ("Reference impedance Z0", f"{format_number(study.reference_impedance)} Ω"),
        ]
        if self.mesh is not None:
            longest = self.mesh.edge_length_range()[1]
            ratio = StudyDialog.wavelength_ratio(study.frequency, longest)
            note = "" if ratio >= 10 else " (coarser than λ/10)"
            rows.append(("Longest mesh edge", f"λ/{format_number(ratio, 3)}{note}"))
        return rows

    def _result_rows(self):
        run = self.run
        if run is None:
            return []
        state = "completed" if run.matches(self.project) else \
            "outdated: the mesh, ports or study changed since this run"
        solver = run.solver or {}
        version = f"{solver.get('package', 'harmolab')} {solver.get('version') or '?'}"
        if solver.get("git_commit"):
            version += f" (commit {solver['git_commit'][:7]}"
            version += ", with uncommitted changes)" if solver.get("git_dirty") else ")"
        rows = [
            ("Run", run.id),
            ("State", state),
            ("Frequency", format_frequency(run.frequency) if run.frequency else "?"),
            ("RWG unknowns", f"{run.n_unknowns}"),
            ("Duration", f"{format_number(run.duration_s, 3)} s" if run.duration_s else "?"),
            ("Solver", version),
        ]
        z0 = (run.inputs.get("study") or {}).get("reference_impedance")
        for port in run.ports:
            prefix = f"{port.name}: " if len(run.ports) > 1 else ""
            rows += [
                (f"{prefix}Z_in", format_complex(port.impedance, "Ω")),
                (f"{prefix}S11 (Z0 = {format_number(z0)} Ω)" if z0 else f"{prefix}S11",
                 f"{format_number(port.s11_db, 4)} dB"),
                (f"{prefix}P_in", f"{format_number(port.power, 4)} W"),
                (f"{prefix}I_port", format_complex(port.current, "A")),
            ]
        if self._result_fits_mesh():
            density = run.surface_current()
            rows.append(("|J| max", f"{format_number(float(np.max(density)), 4)} A/m"))
        rows.append(("Folder", str(run.path)))
        return rows

    # ----------------------------------------------------------------- display

    def _show_mesh(self, mesh: SurfaceMesh):
        """Make `mesh` the displayed one: 3-D view, ports, tree, properties."""
        self.mesh = mesh
        self._solver_mesh = None
        if self.project is not None and self.project.ports:
            self._ensure_solver_mesh()
        self._place_ports()
        self._update_actions()
        self._redraw_scene()
        self._update_tree(select=(MESH, None))
        self.statusBar().showMessage(
            f"{mesh.source.name} — {mesh.n_triangles} triangles, {mesh.n_points} nodes")
        self.log(f"Loaded {mesh.n_triangles} triangles, {mesh.n_points} nodes, "
                 f"{mesh.n_surfaces} surface(s).")
        for name, placed in self._placements.items():
            if isinstance(placed, str):
                self.log(f"Port '{name}' finds no feed edge on this mesh: {placed}", "warning")

    def _clear_mesh(self):
        """Show no mesh (a project without one, or before any project)."""
        self.mesh = None
        self._solver_mesh = None
        self._placements = {}
        self._update_actions()
        self._redraw_scene()
        self._update_tree(select=None)
        self.statusBar().showMessage("No mesh in this project — File > Import mesh…")

    def _apply_view3d_background(self):
        """Vertical gradient of the theme behind the 3-D view."""
        self.plotter.set_background(self.view3d_theme["background"],
                                    top=self.view3d_theme["background_top"])

    def _set_preview(self, placement):
        """Show (or, with None, hide) the edge a port dialog has found."""
        self._preview = placement
        if self.mesh is not None:
            self._redraw_scene(keep_camera=True)

    def _redraw_scene(self, keep_camera=False):
        """Draw the mesh (surface colours or |J|), the ports and the preview."""
        camera = self.plotter.camera_position if keep_camera else None
        for title in list(self.plotter.scalar_bars.keys()):
            self.plotter.remove_scalar_bar(title)
        self.plotter.clear_actors()
        if self.mesh is None:
            self.plotter.render()
            return
        colours = self.view3d_theme
        density = None
        if self._show_current and self._result_fits_mesh():
            try:
                density = self.run.surface_current()
            except SimulationError as error:
                self.log(str(error), "error")
        if density is not None:
            self.plotter.add_mesh(
                current_polydata(self.mesh, density), scalars=CURRENT_SCALARS,
                cmap=_CURRENT_CMAP, show_edges=self._show_edges, edge_color=colours["edges"],
                line_width=0.5,
                scalar_bar_args={"title": CURRENT_SCALARS, "color": colours["text"],
                                 "fmt": "%.3g", "vertical": True})
        else:
            self.plotter.add_mesh(
                to_polydata(self.mesh),
                scalars="colour",           # one colour per Gmsh surface
                rgb=True,
                show_scalar_bar=False,
                show_edges=self._show_edges,
                edge_color=colours["edges"],
                line_width=0.5,
            )
        scale = view_scale(self.mesh)
        for name, placed in self._placements.items():
            if not isinstance(placed, str) and placed is not self._preview:
                self._draw_port(placed, scale, colours["port"], name)
        if self._preview is not None:
            self._draw_port(self._preview, scale, THEMES[self.theme_name]["Highlight"], None)
        if camera is not None:
            self.plotter.camera_position = camera
        else:
            self.plotter.reset_camera()

    def _draw_port(self, placement, scale, colour, label):
        edge, arrow = port_glyphs(placement, scale)
        self.plotter.add_mesh(edge, color=colour, line_width=6, render_lines_as_tubes=True)
        self.plotter.add_mesh(arrow, color=colour)
        if label:
            self.plotter.add_point_labels(
                [placement.midpoint + 0.55 * scale * placement.direction], [label],
                text_color=self.view3d_theme["text"], font_size=14, shape=None,
                show_points=False, always_visible=True)

    def _on_toggle_edges(self, checked):
        self._show_edges = checked
        if self.mesh is not None:
            self._redraw_scene(keep_camera=True)

    def _on_toggle_current(self, checked):
        self._show_current = checked
        if self.mesh is not None:
            self._redraw_scene(keep_camera=True)

    def _on_theme_selected(self, action):
        """Apply the chosen theme at once: Qt palette, 3-D view, console."""
        name = action.data()
        if name == self.theme_name:
            return
        self.theme_name = name
        QSettings().setValue("theme", name)  # read back at the next start (__main__.py)
        # Update view3d_theme first: _redraw_scene reads its colours.
        self.view3d_theme = apply_theme(QApplication.instance(), name)
        self._apply_view3d_background()
        self._redraw_scene(keep_camera=True)
        self._redraw_console()  # message colours belong to the theme
        self.log(f"Theme: {name}.")

    # ----------------------------------------------------------------- console

    def log(self, message: str, level: str = "info"):
        """Write a message in the console.

        level: "info", "solver" (a line printed by the solver), "warning" or "error".
        """
        if level not in _LOG_PREFIX:
            raise ValueError(f"Unknown log level {level!r}")
        entry = (datetime.now(), level, message)
        self._log_entries.append(entry)
        self.console.appendHtml(self._log_html(entry))

    def _log_html(self, entry) -> str:
        """One console line: muted time stamp, message coloured by level."""
        time, level, message = entry
        colours = THEMES[self.theme_name]
        stamp = f'<span style="color:{colours["LogMuted"]}">[{time:%H:%M:%S}]</span>'
        text = html.escape(_LOG_PREFIX[level] + message)  # paths may contain < > &
        if level in _LOG_COLOUR_KEY:
            text = f'<span style="color:{colours[_LOG_COLOUR_KEY[level]]}">{text}</span>'
        return f"{stamp} {text}"

    def _redraw_console(self):
        """Rewrite the whole console with the colours of the current theme."""
        self.console.clear()
        for entry in self._log_entries:
            self.console.appendHtml(self._log_html(entry))

    def closeEvent(self, event):
        if self.running:
            answer = QMessageBox.question(
                self, "Simulation running", "A simulation is running. Stop it and quit?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            process, run_dir = self._process, self._run_dir
            self._process = None
            process.kill()
            process.waitForFinished(5000)
            try:
                mark_stopped(run_dir)
            except SimulationError:
                pass
        self.plotter.close()  # release the VTK render window cleanly
        super().closeEvent(event)
