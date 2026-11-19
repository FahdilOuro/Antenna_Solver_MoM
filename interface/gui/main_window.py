"""Main window: model tree, properties and console docked around a 3-D view.

Milestone 1: display a .msh file. Milestone 2: projects — create, open, and
import a mesh into the open project (interface/README.md). No solver call yet.

Every action that changes the project saves it at once (import calls
Project.save), so there is no "unsaved changes" state and no Save menu.
"""

import html
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QFont, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDockWidget, QFileDialog, QHeaderView, QInputDialog,
    QMainWindow, QMessageBox, QPlainTextEdit, QTableWidget, QTableWidgetItem, QTreeWidget,
    QTreeWidgetItem,
)
from pyvistaqt import QtInteractor

from interface.core import Project, ProjectError, SurfaceMesh
from interface.core.units import format_length
from interface.gui.mesh_view import to_polydata
from interface.gui.theme import THEMES, apply_theme, view3d_colours


APP_TITLE = "Antenna Solver MoM"

# Console message levels: the prefix keeps the level readable without colour.
_LOG_PREFIX = {"info": "", "warning": "Warning: ", "error": "Error: "}
_LOG_COLOUR_KEY = {"warning": "LogWarning", "error": "LogError"}  # keys of the theme


# QSettings key of the folder shown by File > Import mesh (application
# preference, like the theme: not part of the project).
_IMPORT_MESH_DIR_KEY = "dialogs/import_mesh_dir"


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
        interface.gui.theme.apply_theme ("background", "background_top", "edges").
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
        self.resizeDocks([self.dock_console], [150], Qt.Orientation.Vertical)
        self.statusBar().showMessage("No project — File > New project… or Open project…")
        self.log("Ready.")

    # ------------------------------------------------------------------ layout

    def _build_docks(self):
        # Model tree (left, top). Only "Mesh" is active in milestone 1.
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree_items = {}
        for name in ("Geometry", "Mesh", "Ports", "Studies"):
            item = QTreeWidgetItem([name])
            if name != "Mesh":
                item.setDisabled(True)  # placeholders for the next milestones
            self.tree.addTopLevelItem(item)
            self.tree_items[name] = item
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

        # Console (bottom): messages of the application, later the solver log.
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

    def _build_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        act_new = QAction("&New project…", self)
        act_new.setShortcut(QKeySequence.StandardKey.New)
        act_new.triggered.connect(self._on_new_project)
        file_menu.addAction(act_new)
        act_open = QAction("&Open project…", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self._on_open_project)
        file_menu.addAction(act_open)
        file_menu.addSeparator()
        # A mesh always lives in a project: disabled until one is open.
        self.act_import = QAction("&Import mesh…", self)
        self.act_import.setShortcut(QKeySequence("Ctrl+I"))
        self.act_import.setEnabled(False)
        self.act_import.triggered.connect(self._on_import_mesh)
        file_menu.addAction(self.act_import)
        file_menu.addSeparator()
        act_quit = QAction("&Quit", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        view_menu = self.menuBar().addMenu("&View")
        act_fit = QAction("&Fit to window", self)
        act_fit.setShortcut(QKeySequence("F"))
        act_fit.triggered.connect(self.plotter.reset_camera)
        view_menu.addAction(act_fit)
        act_edges = QAction("Show mesh &edges", self, checkable=True, checked=True)
        act_edges.toggled.connect(self._on_toggle_edges)
        view_menu.addAction(act_edges)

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

    # ----------------------------------------------------------------- actions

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
        self.log(f"Opening project {directory} …")
        try:
            with _busy():  # reads the mesh and computes its SHA-256
                project = Project.open(directory)
        except ProjectError as error:
            self._report_error("Open project failed", error)
            return False
        self._set_project(project)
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
        """Make `project` the open one: title, menus, and its mesh (or none)."""
        self.project = project
        self.setWindowTitle(f"{project.name} — {APP_TITLE}")
        self.act_import.setEnabled(True)
        self.log(f"Project '{project.name}' ({project.path})")
        if project.surface_mesh is not None:
            self._show_mesh(project.surface_mesh)
        else:
            self._clear_mesh()

    def _report_error(self, title: str, error):
        self.log(str(error), "error")
        QMessageBox.critical(self, title, str(error))

    def _on_toggle_edges(self, checked):
        self._show_edges = checked
        if self.mesh is not None:
            self._display_mesh(keep_camera=True)

    def _on_theme_selected(self, action):
        """Apply the chosen theme at once: Qt palette, 3-D view, console."""
        name = action.data()
        if name == self.theme_name:
            return
        self.theme_name = name
        QSettings().setValue("theme", name)  # read back at the next start (__main__.py)
        # Update view3d_theme first: _display_mesh reads the edge colour from it.
        self.view3d_theme = apply_theme(QApplication.instance(), name)
        self._apply_view3d_background()
        if self.mesh is not None:
            self._display_mesh(keep_camera=True)
        else:
            self.plotter.render()
        self._redraw_console()  # message colours belong to the theme
        self.log(f"Theme: {name}.")

    # ----------------------------------------------------------------- display

    def _show_mesh(self, mesh: SurfaceMesh):
        """Make `mesh` the displayed one: 3-D view, properties, tree, status."""
        self.mesh = mesh
        self._display_mesh()
        self._fill_properties()
        self._update_tree()
        self.statusBar().showMessage(
            f"{mesh.source.name} — {mesh.n_triangles} triangles, {mesh.n_points} nodes")
        self.log(f"Loaded {mesh.n_triangles} triangles, {mesh.n_points} nodes, "
                 f"{mesh.n_surfaces} surface(s).")

    def _clear_mesh(self):
        """Show no mesh (a project without one, or before any project)."""
        self.mesh = None
        self.plotter.clear_actors()
        self.plotter.render()
        self.properties.setRowCount(0)
        self.tree_items["Mesh"].takeChildren()
        self.statusBar().showMessage("No mesh in this project — File > Import mesh…")

    def _apply_view3d_background(self):
        """Vertical gradient of the theme behind the 3-D view."""
        self.plotter.set_background(self.view3d_theme["background"],
                                    top=self.view3d_theme["background_top"])

    def _display_mesh(self, keep_camera=False):
        camera = self.plotter.camera_position if keep_camera else None
        self.plotter.clear_actors()
        self.plotter.add_mesh(
            to_polydata(self.mesh),
            scalars="colour",           # one colour per Gmsh surface
            rgb=True,
            show_scalar_bar=False,
            show_edges=self._show_edges,
            edge_color=self.view3d_theme["edges"],
            line_width=0.5,
        )
        if camera is not None:
            self.plotter.camera_position = camera
        else:
            self.plotter.reset_camera()

    def _length(self, value_m: float) -> str:
        """A length in metres, shown in the display unit of the window."""
        return format_length(value_m, self.length_unit)

    def _fill_properties(self):
        m = self.mesh
        lo, hi = m.bounding_box()
        size = hi - lo
        shortest, longest = m.edge_length_range()
        length = self._length
        rows = [
            ("File", m.source.name),
            ("Nodes", f"{m.n_points}"),
            ("Triangles", f"{m.n_triangles}"),
            ("Surfaces", f"{m.n_surfaces}"),
            ("Shared edges (≈ unknowns)", f"{m.n_shared_edges()}"),
            ("Size x × y × z", f"{length(size[0])} × {length(size[1])} × {length(size[2])}"),
            ("Edge length min / max", f"{length(shortest)} / {length(longest)}"),
        ]
        self.properties.setRowCount(len(rows))
        for row, (name, value) in enumerate(rows):
            self.properties.setItem(row, 0, QTableWidgetItem(name))
            self.properties.setItem(row, 1, QTableWidgetItem(value))

    def _update_tree(self):
        item = self.tree_items["Mesh"]
        item.takeChildren()
        item.addChild(QTreeWidgetItem([self.mesh.source.name]))
        item.setExpanded(True)

    def log(self, message: str, level: str = "info"):
        """Write a message in the console. level: "info", "warning" or "error"."""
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
        self.plotter.close()  # release the VTK render window cleanly
        super().closeEvent(event)
