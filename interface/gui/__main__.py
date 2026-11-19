"""Entry point:  python -m interface.gui [project_folder]   (from the repository root)."""

import os
import sys

# pyvistaqt finds its Qt binding through `qtpy`, which picks PyQt5 first if it
# is installed (Spyder or some conda packages bring it). The interface is
# written for PySide6, and two Qt bindings in one process crash, so the binding
# is fixed here, before anything imports qtpy.
os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402

from interface.gui import brand  # noqa: E402
from interface.gui.fonts import apply_fonts  # noqa: E402
from interface.gui.main_window import MainWindow  # noqa: E402
from interface.gui.theme import THEMES, apply_theme  # noqa: E402


def _windows_taskbar_identity() -> None:
    """Give the process its own identity in the Windows taskbar.

    Without it, Windows groups the window with python.exe and shows the
    Python icon instead of the application's. No effect on other systems.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LEAT.AntennaSolverMoM")
    except (AttributeError, OSError):
        pass  # cosmetic only: never prevent the start


def main() -> int:
    _windows_taskbar_identity()
    app = QApplication(sys.argv)
    app.setApplicationName("Antenna Solver MoM")
    app.setOrganizationName("LEAT")
    # The logo as icon of every window (title bar, taskbar, dialogs). The light
    # variant has a dark outline, visible on both light and dark taskbars.
    app.setWindowIcon(QIcon(str(brand.LOGO_LIGHT)))

    # Theme chosen at the last run (saved by MainWindow._on_theme_selected).
    theme_name = QSettings().value("theme", "Light", type=str)
    if theme_name not in THEMES:  # unknown or corrupted value
        theme_name = "Light"

    view3d_theme = apply_theme(app, theme_name)
    # Bundled fonts, before any window exists (widgets take the app font).
    console_font, font_problems = apply_fonts(app)

    window = MainWindow(view3d_theme=view3d_theme, theme_name=theme_name,
                        console_font=console_font)
    for problem in font_problems:
        window.log(f"{problem} (system font used instead)", "warning")
    window.show()

    # Optional: a project folder on the command line is opened at start-up.
    if len(sys.argv) > 1:
        window.open_project(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
