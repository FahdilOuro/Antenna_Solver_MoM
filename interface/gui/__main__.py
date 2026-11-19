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

from interface.gui.fonts import apply_fonts  # noqa: E402
from interface.gui.main_window import MainWindow  # noqa: E402
from interface.gui.theme import THEMES, apply_theme  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Antenna Solver MoM")
    app.setOrganizationName("LEAT")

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
        window.log(f"Warning: {problem} (system font used instead)")
    window.show()

    # Optional: a project folder on the command line is opened at start-up.
    if len(sys.argv) > 1:
        window.open_project(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
