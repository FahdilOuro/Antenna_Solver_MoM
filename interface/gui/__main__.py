"""Entry point:  python -m interface.gui [project_folder]   (from the repository root)."""

import os
import sys

# pyvistaqt finds its Qt binding through `qtpy`, which picks PyQt5 first if it
# is installed (Spyder or some conda packages bring it). The interface is
# written for PySide6, and two Qt bindings in one process crash, so the binding
# is fixed here, before anything imports qtpy.
os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtWidgets import QApplication, QSplashScreen  # noqa: E402
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtGui import QIcon, QPainter, QPixmap  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402

from interface.gui import brand, i18n  # noqa: E402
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
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LEAT.HarmoLab")
    except (AttributeError, OSError):
        pass  # cosmetic only: never prevent the start


# Size of the start-up screen, in logical pixels (the loading SVG is 360 x 360).
SPLASH_SIZE = 360


def splash_pixmap(theme_name: str, device_pixel_ratio: float = 1.0) -> QPixmap:
    """The loading screen of the brand kit, rendered for the theme.

    Rendered at the screen's pixel density, so that it stays sharp on a
    high-DPI display. The SVG's dots are animated, but the window is built
    while the event loop waits, so the screen is shown as a still image.
    """
    path = brand.LOADING_DARK if theme_name == "Dark" else brand.LOADING_LIGHT
    side = round(SPLASH_SIZE * device_pixel_ratio)
    pixmap = QPixmap(side, side)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(path)).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(device_pixel_ratio)
    return pixmap


def main() -> int:
    _windows_taskbar_identity()
    app = QApplication(sys.argv)
    app.setApplicationName("HarmoLab")
    app.setOrganizationName("LEAT")
    # The logo as icon of every window (title bar, taskbar, dialogs). The light
    # variant has a dark outline, visible on both light and dark taskbars.
    app.setWindowIcon(QIcon(str(brand.LOGO_LIGHT)))

    # Theme chosen at the last run (saved by MainWindow._on_theme_selected).
    theme_name = QSettings().value("theme", "Light", type=str)
    if theme_name not in THEMES:  # unknown or corrupted value
        theme_name = "Light"

    # Language chosen at the last run (View > Language); English by default.
    language = QSettings().value(i18n.SETTINGS_KEY, i18n.DEFAULT_LANGUAGE, type=str)
    i18n.set_language(language if language in i18n.LANGUAGES else i18n.DEFAULT_LANGUAGE, app)

    # Start-up screen while the window and its 3-D view (VTK) are built.
    splash = QSplashScreen(splash_pixmap(theme_name, app.devicePixelRatio()))
    splash.show()
    app.processEvents()

    view3d_theme = apply_theme(app, theme_name)
    # Bundled fonts, before any window exists (widgets take the app font).
    console_font, font_problems = apply_fonts(app)

    window = MainWindow(view3d_theme=view3d_theme, theme_name=theme_name,
                        console_font=console_font)
    for problem in font_problems:
        window.log(f"{problem} (system font used instead)", "warning")
    window.show()
    splash.finish(window)  # closes the start-up screen once the window is up

    # Optional: a project folder on the command line is opened at start-up.
    if len(sys.argv) > 1:
        window.open_project(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
