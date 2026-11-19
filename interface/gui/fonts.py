"""Fonts bundled with the interface (see resources/fonts/README.md).

Iosevka Aile is the default font of the whole application; Iosevka (fixed
width) is used for the console. The font files are shipped in the repository
and registered for this process only, so the interface looks the same on every
machine, with or without the fonts installed.
"""

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

# Located from this file, not from the working directory: the application may
# be started from anywhere.
FONT_DIR = Path(__file__).resolve().parent / "resources" / "fonts"

UI_FONT_FILES = ("IosevkaAile-Regular.ttf", "IosevkaAile-Bold.ttf")
MONO_FONT_FILES = ("Iosevka-Regular.ttf", "Iosevka-Bold.ttf")

# In points (not pixels), so that the Windows display scaling still applies.
# Iosevka is narrow: 10 pt reads about like the 9 pt system font.
UI_POINT_SIZE = 10
MONO_POINT_SIZE = 10


def _register(files, problems: list[str]) -> str | None:
    """Register font files; return their family name, or None if none loaded."""
    families = []
    for name in files:
        path = FONT_DIR / name
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id == -1:  # missing or unreadable file
            problems.append(f"Font file not loaded: {path}")
            continue
        for family in QFontDatabase.applicationFontFamilies(font_id):
            if family not in families:
                families.append(family)
    # The real family name is read from the files, never written by hand.
    return families[0] if families else None


def apply_fonts(app: QApplication) -> tuple[QFont, list[str]]:
    """Make Iosevka Aile the application font; return the console font.

    Must be called after the QApplication exists and before the windows are
    created. Never raises for a font problem: the system fonts are kept and
    the problem is returned in the list of messages (the caller logs it).

    Returns (fixed-width font for the console, messages).
    """
    problems: list[str] = []

    ui_family = _register(UI_FONT_FILES, problems)
    if ui_family is not None:
        app.setFont(QFont(ui_family, UI_POINT_SIZE))

    mono_family = _register(MONO_FONT_FILES, problems)
    if mono_family is not None:
        mono = QFont(mono_family, MONO_POINT_SIZE)
    else:
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    mono.setStyleHint(QFont.StyleHint.Monospace)  # fallback stays fixed-width

    return mono, problems
