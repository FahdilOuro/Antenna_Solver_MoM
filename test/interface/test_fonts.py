"""Bundled fonts (interface/gui/fonts.py): files present, loaded, applied."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no window needed
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo  # noqa: E402

from interface.gui import fonts  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_font_files_and_licence_are_shipped():
    for name in fonts.UI_FONT_FILES + fonts.MONO_FONT_FILES:
        path = fonts.FONT_DIR / name
        assert path.is_file(), path
        assert path.stat().st_size < 1_000_000, f"{name}: use the reduced file"
    assert (fonts.FONT_DIR / "OFL.md").is_file()  # required by the licence


def test_apply_fonts_uses_bundled_iosevka(app):
    console_font, problems = fonts.apply_fonts(app)
    assert problems == []
    # QFontInfo gives the font really used (Qt silently substitutes a missing one).
    # Iosevka Aile is not installed on the system: it can only come from the bundle.
    assert QFontInfo(app.font()).family() == "Iosevka Aile"
    assert app.font().pointSize() == fonts.UI_POINT_SIZE
    assert QFontInfo(console_font).family() == "Iosevka"
    assert QFontInfo(console_font).fixedPitch()


def test_missing_files_are_reported_not_raised(app, monkeypatch, tmp_path):
    monkeypatch.setattr(fonts, "FONT_DIR", tmp_path)  # empty folder
    before = app.font()
    console_font, problems = fonts.apply_fonts(app)
    assert len(problems) == 4 and all("not loaded" in p for p in problems)
    assert app.font() == before  # application font unchanged
    # Fallback: the system's fixed-width font, with a monospace hint. (Whether
    # it renders fixed-width depends on the platform: Courier New on Windows,
    # but the "offscreen" platform of the tests has no real fixed font, so
    # QFontInfo(...).fixedPitch() would only pass if an earlier test had
    # registered Iosevka.)
    system_fixed = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    assert console_font.family() == system_fixed.family()
    assert console_font.styleHint() == QFont.StyleHint.Monospace
