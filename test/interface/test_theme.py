"""Themes (interface/gui/theme.py): complete, brand colours, readable text."""

import os
import re

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from interface.gui import brand  # noqa: E402
from interface.gui.theme import THEMES, _ROLE_MAP, apply_theme  # noqa: E402

HEX = re.compile(r"#[0-9A-Fa-f]{6}")


def luminance(colour: str) -> float:
    """Relative luminance (WCAG 2)."""
    channels = []
    for i in (1, 3, 5):
        c = int(colour[i:i + 2], 16) / 255
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# (text, background) pairs that must be readable: WCAG AA, contrast >= 4.5.
READABLE = [
    ("WindowText", "Window"), ("Text", "Base"), ("Text", "AlternateBase"),
    ("ButtonText", "Button"), ("HighlightedText", "Highlight"),
    ("ToolTipText", "ToolTipBase"), ("PlaceholderText", "Base"),
    ("Link", "Base"), ("LinkVisited", "Base"), ("WindowText", "AccentBg"),
    ("LogMuted", "Base"), ("LogWarning", "Base"), ("LogError", "Base"),
]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_themes_have_the_same_keys():
    keys = [set(theme) for theme in THEMES.values()]
    assert all(k == keys[0] for k in keys)
    assert set(_ROLE_MAP) <= keys[0]


@pytest.mark.parametrize("name", THEMES)
def test_values_are_hex_colours(name):
    for key, value in THEMES[name].items():
        assert HEX.fullmatch(value), f"{name}.{key} = {value!r}"


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("text, background", READABLE)
def test_text_is_readable(name, text, background):
    colours = THEMES[name]
    ratio = contrast(colours[text], colours[background])
    assert ratio >= 4.5, f"{name}: {text} on {background} = {ratio:.2f}"


def test_brand_colours_are_used():
    assert THEMES["Light"]["Highlight"] == brand.BLUE_TEXT
    assert THEMES["Dark"]["Highlight"] == brand.LAB_CYAN
    assert THEMES["Light"]["Text"] == brand.NAVY
    assert THEMES["Dark"]["Window"] == brand.NIGHT


@pytest.mark.parametrize("name", THEMES)
def test_apply_theme(app, name):
    view3d = apply_theme(app, name)
    assert set(view3d) == {"background", "background_top", "edges", "port", "port_preview",
                           "text", "plot_background", "plot_grid", "plot_lines"}
    assert app.palette().highlight().color().name().upper() == THEMES[name]["Highlight"].upper()
    assert "QDockWidget::title" in app.styleSheet()


def test_theme_switch_keeps_bundled_font(app):
    """Switching theme must not bring back the system font of item views.

    Re-setting the Fusion style at each switch did that on Windows (tree and
    table headers in Segoe UI). The offscreen platform used by the tests has
    no per-class system fonts, so there this only checks the outcome; the
    Windows case was verified on the real platform.
    """
    from PySide6.QtGui import QFontInfo
    from PySide6.QtWidgets import QTreeWidget

    from interface.gui.fonts import apply_fonts

    apply_theme(app, "Light")
    apply_fonts(app)
    tree = QTreeWidget()
    for name in ("Dark", "Light", "Dark"):
        apply_theme(app, name)
        tree.ensurePolished()
        assert QFontInfo(tree.font()).family() == "Iosevka Aile"
    assert app.property("harmolab_style_set")


def test_logo_files_load(app):
    for path in (brand.LOGO_LIGHT, brand.LOGO_DARK, brand.LOGO_MONO_LIGHT, brand.LOGO_MONO_DARK,
                 brand.LOADING_LIGHT, brand.LOADING_DARK):
        assert path.is_file()
        assert not QIcon(str(path)).pixmap(32, 32).isNull(), f"{path.name}: SVG not rendered"


# Check boxes and radio items (menus, dialogs) must show without hovering:
# WCAG 1.4.11, contrast >= 3 for the parts of a control.
VISIBLE = [("CheckBorder", "Base"), ("CheckBorder", "Window"), ("CheckFill", "Base"),
           ("CheckFill", "Window"),
           # curves of the result plots on their background
           ("PlotLine1", "PlotBackground"), ("PlotLine2", "PlotBackground"),
           ("PlotLine3", "PlotBackground")]


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("mark, background", VISIBLE)
def test_check_boxes_are_visible(name, mark, background):
    colours = THEMES[name]
    ratio = contrast(colours[mark], colours[background])
    assert ratio >= 3, f"{name}: {mark} on {background} = {ratio:.2f}"


@pytest.mark.parametrize("name", THEMES)
def test_check_tick_is_drawn(app, name):
    from interface.gui.theme import CHECK_ICON, style_sheet

    assert contrast("#FFFFFF", THEMES[name]["CheckFill"]) >= 3   # the white tick
    assert not QIcon(CHECK_ICON).pixmap(16, 16).isNull()
    assert f'url("{CHECK_ICON}")' in style_sheet(THEMES[name])
