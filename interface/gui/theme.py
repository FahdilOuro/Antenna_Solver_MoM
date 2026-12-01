"""Color theme definitions for the GUI of the application.

This module defines the color themes used in the GUI. Every colour is a brand
colour or a tint of one (interface/gui/brand.py), so the interface matches the
logo and the documentation.
"""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from interface.gui import brand

#-----------------------------------------------------------------------
# 1- Dictionary of color themes
#
# Text colours meet WCAG AA (contrast >= 4.5 with their background); this is
# checked by test/interface/test_theme.py.
#-----------------------------------------------------------------------
LIGHT_THEME = {
    # Qt standard palette colors
    "Window":            "#F4F7FB",          # very light tint of the logo blue
    "WindowText":        brand.INK,
    "Base":              "#FFFFFF",
    "AlternateBase":     "#EEF3F9",
    "Text":              brand.INK,
    "Button":            brand.TPLUS_BG,
    "ButtonText":        brand.INK,
    "Highlight":         brand.TPLUS,        # selection, menus: logo blue
    "HighlightedText":   "#FFFFFF",
    "Accent":            brand.TPLUS,
    "ToolTipBase":       brand.INK,
    "ToolTipText":       "#FFFFFF",
    "PlaceholderText":   "#56677E",
    "Link":              brand.TPLUS,
    "LinkVisited":       brand.TMINUS_TEXT,
    # Relief (borders and bevels drawn by the Fusion style)
    "Light":             "#FFFFFF",
    "Midlight":          "#EEF3F9",
    "Mid":               "#C3D2E4",
    "Dark":              "#8FA5BF",
    "Shadow":            "#56677E",
    # Disabled colors
    "DisabledText":      "#8A9AB0",
    # Brand accents (dock titles, table headers, see style_sheet())
    "AccentBg":          brand.TPLUS_BG,
    # Console messages
    "LogMuted":          "#56677E",          # time stamps
    "LogWarning":        brand.TMINUS_TEXT,  # logo amber, darkened for text
    "LogError":          "#B42318",
    # 3D View colors (vertical gradient, bottom -> top)
    "View3DBackground":    "#FFFFFF",
    "View3DBackgroundTop": brand.TPLUS_BG,
    # Edges: a slate blue between the ink and the surface colours, soft
    # enough that a dense mesh keeps the colour of its surfaces.
    "View3DEdges":         "#2E5584",
    # Ports (feed edge, arrow, label): the logo's arrow colour, the ink, so
    # that a port stands out on every surface colour.
    "View3DPort":          brand.INK,
    "View3DText":          brand.INK,        # labels and colour bar of the view
}

DARK_THEME = {
    "Window":            brand.NIGHT,        # the arrow of the dark logo
    "WindowText":        brand.INK_DARK,
    "Base":              "#0B1522",
    "AlternateBase":     "#13233A",
    "Text":              brand.INK_DARK,
    "Button":            "#1A2C45",
    "ButtonText":        brand.INK_DARK,
    "Highlight":         brand.TPLUS_DARK,
    "HighlightedText":   brand.NIGHT,        # dark text on the light blue
    "Accent":            brand.TPLUS_DARK,
    "ToolTipBase":       brand.INK_DARK,
    "ToolTipText":       brand.NIGHT,
    "PlaceholderText":   "#8597AE",
    "Link":              brand.TPLUS_DARK,
    "LinkVisited":       brand.TMINUS_DARK,
    # Relief
    "Light":             "#3A5272",
    "Midlight":          "#2A3F5C",
    "Mid":               "#22354F",
    "Dark":              "#0A1320",
    "Shadow":            "#050A12",
    # Disabled colors
    "DisabledText":      "#5A6B82",
    # Brand accents
    "AccentBg":          brand.TPLUS_BG_DARK,
    # Console messages
    "LogMuted":          "#8597AE",
    "LogWarning":        brand.TMINUS_DARK,
    "LogError":          "#FF8A80",
    # 3D View colors (vertical gradient, bottom -> top)
    "View3DBackground":    "#0B1522",
    "View3DBackgroundTop": brand.TPLUS_BG_DARK,
    "View3DEdges":         "#1C3452",    # soft, see the light theme
    "View3DPort":          "#FFFFFF",        # brightest: stands out on the surfaces
    "View3DText":          brand.INK_DARK,
}

THEMES = {
    "Light": LIGHT_THEME,
    "Dark": DARK_THEME,
}

#------------------------------------------------------------------------
# 2) Key mapping from dict to QPalette.ColorRole
#
# Only keys that are real QPalette.ColorRole values go here. "DisabledText"
# is a colour of the Disabled *group* (set by hand in build_palette); the
# "AccentBg", "Log*" and "View3D*" colours are not palette roles (style sheet,
# console, PyVista view).
#------------------------------------------------------------------------
_ROLE_MAP = {
    "Window":          QPalette.ColorRole.Window,
    "WindowText":      QPalette.ColorRole.WindowText,
    "Base":            QPalette.ColorRole.Base,
    "AlternateBase":   QPalette.ColorRole.AlternateBase,
    "Text":            QPalette.ColorRole.Text,
    "Button":          QPalette.ColorRole.Button,
    "ButtonText":      QPalette.ColorRole.ButtonText,
    "Highlight":       QPalette.ColorRole.Highlight,
    "HighlightedText": QPalette.ColorRole.HighlightedText,
    "Accent":          QPalette.ColorRole.Accent,
    "ToolTipBase":     QPalette.ColorRole.ToolTipBase,
    "ToolTipText":     QPalette.ColorRole.ToolTipText,
    "PlaceholderText": QPalette.ColorRole.PlaceholderText,
    "Link":            QPalette.ColorRole.Link,
    "LinkVisited":     QPalette.ColorRole.LinkVisited,
    "Light":           QPalette.ColorRole.Light,
    "Midlight":        QPalette.ColorRole.Midlight,
    "Mid":             QPalette.ColorRole.Mid,
    "Dark":            QPalette.ColorRole.Dark,
    "Shadow":          QPalette.ColorRole.Shadow,
}

def build_palette(colors: dict) -> QPalette:
    """Build a QPalette from a dictionary of colors.

    Args:
        colors (dict): A dictionary mapping color roles to color values.

    Returns:
        QPalette: The constructed QPalette.
    """
    palette = QPalette()

    # All three groups start with the same colors; Disabled then gets its
    # own text colours below. (Setting every role in every group means no
    # role is left to the system palette, which could be light in a dark theme.)
    for key, role in _ROLE_MAP.items():
        color = QColor(colors[key])
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive,
                      QPalette.ColorGroup.Disabled):
            palette.setColor(group, role, color)

    # Disabled colors
    disabled_text = QColor(colors["DisabledText"])
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText, QPalette.ColorRole.HighlightedText,
                 QPalette.ColorRole.PlaceholderText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, disabled_text)
    palette.setColor(QPalette.ColorGroup.Disabled,
                     QPalette.ColorRole.Highlight, QColor(colors["Button"]))

    return palette


def style_sheet(colors: dict) -> str:
    """Brand touches that a palette cannot express.

    Kept small on purpose: a style sheet replaces the style's drawing for the
    widgets it targets. No font here, so the application font (fonts.py) stays.
    """
    return f"""
    QDockWidget::title {{
        background: {colors["AccentBg"]};
        border-left: 3px solid {colors["Highlight"]};
        padding: 5px 8px;
    }}
    QDockWidget {{
        color: {colors["WindowText"]};
    }}
    QHeaderView::section {{
        background: {colors["AccentBg"]};
        color: {colors["WindowText"]};
        padding: 4px 6px;
        border: none;
        border-right: 1px solid {colors["Mid"]};
        border-bottom: 2px solid {colors["Highlight"]};
    }}
    QStatusBar {{
        border-top: 1px solid {colors["Mid"]};
    }}
    """

#------------------------------------------------------------------------
# 3) Function to apply a theme to the application
#------------------------------------------------------------------------
def apply_theme(app: QApplication, name: str) -> dict:
    """Apply a color theme to the application.

    Args:
        app (QApplication): The application instance.
        name (str): The name of the theme to apply. Must be one of the keys in THEMES.

    Returns:
        dict: The colours of the 3-D view: "background" (bottom of the
        gradient), "background_top", "edges", "port" and "text".

    Raises:
        ValueError: If the specified theme name is not found in THEMES.
    """
    if name not in THEMES:
        raise ValueError(f"Unknown theme {name!r}; available: {', '.join(THEMES)}")
    colors = THEMES[name]

    # The style is set once. Setting it again (at each theme switch) makes Qt
    # re-apply the system fonts of item views (tree, table headers: Segoe UI
    # on Windows), which replaced the bundled font (fonts.py). A dynamic
    # property records it, because app.style().name() is empty once a style
    # sheet wraps the style.
    if not app.property("harmolab_style_set"):
        app.setStyle("Fusion")
        app.setProperty("harmolab_style_set", True)
    app.setPalette(build_palette(colors))
    app.setStyleSheet(style_sheet(colors))

    return view3d_colours(name)


def view3d_colours(name: str) -> dict:
    """Colours of the 3-D view for theme `name`, without applying anything."""
    colors = THEMES[name]
    return {
        "background":     colors["View3DBackground"],
        "background_top": colors["View3DBackgroundTop"],
        "edges":          colors["View3DEdges"],
        "port":           colors["View3DPort"],
        "text":           colors["View3DText"],
    }
