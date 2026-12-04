"""Color theme definitions for the GUI of the application.

This module defines the color themes used in the GUI. Every colour is a brand
colour or a tint of one (interface/gui/brand.py, brand kit v2), so the
interface matches the logo and the documentation.
"""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from interface.gui import brand

# White tick of the checked boxes (style_sheet); Qt style sheets want "/".
CHECK_ICON = (brand.LOGO_DIR.parent / "icons" / "check.svg").as_posix()

#-----------------------------------------------------------------------
# 1- Dictionary of color themes
#
# Text colours meet WCAG AA (contrast >= 4.5 with their background); this is
# checked by test/interface/test_theme.py.
#-----------------------------------------------------------------------
LIGHT_THEME = {
    # Qt standard palette colors
    "Window":            brand.PAPER,        # the kit's paper white, a hint of blue
    "WindowText":        brand.NAVY,
    "Base":              "#FFFFFF",
    "AlternateBase":     "#EEF5FB",
    "Text":              brand.NAVY,
    "Button":            brand.BLUE_BG,
    "ButtonText":        brand.NAVY,
    "Highlight":         brand.BLUE_TEXT,    # selection, menus: snake blue, readable
    "HighlightedText":   "#FFFFFF",
    "Accent":            brand.BLUE_TEXT,
    "ToolTipBase":       brand.NAVY,
    "ToolTipText":       "#FFFFFF",
    "PlaceholderText":   brand.MUTED,
    "Link":              brand.BLUE_TEXT,
    "LinkVisited":       brand.ORANGE_TEXT,
    # Relief (borders and bevels drawn by the Fusion style)
    "Light":             "#FFFFFF",
    "Midlight":          "#EEF5FB",
    "Mid":               "#C9D7E5",          # the kit's separator line
    "Dark":              "#8FA5BF",
    "Shadow":            brand.MUTED,
    # Disabled colors
    "DisabledText":      "#8A9AB0",
    # Brand accents (dock titles, table headers, see style_sheet())
    "AccentBg":          brand.BLUE_BG,
    # Check boxes and radio items of menus and dialogs (style_sheet()): an
    # outline that shows without hovering, a filled box when checked.
    "CheckBorder":       brand.MUTED,
    "CheckFill":         brand.BLUE_TEXT,    # with a white tick (resources/icons/check.svg)
    # Console messages
    "LogMuted":          brand.MUTED,        # time stamps
    "LogWarning":        brand.ORANGE_TEXT,  # the arrow's orange, darkened for text
    "LogError":          "#B42318",
    # 3D View colors (vertical gradient, bottom -> top)
    "View3DBackground":    "#FFFFFF",
    "View3DBackgroundTop": brand.BLUE_BG,
    # Edges: a navy between the text and the surface colours, soft enough
    # that a dense mesh keeps the colour of its surfaces.
    "View3DEdges":         "#24507E",
    # Ports (feed edge, arrow): the orange of the logo's arrow, vivid on the
    # blue and cyan surfaces (which never use orange). The port being placed
    # in the port dialog is drawn in a bright yellow, to stand apart.
    "View3DPort":          brand.ORANGE,
    "View3DPortPreview":   "#FFD21F",
    "View3DText":          brand.NAVY,       # labels and colour bar of the view
    # Plots of results (polar cuts, ...), drawn in place of the 3-D view.
    "PlotBackground":      "#FFFFFF",
    "PlotGrid":            "#C9D7E5",
    "PlotLine1":           brand.BLUE_TEXT,   # main curve
    "PlotLine2":           "#B07000",         # amber, darkened for white (4.0:1)
    "PlotLine3":           brand.NAVY,
}

DARK_THEME = {
    "Window":            brand.NIGHT,        # background of the dark logo
    "WindowText":        brand.PAPER,
    "Base":              brand.NIGHT_DEEP,
    "AlternateBase":     "#0A2140",
    "Text":              brand.PAPER,
    "Button":            brand.BLUE_BG_DARK,
    "ButtonText":        brand.PAPER,
    "Highlight":         brand.LAB_CYAN,     # the wordmark's "Lab"
    "HighlightedText":   brand.NIGHT,        # dark text on the cyan
    "Accent":            brand.LAB_CYAN,
    "ToolTipBase":       brand.PAPER,
    "ToolTipText":       brand.NIGHT,
    "PlaceholderText":   "#8597AE",
    "Link":              brand.LAB_CYAN,
    "LinkVisited":       brand.AMBER,
    # Relief
    "Light":             "#2E4D72",
    "Midlight":          "#1D3A5E",
    "Mid":               "#42617E",          # the kit's separator line (dark)
    "Dark":              "#030D1D",
    "Shadow":            "#01060F",
    # Disabled colors
    "DisabledText":      "#5E7591",
    # Brand accents
    "AccentBg":          brand.BLUE_BG_DARK,
    "CheckBorder":       brand.MUTED_DARK,
    "CheckFill":         brand.BLUE,         # white tick: 4.46:1
    # Console messages
    "LogMuted":          "#8597AE",
    "LogWarning":        brand.AMBER,
    "LogError":          "#FF8A80",
    # 3D View colors (vertical gradient, bottom -> top)
    "View3DBackground":    brand.NIGHT_DEEP,
    "View3DBackgroundTop": brand.BLUE_BG_DARK,
    "View3DEdges":         "#123459",    # soft, see the light theme
    "View3DPort":          brand.ORANGE,     # see the light theme
    "View3DPortPreview":   "#FFD21F",
    "View3DText":          brand.PAPER,
    "PlotBackground":      brand.NIGHT_DEEP,
    "PlotGrid":            "#42617E",
    "PlotLine1":           brand.LAB_CYAN,
    "PlotLine2":           brand.AMBER,
    "PlotLine3":           brand.PAPER,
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
    QMenu {{
        background: {colors["Base"]};
        color: {colors["Text"]};
        border: 1px solid {colors["Mid"]};
        padding: 4px 0px;
    }}
    QMenu::item {{
        padding: 5px 28px 5px 32px;     /* left: room for the indicator */
        background: transparent;
    }}
    QMenu::item:selected {{
        background: {colors["Highlight"]};
        color: {colors["HighlightedText"]};
    }}
    QMenu::item:disabled {{
        color: {colors["DisabledText"]};
    }}
    QMenu::separator {{
        height: 1px;
        background: {colors["Mid"]};
        margin: 4px 8px;
    }}
    QMenu::icon, QMenu::indicator {{
        left: 9px;
    }}
    QMenu::indicator, QCheckBox::indicator {{
        width: 12px;
        height: 12px;
        border: 2px solid {colors["CheckBorder"]};
        background: {colors["Base"]};
    }}
    QMenu::indicator:non-exclusive, QCheckBox::indicator {{
        border-radius: 3px;
    }}
    QMenu::indicator:exclusive {{
        border-radius: 8px;
    }}
    QMenu::indicator:non-exclusive:checked, QCheckBox::indicator:checked {{
        border-color: {colors["CheckFill"]};
        background: {colors["CheckFill"]};
        image: url("{CHECK_ICON}");
    }}
    QMenu::indicator:exclusive:checked {{
        width: 6px;           /* same outer size: 6 + 2 * 5 = 12 + 2 * 2 */
        height: 6px;
        border: 5px solid {colors["CheckFill"]};
        background: #FFFFFF;
    }}
    QCheckBox::indicator:disabled {{
        border-color: {colors["DisabledText"]};
        background: {colors["Window"]};
    }}
    QCheckBox::indicator:checked:disabled {{
        background: {colors["DisabledText"]};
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
        gradient), "background_top", "edges", "port", "port_preview" and "text";
        and of the result plots: "plot_background", "plot_grid", "plot_lines".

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
        "port_preview":   colors["View3DPortPreview"],
        "text":           colors["View3DText"],
        "plot_background": colors["PlotBackground"],
        "plot_grid":      colors["PlotGrid"],
        "plot_lines":     (colors["PlotLine1"], colors["PlotLine2"], colors["PlotLine3"]),
    }
