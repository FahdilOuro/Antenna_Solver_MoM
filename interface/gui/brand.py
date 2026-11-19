"""Visual identity of Antenna Solver MoM: colours and logo.

Single source of the brand colours for the interface. They come from the logo
(resources/logo/*.svg) and from the documentation site, which uses the same
values (documentation/source/_static/css/custom.css, branch
feature/interactive-documentation): the interface and the documentation look
like one product.

The logo is a pair of RWG triangles: T+ in blue, T- in amber, an outline in
ink, and the current arrow crossing their common edge. Every theme colour in
theme.py is one of these values or a tint of them.
"""

from pathlib import Path

LOGO_DIR = Path(__file__).resolve().parent / "resources" / "logo"
LOGO_LIGHT = LOGO_DIR / "antenna_solver_logo_light.svg"  # for light backgrounds
LOGO_DARK = LOGO_DIR / "antenna_solver_logo_dark.svg"    # for dark backgrounds

# --- Logo, light variant ------------------------------------------------------
TPLUS = "#2563A6"        # blue, triangle T+
TMINUS = "#E28A36"       # amber, triangle T- (graphics only: too light for text)
INK = "#142B45"          # navy outline

# --- Logo, dark variant -------------------------------------------------------
TPLUS_DARK = "#79B5FF"
TMINUS_DARK = "#F2AA68"
INK_DARK = "#D9E6F5"
NIGHT = "#101D2E"        # the arrow of the dark logo: background of the dark theme

# --- Tints used by the documentation ------------------------------------------
TPLUS_BG = "#E4EEFA"         # light blue background
TMINUS_TEXT = "#A85A12"      # amber darkened to be readable as text on white
TMINUS_BG = "#FBEEDF"
TPLUS_BG_DARK = "#15263C"
TMINUS_BG_DARK = "#33240F"

# --- Mesh surfaces in the 3-D view ---------------------------------------------
# One colour per Gmsh surface, cycled. The first two are the logo's T+ and T-
# (a two-surface antenna looks like the logo); the others are muted tones of
# the same lightness, so that the edges stay visible on all of them.
SURFACE_COLOURS = (
    "#4F8AD1",  # T+ blue, lightened so that dark edges stay visible
    TMINUS,     # T- amber
    "#4FA3A0",  # teal
    "#9B7BC0",  # violet
    "#8FAA55",  # olive
    "#C9758F",  # rose
    "#C9A24A",  # sand
    "#7A8CA3",  # slate
)
