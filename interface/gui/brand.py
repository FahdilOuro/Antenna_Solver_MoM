"""Visual identity of HarmoLab: colours and logo (brand kit v2).

Single source of the brand colours for the interface. They come from the
brand kit (brand/README.md at the root of the repository, where the reference
logo files are) and the documentation site uses the same values
(documentation/source/_static/css/custom.css): the interface and the
documentation look like one product.

The mark is a coiled snake, its body a gradient from deep navy through blue to
cyan, crossed by an orange arrow. Meaning kept everywhere: blue to cyan is the
structure and its current, orange is what drives it (a port, an incident
wave). Every theme colour in theme.py is one of these values or a tint of them.
"""

from pathlib import Path

LOGO_DIR = Path(__file__).resolve().parent / "resources" / "logo"
# Application icon: the mark on a white or a night rounded square.
LOGO_LIGHT = LOGO_DIR / "harmolab-app-light.svg"
LOGO_DARK = LOGO_DIR / "harmolab-app-dark.svg"
# One-colour versions, for small or single-colour uses.
LOGO_MONO_LIGHT = LOGO_DIR / "harmolab-app-monochrome-light.svg"
LOGO_MONO_DARK = LOGO_DIR / "harmolab-app-monochrome-dark.svg"
# Start-up screen: mark, wordmark and tagline (and loading dots).
LOADING_LIGHT = LOGO_DIR / "harmolab-loading-light.svg"
LOADING_DARK = LOGO_DIR / "harmolab-loading-dark.svg"

# --- Colours of the kit -----------------------------------------------------------
NAVY = "#0B2D5B"         # wordmark "Harmo" (light): text on light backgrounds
NIGHT = "#061A35"        # background of the dark logo files
DEEP = "#062653"         # start of the snake gradient
BLUE = "#087FB5"         # middle of the snake gradient (graphics: 4.46:1 on white)
CYAN = "#12C5E7"         # end of the snake gradient
LAB_CYAN = "#16B9DD"     # wordmark "Lab": accents, links on dark backgrounds
AMBER = "#F6A623"        # start of the arrow gradient
ORANGE = "#F07818"       # end of the arrow gradient: the excitation (graphics only on white)
MUTED = "#59738D"        # tagline, light
MUTED_DARK = "#B7C9DD"   # tagline, dark
PAPER = "#F5F9FF"        # wordmark "Harmo" (dark): text on dark backgrounds

# --- Tints and shades derived from the kit, for text and backgrounds ---------------
BLUE_TEXT = "#0771A2"    # BLUE darkened: readable as text on white (5.39:1)
ORANGE_TEXT = "#B35300"  # ORANGE darkened: readable as text on white (5.06:1)
BLUE_BG = "#E3F1FA"      # very light blue background
ORANGE_BG = "#FDEFE2"
BLUE_BG_DARK = "#0A2A4F"  # raised surface of the dark theme
NIGHT_DEEP = "#04132A"    # deepest background of the dark theme (inputs, lists)

# --- Mesh surfaces in the 3-D view -------------------------------------------------
# One colour per Gmsh surface, cycled: blues and cyans of the snake first, then
# muted tones of the same lightness, so that the edges stay visible on all of
# them. No orange: orange marks the ports, as the arrow of the logo.
SURFACE_COLOURS = (
    "#3E95C8",  # snake blue, lightened so that dark edges stay visible
    "#5BC8DE",  # snake cyan
    "#7A8CA3",  # slate
    "#4FA3A0",  # teal
    "#9B7BC0",  # violet
    "#8FAA55",  # olive
    "#C9758F",  # rose
    "#C9A24A",  # sand
)
