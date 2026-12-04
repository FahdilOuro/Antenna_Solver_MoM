"""Conversion of interface.core objects into PyVista objects for the 3-D view."""

import numpy as np
import pyvista as pv

from interface.core import SurfaceMesh
from interface.gui.brand import SURFACE_COLOURS as _BRAND_SURFACE_COLOURS


def _hex_to_rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


# RGB colours, one per Gmsh surface (cycled when there are more surfaces),
# from the brand palette: the snake's blue and cyan first, no orange (ports).
SURFACE_COLOURS = np.array([_hex_to_rgb(c) for c in _BRAND_SURFACE_COLOURS], dtype=np.uint8)


def to_polydata(mesh: SurfaceMesh) -> pv.PolyData:
    """Build a PyVista surface from a SurfaceMesh.

    VTK stores the faces as one flat array: for every triangle, the number of
    vertices (3) followed by the three vertex indices -> [3, i, j, k, 3, ...].
    The Gmsh surface number is attached to each triangle as cell data so that
    the view can colour the mesh by surface.
    """
    n = mesh.n_triangles
    faces = np.hstack([np.full((n, 1), 3, dtype=np.int64), mesh.triangles.astype(np.int64)]).ravel()
    polydata = pv.PolyData(mesh.points, faces)
    polydata.cell_data["surface"] = mesh.surface_tags

    # One colour per surface, computed here rather than through a colour map:
    # PyVista's "categorical" option was removed in recent versions (0.49).
    _, index = np.unique(mesh.surface_tags, return_inverse=True)
    polydata.cell_data["colour"] = SURFACE_COLOURS[index % len(SURFACE_COLOURS)]
    return polydata


# Name of the cell array holding the surface current density |J|; it is also
# the title of the colour bar: short, so that it is not cut at the window's
# edge, and without "|", which VTK's font does not draw.
CURRENT_SCALARS = "J (A/m)"


def current_polydata(mesh: SurfaceMesh, density: np.ndarray) -> pv.PolyData:
    """The mesh with |J| per triangle (A/m) as cell data CURRENT_SCALARS.

    `density` comes from the solver in the order of its triangles, which is
    the order of `mesh.triangles` (interface/core/simulation.py, SolverMesh).
    """
    density = np.asarray(density, dtype=float).reshape(-1)
    if density.size != mesh.n_triangles:
        raise ValueError(f"{density.size} current values for {mesh.n_triangles} triangles")
    polydata = to_polydata(mesh)
    polydata.cell_data[CURRENT_SCALARS] = density
    return polydata


def view_scale(mesh: SurfaceMesh) -> float:
    """A length for glyphs: 1/12 of the diagonal of the mesh's bounding box."""
    lo, hi = mesh.bounding_box()
    return float(np.linalg.norm(hi - lo)) / 12 or 1.0


def port_glyphs(placement, scale: float) -> tuple[pv.PolyData, pv.PolyData]:
    """The feed edge of a port (a line) and an arrow, of length `scale`, at the
    middle of that edge along the direction of positive current.

    `placement` is an interface.core.simulation.PortPlacement.
    """
    a, b = placement.endpoints
    edge = pv.Line(a, b)
    start = placement.midpoint - 0.5 * scale * placement.direction
    arrow = pv.Arrow(start=start, direction=placement.direction, scale=scale,
                     tip_length=0.3, tip_radius=0.08, shaft_radius=0.025)
    return edge, arrow


# --- Standard views ----------------------------------------------------------------
# FreeCAD's convention (a CAD tool, one key per face): 0 isometric, 1 front,
# 2 top, 3 right, 4 rear, 5 bottom, 6 left; z up. "Front" looks along +y (the
# camera is on the -y side), so x points right in front and top views.
# key -> (label, shortcut digit, direction from the target to the camera, view-up)
STANDARD_VIEWS = {
    "isometric": ("Isometric", "0", (1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
    "front":     ("Front",     "1", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "top":       ("Top",       "2", (0.0, 0.0, 1.0),  (0.0, 1.0, 0.0)),
    "right":     ("Right",     "3", (1.0, 0.0, 0.0),  (0.0, 0.0, 1.0)),
    "rear":      ("Rear",      "4", (0.0, 1.0, 0.0),  (0.0, 0.0, 1.0)),
    "bottom":    ("Bottom",    "5", (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "left":      ("Left",      "6", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}
DEFAULT_VIEW = "isometric"


def set_standard_view(plotter, key: str) -> None:
    """Point the camera of `plotter` along a standard view and fit the scene."""
    _, _, direction, up = STANDARD_VIEWS[key]
    plotter.view_vector(direction, viewup=up)
    plotter.reset_camera()


# --- Colour maps of |J| --------------------------------------------------------------
def _harmolab_colormap():
    """The snake of the logo: deep navy -> blue -> cyan -> near white.

    Sequential (lightness increases with |J|) and without orange, so that the
    ports, drawn in the orange of the arrow, stay visible on the map.
    """
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "harmolab", ["#123F73", "#087FB5", "#12C5E7", "#E6FAFF"])


# key -> label. "harmolab" is built here; the others are matplotlib's.
COLORMAPS = {
    "harmolab": "HarmoLab",          # navy to cyan, the colours of the logo
    "viridis": "Viridis",
    "turbo": "Turbo",
    "jet": "Jet",
}
DEFAULT_COLORMAP = "harmolab"


def colormap(key: str):
    """What PyVista's `cmap` takes for the colour map `key` of COLORMAPS."""
    if key not in COLORMAPS:
        raise ValueError(f"Unknown colour map {key!r}; known: {', '.join(COLORMAPS)}")
    return _harmolab_colormap() if key == "harmolab" else key
