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
