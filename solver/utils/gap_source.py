"""
Former location of the enhanced gap source, moved to
solver.utils.ports.enhanced_gap so that every port model is in one place.

This module only re-exports the same objects, so that existing imports
(notebooks, scripts, `from solver.utils.gap_source import *`) keep working.
New code imports solver.utils.ports. Note: patching a name here (e.g.
monkeypatch in a test) does not change the real module; patch
solver.utils.ports.enhanced_gap instead.
"""

from solver.utils.ports.enhanced_gap import (  # noqa: F401
    GapSourceError, GapSourceWarning, multiple_gap_sources,
    _clip_polygon_to_box, _gap_fractions, _polygon_area_centroid,
    _warn_if_conductor_crosses_gap_outside_window,
)

__all__ = ["GapSourceError", "GapSourceWarning", "multiple_gap_sources"]
