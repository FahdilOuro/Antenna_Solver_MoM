"""
Former location of the delta-gap port model, moved to solver.utils.ports
(core.py and delta_gap.py) so that the whole solver can use it, not only
solver.optim.

This module only re-exports the same objects, so that existing imports
(notebooks, scripts) keep working. New code imports solver.utils.ports.
Note: patching a name here (e.g. monkeypatch in a test) does not change the
real module; patch solver.utils.ports.core / .delta_gap instead.
"""

from solver.utils.ports.core import (  # noqa: F401
    Port, PortDefinitionError, incidence_matrix, _points_array, _unit,
)
from solver.utils.ports.delta_gap import (  # noqa: F401
    _PARALLEL_TOL, _SIGN_ZERO_RTOL, _distance_to_segment, _edge_signs,
    port_from_cut, port_from_edge,
)

__all__ = ["Port", "PortDefinitionError", "port_from_cut", "port_from_edge", "incidence_matrix"]
