"""
Ports of an RWG mesh: where and how an antenna is fed.

One import point for every port model of the solver:

    from solver.utils.ports import port_from_cut, multiple_gap_sources, ...

core          -- Port (RWG edges + signs), incidence_matrix, PortDefinitionError
delta_gap     -- delta-gap ports on a cut of mesh edges: port_from_cut, port_from_edge
enhanced_gap  -- enhanced gap source of Ding et al. 2013: multiple_gap_sources,
                 GapSourceError, GapSourceWarning

This is the only path: the former modules solver.optim.ports and
solver.utils.gap_source were removed, and solver.optim no longer re-exports
the port names.
"""

from solver.utils.ports.core import Port, PortDefinitionError, incidence_matrix
from solver.utils.ports.delta_gap import port_from_cut, port_from_edge
from solver.utils.ports.enhanced_gap import (
    GapSourceError, GapSourceWarning, multiple_gap_sources,
)

__all__ = [
    "Port", "PortDefinitionError", "incidence_matrix",
    "port_from_cut", "port_from_edge",
    "GapSourceError", "GapSourceWarning", "multiple_gap_sources",
]
