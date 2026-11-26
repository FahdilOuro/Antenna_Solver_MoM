"""
Ports of an RWG mesh: where and how an antenna is fed.

One import point for every port model of the solver:

    from solver.utils.ports import port_from_cut, enhanced_gap_port, port_results, ...

core          -- Port (delta gap: RWG edges + signs), PortLike, incidence_matrix,
                 excitation_vector, port_results / PortResult, PortDefinitionError
delta_gap     -- delta-gap ports on a cut of mesh edges: port_from_cut, port_from_edge
enhanced_gap  -- enhanced gap source of Ding et al. 2013: enhanced_gap_port /
                 EnhancedGapPort, multiple_gap_sources, GapSourceError, GapSourceWarning

Every port is a real vector b_p on the RWG edges: V = B v, i = B^T I,
Z_in = v / i, whatever the model (see core.py).

This is the only path: the former modules solver.optim.ports and
solver.utils.gap_source were removed, and solver.optim no longer re-exports
the port names.
"""

from solver.utils.ports.core import (
    Port, PortDefinitionError, PortLike, PortResult, excitation_vector, incidence_matrix,
    port_results,
)
from solver.utils.ports.delta_gap import port_from_cut, port_from_edge
from solver.utils.ports.enhanced_gap import (
    EnhancedGapPort, GapSourceError, GapSourceWarning, enhanced_gap_port, multiple_gap_sources,
)

__all__ = [
    "Port", "PortDefinitionError", "PortLike", "PortResult",
    "incidence_matrix", "excitation_vector", "port_results",
    "port_from_cut", "port_from_edge",
    "EnhancedGapPort", "enhanced_gap_port",
    "GapSourceError", "GapSourceWarning", "multiple_gap_sources",
]
