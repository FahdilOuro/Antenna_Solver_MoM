"""
Ports of an RWG mesh: where and how an antenna is fed.

One import point for every port model of the solver:

    from harmolab.utils.ports import EnhancedGap, DeltaGapCut, DeltaGapEdge, ...

specs         -- port specifications, geometry only (what the high-level solvers
                 take and what a project stores): EnhancedGap, DeltaGapCut,
                 DeltaGapEdge; resolve_ports places them on a mesh
core          -- Port (delta gap: RWG edges + signs), PortLike, incidence_matrix,
                 excitation_vector, port_results / PortResult, PortDefinitionError
delta_gap     -- delta-gap ports on a cut of mesh edges: port_from_cut, port_from_edge
enhanced_gap  -- enhanced gap source of Ding et al. 2013: enhanced_gap_port /
                 EnhancedGapPort, GapSourceError, GapSourceWarning

Every port is a real vector b_p on the RWG edges: V = B v, i = B^T I,
Z_in = v / i, whatever the model (see core.py).

    from harmolab.src.radiation_algorithm.radiation_algorithm import radiation_algorithm
    ports = [EnhancedGap("feed", feed_point=(0, 0, 0), axis="x", gap_width=1e-3)]
    result = radiation_algorithm(path, 2.4e9, ports, voltages=[1.0])
    result.ports[0].impedance

This is the only path to the ports: the former modules harmolab.optim.ports and
harmolab.utils.gap_source, the re-export by harmolab.optim, the feed arguments
(feed_point, voltage_amplitude, excitation_unit_vector, gap_width,
voltage_phase), multiple_gap_sources and rwg4.compute_port_results were removed.
"""

from harmolab.utils.ports.core import (
    Port, PortDefinitionError, PortLike, PortResult, excitation_vector, incidence_matrix,
    port_results,
)
from harmolab.utils.ports.delta_gap import port_from_cut, port_from_edge
from harmolab.utils.ports.enhanced_gap import (
    EnhancedGapPort, GapSourceError, GapSourceWarning, enhanced_gap_port,
)
from harmolab.utils.ports.specs import (
    DeltaGapCut, DeltaGapEdge, EnhancedGap, PortSpec, check_ports_and_voltages, resolve_ports,
)

__all__ = [
    "EnhancedGap", "DeltaGapCut", "DeltaGapEdge", "PortSpec",
    "resolve_ports", "check_ports_and_voltages",
    "Port", "PortDefinitionError", "PortLike", "PortResult",
    "incidence_matrix", "excitation_vector", "port_results",
    "port_from_cut", "port_from_edge",
    "EnhancedGapPort", "enhanced_gap_port",
    "GapSourceError", "GapSourceWarning",
]
