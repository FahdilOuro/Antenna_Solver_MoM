"""
The port models moved to solver.utils.ports (refactor R1). The former module
paths stay as re-exports: they must give the very same objects, so that
notebooks, scripts and `import *` users see no difference.
"""

import solver.optim as optim
import solver.optim.ports as old_optim_ports
import solver.rwg.rwg4 as rwg4
import solver.utils.gap_source as old_gap_source
import solver.utils.ports as ports
from solver.utils.ports import core, delta_gap, enhanced_gap

PUBLIC = [
    "Port", "PortDefinitionError", "incidence_matrix", "port_from_cut", "port_from_edge",
    "GapSourceError", "GapSourceWarning", "multiple_gap_sources",
]


def test_package_exports():
    assert sorted(ports.__all__) == sorted(PUBLIC)
    assert ports.Port is core.Port
    assert ports.port_from_cut is delta_gap.port_from_cut
    assert ports.multiple_gap_sources is enhanced_gap.multiple_gap_sources


def test_old_optim_ports_path():
    for name in ("Port", "PortDefinitionError", "incidence_matrix", "port_from_cut", "port_from_edge"):
        assert getattr(old_optim_ports, name) is getattr(ports, name), name
        assert getattr(optim, name) is getattr(ports, name), name   # solver.optim re-export
    # private helpers some notebooks may use
    assert old_optim_ports._edge_signs is delta_gap._edge_signs
    assert old_optim_ports._unit is core._unit


def test_old_gap_source_path():
    for name in ("GapSourceError", "GapSourceWarning", "multiple_gap_sources"):
        assert getattr(old_gap_source, name) is getattr(ports, name), name
    assert old_gap_source._gap_fractions is enhanced_gap._gap_fractions


def test_star_import_of_gap_source():
    namespace = {}
    exec("from solver.utils.gap_source import *", namespace)
    for name in ("GapSourceError", "GapSourceWarning", "multiple_gap_sources"):
        assert namespace[name] is getattr(ports, name), name


def test_rwg4_namespace_keeps_gap_source_names():
    # `from solver.rwg.rwg4 import *` (radiation and scattering algorithms)
    # used to bring these names through rwg4's own star import.
    for name in ("GapSourceError", "GapSourceWarning", "multiple_gap_sources"):
        assert getattr(rwg4, name) is getattr(ports, name), name


def test_exceptions_keep_their_bases():
    assert issubclass(ports.PortDefinitionError, ValueError)
    assert issubclass(ports.GapSourceError, ValueError)
    assert issubclass(ports.GapSourceWarning, UserWarning)
