"""
solver.utils.ports is the only path to the port models.

The former modules (solver.optim.ports, solver.utils.gap_source) and the
re-export of the port names by solver.optim were removed on purpose: these
tests keep them from coming back unnoticed.
"""

import importlib

import pytest

import solver.optim as optim
import solver.utils.ports as ports
from solver.utils.ports import core, delta_gap, enhanced_gap

PUBLIC = [
    "Port", "PortDefinitionError", "PortLike", "PortResult",
    "incidence_matrix", "excitation_vector", "port_results",
    "port_from_cut", "port_from_edge",
    "EnhancedGapPort", "enhanced_gap_port",
    "GapSourceError", "GapSourceWarning", "multiple_gap_sources",
]


def test_package_exports():
    assert sorted(ports.__all__) == sorted(PUBLIC)
    for name in PUBLIC:
        assert hasattr(ports, name), name
    assert ports.Port is core.Port
    assert ports.port_from_cut is delta_gap.port_from_cut
    assert ports.multiple_gap_sources is enhanced_gap.multiple_gap_sources


@pytest.mark.parametrize("old_module", ["solver.optim.ports", "solver.utils.gap_source"])
def test_former_modules_are_gone(old_module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old_module)


def test_optim_does_not_reexport_ports():
    for name in PUBLIC:
        assert not hasattr(optim, name), f"solver.optim.{name} should not exist"


def test_exceptions_keep_their_bases():
    assert issubclass(ports.PortDefinitionError, ValueError)
    assert issubclass(ports.GapSourceError, ports.PortDefinitionError)  # one type for every model
    assert issubclass(ports.GapSourceError, ValueError)
    assert issubclass(ports.GapSourceWarning, UserWarning)
