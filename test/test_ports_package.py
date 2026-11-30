"""
harmolab.utils.ports is the only path to the port models, and port
specifications are the only way to feed the high-level solvers.

Removed on purpose, and kept from coming back unnoticed by these tests:
  * the modules harmolab.optim.ports and harmolab.utils.gap_source, and the
    re-export of the port names by harmolab.optim (R1);
  * multiple_gap_sources and rwg4.compute_port_results, and the feed
    arguments feed_point / voltage_amplitude / excitation_unit_vector /
    gap_width / voltage_phase of the solvers (R3).
"""

import importlib
import inspect

import pytest

import harmolab.optim as optim
import harmolab.rwg.rwg4 as rwg4
import harmolab.utils.ports as ports
from harmolab.src.radiation_algorithm.radiation_algorithm import radiation_algorithm
from harmolab.src.scattering_algorithm.scattering_algorithm import scattering_algorithm
from harmolab.utils.frequency_sweep import frequency_sweep
from harmolab.utils.refinement.h_refinement_loop import run_radiation_refinement, run_refinement_cycle
from harmolab.utils.ports import core, delta_gap, enhanced_gap, specs

PUBLIC = [
    "EnhancedGap", "DeltaGapCut", "DeltaGapEdge", "PortSpec",
    "resolve_ports", "check_ports_and_voltages",
    "Port", "PortDefinitionError", "PortLike", "PortResult",
    "incidence_matrix", "excitation_vector", "port_results",
    "port_from_cut", "port_from_edge",
    "EnhancedGapPort", "enhanced_gap_port",
    "GapSourceError", "GapSourceWarning",
]
OLD_FEED_ARGUMENTS = {"feed_point", "voltage_amplitude", "excitation_unit_vector", "gap_width",
                      "voltage_phase"}


def test_package_exports():
    assert sorted(ports.__all__) == sorted(PUBLIC)
    for name in PUBLIC:
        assert hasattr(ports, name), name
    assert ports.Port is core.Port
    assert ports.port_from_cut is delta_gap.port_from_cut
    assert ports.enhanced_gap_port is enhanced_gap.enhanced_gap_port
    assert ports.EnhancedGap is specs.EnhancedGap


@pytest.mark.parametrize("old_module", ["harmolab.optim.ports", "harmolab.utils.gap_source"])
def test_former_modules_are_gone(old_module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old_module)


def test_optim_does_not_reexport_ports():
    for name in PUBLIC:
        assert not hasattr(optim, name), f"harmolab.optim.{name} should not exist"


def test_former_functions_are_gone():
    for module in (ports, enhanced_gap):
        assert not hasattr(module, "multiple_gap_sources")
    for name in ("multiple_gap_sources", "compute_port_results"):
        assert not hasattr(rwg4, name), f"harmolab.rwg.rwg4.{name} should not exist"


@pytest.mark.parametrize("function", [
    radiation_algorithm, frequency_sweep, rwg4.calculate_current_radiation,
    run_radiation_refinement, run_refinement_cycle, scattering_algorithm,
])
def test_no_old_feed_arguments(function):
    params = set(inspect.signature(function).parameters)
    assert not params & OLD_FEED_ARGUMENTS, f"{function.__name__}: {params & OLD_FEED_ARGUMENTS}"


@pytest.mark.parametrize("function", [
    radiation_algorithm, frequency_sweep, rwg4.calculate_current_radiation, run_radiation_refinement,
])
def test_solvers_take_ports_and_voltages(function):
    params = inspect.signature(function).parameters
    assert "ports" in params and "voltages" in params
    assert params["ports"].default is inspect.Parameter.empty      # required
    assert params["voltages"].default is inspect.Parameter.empty


def test_exceptions_keep_their_bases():
    assert issubclass(ports.PortDefinitionError, ValueError)
    assert issubclass(ports.GapSourceError, ports.PortDefinitionError)  # one type for every model
    assert issubclass(ports.GapSourceError, ValueError)
    assert issubclass(ports.GapSourceWarning, UserWarning)
