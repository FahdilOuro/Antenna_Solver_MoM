"""
Port specifications (harmolab.utils.ports.specs): geometry only, checked when
created, placed on a mesh by resolve_ports.
"""

import numpy as np
import pytest

from harmolab.optim.geometries.planar import tensor_grid_mesh
from harmolab.utils.ports import (
    DeltaGapCut, DeltaGapEdge, EnhancedGap, EnhancedGapPort, GapSourceError, Port,
    PortDefinitionError, check_ports_and_voltages, enhanced_gap_port, port_from_cut, resolve_ports,
)

WIDTH = 0.004


@pytest.fixture(scope="module")
def m():
    """Strip along x, 5 mm cells, grid line at x = 0 and x = 0.02."""
    return tensor_grid_mesh(np.linspace(-0.05, 0.05, 21), np.linspace(-WIDTH / 2, WIDTH / 2, 3))


def mesh_args(m):
    return m.points, m.triangles, m.edges, m.vecteurs_rho


# ------------------------------------------------- creation

def test_specs_store_plain_values():
    g = EnhancedGap("feed", feed_point=np.array([0, 0, 0]), axis="x", gap_width="0.007")
    assert g.feed_point == (0.0, 0.0, 0.0) and isinstance(g.feed_point, tuple)
    assert g.gap_width == 0.007
    assert hash(g) == hash(EnhancedGap("feed", (0, 0, 0), "x", 0.007))   # frozen, comparable
    c = DeltaGapCut("cut", p_start=[0, -1, 0], p_end=[0, 1, 0], direction=[2, 0, 0])
    np.testing.assert_array_equal(c.location, [0, 0, 0])                  # middle of the cut
    e = DeltaGapEdge("edge", point=(1, 2, 3), direction=(0, 0, 1))
    np.testing.assert_array_equal(e.location, [1, 2, 3])


@pytest.mark.parametrize("make, match", [
    (lambda: EnhancedGap("", (0, 0, 0), "x", 0.01), "name"),
    (lambda: EnhancedGap(None, (0, 0, 0), "x", 0.01), "name"),
    (lambda: EnhancedGap("p", (0, 0), "x", 0.01), "feed_point"),
    (lambda: EnhancedGap("p", (0, 0, np.nan), "x", 0.01), "feed_point"),
    (lambda: EnhancedGap("p", "abc", "x", 0.01), "feed_point"),
    (lambda: EnhancedGap("p", (0, 0, 0), "w", 0.01), "axis"),
    (lambda: EnhancedGap("p", (0, 0, 0), "x", 0.0), "gap_width"),
    (lambda: EnhancedGap("p", (0, 0, 0), "x", -1), "gap_width"),
    (lambda: EnhancedGap("p", (0, 0, 0), "x", "wide"), "gap_width"),
    (lambda: DeltaGapCut("p", (0, 0, 0), (0, 1, 0), (0, 0, 0)), "direction"),
    (lambda: DeltaGapCut("p", (0, 0, 0), (0, 1), (1, 0, 0)), "p_end"),
    (lambda: DeltaGapEdge("p", (0, 0, 0), (0, 0, 0)), "direction"),
    (lambda: DeltaGapEdge("p", (0, 0, 0), (1, 0, 0), orientation_tol=0), "orientation_tol"),
])
def test_invalid_specs_fail_at_creation(make, match):
    with pytest.raises(PortDefinitionError, match=match):
        make()


# ------------------------------------------------- resolution on a mesh

def test_enhanced_gap_resolves_like_enhanced_gap_port(m):
    spec = EnhancedGap("feed", (0.0, 0.0, 0.0), "x", 0.007)
    port = spec.resolve(*mesh_args(m))
    direct = enhanced_gap_port(*mesh_args(m), (0.0, 0.0, 0.0), "x", 0.007, "feed")
    assert isinstance(port, EnhancedGapPort)
    np.testing.assert_array_equal(port.incidence_vector(m.edges), direct.incidence_vector(m.edges))


def test_delta_gap_cut_resolves_like_port_from_cut(m):
    spec = DeltaGapCut("cut", (0.0, -WIDTH / 2, 0.0), (0.0, WIDTH / 2, 0.0), (1.0, 0.0, 0.0))
    port = spec.resolve(*mesh_args(m))
    direct = port_from_cut(m.points, m.triangles, m.edges, spec.p_start, spec.p_end,
                           spec.direction, "cut")
    assert isinstance(port, Port)
    np.testing.assert_array_equal(port.incidence_vector(m.edges), direct.incidence_vector(m.edges))


def test_delta_gap_edge_resolves_to_one_edge(m):
    port = DeltaGapEdge("edge", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).resolve(*mesh_args(m))
    assert port.n_edges == 1


def test_resolve_ports_mixed_models(m):
    specs = [EnhancedGap("gap", (-0.03, 0.0, 0.0), "x", 0.007),
             DeltaGapCut("cut", (0.02, -WIDTH / 2, 0.0), (0.02, WIDTH / 2, 0.0), (1.0, 0.0, 0.0))]
    ports = resolve_ports(specs, *mesh_args(m))
    assert [p.name for p in ports] == ["gap", "cut"]
    assert isinstance(ports[0], EnhancedGapPort) and isinstance(ports[1], Port)


def test_resolve_ports_errors(m):
    with pytest.raises(PortDefinitionError, match="At least one port"):
        resolve_ports([], *mesh_args(m))
    with pytest.raises(GapSourceError, match="Port 'far'"):
        resolve_ports([EnhancedGap("far", (1.0, 0.0, 0.0), "x", 0.007)], *mesh_args(m))
    overlapping = [EnhancedGap("gap", (0.0, 0.0, 0.0), "x", 0.007),
                   DeltaGapCut("cut", (0.0, -WIDTH / 2, 0.0), (0.0, WIDTH / 2, 0.0), (1.0, 0.0, 0.0))]
    with pytest.raises(PortDefinitionError, match="share edge"):
        resolve_ports(overlapping, *mesh_args(m))


# ------------------------------------------------- cheap checks (before any mesh)

def test_check_ports_and_voltages():
    ports = [EnhancedGap("a", (0, 0, 0), "x", 0.01), EnhancedGap("b", (1, 0, 0), "x", 0.01)]
    specs, v = check_ports_and_voltages(ports, [1, 2 * np.exp(1j)])
    assert specs == ports and v.dtype == complex and v.shape == (2,)

    with pytest.raises(PortDefinitionError, match="At least one port"):
        check_ports_and_voltages([], [])
    with pytest.raises(PortDefinitionError, match="one complex voltage per port"):
        check_ports_and_voltages(ports, [1.0])
    with pytest.raises(PortDefinitionError, match="finite"):
        check_ports_and_voltages(ports, [1.0, np.inf])
    with pytest.raises(PortDefinitionError, match="unique"):
        check_ports_and_voltages([ports[0], ports[0]], [1, 1])
    with pytest.raises(PortDefinitionError, match="not a port specification"):
        check_ports_and_voltages([(0, 0, 0)], [1])
