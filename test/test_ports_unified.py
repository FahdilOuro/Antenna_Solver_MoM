"""
R2: every port model is a real vector b_p on the RWG edges (solver.utils.ports).

  * enhanced_gap_port gives exactly the excitation of multiple_gap_sources;
  * port_results (Z_in = v / b^T I) agrees with rwg4.compute_port_results
    (Z_in from the complex power over the feeding edges);
  * delta-gap and enhanced-gap ports go through the same formulas and can be
    mixed, overlapping ports are refused.

The equivalences are algebraic (they hold for any I), so a random,
well-conditioned complex matrix stands in for Z: no impedance assembly needed.
"""

import warnings

import numpy as np
import pytest

from solver.optim.geometries.planar import tensor_grid_mesh
from solver.rwg.rwg4 import compute_port_results
from solver.utils.ports import (
    EnhancedGapPort, GapSourceError, GapSourceWarning, PortDefinitionError, enhanced_gap_port,
    excitation_vector, incidence_matrix, multiple_gap_sources, port_from_cut, port_results,
)

GAP = 0.007            # gap width: cuts the 5 mm cells, so partial triangles are exercised
WIDTH = 0.004          # strip narrower than the gap: no GapSourceWarning


def strip(width=WIDTH, n_width=2):
    """Strip along x in z = 0, 5 mm cells along x, grid line at x = 0."""
    xs = np.linspace(-0.05, 0.05, 21)
    return tensor_grid_mesh(xs, np.linspace(-width / 2, width / 2, n_width + 1))


def gap_port(m, x, name, axis="x", gap=GAP):
    return enhanced_gap_port(m.points, m.triangles, m.edges, m.vecteurs_rho, (x, 0.0, 0.0), axis,
                             gap, name)


def random_z(n, seed=0):
    """Complex symmetric, diagonally dominant: invertible and well conditioned."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return 0.05 * (a + a.T) + (n + 1j) * np.eye(n)


@pytest.fixture(scope="module")
def m():
    return strip()


# ------------------------------------------------- same excitation as before

def test_single_port_vector_equals_multiple_gap_sources(m):
    V_old, groups = multiple_gap_sources(m.triangles, m.edges, m.vecteurs_rho, 1.0,
                                         [[0.0, 0.0, 0.0]], "x", GAP, points=m.points)
    port = gap_port(m, 0.0, "feed")
    b = port.incidence_vector(m.edges)
    assert np.all(V_old.imag == 0)
    # Equal to rounding: multiple_gap_sources multiplies by the complex voltage
    # 1+0j, b_p is computed in real arithmetic; they differ by at most 1 ulp.
    np.testing.assert_allclose(b, V_old.real, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(port.edge_indices, groups[0])
    assert port.n_edges == groups[0].size
    assert np.any(b != 0)


def test_several_ports_with_amplitudes_and_phases(m):
    feeds = [[-0.03, 0.0, 0.0], [0.02, 0.0, 0.0]]
    amplitudes, phases = np.array([1.0, 2.5]), np.array([0.3, -1.1])
    V_old, groups = multiple_gap_sources(m.triangles, m.edges, m.vecteurs_rho, amplitudes, feeds,
                                         "x", GAP, phases=phases, points=m.points)
    ports = [gap_port(m, -0.03, "p1"), gap_port(m, 0.02, "p2")]
    V_new = excitation_vector(ports, m.edges, amplitudes * np.exp(1j * phases))
    np.testing.assert_allclose(V_new, V_old, rtol=1e-14, atol=1e-15 * np.abs(V_old).max())
    for port, group in zip(ports, groups):
        np.testing.assert_array_equal(port.edge_indices, group)


# ------------------------------------------------- same port results as before

@pytest.mark.parametrize("phases", [[0.0, 0.0], [0.3, -1.1]])
def test_port_results_match_compute_port_results(m, phases):
    feeds = [[-0.03, 0.0, 0.0], [0.02, 0.0, 0.0]]
    amplitudes, phases = np.array([1.0, 2.5]), np.array(phases)
    V, groups = multiple_gap_sources(m.triangles, m.edges, m.vecteurs_rho, amplitudes, feeds, "x",
                                     GAP, phases=phases, points=m.points)
    I = np.linalg.solve(random_z(m.n_edges), V)
    old = compute_port_results(V, I, groups, amplitudes, feeds, verbose=False)

    ports = [gap_port(m, -0.03, "p1"), gap_port(m, 0.02, "p2")]
    v = amplitudes * np.exp(1j * phases)
    new = port_results(ports, m.edges, I, v)

    for o, n, port, v_p, amp in zip(old, new, ports, v, amplitudes):
        np.testing.assert_allclose(n.impedance, o["impedance"], rtol=1e-12)
        np.testing.assert_allclose(n.power, o["power"], rtol=1e-12)
        # i_p is the physical b^T I; the former 'gap_current' carries e^{-j phase}
        np.testing.assert_allclose(n.current, port.incidence_vector(m.edges) @ I, rtol=1e-14)
        np.testing.assert_allclose(o["gap_current"], np.conj(v_p) / amp * n.current, rtol=1e-12)
        assert n.voltage == v_p


def test_delta_gap_port_uses_the_same_formula(m):
    port = port_from_cut(m.points, m.triangles, m.edges, (0.0, -WIDTH / 2, 0.0), (0.0, WIDTH / 2, 0.0),
                         direction=(1.0, 0.0, 0.0), name="cut")
    Z = random_z(m.n_edges, seed=1)
    a = port.incidence_vector(m.edges)
    I = np.linalg.solve(Z, excitation_vector([port], m.edges, [2.0]))
    (res,) = port_results([port], m.edges, I, [2.0])
    np.testing.assert_allclose(res.impedance, 1.0 / (a @ np.linalg.solve(Z, a)), rtol=1e-12)
    np.testing.assert_allclose(res.power, 0.5 * np.real(2.0 * np.conj(res.current)), rtol=1e-14)


# ------------------------------------------------- mixing and overlap

def test_mixed_models_in_one_incidence_matrix(m):
    cut = port_from_cut(m.points, m.triangles, m.edges, (0.02, -WIDTH / 2, 0.0),
                        (0.02, WIDTH / 2, 0.0), direction=(1.0, 0.0, 0.0), name="cut")
    gap = gap_port(m, -0.03, "gap")
    B = incidence_matrix([gap, cut], m.edges)
    assert B.shape == (m.n_edges, 2)
    np.testing.assert_array_equal(B[:, 0], gap.incidence_vector(m.edges))
    np.testing.assert_array_equal(B[:, 1], cut.incidence_vector(m.edges))


def test_overlapping_ports_are_refused(m):
    cut = port_from_cut(m.points, m.triangles, m.edges, (0.0, -WIDTH / 2, 0.0), (0.0, WIDTH / 2, 0.0),
                        direction=(1.0, 0.0, 0.0), name="cut")
    with pytest.raises(PortDefinitionError, match="share edge"):
        incidence_matrix([gap_port(m, 0.0, "gap"), cut], m.edges)
    with pytest.raises(PortDefinitionError, match="share edge"):
        excitation_vector([gap_port(m, 0.0, "a"), gap_port(m, 0.001, "b")], m.edges, [1, 1])


# ------------------------------------------------- errors and warnings

def test_no_edge_in_gap(m):
    with pytest.raises(GapSourceError, match="Port 'far'") as info:
        gap_port(m, 1.0, "far")
    assert isinstance(info.value, PortDefinitionError)   # one exception type for every model


@pytest.mark.parametrize("kwargs, match", [
    ({"axis": "w"}, "axis"),
    ({"gap": 0.0}, "gap_width"),
    ({"gap": -0.001}, "gap_width"),
    ({"gap": float("nan")}, "gap_width"),
])
def test_invalid_parameters(m, kwargs, match):
    with pytest.raises(PortDefinitionError, match=match):
        gap_port(m, 0.0, "p", **kwargs)


def test_invalid_feed_point(m):
    with pytest.raises(PortDefinitionError, match="feed_point"):
        enhanced_gap_port(m.points, m.triangles, m.edges, m.vecteurs_rho, (0.0, 0.0), "x", GAP, "p")


def test_warning_names_the_port_and_points_at_the_caller():
    wide = strip(width=0.02, n_width=4)                  # 20 mm strip, 7 mm gap
    with pytest.warns(GapSourceWarning, match="Port 'feed'") as record:
        gap_port(wide, 0.0, "feed")
    assert record[0].filename == __file__
    with pytest.warns(GapSourceWarning, match="Port 0") as record:
        multiple_gap_sources(wide.triangles, wide.edges, wide.vecteurs_rho, 1.0, [[0.0, 0.0, 0.0]],
                             "x", GAP, points=wide.points)
    assert record[0].filename == __file__


def test_no_warning_when_the_gap_spans_the_conductor(m):
    with warnings.catch_warnings():
        warnings.simplefilter("error", GapSourceWarning)
        gap_port(m, 0.0, "feed")


def test_enhanced_port_validation():
    common = dict(name="p", feed_point=(0, 0, 0), axis="x", gap_width=0.01)
    with pytest.raises(PortDefinitionError, match="weights"):
        EnhancedGapPort(edge_indices=[1, 2], weights=[0.1], **common)
    with pytest.raises(PortDefinitionError, match="non-finite"):
        EnhancedGapPort(edge_indices=[1], weights=[np.inf], **common)
    with pytest.raises(PortDefinitionError, match="no edge"):
        EnhancedGapPort(edge_indices=[], weights=[], **common)
    port = EnhancedGapPort(edge_indices=[3], weights=[0.5], **common)
    assert not port.weights.flags.writeable


def test_port_results_checks_and_zero_current(m):
    port = gap_port(m, 0.0, "feed")
    with pytest.raises(PortDefinitionError, match="voltage"):
        port_results([port], m.edges, np.zeros(m.n_edges), [1.0, 2.0])
    with pytest.raises(ValueError, match="current"):
        port_results([port], m.edges, np.zeros(3), [1.0])
    (res,) = port_results([port], m.edges, np.zeros(m.n_edges), [1.0])
    assert res.current == 0 and np.isinf(res.impedance)
