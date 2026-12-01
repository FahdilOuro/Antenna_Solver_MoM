"""
Every port model is a real vector b_p on the RWG edges (harmolab.utils.ports).

  * the excitation of several ports is the superposition V = sum_p v_p b_p;
  * port_results: Z_in = v / b^T I, and the port powers add up to the total
    input power 1/2 Re(V . I*) (energy identity);
  * delta-gap and enhanced-gap ports go through the same formulas and can be
    mixed, overlapping ports are refused.

(When R2 introduced these objects, they were checked against the former
multiple_gap_sources and rwg4.compute_port_results: same V to 1 ulp, same
Z_in and power to 1e-12. Both were removed in R3.)

The checks are algebraic (they hold for any I), so a random, well-conditioned
complex matrix stands in for Z: no impedance assembly needed.
"""

import warnings

import numpy as np
import pytest

from harmolab.optim.geometries.planar import tensor_grid_mesh
from harmolab.utils.ports import (
    EnhancedGapPort, GapSourceError, GapSourceWarning, PortDefinitionError, enhanced_gap_port,
    excitation_vector, incidence_matrix, port_from_cut, port_results,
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


# ------------------------------------------------- excitation

def test_single_port_vector(m):
    port = gap_port(m, 0.0, "feed")
    b = port.incidence_vector(m.edges)
    assert b.shape == (m.n_edges,) and b.dtype == np.float64
    assert set(np.flatnonzero(b).tolist()) <= set(port.edge_indices.tolist())  # 0 off the port
    assert port.n_edges > 0 and np.any(b != 0)
    # V = v b: a 2 V gap doubles every entry
    np.testing.assert_array_equal(excitation_vector([port], m.edges, [2.0]), 2.0 * b)


def test_several_ports_superpose(m):
    amplitudes, phases = np.array([1.0, 2.5]), np.array([0.3, -1.1])
    v = amplitudes * np.exp(1j * phases)
    ports = [gap_port(m, -0.03, "p1"), gap_port(m, 0.02, "p2")]
    V = excitation_vector(ports, m.edges, v)
    expected = v[0] * ports[0].incidence_vector(m.edges) + v[1] * ports[1].incidence_vector(m.edges)
    np.testing.assert_allclose(V, expected, rtol=1e-15, atol=0)


# ------------------------------------------------- port results

@pytest.mark.parametrize("phases", [[0.0, 0.0], [0.3, -1.1]])
def test_port_results_formulas_and_energy_identity(m, phases):
    amplitudes, phases = np.array([1.0, 2.5]), np.array(phases)
    v = amplitudes * np.exp(1j * phases)
    ports = [gap_port(m, -0.03, "p1"), gap_port(m, 0.02, "p2")]
    V = excitation_vector(ports, m.edges, v)
    I = np.linalg.solve(random_z(m.n_edges), V)
    results = port_results(ports, m.edges, I, v)

    for r, port, v_p in zip(results, ports, v):
        i_p = port.incidence_vector(m.edges) @ I
        assert r.name == port.name and r.voltage == v_p
        np.testing.assert_allclose(r.current, i_p, rtol=1e-14)
        np.testing.assert_allclose(r.impedance, v_p / i_p, rtol=1e-14)
        s = 0.5 * v_p * np.conj(i_p)
        np.testing.assert_allclose([r.power, r.reactive_power], [s.real, s.imag], rtol=1e-14)
    # The ports share no edge, so their powers add up to 1/2 Re(V . I*).
    total = 0.5 * np.real(V @ np.conj(I))
    np.testing.assert_allclose(sum(r.power for r in results), total, rtol=1e-12)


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
    # pytest.warns records every warning of the block: another one (a
    # ResourceWarning of an earlier test, emitted when the garbage collector
    # runs here) can come first. Only the GapSourceWarning is checked.
    gap_warnings = [w for w in record if issubclass(w.category, GapSourceWarning)]
    assert gap_warnings[0].filename == __file__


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
