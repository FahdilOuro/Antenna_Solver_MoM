"""harmolab/efield/far_field.py: the far-field limit of the dipole model of efield1-3."""

import numpy as np
import pytest

from harmolab.efield.far_field import (
    CUTS, FarFieldPattern, angles_of, cut_directions, far_field_components,
    far_field_from_dipoles, far_field_vectors, integrate_over_sphere, pattern_grid,
    polarisation_component, spherical_basis,
)
from harmolab.utils.fields.dipole_parameters import compute_e_h_field

ETA = 376.73
K = 2 * np.pi            # wavelength 1 m


@pytest.fixture
def dipoles():
    rng = np.random.default_rng(1)
    center = rng.uniform(-0.1, 0.1, (3, 25))
    moment = rng.normal(size=(3, 25)) + 1j * rng.normal(size=(3, 25))
    return moment, center


def test_limit_of_the_full_dipole_field(dipoles):
    """r e^{jkr} E(r) of efield1's dipole field tends to F(r_hat)."""
    moment, center = dipoles
    distance = 1e5
    directions = spherical_basis(np.array([0.3, 1.2, 2.5]), np.array([0.1, 2.0, -1.4]))[0]
    far = far_field_vectors(directions, K, ETA, moment, center)
    for i in range(directions.shape[1]):
        point = distance * directions[:, i]
        e_field, *_ = compute_e_h_field(point, ETA, 1j * K, moment, center)
        near = distance * np.exp(1j * K * distance) * e_field
        np.testing.assert_allclose(near, far[:, i], rtol=1e-4, atol=1e-4 * np.abs(far).max())


def test_short_dipole_directivity_and_power():
    """A z-directed Hertzian dipole: D = 1.5 sin^2 theta, P = eta k^2 |I l|^2 / (12 pi)."""
    moment = np.array([[0.0], [0.0], [2e-3 + 1e-3j]])
    pattern = far_field_from_dipoles(3e8, K, ETA, moment, np.zeros((3, 1)))
    expected_power = ETA * K ** 2 * np.abs(moment[2, 0]) ** 2 / (12 * np.pi)
    assert pattern.radiated_power == pytest.approx(expected_power, rel=1e-3)
    d_max, theta, _ = pattern.max_directivity()
    assert d_max == pytest.approx(1.5, rel=1e-3) and theta == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(pattern.directivity(), 1.5 * np.sin(pattern.theta[:, None]) ** 2
                               * np.ones_like(pattern.phi), atol=2e-3)
    assert np.abs(pattern.f_phi).max() < 1e-12 * np.abs(pattern.f_theta).max()   # E_theta only


def test_circular_polarisation_on_the_axis():
    """m = x - j y radiates pure RHCP along +z (IEEE, e^{+j omega t})."""
    moment = np.array([[1.0], [-1j], [0.0]])
    f_theta, f_phi = far_field_components(np.array([0.0]), np.array([0.0]), K, ETA,
                                          moment, np.zeros((3, 1)))
    rhcp = polarisation_component(f_theta, f_phi, "rhcp")
    lhcp = polarisation_component(f_theta, f_phi, "lhcp")
    assert lhcp[0] < 1e-12 * rhcp[0]
    total = polarisation_component(f_theta, f_phi)
    assert total[0] == pytest.approx(rhcp[0] + lhcp[0])
    with pytest.raises(ValueError):
        polarisation_component(f_theta, f_phi, "x")


def test_cuts_follow_the_ieee_angles():
    for cut, (u0, u90) in CUTS.items():
        directions = cut_directions(cut, np.deg2rad([0.0, 90.0]))
        np.testing.assert_allclose(directions[:, 0], u0, atol=1e-15)
        np.testing.assert_allclose(directions[:, 1], u90, atol=1e-15)
    theta, phi = angles_of(cut_directions("phi=90", np.deg2rad([30.0])))
    assert np.rad2deg(theta[0]) == pytest.approx(30.0) and np.rad2deg(phi[0]) == pytest.approx(90.0)


def test_cut_components_keep_the_plane_basis_at_the_poles():
    """A y dipole on the yz cut radiates E_theta only, the poles included (the
    theta and phi vectors of the plane, not those of atan2(0, 0) = 0)."""
    moment = np.array([[0.0], [1.0], [0.0]])
    pattern = far_field_from_dipoles(3e8, K, ETA, moment, np.zeros((3, 1)), theta_step_deg=10,
                                     phi_step_deg=10, cut_step_deg=5)
    angles, f_theta, f_phi = pattern.cuts["phi=90"]
    assert np.abs(f_phi).max() < 1e-12 * np.abs(f_theta).max()
    assert angles[0] == 0.0 and np.abs(f_theta[0]) > 0          # the field at the pole: E_theta


def test_maximum_at_a_pole_reports_phi_zero():
    moment = np.array([[1.0], [-1j], [0.0]])                      # broadside along +-z
    pattern = far_field_from_dipoles(3e8, K, ETA, moment, np.zeros((3, 1)), theta_step_deg=10,
                                     phi_step_deg=10, cut_step_deg=5)
    _, theta, phi = pattern.max_directivity()
    assert np.sin(theta) < 1e-9 and phi == 0.0


def test_sphere_integral_of_one_is_four_pi():
    theta, phi = pattern_grid(5.0, 5.0)
    assert integrate_over_sphere(theta, phi, np.ones((theta.size, phi.size))) == \
        pytest.approx(4 * np.pi, rel=2e-3)


def test_save_and_load(tmp_path, dipoles):
    moment, center = dipoles
    pattern = far_field_from_dipoles(1e9, K, ETA, moment, center, theta_step_deg=10,
                                     phi_step_deg=10, cut_step_deg=5)
    pattern.save(tmp_path / "ff.npz")
    again = FarFieldPattern.load(tmp_path / "ff.npz")
    assert again.radiated_power == pattern.radiated_power and set(again.cuts) == set(CUTS)
    np.testing.assert_array_equal(again.f_theta, pattern.f_theta)
    np.testing.assert_array_equal(again.cuts["phi=0"][2], pattern.cuts["phi=0"][2])
    angles, intensity = again.cut_intensity("theta=90", "phi")
    assert angles.shape == intensity.shape == (73,)
