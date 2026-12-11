"""Trajectories, mirror reflectivity and groove profiles."""

from pathlib import Path

import numpy as np
import periodictable
import pytest
from periodictable import xsf

import xreticolo as xr
from xreticolo.materials import _HC_EV_M

DATA = Path(__file__).parent / "data"


def _has_octave():
    try:
        xr.find_octave_cli()
    except xr.OctaveNotFoundError:
        return False
    return True


needs_octave = pytest.mark.skipif(not _has_octave(), reason="GNU Octave not found")


# --- constant-deviation trajectory ---

def test_constant_deviation_matches_reference_table():
    E_eV, alpha_deg, beta_abs_deg, lambda_nm, included_deg = np.loadtxt(
        DATA / "constant_deviation_200lpmm_6deg.csv", delimiter=",", comments="#"
    ).T
    alpha, beta, theta = xr.constant_deviation_trajectory(E_eV, 200e3, np.radians(6))
    # the table used hc = 1239.854 eV nm, we use CODATA 1239.842: ~5e-6 deg apart
    assert np.degrees(alpha) == pytest.approx(alpha_deg, abs=1e-5)
    assert -np.degrees(beta) == pytest.approx(beta_abs_deg, abs=1e-5)
    assert np.degrees(theta) == pytest.approx(included_deg / 2)


def test_constant_deviation_satisfies_grating_equation():
    E_eV = np.array([100.0, 806.0, 2000.0])
    g, deviation = 1200e3, np.radians(4)
    alpha, beta, theta = xr.constant_deviation_trajectory(E_eV, g, deviation, order=2)
    wavelength = _HC_EV_M / E_eV
    assert np.sin(alpha) + np.sin(beta) == pytest.approx(2 * wavelength * g)
    assert alpha - beta == pytest.approx(np.pi - deviation)


def test_constant_deviation_scalar_and_impossible_cases():
    alpha, beta, theta = xr.constant_deviation_trajectory(700, 200e3, np.radians(6))
    assert isinstance(alpha, float)
    with pytest.raises(ValueError, match="no solution"):
        xr.constant_deviation_trajectory(10, 1200e3, np.radians(1))


# --- mirror reflectivity ---

@pytest.mark.parametrize("material, roughness_A", [("Au", 0), ("Rh", 5), ("SiO2@2.2", 3)])
def test_mirror_reflectivity_matches_periodictable(material, roughness_A):
    E_eV = np.array([300.0, 1000.0, 5000.0])
    angles_deg = np.array([0.5, 1.25, 2.0])
    expected = xsf.mirror_reflectivity(
        periodictable.formula(material), energy=E_eV / 1000, angle=angles_deg,
        roughness=roughness_A,
    )  # shape (angle, energy)
    got = xr.mirror_reflectivity(
        material, E_eV[None, :], np.radians(angles_deg)[:, None], roughness_m=roughness_A * 1e-10
    )
    assert got == pytest.approx(expected, rel=1e-6)


def test_mirror_reflectivity_physics():
    # total reflection well below the critical angle, falling off above it
    assert xr.mirror_reflectivity("Au", 1000, np.radians(0.3)) > 0.9
    assert xr.mirror_reflectivity("Au", 1000, np.radians(5)) < 0.05
    rough = xr.mirror_reflectivity("Au", 1000, np.radians(1.25), roughness_m=1e-9)
    smooth = xr.mirror_reflectivity("Au", 1000, np.radians(1.25))
    assert rough < smooth


# --- blazed (triangular) profiles ---

def test_blazed_profile_geometry():
    g = 200e3
    p = 1 / g
    x, y = xr.blazed_profile(g, 0.2)  # vertical back wall
    assert x == pytest.approx([0, p, p])
    assert y[1] == pytest.approx(p * np.tan(np.radians(0.2)))

    x, y = xr.blazed_profile(g, 0.2, 2.0)
    # both facets meet at the apex with the requested angles
    assert np.degrees(np.arctan(y[1] / x[1])) == pytest.approx(0.2)
    assert np.degrees(np.arctan(y[1] / (p - x[1]))) == pytest.approx(2.0)

    with pytest.raises(ValueError):
        xr.blazed_profile(g, 0)


@needs_octave
@pytest.mark.parametrize("frac_anti", [0.0, 0.2])
def test_anti_blazed_staircase_matches_efficiency_blazed_anti(frac_anti):
    # Blazr.efficiency_blazed_anti builds a 100-layer staircase whose layers
    # extend a fraction frac_anti of their width past the apex. The same
    # staircase through efficiency_profile must give the same efficiency.
    g, n = 175.16e3, 100
    p = 1 / g
    th = p * np.tan(np.radians(0.39))
    E_eV, grazing = 547.0, np.radians(1.23)
    apex = (1 - frac_anti) * p
    xs, ys = [0.0], [0.0]
    for k in range(1, n):  # up the left side
        left = apex - (n - k) * (1 - frac_anti) * p / n
        xs += [left, left]
        ys += [(k - 1) * th / n, k * th / n]
    for k in range(n - 1, 0, -1):  # down the right side
        right = apex + (n - k) * frac_anti * p / n
        xs += [right, right]
        ys += [k * th / n, (k - 1) * th / n]
    xs.append(p)
    ys.append(0.0)

    expected = xr.call("efficiency_blazed_anti", p, th, _HC_EV_M / E_eV, grazing, "Au", frac_anti)
    got = xr.efficiency_profile(xs, ys, g, E_eV, grazing, "Au", 1,
                                n_layers=n - 1, n_fourier=20, polarization="TM")
    assert got == pytest.approx(expected, rel=1e-6)


@needs_octave
def test_blazed_profile_converges_with_layers():
    x, y = xr.blazed_profile(175.16e3, 0.39, 3.0)
    args = (x, y, 175.16e3, 547.0, np.radians(1.23), "Au", 1)
    coarse = xr.efficiency_profile(*args, n_layers=100)
    fine = xr.efficiency_profile(*args, n_layers=200)
    assert 0.2 < fine < 0.5
    assert coarse == pytest.approx(fine, rel=5e-3)


@pytest.mark.parametrize("design", [
    (806.0, 287.44e3, 24.301, 7.573, 1.577),     # quickstart, blazed
    (806.0, 179e3, 24.301, 7.573, 1.632),        # lamellar example
    (100.0, 850e3, 18.0, 23.5, 2.1),             # example 06
])
def test_vls_trajectory_matches_octave(design):
    E0_eV, g_lpm, p_m, q_m, cff = design
    energies = [0.5 * E0_eV, E0_eV, 1.7 * E0_eV, 3 * E0_eV]
    py = np.array(xr.vls_trajectory(np.array(energies), E0_eV, g_lpm, p_m, q_m, cff))
    for i, E in enumerate(energies):
        octave = xr.call("vls_trajectory", E, E0_eV, g_lpm, p_m, q_m, cff, nargout=3)
        # same constants (exact SI) and formulas: rounding only
        np.testing.assert_allclose(py[:, i], octave, rtol=0, atol=1e-12)


def test_vls_trajectory_design_point_and_types():
    E0_eV, g_lpm, p_m, q_m, cff = 806.0, 287.44e3, 24.301, 7.573, 1.577
    alpha, beta, theta = xr.vls_trajectory(E0_eV, E0_eV, g_lpm, p_m, q_m, cff)
    assert all(type(v) is float for v in (alpha, beta, theta))
    assert np.cos(beta) / np.cos(alpha) == pytest.approx(cff, rel=1e-9)
    wavelength_m = _HC_EV_M / E0_eV
    assert np.sin(alpha) + np.sin(beta) == pytest.approx(wavelength_m * g_lpm, rel=1e-9)
    assert theta == pytest.approx((alpha - beta) / 2)
    arrays = xr.vls_trajectory([400.0, 806.0], E0_eV, g_lpm, p_m, q_m, cff)
    assert all(a.shape == (2,) for a in arrays)
    assert arrays[0][1] == pytest.approx(alpha)
