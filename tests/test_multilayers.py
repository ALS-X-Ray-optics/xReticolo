"""Coatings and multilayers (no Octave needed).

Reference data in tests/data:
- multilayer_WSi_reticolo.csv: the same W/Si stack solved with RETICOLO
  (homogeneous layers, zeroth order), with the same optical constants.
- cxro_multilayer_*.dat: CXRO's multilayer calculator
  (henke.lbl.gov/optical_constants/multi2.html), fetched 2026-12-10.
"""

import csv
from pathlib import Path

import numpy as np
import pytest

import xreticolo as xr
from xreticolo.materials import _HC_EV_M

DATA = Path(__file__).parent / "data"


def _wsi(roughness_m=0.0):
    # 100 x (1 nm W on 2 nm Si), W on top
    return xr.periodic_multilayer("W", "Si", 3e-9, 100, gamma=1 / 3, roughness_m=roughness_m)


def _cxro(name):
    return np.loadtxt(DATA / f"cxro_multilayer_{name}.dat", skiprows=2)


def test_matches_reticolo_exactly():
    with (DATA / "multilayer_WSi_reticolo.csv").open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    assert len(rows) == 20
    for row in rows:
        R = xr.multilayer_reflectivity(
            _wsi(), "Si", float(row["E_eV"]), np.deg2rad(float(row["grazing_deg"])),
            polarization=row["polarization"],
        )
        assert R == pytest.approx(float(row["R"]), abs=1e-9)


@pytest.mark.parametrize("name, polarization", [("WSi_12keV_s", "s"), ("WSi_12keV_p", "p")])
def test_matches_cxro_angle_scan(name, polarization):
    data = _cxro(name)
    angles_deg, R_cxro = data[:, 0], data[:, 1]
    R = xr.multilayer_reflectivity(_wsi(), "Si", 12e3, np.deg2rad(angles_deg),
                                   polarization=polarization)
    peak = np.argmax(R_cxro)
    assert np.argmax(R) == peak                     # Bragg peak at 1.005 deg
    assert R[peak] == pytest.approx(R_cxro[peak], rel=1e-3)
    assert np.max(np.abs(R - R_cxro)) < 5e-3       # steep flanks: tiny angle shift


def test_matches_cxro_euv_mo_si():
    # 40 x 6.9 nm, 40% Mo, Si on top, on SiO2, 2 deg from normal incidence
    data = _cxro("MoSi_EUV_energy")
    stack = xr.periodic_multilayer("Si", "Mo", 6.9e-9, 40, gamma=0.6)
    R = xr.multilayer_reflectivity(stack, "SiO2@2.2", data[:, 0], np.deg2rad(88))
    assert R.max() == pytest.approx(data[:, 1].max(), rel=1e-3)
    assert np.max(np.abs(R - data[:, 1])) < 1e-3


def test_roughness_close_to_cxro_interdiffusion():
    # CXRO's "interdiffusion" model isn't Nevot-Croce: within 1% at 0.3 nm
    data = _cxro("WSi_12keV_s_rough")
    R = xr.multilayer_reflectivity(_wsi(0.3e-9), "Si", 12e3, np.deg2rad(data[:, 0]))
    assert R.max() == pytest.approx(data[:, 1].max(), rel=1e-2)
    assert R.max() < xr.multilayer_reflectivity(_wsi(), "Si", 12e3, np.deg2rad(data[:, 0])).max()


def test_bare_substrate_is_mirror_reflectivity():
    E = np.array([300.0, 806.0, 3000.0])[:, None]
    angles = np.deg2rad([0.5, 2.0, 5.0])[None, :]
    for roughness_m in (0.0, 1e-9):
        np.testing.assert_allclose(
            xr.multilayer_reflectivity([], ("Au", roughness_m), E, angles),
            xr.mirror_reflectivity("Au", E, angles, roughness_m), rtol=1e-12)


def test_thick_layer_hides_the_substrate():
    E, angle = np.array([500.0, 806.0, 3000.0]), np.deg2rad(2.0)
    np.testing.assert_allclose(
        xr.multilayer_reflectivity([("Au", 300e-9)], "Si", E, angle),
        xr.mirror_reflectivity("Au", E, angle), rtol=1e-9)


def test_zero_thickness_layer_changes_nothing():
    E, angle = np.linspace(200, 2000, 7), np.deg2rad(1.5)
    np.testing.assert_allclose(
        xr.multilayer_reflectivity([("W", 0.0), ("B4C@2.52", 10e-9)], "Au", E, angle),
        xr.multilayer_reflectivity([("B4C@2.52", 10e-9)], "Au", E, angle), rtol=1e-12)


def test_complex_index_same_as_formula():
    E, angle = 806.0, np.deg2rad(2.0)
    n_c = complex(xr.index_of_refraction("C", E))
    n_au = complex(xr.index_of_refraction("Au", E))
    assert xr.multilayer_reflectivity([(n_c, 20e-9)], n_au, E, angle) == pytest.approx(
        xr.multilayer_reflectivity([("C", 20e-9)], "Au", E, angle), rel=1e-12)


def test_lossless_total_reflection():
    # no absorption, below the critical angle sqrt(2*delta): everything reflects
    n = 1 - 1e-4
    critical_rad = np.sqrt(2e-4)
    angles = np.linspace(0.1, 0.9, 5) * critical_rad
    for pol in ("s", "p"):
        R = xr.multilayer_reflectivity([(1 - 5e-5, 5e-9)], n, 1000.0, angles, polarization=pol)
        np.testing.assert_allclose(R, 1.0, atol=1e-12)


def test_bragg_peak_follows_corrected_bragg_law():
    # weak, lossless multilayer, where the refraction-corrected Bragg law
    # sin^2(theta) = (m lambda / 2d)^2 + 2 delta_avg holds; m = 1 and 2
    E, d_m, gamma = 12e3, 3e-9, 1 / 3
    delta_top, delta_bottom = 2e-5, 4e-6
    stack = xr.periodic_multilayer(1 - delta_top, 1 - delta_bottom, d_m, 200, gamma=gamma)
    wavelength_m = _HC_EV_M / E
    delta_avg = gamma * delta_top + (1 - gamma) * delta_bottom
    for m in (1, 2):
        expected_rad = np.arcsin(np.sqrt((m * wavelength_m / (2 * d_m)) ** 2 + 2 * delta_avg))
        angles = np.linspace(0.98, 1.02, 4001) * expected_rad
        R = xr.multilayer_reflectivity(stack, 1 - delta_bottom, E, angles)
        # the law itself is good to ~2e-4 here; the refraction correction
        # it adds is a ~3% shift, so this still tests it
        assert angles[np.argmax(R)] == pytest.approx(expected_rad, rel=5e-4)


def test_unpolarized_is_the_average():
    E, angles = 12e3, np.deg2rad([0.9, 1.0, 1.1])
    s = xr.multilayer_reflectivity(_wsi(), "Si", E, angles, polarization="s")
    p = xr.multilayer_reflectivity(_wsi(), "Si", E, angles, polarization="p")
    u = xr.multilayer_reflectivity(_wsi(), "Si", E, angles, polarization="unpolarized")
    np.testing.assert_allclose(u, (s + p) / 2)


def test_shapes_and_types():
    stack = [("B4C@2.52", 10e-9)]
    assert type(xr.multilayer_reflectivity(stack, "Au", 806.0, 0.03)) is float
    assert type(xr.multilayer_reflectivity(stack, "Au", 806.0, 0.03, polarization="unpolarized")) is float
    grid = xr.multilayer_reflectivity(stack, "Au", np.ones((4, 1)) * 806, np.ones((1, 3)) * 0.03)
    assert grid.shape == (4, 3)


def test_periodic_multilayer_layout():
    stack = xr.periodic_multilayer("W", "Si", 3e-9, 2, gamma=1 / 3, roughness_m=0.2e-9)
    assert [m for m, _, _ in stack] == ["W", "Si", "W", "Si"]
    np.testing.assert_allclose([t for _, t, _ in stack], [1e-9, 2e-9, 1e-9, 2e-9])
    assert all(r == 0.2e-9 for _, _, r in stack)


@pytest.mark.parametrize("call", [
    lambda: xr.multilayer_reflectivity([("W", 1e-9)], "Si", 806, 0.03, polarization="x"),
    lambda: xr.multilayer_reflectivity([("W", -1e-9)], "Si", 806, 0.03),
    lambda: xr.multilayer_reflectivity([("W", 1e-9, -1e-10)], "Si", 806, 0.03),
    lambda: xr.multilayer_reflectivity(["W"], "Si", 806, 0.03),
    lambda: xr.multilayer_reflectivity([("W",)], "Si", 806, 0.03),
    lambda: xr.periodic_multilayer("W", "Si", 3e-9, 0),
    lambda: xr.periodic_multilayer("W", "Si", 3e-9, 10, gamma=1.0),
    lambda: xr.periodic_multilayer("W", "Si", 0.0, 10),
])
def test_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()
