"""Coated groove profiles: efficiency_profile(..., coating=...)."""

import numpy as np
import pytest

import xreticolo as xr
from xreticolo._slicing import _offset_normal, coated_slices
from xreticolo.materials import _HC_EV_M


def _has_octave():
    try:
        xr.find_octave_cli()
    except xr.OctaveNotFoundError:
        return False
    return True


octave = pytest.mark.skipif(not _has_octave(), reason="GNU Octave not found")

G_LPM = 4444e3
PITCH_M = 1 / G_LPM
THIN = [("Au", 4e-9), ("Cr", 1e-9)]
THICK = [("Au", 30e-9), ("Cr", 5e-9)]


def _qerlin_profile():
    # Voronov et al., Opt. Lett. 50, 5929 (2025): 4444 l/mm, 2.9 deg blaze;
    # facets facing away from the beam, to blaze the -1 order at 82 deg
    x, y = xr.blazed_profile(G_LPM, 2.9, 67.6)
    return (PITCH_M - x)[::-1], y[::-1]


# --- slicing, no Octave -------------------------------------------------------

def test_flat_coating_is_sliced_exactly():
    slices = coated_slices([0, PITCH_M / 2], [0, 0], PITCH_M, [1e-9, 4e-9], n_slices=3)
    # bounds at 0, 1, 5 nm plus the uniform ones at 5/3 and 10/3 nm
    thicknesses = [t for t, _, _ in slices][::-1]
    np.testing.assert_allclose(np.cumsum(thicknesses)[[0, -1]], [1e-9, 5e-9])
    for t, starts, codes in slices:
        assert starts.tolist() == [0.0] and len(codes) == 1   # homogeneous
    assert [int(c[0]) for _, _, c in slices][::-1] == [1, 2, 2, 2]  # Cr, then Au


def test_vertical_growth_shifts_the_profile():
    x, y = _qerlin_profile()
    layers = xr.coated_profile_layers(x, y, G_LPM, "Si", THICK, n_layers=50)
    assert layers[0][1] == pytest.approx(y.max() + 35e-9, rel=1e-9)
    assert layers[-1][0] == pytest.approx(0, abs=1e-15)
    names = {name for _, _, segments in layers for _, _, name in segments}
    assert names == {"vacuum", "Au", "Cr", "Si"}
    for z0, z1, segments in layers:
        assert z1 > z0
        assert segments[0][0] == 0 and segments[-1][1] == pytest.approx(PITCH_M)


def test_normal_growth_offsets_along_the_normal():
    # symmetric triangle, 20 deg facets: the offset surface sits T/cos(20 deg)
    # above a facet's middle, and T above the (rounded) apex
    pitch, angle = 100e-9, np.deg2rad(20)
    h = pitch / 2 * np.tan(angle)
    X = np.array([0, pitch / 2, pitch])
    Y = np.array([0, h, 0])
    T = 3e-9
    grid, top = _offset_normal(X, Y, pitch, T, n_grid=4000)
    quarter = np.argmin(np.abs(grid - pitch / 4))
    assert top[quarter] - h / 2 == pytest.approx(T / np.cos(angle), rel=1e-4)
    assert top.max() - h == pytest.approx(T, rel=1e-4)


def test_coating_validation():
    x, y = _qerlin_profile()
    with pytest.raises(ValueError, match="roughness"):
        xr.coated_profile_layers(x, y, G_LPM, "Si", [("Au", 4e-9, 0.5e-9)])
    with pytest.raises(ValueError, match="growth"):
        xr.coated_profile_layers(x, y, G_LPM, "Si", THIN, growth="sideways")
    with pytest.raises(ValueError, match="more than one period"):
        coated_slices([0, 2 * PITCH_M], [0, 1e-9], PITCH_M, [1e-9], 10)
    with pytest.raises(ValueError, match="flat and uncoated"):
        coated_slices([0, PITCH_M / 2], [0, 0], PITCH_M, [], 10)


# --- efficiencies, with Octave ------------------------------------------------

@octave
@pytest.mark.parametrize("polarization, parratt", [("TE", "s"), ("TM", "p")])
@pytest.mark.parametrize("coating", [THIN, THICK])
def test_flat_coated_grating_is_the_multilayer(polarization, parratt, coating):
    E, grazing = 640.0, np.deg2rad(8)
    eta0 = xr.efficiency_profile([0, PITCH_M / 2], [0, 0], G_LPM, E, grazing, "Si", 0,
                                 coating=coating, n_layers=5, polarization=polarization)
    R = xr.multilayer_reflectivity(coating, "Si", E, grazing, polarization=parratt)
    assert eta0 == pytest.approx(R, rel=1e-10)


@octave
def test_uncoated_matches_efficiency_profile():
    # same slicing, same optical constants (Octave interpolates the same
    # Henke table that Python evaluates directly)
    x, y = _qerlin_profile()
    E, grazing = 640.0, np.deg2rad(8)
    for polarization in ("TE", "TM"):
        old = xr.efficiency_profile(x, y, G_LPM, E, grazing, "Si", [-1, 0, 1],
                                    polarization=polarization)
        new = xr.efficiency_profile(x, y, G_LPM, E, grazing, "Si", [-1, 0, 1],
                                    polarization=polarization, coating=[])
        np.testing.assert_allclose(new, old, rtol=1e-5)


@octave
def test_zero_thickness_and_same_material_coatings_change_nothing():
    x, y = _qerlin_profile()
    E, grazing = 640.0, np.deg2rad(8)
    bare = xr.efficiency_profile(x, y, G_LPM, E, grazing, "Si", -1, coating=[], n_layers=200)
    assert xr.efficiency_profile(x, y, G_LPM, E, grazing, "Si", -1, coating=[("Au", 0.0)],
                                 n_layers=200) == pytest.approx(bare, rel=1e-12)
    # Si on Si, grown vertically, is the same grating shifted up
    assert xr.efficiency_profile(x, y, G_LPM, E, grazing, "Si", -1, coating=[("Si", 5e-9)],
                                 n_layers=400) == pytest.approx(bare, rel=2e-3)


@octave
def test_thin_film_doubles_the_efficiency():
    # Voronov et al. 2025: at 640 eV, 82 deg from the normal, order -1,
    # 1 nm Cr + 4 nm Au beats 5 nm Cr + 30 nm Au by almost 2x (measured
    # 7.3% vs 4.1%), and ~4 nm is the best Au thickness
    x, y = _qerlin_profile()
    E, grazing = 640.0, np.deg2rad(8)

    def eta(coating):
        return xr.efficiency_profile(x, y, G_LPM, E, grazing, "Si", -1, coating=coating,
                                     n_layers=200, polarization="TE")

    thin, thick = eta(THIN), eta(THICK)
    assert 1.7 < thin / thick < 2.0
    by_thickness = {t: eta([("Au", t * 1e-9), ("Cr", 1e-9)]) for t in (2, 4, 7)}
    assert max(by_thickness, key=by_thickness.get) == 4


@octave
def test_multilayer_coated_lamellar_grating():
    # Dennetiere et al., J. Synchrotron Rad. 33, 63 (2026), design model:
    # 2400 l/mm lamellar Si, 3.3 nm deep, 35 x 6.6 nm Cr/B4C (Gamma 0.38),
    # sharp interfaces; their Fig. 1 peaks at ~0.69 at 4.2 keV, Omega 0.80 deg
    g, h = 2400e3, 3.3e-9
    p = 1 / g
    x, y = np.array([0, 0, p / 2, p / 2]), np.array([0, h, h, 0])
    stack = xr.periodic_multilayer("Cr", "B4C@2.52", 6.6e-9, 35, gamma=0.38)
    E, omega = 4200.0, np.deg2rad(0.80)
    alpha = np.arccos(_HC_EV_M / E * g / (2 * np.sin(omega))) - omega
    eta = xr.efficiency_profile(x, y, g, E, np.pi / 2 - alpha, "Si", [-1, 0, 1],
                                coating=stack, n_layers=1, n_fourier=8, polarization="TE")
    assert eta[0] == pytest.approx(0.69, abs=0.01)
    assert eta[1] < 0.1 and eta[2] < 1e-3          # the Bragg order takes it all
    # 141 slices but only a few distinct ones: one per material pattern
    assert len(xr.coated_profile_layers(x, y, g, "Si", stack, n_layers=1)) == 141
