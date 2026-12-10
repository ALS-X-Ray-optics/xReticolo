"""Arbitrary groove profiles (efficiency_profile, profile_layers)."""

import numpy as np
import pytest

import xreticolo as xr
from xreticolo._octave import _to_octave_literal


def _has_octave():
    try:
        xr.find_octave_cli()
    except xr.OctaveNotFoundError:
        return False
    return True


needs_octave = pytest.mark.skipif(not _has_octave(), reason="GNU Octave not found")

E_EV = 806
GRAZING_RAD = 0.0244  # ~1.4 deg


def test_numpy_arrays_and_scalars_pass_to_octave():
    assert _to_octave_literal(np.array([1, 2.5])) == "[1.0,2.5]"
    assert _to_octave_literal(np.float32(0.5)) == "0.5"
    assert _to_octave_literal(np.int64(3)) == "3.0"
    with pytest.raises(TypeError):
        _to_octave_literal(np.zeros((2, 2)))


@needs_octave
@pytest.mark.parametrize("order", [1, 2])
def test_staircase_reproduces_efficiency_blazedx(order):
    # efficiency_blazedx models a sawtooth as 20 layers whose top one is
    # empty: the same thing as a 19-step staircase, sliced in 19 layers.
    g_lpm, blaze_deg, n = 287.44e3, 0.40, 20
    p = 1 / g_lpm
    h = p * np.tan(np.radians(blaze_deg))
    x = np.repeat(np.arange(n + 1) * p / n, 2)[1:-1]  # each step edge twice
    y = np.repeat(np.arange(n) * h / n, 2)
    expected = xr.efficiency_blazedx(g_lpm, blaze_deg, E_EV, GRAZING_RAD, "Au", order)
    got = xr.efficiency_profile(
        x, y, g_lpm, E_EV, GRAZING_RAD, "Au", order,
        n_layers=n - 1, n_fourier=10, polarization="TM",
    )
    assert got == pytest.approx(expected, rel=1e-9)


@needs_octave
@pytest.mark.parametrize("order", [1, 3])
def test_rectangle_reproduces_efficiency_lamellarx(order):
    g_lpm, thickness_m, duty = 179e3, 19e-9, 0.38
    p = 1 / g_lpm
    x = [0, (1 - duty) * p, (1 - duty) * p, p]  # vertical walls: repeated x
    y = [0, 0, thickness_m, thickness_m]
    expected = xr.efficiency_lamellarx(g_lpm, thickness_m, E_EV, GRAZING_RAD, "Au", duty, order)
    got = xr.efficiency_profile(
        x, y, g_lpm, E_EV, GRAZING_RAD, "Au", order,
        n_layers=1, n_fourier=10, polarization="TE",
    )
    assert got == pytest.approx(expected, rel=1e-9)


@needs_octave
def test_two_bumps_per_period_equal_one_bump_per_half_period():
    # Needs two material intervals per slice. A period-p grating with two
    # identical bumps is a period-p/2 grating: its odd orders vanish and its
    # order 2m is the half-period grating's order m.
    g_lpm, h = 100e3, 20e-9
    p = 1 / g_lpm
    x1 = np.linspace(0, p / 2, 101)
    bump = h * np.sin(np.pi * x1 / (p / 2)) ** 2
    x2 = np.concatenate([x1, x1[1:] + p / 2])
    y2 = np.concatenate([bump, bump[1:]])

    two = xr.efficiency_profile(x2, y2, g_lpm, E_EV, GRAZING_RAD, "Au", [1, 2, 4],
                                n_layers=40, n_fourier=20)
    one = xr.efficiency_profile(x1, bump, 2 * g_lpm, E_EV, GRAZING_RAD, "Au", [1, 2],
                                n_layers=40, n_fourier=10)
    assert two[0] == pytest.approx(0, abs=1e-12)
    assert two[1:] == pytest.approx(one, rel=1e-9)


@needs_octave
def test_scalar_order_gives_float_and_sequence_gives_array():
    p = 1 / 200e3
    x = np.linspace(0, p, 101)
    y = x * np.tan(np.radians(0.2))
    single = xr.efficiency_profile(x, y, 200e3, 700, np.radians(2.8), "Au", 1, n_layers=20)
    several = xr.efficiency_profile(x, y, 200e3, 700, np.radians(2.8), "Au", [1, 0, 99], n_layers=20)
    assert isinstance(single, float)
    assert several.shape == (3,)
    assert several[0] == pytest.approx(single, rel=1e-12)
    assert several[2] == 0  # does not propagate
    assert 0.3 < single < 0.45  # 0.2 deg blaze at 700 eV, ~0.38


@needs_octave
def test_profile_layers_reports_each_interval():
    p = 1e-5
    x1 = np.linspace(0, p / 2, 51)
    bump = 2e-8 * np.sin(np.pi * x1 / (p / 2)) ** 2
    x = np.concatenate([x1, x1[1:] + p / 2])
    y = np.concatenate([bump, bump[1:]])
    layers, height_m = xr.profile_layers(x, y, 1 / p, n_layers=4)
    assert height_m == pytest.approx(2e-8)
    assert [len(layer) for layer in layers] == [2, 2, 2, 2]
    widths = [b - a for a, b in layers[0]]
    assert widths[0] == pytest.approx(widths[1])  # the two bumps are identical
    assert layers[0][0][1] - layers[0][0][0] > layers[3][0][1] - layers[3][0][0]  # narrower on top


@needs_octave
@pytest.mark.parametrize("x, y, message", [
    ([0, 2e-6, 1e-6], [0, 1e-9, 0], "non-decreasing"),
    ([0, 1e-5, 2e-5], [0, 1e-9, 0], "more than one period"),
    ([0, 1e-6], [0, np.nan], "NaN"),
])
def test_bad_profiles_are_explained(x, y, message):
    with pytest.raises(xr.OctaveError, match=message):
        xr.efficiency_profile(x, y, 200e3, 700, np.radians(2.8), "Au", 1)


def test_mismatched_lengths_are_rejected_before_octave():
    with pytest.raises(ValueError, match="different lengths"):
        xr.efficiency_profile([0, 1e-6, 2e-6], [0, 1e-9], 200e3, 700, 0.05, "Au", 1)
