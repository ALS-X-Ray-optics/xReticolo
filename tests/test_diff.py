"""xreticolo.diff (meent, JAX) against the Octave/RETICOLO functions and itself."""
import math
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("meent")
pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402

import xreticolo as xr  # noqa: E402
from xreticolo import diff as xd  # noqa: E402

HC = xr.materials._HC_EV_M


def vls_grazing(E_eV):
    alpha, _, _ = xr.vls_trajectory(E_eV, 806.0, 287.44e3, 24.301, 7.573, 1.577)
    return np.pi / 2 - alpha


def test_import_xreticolo_does_not_import_jax():
    code = "import sys, xreticolo; print('jax' in sys.modules, 'meent' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_layer_matrices_match_meent():
    from meent.on_numpy.emsolver.convolution_matrix import to_conv_mat_raster_continuous

    n = complex(xr.index_of_refraction("Au", 700.0))
    ucell = np.ones((1, 1, 1000), dtype=complex)
    ucell[0, 0, 300:] = n
    expected = to_conv_mat_raster_continuous(ucell, 10, 0)
    got = xd.layer_fourier_matrices(jnp.array([0.0, 0.3, 1.0]), jnp.array([1.0 + 0j, n]), 10)
    for a, b in zip(got, expected):
        assert np.abs(np.asarray(a) - b[0]).max() < 1e-12 * np.abs(b[0]).max()


@pytest.mark.parametrize("polarization, fresnel", [("TE", "s"), ("TM", "p")])
def test_flat_substrate_is_fresnel(polarization, fresnel):
    # catches meent's TM error for an absorbing bottom medium (worked around)
    E, grazing = 1000.0, math.radians(1.5)
    n = jnp.asarray(xr.index_of_refraction("Au", E))
    de = xd.reflected_efficiencies([], jnp.zeros(0), n, HC / E, 1e-6, grazing, polarization, 0)
    expected = xr.multilayer_reflectivity([], "Au", E, grazing, polarization=fresnel)
    assert float(de[0]) == pytest.approx(float(expected), rel=1e-10)


@pytest.mark.parametrize("E, grazing_deg, duty, depth", [
    (700.0, 2.0, 0.5, 10e-9), (300.0, 3.0, 0.3, 6e-9), (1500.0, 1.2, 0.65, 4e-9),
])
def test_lamellar_matches_octave(E, grazing_deg, duty, depth):
    grazing = math.radians(grazing_deg)
    for order in (1, 2):
        expected = xr.efficiency_lamellarx(600e3, depth, E, grazing, "Au", duty, order)
        got = float(xd.efficiency_lamellarx(600e3, depth, E, grazing, "Au", duty, order))
        assert got == pytest.approx(expected, rel=2e-5, abs=1e-9)


@pytest.mark.parametrize("g, blaze, E, material", [
    (287.44e3, 0.4, 806.0, "Au"), (1200e3, 1.0, 500.0, "Ni"), (850e3, 1.2, 150.0, "Au"),
])
def test_blazed_matches_octave(g, blaze, E, material):
    alpha, _, _ = xr.fixed_cff_trajectory(E, g, 2.0)
    grazing = np.pi / 2 - alpha
    # Octave interpolates the index in a table, xr.diff evaluates it exactly
    # (~1e-6), and RETICOLO and meent differ by up to ~1e-7 absolute in weak
    # orders: 30x below the change from 21 to 41 Fourier orders.
    for order in (1, 2, 3):
        expected = xr.efficiency_blazedx(g, blaze, E, grazing, material, order)
        got = float(xd.efficiency_blazedx(g, blaze, E, grazing, material, order))
        assert got == pytest.approx(expected, rel=2e-5, abs=2e-7)


def test_order_sign_follows_blazr():
    # a blazed grating sends light into its +1 order, not -1
    grazing = vls_grazing(806.0)
    plus = float(xd.efficiency_blazedx(287.44e3, 0.4, 806.0, grazing, "Au", 1))
    minus = float(xd.efficiency_blazedx(287.44e3, 0.4, 806.0, grazing, "Au", -1))
    assert plus > 0.3 and minus < 0.01


def test_arrays_broadcast_like_a_loop():
    Es = np.array([300.0, 806.0, 1500.0])
    grazings = vls_grazing(Es)
    together = np.asarray(xd.efficiency_blazedx(287.44e3, 0.4, Es, grazings, "Au", 1))
    one_by_one = [float(xd.efficiency_blazedx(287.44e3, 0.4, E, a, "Au", 1))
                  for E, a in zip(Es, grazings)]
    assert together == pytest.approx(one_by_one, rel=1e-12)


def central_difference(f, x, h):
    return (float(f(x + h)) - float(f(x - h))) / (2 * h)


@pytest.mark.parametrize("argnum, x, h", [
    (0, 179e3, 1.0),            # line density
    (1, 19e-9, 1e-13),          # depth
    (3, 0.02, 1e-7),            # grazing angle
    (5, 0.38, 1e-6),            # duty cycle
])
def test_lamellar_gradients(argnum, x, h):
    args = [179e3, 19e-9, 806.0, 0.02, "Au", 0.38, 1]

    def f(value):
        a = list(args)
        a[argnum] = value
        return xd.efficiency_lamellarx(*a)

    grad = float(jax.grad(f)(x))
    assert grad == pytest.approx(central_difference(f, x, h), rel=1e-5)


def test_blazed_gradient_in_blaze_angle():
    grazing = vls_grazing(806.0)

    def f(blaze):
        return xd.efficiency_blazedx(287.44e3, blaze, 806.0, grazing, "Au", 1)

    assert float(jax.grad(f)(0.4)) == pytest.approx(central_difference(f, 0.4, 1e-6), rel=1e-5)


def test_index_as_material():
    E, grazing = 806.0, vls_grazing(806.0)
    n = complex(xr.index_of_refraction("Au", E))
    by_name = float(xd.efficiency_lamellarx(179e3, 19e-9, E, grazing, "Au", 0.38, 1))
    by_index = float(xd.efficiency_lamellarx(179e3, 19e-9, E, grazing, n, 0.38, 1))
    assert by_index == pytest.approx(by_name, rel=1e-12)
    # an index carries a gradient too (here d eta / d delta, delta = 1 - Re n)
    d_eta_d_delta = jax.grad(lambda delta: xd.efficiency_lamellarx(
        179e3, 19e-9, E, grazing, 1 - delta - 1j * (-n.imag), 0.38, 1))(1 - n.real)
    assert math.isfinite(float(d_eta_d_delta)) and float(d_eta_d_delta) != 0


def test_energy_gradient_holds_optical_constants():
    # with a named material, d/dE keeps the index fixed: same as a fixed index
    E, grazing = 806.0, 0.02
    n = complex(xr.index_of_refraction("Au", E))
    by_name = jax.grad(xd.efficiency_lamellarx, argnums=2)(179e3, 19e-9, E, grazing, "Au", 0.38, 1)
    fixed = jax.grad(xd.efficiency_lamellarx, argnums=2)(179e3, 19e-9, E, grazing, n, 0.38, 1)
    assert float(by_name) == pytest.approx(float(fixed), rel=1e-10)


def test_late_import_inside_jit_gives_clear_error():
    code = """
import jax, xreticolo as xr
f = jax.jit(lambda depth: xr.diff.efficiency_lamellarx(179e3, depth, 806.0, 0.02, 'Au', 0.38, 1))
try:
    f(19e-9)
except RuntimeError as err:
    print('clear' if 'Import xreticolo.diff' in str(err) else err)
print(float(f(19e-9)) > 0)     # traced again in 64-bit: works
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["clear", "True"]


def test_jacobian_over_energies_and_second_derivative():
    Es = np.array([400.0, 806.0, 1500.0])
    grazings = vls_grazing(Es)

    def eta(depth):
        return xd.efficiency_lamellarx(179e3, depth, Es, grazings, "Au", 0.38, 1)

    jac = np.asarray(jax.jacrev(eta)(19e-9))
    for i in range(3):
        fd = (float(eta(19e-9 + 1e-13)[i]) - float(eta(19e-9 - 1e-13)[i])) / 2e-13
        assert jac[i] == pytest.approx(fd, rel=1e-5)
    # second derivative of a scalar, as Newton's method uses it
    mean = lambda d: jnp.mean(eta(d))  # noqa: E731
    second = float(jax.grad(jax.grad(mean))(19e-9))
    g = jax.grad(mean)
    fd2 = (float(g(19e-9 + 1e-12)) - float(g(19e-9 - 1e-12))) / 2e-12
    assert second == pytest.approx(fd2, rel=1e-4)


def test_bad_order():
    with pytest.raises(ValueError, match="order"):
        xd.efficiency_lamellarx(179e3, 19e-9, 806.0, 0.02, "Au", 0.38, 0)
