"""Differentiable grating efficiencies, computed with meent in JAX (experimental).

Same functions and arguments as the main package, but solved with meent
(https://github.com/kc-ml2/meent), an RCWA code written in JAX, instead of
RETICOLO in Octave. The results are JAX arrays, so jax.grad, jax.jit and
jax.vmap work through them:

    import jax
    import xreticolo as xr

    eta = xr.diff.efficiency_lamellarx(179e3, 19e-9, 806.0, 0.02, "Au", 0.38, 1)
    d_eta_d_depth = jax.grad(xr.diff.efficiency_lamellarx, argnums=1)(
        179e3, 19e-9, 806.0, 0.02, "Au", 0.38, 1)

Install with `pip install xreticolo[diff]` (jax, optax, meent). Octave is
not needed. Importing this module switches JAX to 64-bit floats
(jax_enable_x64): x-ray permittivities differ from 1 by ~1e-3, below what
32-bit floats resolve. Import it before tracing any JAX function that uses
it (a function traced in 32-bit gets a clear error).

Each layer's permittivity Fourier matrices are computed exactly from its edge
positions, as RETICOLO does for Blazr's textures, so the geometry (depth,
duty cycle, blaze angle, line density) is differentiable as well as the
incidence angle and the refractive index. Agreement with the Octave functions
is ~1e-5 or better; see tests/test_diff.py.

Gradients with respect to E_eV hold the optical constants fixed: the
material's index is looked up from the Henke tables, which are not
differentiable. To include them, pass the index itself (a complex number,
n = 1 - delta - i*beta as from xr.index_of_refraction) as `material`.

Use reverse-mode derivatives: jax.grad, jax.jacrev, jax.value_and_grad (and
derivatives of those, e.g. a Hessian). meent gives its eigendecomposition a
reverse-mode rule only, so jax.jacfwd and jax.jvp raise an error.

E_eV, grazing_angle_rad and an index given as `material` may be arrays: they
broadcast, and one compiled solve handles them all, much faster than a loop.
"""

import functools

try:
    import jax
    import jax.numpy as jnp
    import meent
except ImportError as err:            # pragma: no cover - depends on the install
    raise ImportError(
        "xreticolo.diff needs JAX and meent: pip install 'xreticolo[diff]'"
    ) from err

import numpy as np

from .materials import _HC_EV_M, index_of_refraction

jax.config.update("jax_enable_x64", True)

__all__ = ["efficiency_blazedx", "efficiency_lamellarx", "layer_fourier_matrices",
           "reflected_efficiencies"]

# substrate thickness in decay lengths of the zeroth-order field (see _stack)
_SUBSTRATE_DECAY_LENGTHS = 30.0


# -- Fourier matrices ---------------------------------------------------------

def _fourier_coefficients(edges, values, n_modes):
    """c_m = integral over one period of f(u) exp(-2 pi i m u) du, m = -n_modes..n_modes.

    edges: (K+1,) increasing, from 0 to 1 (fractions of the period);
    values: (K,) the value of f on each segment.
    """
    m = jnp.arange(-n_modes, n_modes + 1)
    m_safe = jnp.where(m == 0, 1, m)[:, None]
    left, right = edges[:-1][None, :], edges[1:][None, :]
    integrals = (jnp.exp(-2j * jnp.pi * m_safe * left)
                 - jnp.exp(-2j * jnp.pi * m_safe * right)) / (2j * jnp.pi * m_safe)
    c = integrals @ values
    return jnp.where(m == 0, jnp.sum((edges[1:] - edges[:-1]) * values), c)


def _toeplitz(c, n_orders):
    """T[i, j] = c[j - i], orders -n..n. meent's orientation: the transpose
    mirrors the profile, which would flip the blaze."""
    i = jnp.arange(2 * n_orders + 1)
    return c[(i[None, :] - i[:, None]) + 2 * n_orders]


def layer_fourier_matrices(edges, n, n_orders):
    """meent's (epx, epy, inverse epz) for one layer, with Li's factorization rules.

    edges: (K+1,) segment edges as fractions of the period, from 0 to 1;
    n: (K,) refractive index of each segment (1 - delta - i*beta).
    """
    eps = jnp.asarray(n) ** 2
    toeplitz_eps = _toeplitz(_fourier_coefficients(edges, eps, 2 * n_orders), n_orders)
    toeplitz_inv = _toeplitz(_fourier_coefficients(edges, 1 / eps, 2 * n_orders), n_orders)
    return (jnp.linalg.inv(toeplitz_inv), toeplitz_eps, jnp.linalg.inv(toeplitz_eps))


# -- solver -------------------------------------------------------------------

def reflected_efficiencies(layers, thicknesses_m, n_substrate, wavelength_m, period_m,
                           grazing_angle_rad, polarization, n_orders):
    """Reflected efficiency of every order, for a stack of layers on a substrate.

    layers: list of (edges, n) from the top, as for layer_fourier_matrices;
    thicknesses_m: (L,). polarization: "TE" or "TM". Returns (2*n_orders+1,)
    efficiencies of meent's orders -n_orders..n_orders; Blazr's order m is
    index n_orders - m.
    """
    pol = {"TE": 0, "TM": 1}[polarization]
    # meent 0.13 mishandles an absorbing bottom medium in TM (kz is conjugated,
    # n**2 is not). Burying the substrate's top under a thick layer of the
    # same material makes that boundary irrelevant: exact to e**-60.
    kz = jnp.sqrt(n_substrate ** 2 - jnp.cos(grazing_angle_rad) ** 2)
    d_substrate = _SUBSTRATE_DECAY_LENGTHS * wavelength_m / (2 * jnp.pi * jnp.abs(kz.imag))
    matrices = [layer_fourier_matrices(edges, n, n_orders) for edges, n in layers]
    matrices.append(layer_fourier_matrices(jnp.array([0.0, 1.0]),
                                           jnp.reshape(n_substrate, (1,)), n_orders))
    epx, epy, epz_inv = (jnp.stack(m) for m in zip(*matrices))
    thickness = jnp.concatenate([jnp.ravel(jnp.asarray(thicknesses_m, dtype=float)),
                                 jnp.reshape(d_substrate, (1,))])
    solver = meent.call_mee(
        backend=1, pol=pol, n_top=1.0, n_bot=n_substrate,
        theta=jnp.pi / 2 - grazing_angle_rad, fto=[n_orders, 0],
        period=jnp.stack([period_m, period_m]), wavelength=wavelength_m,
        thickness=thickness, type_complex=jnp.complex128,
        ucell=np.ones((len(matrices), 1, 1)),   # only routes to the 1D TE/TM solver
    )
    return jnp.ravel(solver.solve_for_conv(wavelength_m, epx, epy, epz_inv).de_ri)


# -- gratings -----------------------------------------------------------------

def _material_index(material, E_eV):
    """Refractive index (1 - delta - i beta) at E_eV, as a complex JAX array."""
    if not isinstance(material, str):
        return jnp.asarray(material, dtype=jnp.complex128)
    if not isinstance(E_eV, jax.core.Tracer):
        return jnp.asarray(index_of_refraction(material, np.asarray(E_eV, dtype=float)))
    # E_eV is being traced (inside jax.grad, jit or vmap): look the index up
    # on the host. The Henke tables are not differentiable: hold them fixed.
    E = jax.lax.stop_gradient(E_eV)
    return jax.pure_callback(
        lambda e: np.asarray(index_of_refraction(material, np.asarray(e, dtype=float)),
                             dtype=np.complex128),
        jax.ShapeDtypeStruct(jnp.shape(E), jnp.complex128), E,
        vmap_method="expand_dims",
    )


@functools.partial(jax.jit, static_argnames=("order", "n_layers", "n_orders"))
def _blazed(g_lpm, blazed_angle_deg, E_eV, grazing_angle_rad, n, *, order, n_layers, n_orders):
    def one(E, grazing, n_mat):
        height_m = jnp.tan(jnp.radians(blazed_angle_deg)) / g_lpm
        # Blazr's staircase: layer i (from the top) holds material on the last
        # (i-1)/N of the period, so the top layer is empty.
        layers = [(jnp.array([0.0, 1.0 - (i - 1) / n_layers, 1.0]),
                   jnp.stack([jnp.asarray(1.0 + 0j), n_mat]))
                  for i in range(1, n_layers + 1)]
        thicknesses = jnp.full(n_layers, height_m / n_layers)
        de = reflected_efficiencies(layers, thicknesses, n_mat, _HC_EV_M / E, 1 / g_lpm,
                                    grazing, "TM", n_orders)
        return de[n_orders - order]
    return jnp.vectorize(one)(E_eV, grazing_angle_rad, n)


@functools.partial(jax.jit, static_argnames=("order", "n_orders"))
def _lamellar(g_lpm, thickness_m, E_eV, grazing_angle_rad, n, duty, *, order, n_orders):
    def one(E, grazing, n_mat):
        # Blazr: material on the last `duty` fraction of the period
        layer = (jnp.stack([jnp.asarray(0.0), 1.0 - duty, jnp.asarray(1.0)]),
                 jnp.stack([jnp.asarray(1.0 + 0j), n_mat]))
        de = reflected_efficiencies([layer], jnp.reshape(thickness_m, (1,)), n_mat,
                                    _HC_EV_M / E, 1 / g_lpm, grazing, "TE", n_orders)
        return de[n_orders - order]
    return jnp.vectorize(one)(E_eV, grazing_angle_rad, n)


def _check_precision(*args):
    """Refuse 32-bit inputs: x-ray permittivities need 64-bit floats."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError("xreticolo.diff needs 64-bit JAX; it was switched off: "
                           "jax.config.update('jax_enable_x64', True)")
    for a in args:
        if isinstance(a, jax.core.Tracer) and a.dtype in (jnp.float32, jnp.complex64):
            raise RuntimeError(
                "a 32-bit JAX value reached xreticolo.diff: the function being traced "
                "started before xreticolo.diff switched JAX to 64-bit. Import "
                "xreticolo.diff (or touch xr.diff) before calling jax.jit or jax.grad.")


def _check_order(order):
    if int(order) != order or order == 0:
        raise ValueError("order must be a non-zero integer")
    return int(order)


def efficiency_blazedx(g_lpm, blazed_angle_deg, E_eV, grazing_angle_rad, material, order,
                       *, n_layers=20, n_fourier=10):
    """Diffraction efficiency of a blazed grating at a given order (differentiable).

    Same as xr.efficiency_blazedx (Blazr.efficiency_blazedx): an ideal sawtooth
    of blaze angle blazed_angle_deg and a vertical back wall, approximated by
    n_layers steps, TM polarization, orders -n_fourier..n_fourier. material is a
    formula ("Au", "SiO2@2.2") or a complex index. E_eV, grazing_angle_rad and
    an index broadcast. Returns a JAX array.
    """
    _check_precision(g_lpm, blazed_angle_deg, E_eV, grazing_angle_rad, material)
    n = _material_index(material, E_eV)
    return _blazed(g_lpm, blazed_angle_deg, E_eV, grazing_angle_rad, n,
                   order=_check_order(order), n_layers=int(n_layers), n_orders=int(n_fourier))


def efficiency_lamellarx(g_lpm, thickness_m, E_eV, grazing_angle_rad, material, duty, order,
                         *, n_fourier=10):
    """Diffraction efficiency of a lamellar grating at a given order (differentiable).

    Same as xr.efficiency_lamellarx (Blazr.efficiency_lamellarx): grooves of
    depth thickness_m, lands filling the fraction `duty` of the period, TE
    polarization, orders -n_fourier..n_fourier. material is a formula or a
    complex index. E_eV, grazing_angle_rad and an index broadcast. Returns a
    JAX array.
    """
    _check_precision(g_lpm, thickness_m, E_eV, grazing_angle_rad, material, duty)
    n = _material_index(material, E_eV)
    return _lamellar(g_lpm, thickness_m, E_eV, grazing_angle_rad, n, duty,
                     order=_check_order(order), n_orders=int(n_fourier))
