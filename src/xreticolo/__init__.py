"""xreticolo: Python bindings for Blazr/RETICOLO x-ray grating diffraction calculations.

Wraps Blazr.m's static methods, running under GNU Octave (no MATLAB license
required). Bundles the RETICOLO RCWA solver (Hugonin & Lalanne, CC-BY-4.0)
material optical constants are computed on the fly from Henke tables (via
periodictable), so any element or compound works.

    import xreticolo as xr

    eta = xr.call("efficiency_lamellar", pitch_m, thickness_m, wavelength_m,
                   grazing_angle_rad, "Au")

    n = xr.index_of_refraction("SiO2@2.2", 806)   # 1 - delta - i*beta

    alpha_rad, beta_rad, theta_rad = xr.vls_trajectory(
        E_eV, E0_eV, g_lpm, p_m, q_m, cff
    )

`call()` works with any Blazr.m static method, present or future. The other
functions are thin, tested convenience wrappers around the ones used most.
"""

import numpy as np

from ._locate import OctaveNotFoundError, find_octave_cli
from ._octave import OctaveError, OctaveSession, call
from ._slicing import coated_slices
from .gratings import (blazed_profile, constant_deviation_trajectory, fixed_cff_trajectory,
                       vls_trajectory)
from .server import serve
from .benchmark import speed_test
from .export import read_efficiency_csv, save_efficiency_csv
from .materials import _HC_EV_M, index_of_refraction, mirror_reflectivity
from .multilayers import _index, _normalise_layers, multilayer_reflectivity, periodic_multilayer

__version__ = "0.5.0"


def efficiency_blazedx(g_lpm, blazed_angle_deg, E_eV, grazing_angle_rad, material, order):
    """Diffraction efficiency of a blazed grating at a given order."""
    return call(
        "efficiency_blazedx",
        g_lpm, blazed_angle_deg, E_eV, grazing_angle_rad, material, order,
    )


def efficiency_lamellarx(g_lpm, thickness_m, E_eV, grazing_angle_rad, material, duty, order):
    """Diffraction efficiency of a lamellar grating at a given order."""
    return call(
        "efficiency_lamellarx",
        g_lpm, thickness_m, E_eV, grazing_angle_rad, material, duty, order,
    )


def efficiency_profile(x_m, y_m, g_lpm, E_eV, grazing_angle_rad, material, order=1,
                       *, n_layers=100, n_fourier=20, polarization="TM",
                       coating=None, growth="vertical"):
    """Diffraction efficiency of a grating with an arbitrary groove profile.

    x_m, y_m: one period of the groove profile [m], e.g. an AFM trace:
        positions (non-decreasing; a repeated x makes a vertical wall) and
        heights (any offset). The period is 1/g_lpm; the profile is closed
        back to its first point at x_m[0] + 1/g_lpm.
    material: the grating's material (the substrate, if coated).
    order: diffraction order, or a sequence of orders (returns an array).
        Same sign convention as efficiency_blazedx: a profile rising with x
        is blazed for order +1.
    n_layers: number of slices the profile is cut into for RCWA.
    n_fourier: Fourier orders kept, -n_fourier..n_fourier.
    polarization: "TM" (as efficiency_blazedx) or "TE".
    coating: layers on top of the profile, from the top down, each
        (material, thickness_m), as for multilayer_reflectivity, e.g.
        [("Au", 4e-9), ("Cr", 1e-9)] for 4 nm of Au on a 1 nm Cr binder.
        A material is a formula or a complex index 1 - delta - i*beta.
    growth: how the coating follows the grooves. "vertical": every
        interface is the profile shifted up by the thickness (directional
        deposition, e.g. evaporation). "normal": the thickness is measured
        normal to the surface everywhere (conformal, e.g. sputtering).

    Each slice holds, at each x, the material found at the slice's
    mid-height (interpolated edges, any number of intervals per slice).
    With a coating, slices are also cut at every flat part of an interface.
    Increase n_layers and n_fourier until the result stops changing: thin
    coatings need more slices.
    """
    pol = {"TE": 1, "TM": -1}.get(str(polarization).upper())
    if pol is None:
        raise ValueError(f"polarization must be 'TE' or 'TM', not {polarization!r}")
    x_m = np.asarray(x_m, dtype=float).ravel()
    y_m = np.asarray(y_m, dtype=float).ravel()
    if x_m.shape != y_m.shape:
        raise ValueError(f"x_m and y_m have different lengths ({x_m.size} and {y_m.size})")
    orders = np.atleast_1d(np.asarray(order, dtype=float))
    if coating is None:
        eta = call(
            "efficiency_profile", x_m, y_m, g_lpm, E_eV, grazing_angle_rad, material,
            orders, int(n_layers), int(n_fourier), pol,
        )
    else:
        eta = _efficiency_coated(x_m, y_m, g_lpm, E_eV, grazing_angle_rad, material,
                                 orders, coating, growth, int(n_layers), int(n_fourier), pol)
    eta = np.atleast_1d(np.asarray(eta, dtype=float)).ravel()
    return float(eta[0]) if np.ndim(order) == 0 else eta


def _coating_layers(coating):
    """[(material, thickness_m), ...] top first, without roughness."""
    layers = _normalise_layers(coating)
    if any(r > 0 for _, _, r in layers):
        raise ValueError("coating roughness can't be modelled in RCWA: give (material, thickness_m)")
    return [(m, t) for m, t, _ in layers]


def _efficiency_coated(x_m, y_m, g_lpm, E_eV, grazing_angle_rad, material, orders,
                       coating, growth, n_layers, n_fourier, pol):
    layers = _coating_layers(coating)[::-1]                 # bottom first
    pitch_m = 1 / g_lpm
    slices = coated_slices(x_m, y_m, pitch_m, [t for _, t in layers], n_layers, growth)
    # RETICOLO's indices (1 - delta + i*beta): vacuum, layers bottom up, substrate
    n = [1.0 + 0j] + [complex(np.conj(_index(m, E_eV))) for m, _ in layers]
    n.append(complex(np.conj(_index(material, E_eV))))
    substrate_code, vacuum_code = len(n), 1                 # 1-based, as in Octave
    K = len(layers)

    def to_octave(c):                                       # 0 / 1..K / K+1
        return substrate_code if c == 0 else (vacuum_code if c == K + 1 else c + 1)

    # each distinct slice is sent (and solved by RETICOLO) once
    n_edges, edges, codes, heights, slice_textures = [], [], [], [], []
    textures = {}
    for thickness, starts, slice_codes in slices:
        heights.append(thickness)
        key = (tuple(np.round(starts / pitch_m, 12)), tuple(int(c) for c in slice_codes))
        if key not in textures:
            textures[key] = len(textures) + 1
            if starts.size == 1:
                n_edges.append(0)
            else:
                n_edges.append(starts.size)
                edges.extend(starts.tolist())
            codes.extend(to_octave(int(c)) for c in slice_codes)
        slice_textures.append(textures[key])
    return call(
        "efficiency_slices", pitch_m, _HC_EV_M / float(E_eV), grazing_angle_rad,
        [v.real for v in n], [v.imag for v in n], n_edges, edges, codes,
        slice_textures, heights, orders, n_fourier, pol,
    )


def coated_profile_layers(x_m, y_m, g_lpm, material, coating, n_layers=100,
                          growth="vertical"):
    """How efficiency_profile slices a coated profile, e.g. to plot it.

    Same arguments as efficiency_profile. Returns a list of slices from the
    top down, each (z_bottom_m, z_top_m, [(x_start_m, x_end_m, name), ...])
    with x within one period [0, 1/g_lpm] measured from x_m[0], z measured
    from the profile's lowest point, and name "vacuum", a coating material
    or the substrate material (as given).
    """
    layers = _coating_layers(coating)[::-1]
    pitch_m = 1 / g_lpm
    slices = coated_slices(x_m, y_m, pitch_m, [t for _, t in layers], n_layers, growth)
    names = [material] + [m for m, _ in layers] + ["vacuum"]
    top = sum(t for t, _, _ in slices)
    out = []
    for thickness, starts, codes in slices:
        ends = np.append(starts[1:], pitch_m)
        out.append((top - thickness, top,
                    [(float(a), float(b), names[int(c)]) for a, b, c in zip(starts, ends, codes)]))
        top -= thickness
    return out


def profile_layers(x_m, y_m, g_lpm, n_layers=100):
    """How efficiency_profile slices a groove profile, e.g. to plot it.

    Returns (layers, height_m): layers[k] for k = 0 (bottom) .. n_layers-1
    (top) is a list of (x_start_m, x_end_m) intervals filled with material,
    within one period [0, 1/g_lpm] measured from x_m[0]; each slice is
    height_m / n_layers thick, its bottom at k * height_m / n_layers above
    the profile's lowest point.
    """
    x_m = np.asarray(x_m, dtype=float).ravel()
    y_m = np.asarray(y_m, dtype=float).ravel()
    raw, height_m = call("profile_layers", x_m, y_m, 1 / g_lpm, int(n_layers), nargout=2)
    if isinstance(raw, dict):  # a single layer comes back unwrapped
        raw = [raw]
    layers = []
    for layer in raw:
        edges = np.atleast_1d(np.asarray(layer["edges_m"], dtype=float))
        filled = np.atleast_1d(np.asarray(layer["filled"], dtype=bool))
        starts = np.concatenate([[0.0], edges[:-1]])
        layers.append([(float(a), float(b)) for a, b, f in zip(starts, edges, filled) if f])
    return layers, float(height_m)


def __getattr__(name):
    # xr.diff: the differentiable (JAX/meent) versions, imported on first use
    # so that the package never needs JAX otherwise.
    if name == "diff":
        import importlib

        return importlib.import_module(".diff", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "call",
    "OctaveError",
    "OctaveSession",
    "OctaveNotFoundError",
    "find_octave_cli",
    "index_of_refraction",
    "mirror_reflectivity",
    "multilayer_reflectivity",
    "periodic_multilayer",
    "constant_deviation_trajectory",
    "blazed_profile",
    "vls_trajectory",
    "fixed_cff_trajectory",
    "serve",
    "efficiency_blazedx",
    "efficiency_lamellarx",
    "efficiency_profile",
    "profile_layers",
    "coated_profile_layers",
    "speed_test",
    "save_efficiency_csv",
    "read_efficiency_csv",
    "__version__",
]
