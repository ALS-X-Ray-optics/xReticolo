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
from .gratings import blazed_profile, constant_deviation_trajectory, vls_trajectory
from .benchmark import speed_test
from .export import read_efficiency_csv, save_efficiency_csv
from .materials import index_of_refraction, mirror_reflectivity

__version__ = "0.3.0"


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
                       *, n_layers=100, n_fourier=20, polarization="TM"):
    """Diffraction efficiency of a grating with an arbitrary groove profile.

    x_m, y_m: one period of the groove profile [m], e.g. an AFM trace:
        positions (non-decreasing; a repeated x makes a vertical wall) and
        heights (any offset). The period is 1/g_lpm; the profile is closed
        back to its first point at x_m[0] + 1/g_lpm.
    order: diffraction order, or a sequence of orders (returns an array).
        Same sign convention as efficiency_blazedx: a profile rising with x
        is blazed for order +1.
    n_layers: number of slices the profile is cut into for RCWA.
    n_fourier: Fourier orders kept, -n_fourier..n_fourier.
    polarization: "TM" (as efficiency_blazedx) or "TE".

    Each slice holds material wherever the profile is above the slice's
    mid-height (interpolated edges, any number of intervals per slice).
    Increase n_layers and n_fourier until the result stops changing.
    """
    pol = {"TE": 1, "TM": -1}.get(str(polarization).upper())
    if pol is None:
        raise ValueError(f"polarization must be 'TE' or 'TM', not {polarization!r}")
    x_m = np.asarray(x_m, dtype=float).ravel()
    y_m = np.asarray(y_m, dtype=float).ravel()
    if x_m.shape != y_m.shape:
        raise ValueError(f"x_m and y_m have different lengths ({x_m.size} and {y_m.size})")
    orders = np.atleast_1d(np.asarray(order, dtype=float))
    eta = call(
        "efficiency_profile", x_m, y_m, g_lpm, E_eV, grazing_angle_rad, material,
        orders, int(n_layers), int(n_fourier), pol,
    )
    eta = np.atleast_1d(np.asarray(eta, dtype=float)).ravel()
    return float(eta[0]) if np.ndim(order) == 0 else eta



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


__all__ = [
    "call",
    "OctaveError",
    "OctaveSession",
    "OctaveNotFoundError",
    "find_octave_cli",
    "index_of_refraction",
    "mirror_reflectivity",
    "constant_deviation_trajectory",
    "blazed_profile",
    "vls_trajectory",
    "efficiency_blazedx",
    "efficiency_lamellarx",
    "efficiency_profile",
    "profile_layers",
    "speed_test",
    "save_efficiency_csv",
    "read_efficiency_csv",
    "__version__",
]
