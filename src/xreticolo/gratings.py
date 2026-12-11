"""Grating geometry: trajectories and groove profiles (no Octave needed)."""

import numpy as np

from .materials import _HC_EV_M


def vls_trajectory(E_eV, E0_eV, g_lpm, p_m, q_m, cff):
    """Grating angles for a VLS grating monochromator, first order.

    The included angle varies with energy so that the focus stays put: the
    grating is set at the fixed-focus constant cff = cos(beta)/cos(alpha) at
    the design energy E0_eV, which fixes the defocus coefficient b2 of the
    groove-density variation; at each energy, alpha is the root of the
    focusing condition with that b2 (a quadratic in sin(alpha)).

    E_eV: photon energy [eV], scalar or array. E0_eV: design energy [eV].
    g_lpm: central line density [lines/m]. p_m, q_m: source-grating and
    grating-focus distances [m]. cff: fixed-focus constant at E0_eV (> 1).

    Returns (alpha_rad, beta_rad, theta_rad): angles from the grating normal,
    beta negative (the other side of the normal), theta = (alpha - beta)/2
    the half included angle. The grazing incidence angle on the grating is
    pi/2 - alpha. Floats for a scalar energy, arrays otherwise; NaN where an
    energy has no solution. Same as Blazr.vls_trajectory in Octave.
    """
    E = np.asarray(E_eV, dtype=float)
    lambda_m = _HC_EV_M / E
    lambda0_m = _HC_EV_M / float(E0_eV)
    m = 1                                       # diffraction order

    # design energy: sin(alpha0) from cff, then the defocus coefficient b2
    k0 = m * lambda0_m * g_lpm
    x0 = (-2 * k0 + np.sqrt((2 * k0) ** 2 - 4 * (cff**2 - 1) * (1 - k0**2 - cff**2))) \
        / (2 * (cff**2 - 1))
    y0 = -np.sqrt(1 - cff**2 * (1 - x0**2))
    b2 = (1 - x0**2) / p_m + (1 - y0**2) / q_m
    b2 /= 2 * g_lpm * lambda0_m

    # each energy: p2 x^2 + p1 x + p0 = 0 for x = sin(alpha)
    k = m * g_lpm * lambda_m
    p2 = -(1 / p_m + 1 / q_m)
    p1 = 2 * k / q_m
    p0 = 1 / p_m + 1 / q_m - k**2 / q_m - 2 * b2 * k
    with np.errstate(invalid="ignore"):
        x = (-p1 - np.sqrt(p1**2 - 4 * p2 * p0)) / (2 * p2)
        alpha_rad = np.arcsin(x)
        beta_rad = -np.arcsin(x - k)
    theta_rad = (alpha_rad - beta_rad) / 2
    if alpha_rad.ndim == 0:
        return float(alpha_rad), float(beta_rad), float(theta_rad)
    return alpha_rad, beta_rad, theta_rad


def constant_deviation_trajectory(E_eV, g_lpm, deviation_rad, order=1):
    """Grating angles for a monochromator with a fixed deviation angle.

    For a plane grating scanned at a constant deviation (180 deg minus the
    included angle), e.g. a PGM without a variable included angle. Exact
    solution of the grating equation sin(alpha) + sin(beta) = order*lambda*g
    with alpha - beta = pi - deviation.

    Returns (alpha_rad, beta_rad, theta_rad) with the conventions of
    vls_trajectory: angles from the grating normal, beta negative (the other
    side of the normal), theta = (alpha - beta)/2 the half included angle.
    The grazing incidence angle on the grating is pi/2 - alpha.
    """
    E_eV = np.asarray(E_eV, dtype=float)
    lambda_m = _HC_EV_M / E_eV
    theta_rad = np.full_like(lambda_m, (np.pi - deviation_rad) / 2)
    s = order * lambda_m * g_lpm / (2 * np.cos(theta_rad))
    if np.any(np.abs(s) > 1):
        raise ValueError(
            "no solution: the wavelength is too long for this line density and "
            "deviation angle (order*lambda*g > 2*sin(deviation/2))"
        )
    half_difference_rad = np.arcsin(s)
    alpha_rad = theta_rad + half_difference_rad
    beta_rad = -(theta_rad - half_difference_rad)
    if alpha_rad.ndim == 0:
        return float(alpha_rad), float(beta_rad), float(theta_rad)
    return alpha_rad, beta_rad, theta_rad


def fixed_cff_trajectory(E_eV, g_lpm, cff, order=1):
    """Grating angles for a plane grating monochromator at a fixed cff.

    cff = cos(beta)/cos(alpha) is held constant while scanning, e.g. a PGM
    in collimated light. Exact solution of the grating equation
    sin(alpha) + sin(beta) = order*lambda*g with that constraint (the
    angles vls_trajectory gives at its design energy).

    Returns (alpha_rad, beta_rad, theta_rad) with the conventions of
    vls_trajectory: angles from the grating normal, beta negative, theta the
    half included angle. The grazing incidence angle is pi/2 - alpha.
    Floats for a scalar energy, arrays otherwise; NaN where an energy has no
    solution.
    """
    if cff <= 0 or cff == 1:
        raise ValueError("cff must be positive and not 1")
    E = np.asarray(E_eV, dtype=float)
    k = order * g_lpm * _HC_EV_M / E
    c2 = cff**2
    with np.errstate(invalid="ignore"):
        x = (-2 * k + np.sqrt((2 * k) ** 2 - 4 * (c2 - 1) * (1 - k**2 - c2))) / (2 * (c2 - 1))
        alpha_rad = np.arcsin(x)
        beta_rad = -np.arcsin(x - k)
    theta_rad = (alpha_rad - beta_rad) / 2
    if alpha_rad.ndim == 0:
        return float(alpha_rad), float(beta_rad), float(theta_rad)
    return alpha_rad, beta_rad, theta_rad


def blazed_profile(g_lpm, blaze_angle_deg, antiblaze_angle_deg=90.0):
    """One period of a triangular (blazed) groove, for efficiency_profile.

    The facet rises from x = 0 at blaze_angle_deg to the apex, then falls at
    antiblaze_angle_deg back to the next period at x = 1/g_lpm. The default,
    90 deg, is a vertical back wall: the ideal sawtooth of efficiency_blazedx.

    Returns (x_m, y_m). Three points describe the triangle exactly, since
    efficiency_profile interpolates linearly between points.
    """
    if not 0 < blaze_angle_deg < 90:
        raise ValueError("blaze_angle_deg must be between 0 and 90")
    if not 0 < antiblaze_angle_deg <= 90:
        raise ValueError("antiblaze_angle_deg must be in (0, 90]")
    pitch_m = 1 / g_lpm
    tan_blaze = np.tan(np.radians(blaze_angle_deg))
    if antiblaze_angle_deg == 90:
        apex_m = pitch_m
    else:
        tan_anti = np.tan(np.radians(antiblaze_angle_deg))
        apex_m = pitch_m * tan_anti / (tan_blaze + tan_anti)
    height_m = apex_m * tan_blaze
    return np.array([0.0, apex_m, pitch_m]), np.array([0.0, height_m, 0.0])
