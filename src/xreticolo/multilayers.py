"""Reflectivity of flat coatings and multilayers (no Octave needed).

    import xreticolo as xr

    # 30 nm of B4C on a gold mirror
    R = xr.multilayer_reflectivity([("B4C@2.52", 30e-9)], "Au", E_eV, grazing_rad)

    # W/Si multilayer: 100 periods of 3 nm, 1 nm of W per period, on Si
    stack = xr.periodic_multilayer("W", "Si", period_m=3e-9, n_periods=100, gamma=1/3)
    R = xr.multilayer_reflectivity(stack, "Si", 12e3, np.deg2rad(1.0))

Exact for flat layers (Parratt's recursion, equivalent to the transfer-matrix
method), with Nevot-Croce roughness at each interface: the model of the CXRO
multilayer calculator and IMD. Optical constants come from
index_of_refraction (Henke tables), or can be given directly.
"""

import numbers

import numpy as np

from .materials import _HC_EV_M, index_of_refraction


def _index(material, E_eV):
    """n = 1 - delta - i*beta for a material name or a given complex index."""
    if isinstance(material, numbers.Number):
        return np.full(np.shape(E_eV), complex(material))
    return index_of_refraction(material, E_eV)


def _normalise_layers(layers):
    """[(material, thickness_m, roughness_m), ...] from the user's layers."""
    out = []
    for i, layer in enumerate(layers):
        if isinstance(layer, (str, numbers.Number)) or len(layer) not in (2, 3):
            raise ValueError(
                f"layer {i} must be (material, thickness_m) or "
                f"(material, thickness_m, roughness_m), not {layer!r}"
            )
        material, thickness_m, *rest = layer
        roughness_m = rest[0] if rest else 0.0
        if not thickness_m >= 0 or not roughness_m >= 0:
            raise ValueError(f"layer {i}: thickness and roughness must be >= 0")
        out.append((material, float(thickness_m), float(roughness_m)))
    return out


def multilayer_reflectivity(layers, substrate, E_eV, grazing_angle_rad, *,
                            polarization="s"):
    """Reflectivity of a stack of flat layers on a thick substrate.

    layers: the layers from the top (vacuum side) down, each
        (material, thickness_m) or (material, thickness_m, roughness_m).
        roughness_m is the rms roughness of the layer's top interface
        (Nevot-Croce). An empty list is a bare substrate.
    substrate: material, or (material, roughness_m) for the roughness of
        the substrate's top interface.
    A material is a formula as for index_of_refraction ("W", "B4C@2.52",
    ...) or a complex index n = 1 - delta - i*beta.
    E_eV, grazing_angle_rad: photon energy [eV] and grazing angle [rad];
        they broadcast like numpy arrays, so a grid works:
        multilayer_reflectivity(stack, "Si", Es[:, None], angles[None, :]).
    polarization: "s" (TE, as mirror_reflectivity), "p" (TM) or
        "unpolarized" (their average).

    Returns the reflectivity (a float for scalar inputs). With no layers and
    "s", it is mirror_reflectivity.
    """
    pol = str(polarization).lower()
    if pol not in ("s", "p", "unpolarized"):
        raise ValueError(f"polarization must be 's', 'p' or 'unpolarized', not {polarization!r}")
    if pol == "unpolarized":
        R = 0.5 * (multilayer_reflectivity(layers, substrate, E_eV, grazing_angle_rad, polarization="s")
                   + multilayer_reflectivity(layers, substrate, E_eV, grazing_angle_rad, polarization="p"))
        return float(R) if np.ndim(R) == 0 else R

    stack = _normalise_layers(layers)
    if isinstance(substrate, (tuple, list)):
        substrate, substrate_roughness_m = substrate
    else:
        substrate_roughness_m = 0.0

    E_eV, grazing_angle_rad = np.broadcast_arrays(
        np.asarray(E_eV, dtype=float), np.asarray(grazing_angle_rad, dtype=float)
    )
    k0 = 2 * np.pi * E_eV / _HC_EV_M
    cos2 = np.cos(grazing_angle_rad) ** 2

    # media from the top: vacuum, the layers, the substrate. Waves go as
    # exp(i kz z) with n = 1 - delta + i*beta, so Im(kz) >= 0 means decay.
    indices = [np.ones_like(E_eV, dtype=complex)]
    indices += [np.conj(_index(m, E_eV)) for m, _, _ in stack]
    indices.append(np.conj(_index(substrate, E_eV)))
    thicknesses = [t for _, t, _ in stack]
    roughnesses = [r for _, _, r in stack] + [float(substrate_roughness_m)]

    kz = [k0 * np.sqrt(n**2 - cos2) for n in indices]
    # p: the Fresnel coefficient uses kz/n^2 in place of kz
    q = kz if pol == "s" else [k / n**2 for k, n in zip(kz, indices)]

    # Parratt's recursion, from the substrate up
    X = np.zeros_like(E_eV, dtype=complex)
    for j in range(len(indices) - 2, -1, -1):
        r = (q[j] - q[j + 1]) / (q[j] + q[j + 1])
        r = r * np.exp(-2 * kz[j] * kz[j + 1] * roughnesses[j] ** 2)
        if j + 1 < len(indices) - 1:            # the layer below has a thickness
            X = X * np.exp(2j * kz[j + 1] * thicknesses[j])
        X = (r + X) / (1 + r * X)
    R = np.abs(X) ** 2
    return float(R) if R.ndim == 0 else R


def periodic_multilayer(top, bottom, period_m, n_periods, gamma=0.5, *,
                        roughness_m=0.0):
    """Layers of a periodic multilayer, for multilayer_reflectivity.

    top, bottom: the two materials of each period, top one first (e.g. the
        absorber "W" and the spacer "Si"); formulas or complex indices.
    period_m: period [m]. n_periods: number of periods.
    gamma: fraction of each period taken by the top material.
    roughness_m: rms roughness of every interface [m].

    Returns a list of (material, thickness_m, roughness_m), top first; add
    a capping layer by putting it in front, e.g. [("B4C", 2e-9)] + stack.
    """
    n_periods = int(n_periods)
    if n_periods < 1 or not 0 < gamma < 1 or not period_m > 0:
        raise ValueError("need n_periods >= 1, 0 < gamma < 1 and period_m > 0")
    pair = [(top, gamma * period_m, roughness_m),
            (bottom, (1 - gamma) * period_m, roughness_m)]
    return pair * n_periods
