"""X-ray optical constants, computed on the fly from Henke tables.

Uses ``periodictable`` (Henke/CXRO atomic scattering factors, 10 eV - 30 keV),
so any element or compound works, not just a fixed list of bundled files:

    import xreticolo as xr

    xr.index_of_refraction("Au", 806)          # 1 - delta - i*beta
    xr.index_of_refraction("SiO2@2.2", 806)    # formula@density [g/cm^3]

A material is a chemical formula, optionally followed by ``@density``.
Without one, the element's tabulated density is used (or, for the few
compounds listed in ``DEFAULT_DENSITIES``, the value there).
"""

from functools import lru_cache

import numpy as np
import periodictable
from periodictable import xsf

# Densities [g/cm^3] for compounds periodictable has no default for. SiC uses
# 2.9 to match the static table xreticolo used to bundle (crystalline SiC is
# ~3.21: pass "SiC@3.21" for that).
DEFAULT_DENSITIES = {
    "SiC": 2.9,
}

# exact SI (2019) values, the same as Blazr.m's
_PLANCK_JS = 6.62607015e-34
_SPEED_OF_LIGHT_M_S = 299792458.0
_ELEMENTARY_CHARGE_C = 1.602176634e-19
# h*c/e [eV*m]: photon wavelength = _HC_EV_M / E_eV
_HC_EV_M = _PLANCK_JS * _SPEED_OF_LIGHT_M_S / _ELEMENTARY_CHARGE_C

# Henke tables cover 10 eV - 30 keV.
E_MIN_EV = 10.0
E_MAX_EV = 30000.0
# Log-spaced points added to the elements' own tabulated energies, so the
# table stays dense between Henke's (already edge-resolved) native points.
_N_LOG_POINTS = 4000


def _formula(material):
    try:
        compound = periodictable.formula(material)
    except Exception as err:
        raise ValueError(f"not a valid material formula: {material!r} ({err})") from None
    if not compound.atoms:
        raise ValueError(f"not a valid material formula: {material!r}")
    if compound.density is None:
        density = DEFAULT_DENSITIES.get(str(compound))
        if density is None:
            raise ValueError(
                f"no default density for {material!r}: give one as '{material}@<g/cm^3>'"
            )
        compound = periodictable.formula(compound, density=density)
    return compound


def _native_energies_eV(compound):
    """Union of the Henke tabulated energies of the compound's elements."""
    grids = [np.geomspace(E_MIN_EV, E_MAX_EV, _N_LOG_POINTS)]
    for element in compound.atoms:
        xray = element.xray
        xray.scattering_factors(energy=1.0)  # loads the element's table
        table = getattr(xray, "_table", None)
        if table is not None:
            grids.append(np.asarray(table[0], dtype=float) * 1000.0)
    energies = np.unique(np.concatenate(grids))
    return energies[(energies >= E_MIN_EV) & (energies <= E_MAX_EV)]


def index_of_refraction(material, E_eV):
    """Complex index of refraction n = 1 - delta - i*beta at photon energy E_eV.

    ``material`` is a chemical formula, optionally ``formula@density``
    (g/cm^3), e.g. "Au", "Ni", "SiC@3.21", "SiO2@2.2". Returns NaN outside
    10 eV - 30 keV.
    """
    energy_keV = np.asarray(E_eV, dtype=float) / 1000.0
    return xsf.index_of_refraction(_formula(material), energy=energy_keV)


@lru_cache(maxsize=None)
def index_table(material):
    """(E_eV, n) arrays tabulating index_of_refraction over 10 eV - 30 keV.

    This is what is handed to Blazr.m, which interpolates it linearly. NaN
    entries (gaps in the Henke data) are dropped.
    """
    compound = _formula(material)
    E_eV = _native_energies_eV(compound)
    n = xsf.index_of_refraction(compound, energy=E_eV / 1000.0)
    keep = np.isfinite(n)
    E_eV, n = E_eV[keep], n[keep]
    E_eV.setflags(write=False)
    n.setflags(write=False)
    return E_eV, n


def is_material(value):
    """True if value is a string naming a valid material."""
    if not isinstance(value, str):
        return False
    try:
        _formula(value)
    except ValueError:
        return False
    return True


def mirror_reflectivity(material, E_eV, grazing_angle_rad, roughness_m=0.0):
    """Reflectivity of a thick, flat mirror (s-polarization).

    Fresnel reflectivity of a single interface with Nevot-Croce roughness,
    the model of the CXRO "mirror" calculator. Arguments broadcast against
    each other like numpy arrays, so a grid of energies and angles works:

        R = mirror_reflectivity("Au", Es_eV[:, None], angles_rad[None, :])

    ``material`` as for index_of_refraction ("Rh", "SiO2@2.2", ...);
    ``roughness_m`` is the rms high-spatial-frequency roughness [m].
    """
    E_eV, grazing_angle_rad = np.broadcast_arrays(
        np.asarray(E_eV, dtype=float), np.asarray(grazing_angle_rad, dtype=float)
    )
    n = index_of_refraction(material, E_eV)
    k0 = 2 * np.pi * E_eV / _HC_EV_M
    k_in = k0 * np.sin(grazing_angle_rad)
    k_out = k0 * np.sqrt(n**2 - np.cos(grazing_angle_rad) ** 2)
    r = (k_in - k_out) / (k_in + k_out) * np.exp(-2 * k_in * k_out * roughness_m**2)
    R = np.abs(r) ** 2
    return float(R) if R.ndim == 0 else R
