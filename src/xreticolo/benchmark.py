"""Measure how fast this computer runs xreticolo, and what the examples will cost.

    import xreticolo as xr
    result = xr.speed_test()

The typical case is the quickstart's: the +1 order of a blazed Au grating
(287.44 l/mm, 0.40 deg blaze, 20 layers, 21 Fourier orders) at energies
spread over 400-1600 eV on its VLS trajectory. Each energy is one
RETICOLO solve, i.e. one "iteration".
"""

import time

import numpy as np

from ._octave import OctaveSession, call
from .gratings import vls_trajectory

# Measured with xreticolo 0.3.0 and Octave 10.3.0 on an Apple M2 Max
# MacBook Pro (macOS 26), the reference for the runtime estimates.
REFERENCE_MACHINE = "Apple M2 Max (MacBook Pro), Octave 10.3.0"
REFERENCE_RATES = {          # iterations per second
    "blazed": 11.7,
    "lamellar": 40.0,
    "profile": 1.9,
}
REFERENCE_EXAMPLE_RUNTIMES_S = {   # whole notebook, run top to bottom
    "example_01_blazed": 7,
    "example_02_lamellar": 5,
    "example_03_harmonics": 13,
    "example_04_arbitrary_profile": 60,
    "example_05_monochromator_throughput": 18,
    "example_06_lamellar_param_sweep": 103,
    "example_09_coated_grating": 231,
}

_G_LPM = 287.44e3
_BLAZE_DEG = 0.40
_CFF, _P_M, _Q_M, _E0_EV = 1.577, 24.301, 7.573, 806.0


def _cases():
    """name -> (function of the energy, short description)."""
    def blazed(E):
        alpha, _, _ = vls_trajectory(E, _E0_EV, _G_LPM, _P_M, _Q_M, _CFF)
        return call("efficiency_blazedx", _G_LPM, _BLAZE_DEG, E, np.pi / 2 - alpha, "Au", 1)

    def lamellar(E):
        alpha, _, _ = vls_trajectory(E, _E0_EV, _G_LPM, _P_M, _Q_M, _CFF)
        return call("efficiency_lamellarx", _G_LPM, 8e-9, E, np.pi / 2 - alpha, "Au", 0.5, 1)

    p = 1 / _G_LPM
    x = np.array([0.0, p])                      # a sawtooth, sliced 100 times
    y = np.array([0.0, p * np.tan(np.deg2rad(_BLAZE_DEG))])

    def profile(E):
        alpha, _, _ = vls_trajectory(E, _E0_EV, _G_LPM, _P_M, _Q_M, _CFF)
        return call("efficiency_profile", x, y, _G_LPM, E, np.pi / 2 - alpha, "Au",
                    np.array([1.0]), 100, 20, -1)

    return {
        "blazed": (blazed, "blazed grating (efficiency_blazedx)"),
        "lamellar": (lamellar, "lamellar grating (efficiency_lamellarx)"),
        "profile": (profile, "arbitrary profile, 100 layers (efficiency_profile)"),
    }


def _progress(iterable, total, desc, enabled):
    if enabled:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            pass
        else:
            return tqdm(iterable, total=total, desc=desc, unit="it")
    return iterable


def _format_duration(seconds):
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def speed_test(n=20, *, cases=("blazed", "lamellar", "profile"), progress=True,
               verbose=True):
    """Time typical RETICOLO solves on this computer.

    n: energies per case (the profile case, about 6x slower, runs
        max(2, n // 4) of them).
    cases: any of "blazed", "lamellar", "profile".
    progress: show a tqdm progress bar if tqdm is installed.
    verbose: print a summary, with each example's expected runtime here.

    Returns a dict with "startup_s" (starting Octave and loading Blazr.m),
    "rates" ({case: iterations per second}), "relative_speed" (blazed rate
    over the reference machine's: 2.0 is twice as fast) and
    "example_runtimes_s" (expected runtime of each example notebook here).
    """
    available = _cases()
    unknown = [c for c in cases if c not in available]
    if unknown:
        raise ValueError(f"unknown case(s) {unknown}; choose from {list(available)}")
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")

    t0 = time.perf_counter()
    with OctaveSession() as session:            # a fresh Octave, just to time it
        session.call("material_index", "Au", 806.0)
    startup_s = time.perf_counter() - t0

    rates = {}
    for name in cases:
        func, desc = available[name]
        count = n if name != "profile" else max(2, n // 4)
        energies = np.linspace(400.0, 1600.0, count)
        func(_E0_EV)                            # warm-up: materials, paths, caches
        t0 = time.perf_counter()
        for E in _progress(energies, count, name, progress):
            func(float(E))
        rates[name] = count / (time.perf_counter() - t0)

    relative = None
    reference = rates.get("blazed")
    if reference is not None:
        relative = reference / REFERENCE_RATES["blazed"]
    example_runtimes = {
        k: v / relative
        for k, v in REFERENCE_EXAMPLE_RUNTIMES_S.items()
        if v is not None and relative
    }

    if verbose:
        print(f"Octave startup: {startup_s:.1f} s")
        for name, rate in rates.items():
            ref = REFERENCE_RATES[name]
            print(f"{available[name][1]:<52s} {rate:6.2f} it/s "
                  f"({rate / ref:.2f}x the reference)")
        if relative is not None:
            print(f"\nReference: {REFERENCE_MACHINE}")
            print("Expected example runtimes on this computer:")
            for k, v in example_runtimes.items():
                print(f"  {k:<40s} {_format_duration(v)}")

    return {
        "startup_s": startup_s,
        "rates": rates,
        "relative_speed": relative,
        "example_runtimes_s": example_runtimes,
    }
