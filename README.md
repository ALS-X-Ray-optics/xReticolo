# xReticolo

Python bindings for `Blazr.m`, a grating-monochromator diffraction-efficiency
tool built on top of [RETICOLO](https://zenodo.org/records/14631951) (RCWA
solver by J.P. Hugonin and P. Lalanne). Calculations run in
[GNU Octave](https://octave.org/) — no MATLAB license required.

xReticolo is introduced, with worked examples, in
[Islegen-Wojdyla *et al.*, Proc. SPIE (2026)](https://doi.org/10.1117/12.3118611)
— see [Citing](#citing).

## Requirements

- Python >= 3.9
- [GNU Octave](https://octave.org/) (tested with 10.3.0 on macOS and
  11.3.0 on Windows 11), any of:
  - macOS: `brew install octave` (or MacPorts: `sudo port install octave`)
  - Debian/Ubuntu: `sudo apt install octave`; Fedora/RHEL: `sudo dnf install octave`
  - Windows: the installer from
    [octave.org/download](https://octave.org/download#ms-windows)
  - macOS/Linux with conda: `conda install -c conda-forge octave`

xreticolo finds Octave even when it isn't on `PATH`, which is common: the
Windows installer doesn't add it, apps started from the macOS Dock don't see
Homebrew's folder, and a conda environment's folders are only on `PATH` when
it is activated. It looks on `PATH`, in the running Python environment, and
in the standard install folders (`C:\Program Files\GNU Octave\Octave-*`,
Homebrew, MacPorts, `Octave-*.app`, `/usr/bin`, snap). For an install
elsewhere, set `XRETICOLO_OCTAVE` to the `octave-cli` executable or its
folder:

```python
import os
os.environ["XRETICOLO_OCTAVE"] = r"D:\tools\Octave-11.3.0\mingw64\bin"
```

If Octave can't be found or can't start, the error says where xreticolo
looked and how to fix it. `xr.find_octave_cli()` returns the path that will
be used. Octave installed with Flatpak is not supported.

## Install

```bash
pip install xreticolo
```

## Quickstart

```python
import xreticolo as xr

# blazed grating, +1 order efficiency at 806 eV
alpha_rad, beta_rad, theta_rad = xr.vls_trajectory(
    E_eV=806, E0_eV=806, g_lpm=287.44e3, p_m=24.301, q_m=7.573, cff=1.577
)
eta = xr.efficiency_blazedx(
    g_lpm=287.44e3, blazed_angle_deg=0.40, E_eV=806,
    grazing_angle_rad=1.5707963267948966 - alpha_rad, material="Au", order=1,
)
print(eta)
```

`xr.call(method, *args, nargout=1)` invokes any `Blazr.<method>` static
method directly, so it keeps working as `Blazr.m` gains new methods:

```python
eta = xr.call("efficiency_lamellar", pitch_m, thickness_m, wavelength_m,
              grazing_angle_rad, "Au")
```

### Saving results

`xr.save_efficiency_csv` writes efficiencies to a CSV file: the first row
describes the grating (`key=value` cells, plus the xreticolo version and
the column names), and each following row is one photon energy, with one
efficiency column per curve. `xr.read_efficiency_csv` reads it back.

```python
import numpy as np
import xreticolo as xr

g_lpm, blaze_deg, E0_eV, p_m, q_m, cff = 287.44e3, 0.40, 806, 24.301, 7.573, 1.577
E_eV = np.linspace(400, 1600, 7)
alpha_rad, _, _ = xr.vls_trajectory(E_eV, E0_eV, g_lpm, p_m, q_m, cff)
eta = {f"{coating} order 1": [xr.efficiency_blazedx(g_lpm, blaze_deg, E, np.pi / 2 - a, coating, 1)
                            for E, a in zip(E_eV, alpha_rad)]
       for coating in ("Au", "Ni")}

xr.save_efficiency_csv(
    "blazed_grating.csv", E_eV, eta,
    grating={"type": "blazed", "g_lpm": g_lpm, "blaze_deg": blaze_deg,
             "E0_eV": E0_eV, "cff": cff},
)
E_eV, eta, grating = xr.read_efficiency_csv("blazed_grating.csv")
```

gives

```text
type=blazed,g_lpm=287440.0,blaze_deg=0.4,E0_eV=806,cff=1.577,xreticolo=0.3.0,columns=E_eV;Au order 1;Ni order 1
400.0,0.28139751892122195,0.39789317971834565
600.0,0.3563514784240398,0.47914988814815884
...
```

## Materials

The `material` argument is any chemical formula, optionally with a density
in g/cm³: `"Au"`, `"Ni"`, `"Pt"`, `"B4C@2.52"`, `"SiO2@2.2"`. Elements
default to their tabulated density; `"SiC"` defaults to 2.9 g/cm³.

Optical constants are computed on the fly from the Henke atomic scattering
factors (10 eV – 30 keV, via [periodictable](https://github.com/python-periodictable/periodictable))
and handed to `Blazr.m` automatically, so any formula works with `xr.call()`
too. The index itself is available directly:

```python
xr.index_of_refraction("Au", 806)   # 1 - delta - i*beta
```

See [`examples/`](https://github.com/ALS-X-Ray-optics/xReticolo/tree/main/examples)
for full worked notebooks: blazed and lamellar gratings, efficiency vs.
photon energy, the harmonics example below, a measured (AFM) groove
profile, the throughput of a whole monochromator (pre-mirror × grating), a
lamellar-grating depth and duty-cycle sweep against harmonic contamination,
and a speed test for your computer.

## How long does it take?

Each efficiency is one RETICOLO solve in Octave (one "iteration"). Speed
depends a lot on the computer: an Apple M2 Max does about 12 it/s on a
typical blazed grating, while a small Windows PC (an Intel NUC) has been
seen at about 1 it/s. Measure yours, and get each example's expected
runtime on it, with:

```python
import xreticolo as xr
xr.speed_test()
```

| Typical solve (one energy, one order) | Apple M2 Max |
|---|---|
| Starting Octave (once per Python session) | 0.6 s |
| Blazed grating, `efficiency_blazedx` (20 layers, 21 Fourier orders) | 12 it/s |
| Lamellar grating, `efficiency_lamellarx` | 40 it/s |
| Arbitrary profile, `efficiency_profile` (100 layers, 41 Fourier orders) | 1.9 it/s |

| Example notebook, run top to bottom | Apple M2 Max | Windows NUC at ~1 it/s (estimated) |
|---|---|---|
| 01 blazed grating | 7 s | ~1.5 min |
| 02 lamellar grating | 5 s | ~1 min |
| 03 blazed-grating harmonics | 13 s | ~2.5 min |
| 04 arbitrary (AFM) profile | 1 min | ~12 min |
| 05 monochromator throughput | 18 s | ~3.5 min |
| 06 lamellar depth and duty-cycle sweep | 1.7 min | ~20 min |
| 07 speed test | 30 s | ~5 min |

The M2 Max times were measured with Octave 10.3.0. The NUC column scales
them by the ~12× difference in blazed-grating speed, so treat it as a rough
guide.
[Example 07](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_07_speed_test.ipynb)
runs the speed test with live progress bars, compares your computer with
these two, and shows how solve time grows with the number of layers and
Fourier orders, which is where `efficiency_profile` spends its time.

## Example: a blazed grating and its harmonics

A grating set to pass energy *E* in the +1 order also passes 2*E* in the +2
order and 3*E* in the +3 order, at the same angles. This follows an
850 l/mm, 1.2° blaze, gold-coated VLS grating (parameters from an SSRL 10-1
low-energy grating design) from 50 to 200 eV and computes all three
([full notebook](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_03_harmonics.ipynb)):

```python
import numpy as np
import xreticolo as xr

g_lpm, blazed_angle_deg, cff, material = 850e3, 1.2, 2.1, "Au"
E_opt_eV, p_m, q_m = 100, 18.0, 23.5       # VLS focusing
Es_eV = np.linspace(50, 200, 31)           # fundamental energies

eta = {m: np.zeros_like(Es_eV) for m in (1, 2, 3)}
for i, E_eV in enumerate(Es_eV):
    alpha_rad, _, _ = xr.vls_trajectory(E_eV, E_opt_eV, g_lpm, p_m, q_m, cff)
    for m in (1, 2, 3):   # order m passes energy m*E at the same angle
        eta[m][i] = xr.efficiency_blazedx(
            g_lpm, blazed_angle_deg, m * E_eV, np.pi / 2 - alpha_rad, material, m
        )
```

![Efficiency of the 1st, 2nd and 3rd orders vs. fundamental photon energy](https://raw.githubusercontent.com/ALS-X-Ray-optics/xReticolo/main/docs/example_03_harmonics.png)

The +2 order reaches about 30% of the +1 order's efficiency at 200 eV; the
+3 order stays below 6%. The 93 calculations take under ten seconds.

## Arbitrary groove profiles

Real grooves are never ideal sawtooths or rectangles. `xr.efficiency_profile`
takes any measured or modeled profile, e.g. an AFM trace, as one period of
positions and heights
([full notebook](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_04_arbitrary_profile.ipynb)):

```python
import numpy as np
import xreticolo as xr

g_lpm = 200e3                         # 200 l/mm, period 5 um
data = np.loadtxt("afm_profile.csv", delimiter=",", comments="#")
x_m = data[:, 0] / g_lpm              # position: fraction of the period -> m
y_m = data[:, 1] * 1e-9               # height: nm -> m

eta = xr.efficiency_profile(x_m, y_m, g_lpm, E_eV=700,
                            grazing_angle_rad=np.radians(2.8),
                            material="Au", order=[-1, 0, 1, 2])
```

The profile is cut into horizontal slices (`n_layers`, default 100); in each,
material fills wherever the profile is above the slice's mid-height, with
interpolated edges and any number of material intervals per slice.
`xr.profile_layers` returns the slices, to check them. Orders follow
`efficiency_blazedx`: a profile rising with *x* is blazed for +1. Increase
`n_layers` and `n_fourier` until the result stops changing. A staircase
profile reproduces `efficiency_blazedx` and a rectangular one
`efficiency_lamellarx` exactly.

![+1 order efficiency vs photon energy for a measured AFM groove profile and an ideal 0.2 degree sawtooth](https://raw.githubusercontent.com/ALS-X-Ray-optics/xReticolo/main/docs/example_04_arbitrary_profile.png)

## Monochromator geometry, mirrors and groove shapes

A few helpers that need no Octave:

- `xr.constant_deviation_trajectory(E_eV, g_lpm, deviation_rad)`: grating
  angles of a plane-grating monochromator scanned at a fixed deviation angle
  (exact; `xr.vls_trajectory` covers VLS gratings with a varying included
  angle). Both return `(alpha, beta, theta)` from the grating normal.
- `xr.mirror_reflectivity(material, E_eV, grazing_angle_rad, roughness_m=0)`:
  thick-mirror reflectivity (Fresnel, Névot–Croce roughness), e.g. for a
  pre-mirror; arguments broadcast like numpy arrays.
- `xr.blazed_profile(g_lpm, blaze_angle_deg, antiblaze_angle_deg=90)`: one
  period of a triangular groove for `xr.efficiency_profile`, e.g. to study
  the anti-blaze (back-wall) angle.

For example, the throughput of a pre-mirror and a blazed grating with a 3°
anti-blaze angle, along a 6° constant-deviation scan:

```python
import numpy as np
import xreticolo as xr

g_lpm = 200e3
Es_eV = np.linspace(250, 1200, 20)
alpha, beta, theta = xr.constant_deviation_trajectory(Es_eV, g_lpm, np.radians(6))

R_mirror = xr.mirror_reflectivity("Au", Es_eV, np.pi / 2 - theta)  # pre-mirror
x_m, y_m = xr.blazed_profile(g_lpm, blaze_angle_deg=0.2, antiblaze_angle_deg=3)
eta = np.array([xr.efficiency_profile(x_m, y_m, g_lpm, E, np.pi / 2 - a, "Au", 1)
                for E, a in zip(Es_eV, alpha)])
throughput = R_mirror * eta
```

For a VLS grating, the pre-mirror follows `np.pi / 2 - theta` from
`xr.vls_trajectory`.
[Example 05](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_05_monochromator_throughput.ipynb)
computes the monochromator's efficiency that way and plots the pre-mirror
trajectory over the mirror's reflectivity map, to see where it crosses the
critical angle and cuts off:

![Pre-mirror trajectory over gold and carbon reflectivity maps (photon energy vs grazing angle), with the critical angle](https://raw.githubusercontent.com/ALS-X-Ray-optics/xReticolo/main/docs/example_05_reflectivity_map.png)

## What's bundled

- `Blazr.m` — the grating efficiency/trajectory wrapper.
- The RETICOLO V7 RCWA engine (`reticolo_allege`), by J.P. Hugonin and
  P. Lalanne, CC-BY-4.0 — see
  [arXiv:2101.00901](https://arxiv.org/abs/2101.00901) and
  [zenodo.org/records/14631951](https://zenodo.org/records/14631951).
  If you use this package for published work, please cite that paper.

## Citing

If you use xReticolo in published work, please cite:

> A. Islegen-Wojdyla, K. H. Chan, M. Bergeret, C. Huschke, E. M. Gullikson,
> D. Voronov, S. Park, F. Riminucci, H. A. Padmore, K. A. Goldberg,
> "Adaptive trajectories for variable-included angle monochromator with
> variable line spacing gratings, and computation of diffraction efficiency
> using Reticolo," *Advances in Computational Methods for X-Ray Optics VII*,
> Proc. SPIE (2026). https://doi.org/10.1117/12.3118611

and, for the underlying RCWA solver, RETICOLO
([arXiv:2101.00901](https://arxiv.org/abs/2101.00901)).

## Development

```bash
pip install -e ".[examples,test]"
pytest
```

## License

BSD-3-Clause (see `LICENSE`) for the Python bindings and `Blazr.m`. The
bundled RETICOLO engine is distributed under its original CC-BY-4.0 license
from the authors.
