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

### From a spreadsheet (*experimental*)

> **Experimental, and only for Excel for Windows or LibreOffice Calc** (any
> system). It relies on the `WEBSERVICE` function, which Excel for Mac, Excel
> on the web and Google Sheets do not have. Google Sheets could not use it
> anyway: it fetches URLs from Google's computers, which cannot reach a server
> on yours.

`xreticolo-serve` starts a small web server on your computer that answers
efficiency queries, and spreadsheet cells fetch the answers with
`WEBSERVICE`.

1. Install xreticolo 0.5.0 or later, which includes the server:

   ```bash
   pip install --upgrade xreticolo
   ```

2. Start the server and leave the terminal open (Ctrl+C stops it):

   ```bash
   xreticolo-serve          # or: python -m xreticolo.server
   ```

   It prints `xreticolo server on http://127.0.0.1:8765/`. Open that address
   in a browser to see the endpoints. `--port 9000` picks another port, and
   `--quiet` stops it logging each request. From Python, `xr.serve()` does the
   same (it blocks until interrupted).

3. In a cell, fetch a value:

   ```text
   =NUMBERVALUE(WEBSERVICE("http://127.0.0.1:8765/blazed?g_lpm=1200e3&blaze_deg=1&E_eV="&A2&"&cff=2&material=Au"), ".")
   ```

   Put energies in column A and fill the formula down. Each answer is plain
   text; `NUMBERVALUE(..., ".")` turns it into a number whatever the
   spreadsheet's decimal separator.

4. If cells stay empty, force a full recalculation: Ctrl+Alt+F9 in Excel,
   Ctrl+Shift+F9 in LibreOffice. Excel calculates nothing until you click
   "Enable Editing" on a downloaded file; LibreOffice may ask you to allow
   updating links.

Endpoints: `/blazed`, `/lamellar`, `/mirror` and `/angles` (grazing angles:
`which=grating`, the default, `exit` for the diffracted beam, or `premirror`
for a PGM pre-mirror, 90° − θ). The grating angle is given as `grazing_deg`, `deviation_deg` (plane
grating, constant deviation), `cff` (plane grating, fixed cff) or `cff` with
`E0_eV`, `p_m` and `q_m` (VLS grating; order *m* at *E* uses the first-order
angle for *E*/*m*). `E_eV` also takes a comma-separated list, and
`&format=csv` adds a header and an energy column.

Two examples come as workbooks. Each has a "Live" sheet that fetches its
values from the server (edit the yellow cells to change the inputs) and a
"Computed values" sheet with the same results as plain numbers and charts,
which opens in any spreadsheet:

- [`examples/example_03_harmonics.xlsx`](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_03_harmonics.xlsx):
  example 03 from 50 to 1600 eV, the efficiency of the first three orders.
- [`examples/example_05_monochromator_throughput.xlsx`](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_05_monochromator_throughput.xlsx):
  example 05 from 250 to 4000 eV: pre-mirror and grating angles, mirror
  reflectivity at E, 2E and 3E, grating efficiency in orders 1–3, the
  throughput of each order and the harmonic contamination (2E/E and 3E/E,
  ratios of throughputs, so the mirror's lower reflectivity at 2E and 3E is
  included).

The scripts that build them, and one that checks a workbook's formulas
against a running server, are in
[`examples/tools/`](https://github.com/ALS-X-Ray-optics/xReticolo/tree/main/examples/tools)
(they need `openpyxl`).

If a cell shows `#NAME?`, the spreadsheet has no `WEBSERVICE`. If every cell
shows `#VALUE!`, the server is not running (or is on another port); if only
some do, open that cell's URL in a browser to read the error.

The server listens on 127.0.0.1 only (this computer), has no password,
computes one query at a time and remembers answers, so recalculating a sheet
is instant.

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
a speed test for your computer, coated mirrors and multilayers, and coated
gratings (a thin-film blazed grating and a multilayer grating).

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
| 08 coated mirrors and multilayers | 7 s | seconds (Python only, no Octave) |
| 09 coated gratings (thin film, multilayer) | 4 min | ~45 min |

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
  angle; `xr.fixed_cff_trajectory(E_eV, g_lpm, cff)` a plane grating at a
  fixed cff). All return `(alpha, beta, theta)` from the grating normal.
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

## Coatings and multilayers

`xr.multilayer_reflectivity` gives the reflectivity of any stack of flat
layers on a substrate: a protective or low-energy coating on a mirror, or
a periodic multilayer. It is exact for flat layers (Parratt's recursion),
with Névot–Croce roughness at each interface, runs in Python without
Octave, and takes about 40 µs per point even for a 200-layer stack.

```python
import numpy as np
import xreticolo as xr

E_eV = np.linspace(100, 4000, 1000)
grazing_rad = np.deg2rad(1.5)

# 10 nm of carbon on a gold mirror, 0.3 nm rms roughness on the gold
R_coated = xr.multilayer_reflectivity([("C@2.2", 10e-9)], ("Au", 0.3e-9), E_eV, grazing_rad)

# W/Si multilayer: 100 periods of 3 nm, 1 nm of W in each, on Si
stack = xr.periodic_multilayer("W", "Si", period_m=3e-9, n_periods=100,
                               gamma=1/3, roughness_m=0.3e-9)
R_ml = xr.multilayer_reflectivity(stack, "Si", 12e3, np.deg2rad(np.linspace(0.5, 1.5, 1001)))
```

It agrees with RETICOLO solving the same flat stack to 1e-10, and with
CXRO's multilayer calculator to 1e-4 at the Bragg peak.
[Example 08](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_08_multilayers.ipynb)
covers a carbon-coated gold mirror, a W/Si multilayer at 12 keV and a Mo/Si
EUV multilayer:

![Reflectivity of a gold mirror with 10 and 30 nm carbon coatings, against bare gold and solid carbon, 100-4000 eV at 1.5 degrees grazing](https://raw.githubusercontent.com/ALS-X-Ray-optics/xReticolo/main/docs/example_08_coated_mirror.png)

## Coated gratings

`efficiency_profile` also takes a `coating`: layers on top of the groove
profile, from the top down, as for `multilayer_reflectivity`. The coating
follows the grooves, either shifted straight up (`growth="vertical"`, as
from evaporation) or with the same thickness normal to every facet
(`growth="normal"`, closer to sputtering):

```python
import numpy as np
import xreticolo as xr

g_lpm = 4444e3
x_m, y_m = xr.blazed_profile(g_lpm, blaze_angle_deg=2.9, antiblaze_angle_deg=67.6)
x_m, y_m = (1 / g_lpm - x_m)[::-1], y_m[::-1]     # mirrored: blazed for order -1
eta = xr.efficiency_profile(x_m, y_m, g_lpm, 640, np.deg2rad(8), "Si", order=-1,
                            coating=[("Au", 4e-9), ("Cr", 1e-9)], n_layers=200)
print(f"{eta:.3f}")   # 0.098 (TM; 0.100 in TE)
```

A flat "grating" coated this way gives exactly `multilayer_reflectivity`.
[Example 09](https://github.com/ALS-X-Ray-optics/xReticolo/blob/main/examples/example_09_coated_grating.ipynb)
reproduces Voronov *et al.*,
[Opt. Lett. 50, 5929 (2025)](https://doi.org/10.1364/OL.573022): on a
4444 l/mm blazed grating at 640 eV, 4 nm of Au on 1 nm of Cr nearly doubles
the efficiency of the usual 30 nm of Au, by thin-film interference:

![Efficiency of a 4444 l/mm blazed grating at 640 eV against Au thickness on 1 nm Cr, with the paper's measured and calculated values](https://raw.githubusercontent.com/ALS-X-Ray-optics/xReticolo/main/docs/example_09_thin_film.png)

The same example reproduces the design calculation of the multilayer grating
of SOLEIL's SIRIUS beamline, from Dennetière *et al.*,
[J. Synchrotron Rad. 33, 63–72 (2026)](https://doi.org/10.1107/S1600577525009968):
a 2400 l/mm lamellar grating, 3.3 nm deep, under 35 periods of Cr/B4C,
used from 1 to 5 keV:

```python
import numpy as np
import xreticolo as xr

g_lpm, depth_m = 2400e3, 3.3e-9
p_m = 1 / g_lpm
x_m = np.array([0, 0, p_m / 2, p_m / 2])          # lamellar, duty cycle 0.5
y_m = np.array([0, depth_m, depth_m, 0])
stack = xr.periodic_multilayer("Cr", "B4C@2.52", period_m=6.6e-9, n_periods=35, gamma=0.38)

# angles from the paper's grating angle Omega = (alpha - beta)/2 = 0.80 deg
E_eV, omega = 4200, np.deg2rad(0.80)
wavelength_m = 6.62607015e-34 * 299792458 / 1.602176634e-19 / E_eV
alpha = np.arccos(wavelength_m * g_lpm / (2 * np.sin(omega))) - omega
eta = xr.efficiency_profile(x_m, y_m, g_lpm, E_eV, np.pi / 2 - alpha, "Si", order=-1,
                            coating=stack, n_layers=1, n_fourier=8, polarization="TE")
print(f"{eta:.2f}")   # 0.69
```

![Efficiency of the SIRIUS Cr/B4C multilayer grating against photon energy for six grating angles, reproducing Dennetiere et al. 2026, Fig. 1](https://raw.githubusercontent.com/ALS-X-Ray-optics/xReticolo/main/docs/example_09_multilayer_grating.png)

## Differentiable gratings (*experimental*)

`xr.diff` has the same functions and arguments as the main package, so far
`efficiency_blazedx` and `efficiency_lamellarx`, solved with the RCWA code
[meent](https://github.com/kc-ml2/meent) in [JAX](https://docs.jax.dev)
instead of RETICOLO in Octave. The results are JAX arrays: `jax.grad` gives
derivatives with respect to any input (line density, blaze angle, depth, duty
cycle, angle, energy, index), and arrays of energies are solved together in
one compiled call. Octave is not needed.

```bash
pip install "xreticolo[diff]"      # adds jax, optax and meent
```

```python
import jax
import numpy as np
import xreticolo as xr
import xreticolo.diff as xd        # import first: switches JAX to 64-bit floats

Es_eV = np.linspace(250, 2500, 21)
alpha, _, _ = xr.vls_trajectory(Es_eV, 806, 287.44e3, 24.301, 7.573, 1.577)
eta = xd.efficiency_blazedx(287.44e3, 0.40, Es_eV, np.pi / 2 - alpha, "Au", 1)

# derivative of the mean efficiency with respect to the blaze angle
mean_eta = lambda blaze: xd.efficiency_blazedx(287.44e3, blaze, Es_eV, np.pi / 2 - alpha, "Au", 1).mean()
print(jax.grad(mean_eta)(0.40))     # -0.61 per degree: a smaller blaze would do better
```

It agrees with the Octave functions to about 1e-6 (see `tests/test_diff.py`).
Each layer's Fourier matrices are computed exactly from its edges, as
RETICOLO does, so the geometry is differentiable. Things to know:

- Use reverse-mode derivatives (`jax.grad`, `jax.jacrev`, and derivatives of
  those): meent differentiates its eigendecomposition in reverse mode only,
  so `jax.jacfwd` fails.
- Derivatives with respect to `E_eV` hold the optical constants fixed (the
  Henke tables are not differentiable). Pass the index itself as `material`
  to differentiate with respect to it.
- A single solve is slower than Octave (~0.15 s against ~0.09 s for a blazed
  grating), but an array of energies runs at a few ms per energy.
- meent 0.13 mishandles an absorbing substrate in TM polarization; `xr.diff`
  works around it, and a test checks the flat-mirror case against Fresnel.

[`examples/diff/`](https://github.com/ALS-X-Ray-optics/xReticolo/tree/main/examples/diff)
has examples 01, 02 and 03 computed this way, each compared with RETICOLO,
plus what the derivatives add: blaze-angle sensitivity and optimization (01),
fabrication tolerances of depth and duty cycle (02), and how the harmonic
content changes with the blaze angle (03).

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
