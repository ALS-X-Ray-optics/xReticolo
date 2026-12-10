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
photon energy, and the harmonics example below.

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
