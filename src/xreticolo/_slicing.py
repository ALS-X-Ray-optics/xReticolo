"""Cut a coated groove profile into the flat slices RCWA needs.

The substrate surface is a closed polyline over one period. Each coating
layer adds an interface above it:

- growth="vertical": the interface is the surface shifted up by the
  cumulative thickness (directional deposition, e.g. evaporation: the
  thickness is measured vertically, so a facet tilted by phi gets t*cos(phi)
  normal to itself);
- growth="normal": the interface is the set of points at that distance
  from the surface (conformal deposition: the thickness is the same normal
  to every facet, convex corners round off).

Every slice is then split into segments at the interfaces' crossings with
its mid-height, like Blazr.profile_layers does for a bare profile.
"""

import numpy as np

GROWTH_MODES = ("vertical", "normal")


def _closed_polyline(x_m, y_m, pitch_m):
    """Vertices of one period, closed at x[0] + pitch, starting at x = 0."""
    x = np.asarray(x_m, dtype=float).ravel()
    y = np.asarray(y_m, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError(f"x_m and y_m have different lengths ({x.size} and {y.size})")
    if x.size < 2:
        raise ValueError("a groove profile needs at least two points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x_m and y_m must not contain NaN or Inf")
    if np.any(np.diff(x) < 0):
        raise ValueError("x_m must be non-decreasing")
    x = x - x[0]
    if x[-1] > pitch_m * (1 + 1e-9):           # same rule as Blazr.profile_layers
        raise ValueError(f"the profile spans {x[-1]:.6g} m, more than one period "
                         f"(1/g_lpm = {pitch_m:.6g} m): give a single period")
    x[-1] = min(x[-1], pitch_m)
    return np.append(x, pitch_m), np.append(y, y[0])


def _offset_normal(X, Y, pitch_m, distance_m, n_grid):
    """Upper boundary of the points within distance_m of the surface."""
    grid = np.linspace(0.0, pitch_m, n_grid + 1)
    # points along every segment, spaced well below the offset distance
    step = min(pitch_m / n_grid, distance_m / 20)
    cx, cy = [X[:1]], [Y[:1]]
    for i in range(X.size - 1):
        length = np.hypot(X[i + 1] - X[i], Y[i + 1] - Y[i])
        t = np.linspace(0, 1, max(2, int(np.ceil(length / step)) + 1))[1:]
        cx.append(X[i] + t * (X[i + 1] - X[i]))
        cy.append(Y[i] + t * (Y[i + 1] - Y[i]))
    cx, cy = np.concatenate(cx), np.concatenate(cy)
    cx = np.concatenate([cx - pitch_m, cx, cx + pitch_m])   # periodic
    cy = np.concatenate([cy, cy, cy])
    order = np.argsort(cx)
    cx, cy = cx[order], cy[order]

    top = np.empty_like(grid)
    lo = np.searchsorted(cx, grid - distance_m, side="left")
    hi = np.searchsorted(cx, grid + distance_m, side="right")
    for i, (a, b) in enumerate(zip(lo, hi)):
        dx = cx[a:b] - grid[i]
        top[i] = np.max(cy[a:b] + np.sqrt(np.maximum(distance_m**2 - dx**2, 0.0)))
    return grid, top


def _crossings(X, Y, z):
    """x where the polyline crosses height z (not at a vertex level)."""
    above = Y > z
    i = np.nonzero(above[:-1] != above[1:])[0]
    return X[i] + (z - Y[i]) * (X[i + 1] - X[i]) / (Y[i + 1] - Y[i])


def coated_slices(x_m, y_m, pitch_m, thicknesses_m, n_slices, growth="vertical",
                  n_grid=4096):
    """Slices of a coated profile, from the top down.

    thicknesses_m: coating layers from the BOTTOM (substrate side) up.
    Returns a list of (thickness_m, starts_m, codes): segment starts within
    [0, pitch_m) (the first at 0) and, per segment, 0 for the substrate,
    k = 1..K for coating layer k from the bottom, K + 1 for vacuum.
    """
    if growth not in GROWTH_MODES:
        raise ValueError(f"growth must be one of {GROWTH_MODES}, not {growth!r}")
    if any(not t >= 0 for t in thicknesses_m):
        raise ValueError("coating thicknesses must be >= 0")
    n_slices = int(n_slices)
    if n_slices < 1:
        raise ValueError("n_slices must be at least 1")

    X, Y = _closed_polyline(x_m, y_m, pitch_m)
    interfaces = [(X, Y)]
    total = 0.0
    for t in thicknesses_m:
        total += t
        if growth == "vertical" or total == 0:
            interfaces.append((X, Y + total))
        else:
            interfaces.append(_offset_normal(X, Y, pitch_m, total, n_grid))

    z_lo = Y.min()
    z_hi = max(Yk.max() for _, Yk in interfaces)
    if z_hi <= z_lo:
        raise ValueError("the profile is flat and uncoated: nothing to slice")
    bounds = np.linspace(z_lo, z_hi, n_slices + 1)
    # also cut at every interface's lowest and highest point, so flat parts
    # (a flat substrate, the coating on a flat top) are sliced exactly
    extra = [v for _, Yk in interfaces for v in (Yk.min(), Yk.max())]
    bounds = np.unique(np.concatenate([bounds, extra]))
    bounds = bounds[np.concatenate([[True], np.diff(bounds) > 1e-6 * (z_hi - z_lo)])]
    bounds[-1] = z_hi

    slices = []
    for z0, z1 in zip(bounds[-2::-1], bounds[:0:-1]):      # top down
        zm = 0.5 * (z0 + z1)
        cuts = np.concatenate([_crossings(Xk, Yk, zm) for Xk, Yk in interfaces])
        cuts = np.unique(cuts[(cuts > 0) & (cuts < pitch_m)])
        starts = np.concatenate([[0.0], cuts])
        mids = 0.5 * (starts + np.append(cuts, pitch_m))
        codes = sum((np.interp(mids, Xk, Yk) <= zm).astype(int) for Xk, Yk in interfaces)
        keep = np.concatenate([[True], codes[1:] != codes[:-1]])
        starts, codes = starts[keep], codes[keep]
        slices.append((z1 - z0, starts, codes))
    return slices
