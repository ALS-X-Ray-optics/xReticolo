"""Save efficiencies to CSV, and read them back.

Layout (one photon energy per row):

    type=blazed,g_lpm=287440.0,blaze_deg=0.4,material=Au,xreticolo=0.3.0,columns=E_eV;order 1;order 2
    400.0,0.21,0.012
    500.0,0.27,0.018
    ...

Row 1 describes the grating as key=value cells; its "columns" cell names
the columns, separated by ";". Every following row is one photon energy:
the energy [eV], then one efficiency per curve (e.g. per order).
read_efficiency_csv turns the file back into arrays and a dict.
"""

import csv
from pathlib import Path

import numpy as np

_COLUMNS_KEY = "columns"
_ENERGY_COLUMN = "E_eV"


def _curves(efficiency, labels, n_energies):
    """Normalise efficiency to {label: 1-D array of n_energies}."""
    if isinstance(efficiency, dict):
        if labels is not None:
            raise ValueError("labels is not used when efficiency is a dict (its keys are the labels)")
        items = list(efficiency.items())
    else:
        eta = np.asarray(efficiency, dtype=float)
        if eta.ndim == 1:
            eta = eta[:, np.newaxis]
        if eta.ndim != 2 or eta.shape[0] != n_energies:
            raise ValueError(f"efficiency must have one row per energy ({n_energies}), "
                             f"not shape {np.shape(efficiency)}")
        if labels is None:
            labels = ["efficiency"] if eta.shape[1] == 1 else [f"curve {i + 1}" for i in range(eta.shape[1])]
        labels = list(labels)
        if len(labels) != eta.shape[1]:
            raise ValueError(f"{len(labels)} labels for {eta.shape[1]} efficiency columns")
        items = list(zip(labels, eta.T))
    curves = {}
    for label, values in items:
        values = np.asarray(values, dtype=float).ravel()
        if values.size != n_energies:
            raise ValueError(f"curve {label!r} has {values.size} values for {n_energies} energies")
        label = str(label)
        if ";" in label or label in curves or label == _ENERGY_COLUMN:
            raise ValueError(f"curve label {label!r} is repeated, reserved or contains ';'")
        curves[label] = values
    return curves


def save_efficiency_csv(path, E_eV, efficiency, grating=None, labels=None):
    """Write efficiencies to a CSV file, one photon energy per row.

    path: file to write (overwritten).
    E_eV: photon energies [eV], 1-D.
    efficiency: one value per energy and curve, as
        - a 1-D array (one curve),
        - a 2-D array of shape (energies, curves), e.g. one column per order, or
        - a dict {label: 1-D array}, e.g. {"order 1": eta1, "order 2": eta2}.
    grating: dict describing the grating, written to row 1 as key=value
        cells, e.g. {"type": "blazed", "g_lpm": 287.44e3, "blaze_deg": 0.4,
        "material": "Au", "cff": 1.577}. The xreticolo version and the
        column names are added.
    labels: names of the columns of a 1-D or 2-D efficiency (default
        "efficiency", or "curve 1", "curve 2", ...).

    Values are written at full precision; NaN is written as "nan".
    Returns the path written, as a pathlib.Path.
    """
    from . import __version__

    E = np.asarray(E_eV, dtype=float).ravel()
    curves = _curves(efficiency, labels, E.size)
    info = dict(grating or {})
    for key in info:
        if "=" in str(key) or str(key) == _COLUMNS_KEY:
            raise ValueError(f"grating key {key!r} is reserved or contains '='")
    info.setdefault("xreticolo", __version__)
    info[_COLUMNS_KEY] = ";".join([_ENERGY_COLUMN, *curves])

    path = Path(path)
    table = np.column_stack([E, *curves.values()])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([f"{k}={v}" for k, v in info.items()])
        for row in table:
            writer.writerow([repr(float(v)) for v in row])
    return path


def _parse_value(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_efficiency_csv(path):
    """Read a file written by save_efficiency_csv.

    Returns (E_eV, curves, grating): the energies as a 1-D array, the curves
    as {label: 1-D array}, and the grating description as a dict (numbers
    come back as int or float, everything else as text; the "columns" entry
    is removed).
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    if not rows:
        raise ValueError(f"{path} is empty")
    grating = {}
    for cell in rows[0]:
        key, sep, value = cell.partition("=")
        if not sep:
            raise ValueError(f"{path}: first-row cell {cell!r} is not key=value; "
                             "not an xreticolo efficiency file?")
        grating[key] = value if key == _COLUMNS_KEY else _parse_value(value)
    if _COLUMNS_KEY not in grating:
        raise ValueError(f"{path}: the first row has no '{_COLUMNS_KEY}=' cell; "
                         "not an xreticolo efficiency file?")
    names = grating.pop(_COLUMNS_KEY).split(";")
    for row in rows[1:]:
        if len(row) != len(names):
            raise ValueError(f"{path}: row starting {row[0]!r} has {len(row)} values, "
                             f"expected {len(names)} ({', '.join(names)})")
    table = np.array(rows[1:], dtype=float).reshape(-1, len(names))
    return table[:, 0], {name: table[:, i] for i, name in enumerate(names) if i > 0}, grating
