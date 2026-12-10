"""save_efficiency_csv / read_efficiency_csv (no Octave needed)."""

import csv

import numpy as np
import pytest

import xreticolo as xr

E = np.array([400.0, 806.0, 1600.0])
GRATING = {"type": "blazed", "g_lpm": 287.44e3, "blaze_deg": 0.4,
           "material": "Au", "cff": 1.577, "n_layers": 20}


def test_layout_one_energy_per_row(tmp_path):
    path = xr.save_efficiency_csv(tmp_path / "eta.csv", E, {"order 1": [0.2, 0.4, 0.3],
                                                            "order 2": [0.01, 0.02, np.nan]},
                                  grating=GRATING)
    rows = list(csv.reader(path.open()))
    assert rows[0][:2] == ["type=blazed", "g_lpm=287440.0"]
    assert rows[0][-1] == "columns=E_eV;order 1;order 2"
    assert f"xreticolo={xr.__version__}" in rows[0]
    assert rows[1:] == [["400.0", "0.2", "0.01"], ["806.0", "0.4", "0.02"],
                        ["1600.0", "0.3", "nan"]]


def test_round_trip_is_exact(tmp_path):
    rng = np.random.default_rng(0)
    eta = rng.random((E.size, 3))
    path = xr.save_efficiency_csv(tmp_path / "eta.csv", E, eta, grating=GRATING,
                                  labels=["order 1", "order 2", "order 3"])
    E_back, curves, grating = xr.read_efficiency_csv(path)
    np.testing.assert_array_equal(E_back, E)
    assert list(curves) == ["order 1", "order 2", "order 3"]
    for i, values in enumerate(curves.values()):
        np.testing.assert_array_equal(values, eta[:, i])
    assert grating == {**GRATING, "xreticolo": xr.__version__}
    assert type(grating["n_layers"]) is int and type(grating["cff"]) is float


def test_one_curve_default_label(tmp_path):
    path = xr.save_efficiency_csv(tmp_path / "eta.csv", E, [0.1, 0.2, 0.3])
    _, curves, grating = xr.read_efficiency_csv(path)
    assert list(curves) == ["efficiency"]
    assert grating == {"xreticolo": xr.__version__}


@pytest.mark.parametrize("kwargs", [
    {"efficiency": [0.1, 0.2]},                                  # wrong length
    {"efficiency": np.zeros((3, 2)), "labels": ["a"]},           # wrong label count
    {"efficiency": {"a": [0, 0, 0]}, "labels": ["a"]},           # labels with dict
    {"efficiency": {"a;b": [0, 0, 0]}},                          # ';' in label
    {"efficiency": [0, 0, 0], "grating": {"columns": "x"}},      # reserved key
    {"efficiency": [0, 0, 0], "grating": {"a=b": 1}},            # '=' in key
])
def test_save_rejects_bad_input(tmp_path, kwargs):
    with pytest.raises(ValueError):
        xr.save_efficiency_csv(tmp_path / "eta.csv", E, **kwargs)


def test_read_rejects_other_files(tmp_path):
    other = tmp_path / "other.csv"
    other.write_text("E,eta\n400,0.2\n")
    with pytest.raises(ValueError, match="not key=value"):
        xr.read_efficiency_csv(other)
    ragged = tmp_path / "ragged.csv"
    ragged.write_text("columns=E_eV;eta\n400,0.2\n500\n")
    with pytest.raises(ValueError, match="expected 2"):
        xr.read_efficiency_csv(ragged)
