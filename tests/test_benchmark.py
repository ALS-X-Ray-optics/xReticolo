import pytest

import xreticolo as xr
from xreticolo import benchmark


def test_speed_test_runs_and_reports(capsys):
    result = xr.speed_test(n=2, progress=False)
    assert result["startup_s"] > 0
    assert set(result["rates"]) == {"blazed", "lamellar", "profile"}
    assert all(rate > 0 for rate in result["rates"].values())
    assert result["relative_speed"] == pytest.approx(
        result["rates"]["blazed"] / benchmark.REFERENCE_RATES["blazed"])
    assert set(result["example_runtimes_s"]) == set(benchmark.REFERENCE_EXAMPLE_RUNTIMES_S)
    out = capsys.readouterr().out
    assert "it/s" in out and "example_06_lamellar_param_sweep" in out


def test_speed_test_single_case_quiet(capsys):
    result = xr.speed_test(n=1, cases=("lamellar",), progress=False, verbose=False)
    assert list(result["rates"]) == ["lamellar"]
    assert result["relative_speed"] is None
    assert result["example_runtimes_s"] == {}
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kwargs", [{"cases": ("fast",)}, {"n": 0}])
def test_speed_test_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        xr.speed_test(progress=False, verbose=False, **kwargs)


def test_cases_compute_sensible_efficiencies():
    for name, (func, _) in benchmark._cases().items():
        eta = float(func(806.0))
        assert 0.01 < eta < 1, name
