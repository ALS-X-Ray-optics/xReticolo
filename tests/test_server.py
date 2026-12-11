import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import xreticolo as xr
from xreticolo import server as srv


def test_fixed_cff_matches_vls_at_design_energy():
    E0, g, cff = 500.0, 600e3, 2.25
    for E in (200.0, 500.0, 1500.0):
        a, b, t = xr.fixed_cff_trajectory(E, g, cff)
        a_vls, b_vls, _ = xr.vls_trajectory(E, E, g, 20.0, 5.0, cff)
        assert a == pytest.approx(a_vls, abs=1e-12)
        assert b == pytest.approx(b_vls, abs=1e-12)
        assert math.cos(b) / math.cos(a) == pytest.approx(cff, rel=1e-10)
        lam = xr.materials._HC_EV_M / E
        assert math.sin(a) + math.sin(b) == pytest.approx(lam * g, rel=1e-10)
    alphas, _, _ = xr.fixed_cff_trajectory(np.array([300.0, 600.0]), g, cff)
    assert alphas.shape == (2,)


@pytest.fixture(scope="module")
def base_url():
    server = srv.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode()


def test_help_and_health(base_url):
    status, text = get(base_url + "/")
    assert status == 200 and "/blazed" in text
    status, text = get(base_url + "/health")
    assert status == 200 and text.startswith("ok xreticolo")


def test_blazed_matches_python(base_url):
    g, blaze, cff = 1200e3, 1.0, 2.0
    Es = [400.0, 800.0]
    status, text = get(f"{base_url}/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=400,800"
                       f"&cff=2&material=Au")
    assert status == 200
    values = [float(v) for v in text.split()]
    for E, v in zip(Es, values):
        alpha, _, _ = xr.fixed_cff_trajectory(E, g, cff)
        expected = xr.efficiency_blazedx(g, blaze, E, math.pi / 2 - alpha, "Au", 1)
        assert v == pytest.approx(expected, rel=1e-12)


def test_vls_harmonic_uses_fundamental_angle(base_url):
    # example 03: order 2 at 2E is diffracted at the same angle as order 1 at E
    vls = "cff=2.1&E0_eV=100&p_m=18&q_m=23.5&g_lpm=850e3"
    _, first = get(f"{base_url}/angles?E_eV=150&order=1&{vls}")
    _, second = get(f"{base_url}/angles?E_eV=300&order=2&{vls}")
    assert float(second) == pytest.approx(float(first), rel=1e-12)
    status, text = get(f"{base_url}/blazed?E_eV=300&order=2&blaze_deg=1.2&material=Au&{vls}")
    alpha, _, _ = xr.vls_trajectory(150.0, 100.0, 850e3, 18.0, 23.5, 2.1)
    assert status == 200
    assert float(text) == pytest.approx(
        xr.efficiency_blazedx(850e3, 1.2, 300.0, math.pi / 2 - alpha, "Au", 2), rel=1e-12)


def test_premirror_and_exit_angles(base_url):
    # example 05: VLS grating, pre-mirror at 90 deg - theta
    vls = "cff=1.577&E0_eV=806&p_m=24.301&q_m=7.573&g_lpm=287.44e3"
    alpha, beta, theta = xr.vls_trajectory(1000.0, 806.0, 287.44e3, 24.301, 7.573, 1.577)
    for which, expected in (("premirror", math.pi / 2 - theta), ("exit", math.pi / 2 + beta),
                            ("grating", math.pi / 2 - alpha)):
        status, text = get(f"{base_url}/angles?E_eV=1000&which={which}&{vls}")
        assert status == 200
        assert float(text) == pytest.approx(math.degrees(expected), rel=1e-12)
    # a given grazing angle: beta from the grating equation
    status, text = get(f"{base_url}/angles?E_eV=1000&which=premirror&g_lpm=287.44e3"
                       f"&grazing_deg={math.degrees(math.pi / 2 - alpha)!r}")
    assert float(text) == pytest.approx(math.degrees(math.pi / 2 - theta), rel=1e-9)
    status, text = get(f"{base_url}/angles?E_eV=1000&which=mirror&{vls}")
    assert status == 400 and "which" in text


def test_csv_format_and_angles(base_url):
    status, text = get(f"{base_url}/angles?g_lpm=600e3&E_eV=500&deviation_deg=6&format=csv")
    assert status == 200
    header, row = text.strip().splitlines()
    assert header == "E_eV,grazing_deg"
    alpha, _, _ = xr.constant_deviation_trajectory(500.0, 600e3, math.radians(6))
    assert float(row.split(",")[1]) == pytest.approx(math.degrees(math.pi / 2 - alpha))


def test_mirror_and_lamellar(base_url):
    status, text = get(f"{base_url}/mirror?material=Au&E_eV=1000&grazing_deg=1.5")
    assert status == 200
    assert float(text) == pytest.approx(
        xr.mirror_reflectivity("Au", 1000.0, math.radians(1.5)), rel=1e-12)
    status, text = get(f"{base_url}/lamellar?g_lpm=600e3&depth_m=10e-9&E_eV=700"
                       f"&grazing_deg=2&material=Au")
    assert status == 200
    assert float(text) == pytest.approx(
        xr.efficiency_lamellarx(600e3, 10e-9, 700.0, math.radians(2), "Au", 0.5, 1), rel=1e-12)


@pytest.mark.parametrize("query, message", [
    ("/blazed?g_lpm=1200e3&E_eV=500&cff=2&material=Au", "blaze_deg"),
    ("/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=500&material=Au", "exactly one"),
    ("/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=500&cff=2&grazing_deg=1&material=Au", "exactly one"),
    ("/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=abc&cff=2&material=Au", "E_eV"),
    ("/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=500&cff=2&material=Au');exit", "material"),
    ("/mirror?material=Au&E_eV=500&grazing_deg=95", "grazing_deg"),
    ("/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=5&deviation_deg=1&material=Au", "no grating angle"),
])
def test_bad_requests(base_url, query, message):
    status, text = get(base_url + query)
    assert status == 400
    assert message in text


def test_too_many_energies(base_url):
    energies = ",".join(str(100 + i) for i in range(srv.MAX_ENERGIES + 1))
    status, text = get(f"{base_url}/mirror?material=Au&grazing_deg=1&E_eV={energies}")
    assert status == 400 and "at most" in text


def test_unknown_endpoint(base_url):
    assert get(base_url + "/nothing?E_eV=1")[0] == 404


def test_other_host_names_refused(base_url):
    status, _ = get(base_url + "/health", headers={"Host": "evil.example:8765"})
    assert status == 403


def test_refuses_network_address():
    with pytest.raises(ValueError, match="no authentication"):
        srv.make_server("0.0.0.0", 0)
