"""A local HTTP server that answers efficiency queries, for spreadsheets.

Start it with

    xreticolo-serve                 # or: python -m xreticolo.server
    xr.serve()                      # from Python (blocks; Ctrl+C to stop)

then ask for a value with a URL, e.g. in Excel for Windows or LibreOffice Calc:

    =NUMBERVALUE(WEBSERVICE("http://127.0.0.1:8765/blazed?g_lpm=1200e3&blaze_deg=1&E_eV=500&cff=2&material=Au"), ".")

Each answer is plain text: one number, or one per line when E_eV is a
comma-separated list. Add format=csv for a header and an E_eV column.
Open http://127.0.0.1:8765/ in a browser for the list of endpoints.

The server listens on 127.0.0.1 only (this computer), runs one calculation
at a time (there is one Octave session) and caches answers, so a spreadsheet
that recalculates does not recompute.
"""

import argparse
import functools
import ipaddress
import logging
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np

logger = logging.getLogger("xreticolo.server")

DEFAULT_PORT = 8765
MAX_ENERGIES = 500          # per request: a blazed solve takes ~0.1 s
_MATERIAL_RE = re.compile(r"^[A-Za-z0-9@.()]{1,40}$")
_LOCK = threading.Lock()    # one Octave session: calculations run one at a time

HELP = """xreticolo {version} efficiency server

All lengths in m, energies in eV, angles in degrees. Returns plain text:
one number per energy, one per line. Add &format=csv for a header row.
E_eV takes one value or a comma-separated list (at most {max_e}).

GET /blazed    g_lpm, blaze_deg, E_eV, material, [order=1], ANGLE
GET /lamellar  g_lpm, depth_m, E_eV, material, [duty=0.5], [order=1], ANGLE
GET /mirror    material, E_eV, grazing_deg, [roughness_m=0]
GET /angles    E_eV, g_lpm, [order=1], [which=grating], ANGLE   -> grazing angle (deg):
               which=grating (incidence), exit (diffracted beam) or premirror
               (PGM plane pre-mirror: 90 - theta, theta = (alpha - beta)/2)
GET /health

ANGLE, one of:
  grazing_deg=...                       grazing incidence angle on the grating
  deviation_deg=...                     plane grating at constant deviation (180 - included angle)
  cff=...                               plane grating at fixed cff
  cff=..., E0_eV=..., p_m=..., q_m=...  VLS grating (xr.vls_trajectory; order m at E
                                        uses the first-order angle for E/m)

Example (Excel for Windows, LibreOffice Calc; NUMBERVALUE works in any locale):
  =NUMBERVALUE(WEBSERVICE("http://127.0.0.1:{port}/blazed?g_lpm=1200e3&blaze_deg=1&E_eV="&A2&"&cff=2&material=Au"), ".")
"""


class BadRequest(ValueError):
    """A request the server cannot answer as asked (HTTP 400)."""


# -- parameter parsing --------------------------------------------------------

def _single(params, name, default=None):
    values = params.get(name)
    if not values:
        if default is None:
            raise BadRequest(f"missing parameter: {name}")
        return default
    if len(values) > 1:
        raise BadRequest(f"parameter given twice: {name}")
    return values[0]


def _number(params, name, default=None):
    text = _single(params, name, None if default is None else str(default))
    try:
        value = float(text)
    except ValueError:
        raise BadRequest(f"{name} must be a number, got {text!r}") from None
    if not math.isfinite(value):
        raise BadRequest(f"{name} must be finite")
    return value


def _positive(params, name, default=None):
    value = _number(params, name, default)
    if value <= 0:
        raise BadRequest(f"{name} must be positive")
    return value


def _order(params):
    value = _number(params, "order", 1)
    if value != int(value) or value == 0:
        raise BadRequest("order must be a non-zero integer")
    return int(value)


def _energies(params):
    text = _single(params, "E_eV")
    try:
        values = tuple(float(v) for v in text.split(",") if v.strip())
    except ValueError:
        raise BadRequest(f"E_eV must be numbers separated by commas, got {text!r}") from None
    if not values:
        raise BadRequest("E_eV is empty")
    if len(values) > MAX_ENERGIES:
        raise BadRequest(f"at most {MAX_ENERGIES} energies per request")
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise BadRequest("energies must be positive")
    return values


def _material(params):
    name = _single(params, "material")
    if not _MATERIAL_RE.match(name):
        raise BadRequest(
            f"material {name!r}: use a formula with an optional density, e.g. Au or SiO2@2.2"
        )
    return name


def _angle_spec(params):
    """The way the grazing angle is given, as a hashable tuple."""
    given = [k for k in ("grazing_deg", "deviation_deg", "cff") if k in params]
    if len(given) != 1:
        raise BadRequest("give exactly one of grazing_deg, deviation_deg or cff")
    kind = given[0]
    if kind == "grazing_deg":
        value = _number(params, "grazing_deg")
        if not 0 < value < 90:
            raise BadRequest("grazing_deg must be between 0 and 90")
        return ("grazing", value)
    if kind == "deviation_deg":
        value = _number(params, "deviation_deg")
        if not 0 < value < 180:
            raise BadRequest("deviation_deg must be between 0 and 180")
        return ("deviation", value)
    cff = _positive(params, "cff")
    vls = [k for k in ("E0_eV", "p_m", "q_m") if k in params]
    if not vls:
        return ("cff", cff)
    if len(vls) != 3:
        raise BadRequest("a VLS grating needs all of E0_eV, p_m and q_m")
    return ("vls", cff, _positive(params, "E0_eV"), _positive(params, "p_m"),
            _positive(params, "q_m"))


# -- calculations (cached) ----------------------------------------------------

@functools.lru_cache(maxsize=16384)
def _alpha_beta(spec, E_eV, g_lpm, order):
    """Incidence and diffraction angles from the grating normal (rad), beta < 0.

    beta is NaN when the grazing angle is given and no order diffracts there.
    """
    from .gratings import constant_deviation_trajectory, fixed_cff_trajectory, vls_trajectory
    from .materials import _HC_EV_M

    kind = spec[0]
    try:
        if kind == "grazing":
            alpha = math.pi / 2 - math.radians(spec[1])
            k = order * g_lpm * _HC_EV_M / E_eV       # sin(alpha) + sin(beta) = k
            beta = math.asin(k - math.sin(alpha)) if abs(k - math.sin(alpha)) <= 1 else math.nan
            return alpha, beta
        if kind == "deviation":
            alpha, beta, _ = constant_deviation_trajectory(
                E_eV, g_lpm, math.radians(spec[1]), order)
        elif kind == "cff":
            alpha, beta, _ = fixed_cff_trajectory(E_eV, g_lpm, spec[1], order)
        else:
            # Only order*lambda enters the grating and focusing equations, so
            # order m at E sits at the first-order angles for E/m (harmonics).
            _, cff, E0_eV, p_m, q_m = spec
            alpha, beta, _ = vls_trajectory(E_eV / order, E0_eV, g_lpm, p_m, q_m, cff)
    except ValueError as err:
        raise BadRequest(f"no grating angle at {E_eV:g} eV: {err}") from None
    if not (math.isfinite(alpha) and math.isfinite(beta)):
        raise BadRequest(f"no grating angle at {E_eV:g} eV for these parameters")
    return alpha, beta


def _grazing_rad(spec, E_eV, g_lpm, order):
    """Grazing incidence angle on the grating."""
    return math.pi / 2 - _alpha_beta(spec, E_eV, g_lpm, order)[0]


def _angle_deg(which, spec, E_eV, g_lpm, order):
    """Grazing angle (deg) on the grating, at its exit, or on a PGM pre-mirror."""
    alpha, beta = _alpha_beta(spec, E_eV, g_lpm, order)
    if which == "grating":
        return math.degrees(math.pi / 2 - alpha)
    if not math.isfinite(beta):
        raise BadRequest(f"no diffracted order {order} at {E_eV:g} eV for this grazing angle")
    if which == "exit":
        return math.degrees(math.pi / 2 + beta)
    return math.degrees(math.pi / 2 - (alpha - beta) / 2)   # premirror: 90 deg - theta


@functools.lru_cache(maxsize=16384)
def _blazed(g_lpm, blaze_deg, E_eV, spec, material, order):
    from . import efficiency_blazedx

    grazing = _grazing_rad(spec, E_eV, g_lpm, order)
    return float(efficiency_blazedx(g_lpm, blaze_deg, E_eV, grazing, material, order))


@functools.lru_cache(maxsize=16384)
def _lamellar(g_lpm, depth_m, duty, E_eV, spec, material, order):
    from . import efficiency_lamellarx

    grazing = _grazing_rad(spec, E_eV, g_lpm, order)
    return float(efficiency_lamellarx(g_lpm, depth_m, E_eV, grazing, material, duty, order))


@functools.lru_cache(maxsize=16384)
def _mirror(material, E_eV, grazing_deg, roughness_m):
    from .materials import mirror_reflectivity

    return float(mirror_reflectivity(material, E_eV, math.radians(grazing_deg), roughness_m))


def answer(path, params):
    """(column name, values, energies) for a request. Raises BadRequest."""
    energies = _energies(params)
    if path == "/blazed":
        g, blaze = _positive(params, "g_lpm"), _positive(params, "blaze_deg")
        if blaze >= 90:
            raise BadRequest("blaze_deg must be below 90")
        spec, material, order = _angle_spec(params), _material(params), _order(params)
        return "efficiency", [_blazed(g, blaze, E, spec, material, order) for E in energies], energies
    if path == "/lamellar":
        g, depth = _positive(params, "g_lpm"), _positive(params, "depth_m")
        duty = _number(params, "duty", 0.5)
        if not 0 < duty < 1:
            raise BadRequest("duty must be between 0 and 1")
        spec, material, order = _angle_spec(params), _material(params), _order(params)
        return ("efficiency",
                [_lamellar(g, depth, duty, E, spec, material, order) for E in energies], energies)
    if path == "/mirror":
        material = _material(params)
        grazing = _number(params, "grazing_deg")
        if not 0 < grazing < 90:
            raise BadRequest("grazing_deg must be between 0 and 90")
        roughness = _number(params, "roughness_m", 0.0)
        if roughness < 0:
            raise BadRequest("roughness_m must not be negative")
        return ("reflectivity",
                [_mirror(material, E, grazing, roughness) for E in energies], energies)
    if path == "/angles":
        g, order, spec = _positive(params, "g_lpm"), _order(params), _angle_spec(params)
        which = _single(params, "which", "grating")
        if which not in ("grating", "exit", "premirror"):
            raise BadRequest("which must be grating, exit or premirror")
        column = "grazing_deg" if which == "grating" else f"{which}_grazing_deg"
        return column, [_angle_deg(which, spec, E, g, order) for E in energies], energies
    raise LookupError(path)


def _format(column, values, energies, fmt):
    if fmt == "csv":
        lines = [f"E_eV,{column}"] + [f"{E!r},{v!r}" for E, v in zip(energies, values)]
    else:
        lines = [repr(v) for v in values]
    return "\n".join(lines) + "\n"


# -- HTTP ---------------------------------------------------------------------

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


class _Handler(BaseHTTPRequestHandler):
    server_version = "xreticolo"

    def log_message(self, fmt, *args):          # route to logging, not stderr
        logger.info("%s %s", self.address_string(), fmt % args)

    def _send(self, status, text):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                           # noqa: N802 (http.server API)
        from . import __version__

        # Refuse other host names: stops a web page from reaching the server
        # through DNS rebinding. Spreadsheets use 127.0.0.1 or localhost.
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
        if not self.server.allow_remote and host not in _LOCAL_HOSTS:
            self._send(403, "use http://127.0.0.1 or http://localhost\n")
            return

        url = urlsplit(self.path)
        if url.path in ("/", "/help"):
            self._send(200, HELP.format(version=__version__, max_e=MAX_ENERGIES,
                                        port=self.server.server_address[1]))
            return
        if url.path == "/health":
            self._send(200, f"ok xreticolo {__version__}\n")
            return
        if len(url.query) > 20000:
            self._send(414, "query too long\n")
            return
        params = parse_qs(url.query, keep_blank_values=False)
        try:
            fmt = _single(params, "format", "values")
            if fmt not in ("values", "csv"):
                raise BadRequest("format must be values or csv")
            with _LOCK:
                column, values, energies = answer(url.path, params)
        except BadRequest as err:
            self._send(400, f"error: {err}\n")
            return
        except LookupError:
            self._send(404, "unknown endpoint; see / for the list\n")
            return
        except Exception as err:                 # Octave or numerical failure
            logger.exception("calculation failed for %s", self.path)
            self._send(500, f"error: calculation failed: {err}\n")
            return
        self._send(200, _format(column, values, energies, fmt))


def make_server(host="127.0.0.1", port=DEFAULT_PORT, *, allow_remote=False):
    """Create the server without starting it (for tests or a custom loop)."""
    if not allow_remote and not ipaddress.ip_address(
            "127.0.0.1" if host == "localhost" else host).is_loopback:
        raise ValueError(
            f"refusing to listen on {host}: this server has no authentication and "
            "would be open to the whole network. Use 127.0.0.1, or pass "
            "allow_remote=True if you really mean it."
        )
    server = ThreadingHTTPServer((host, port), _Handler)
    server.allow_remote = allow_remote
    server.daemon_threads = True
    return server


def serve(host="127.0.0.1", port=DEFAULT_PORT, *, allow_remote=False):
    """Run the efficiency server until interrupted (Ctrl+C).

    Listens on http://127.0.0.1:8765 by default, i.e. this computer only.
    See the module docstring, or open the URL in a browser, for endpoints.
    """
    from . import _octave

    server = make_server(host, port, allow_remote=allow_remote)
    _octave._get_default_session()              # start Octave now, not on the first query
    logger.info("xreticolo server on http://%s:%d/ (Ctrl+C to stop)", host, port)
    print(f"xreticolo server on http://{host}:{server.server_address[1]}/ (Ctrl+C to stop)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="xreticolo-serve",
        description="Serve xreticolo efficiencies over HTTP for spreadsheets (WEBSERVICE).",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default 127.0.0.1, this computer only)")
    parser.add_argument("--allow-remote", action="store_true",
                        help="allow a non-local address; there is no authentication")
    parser.add_argument("--quiet", action="store_true", help="do not log each request")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    serve(args.host, args.port, allow_remote=args.allow_remote)


if __name__ == "__main__":
    main()
