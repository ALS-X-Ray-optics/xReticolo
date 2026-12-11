"""Low-level bridge to Blazr.m running under GNU Octave.

Requires GNU Octave (tested with 10.3.0 on macOS, 11.3.0 on Windows). It is
found on PATH or in the standard install folders, or set XRETICOLO_OCTAVE:
see _locate.find_octave_cli.

Calls are piped to a single, lazily-started, long-lived octave-cli process
rather than spawning a fresh one per call: process startup is the dominant
cost (~0.5-1s) compared to the actual RCWA computation, so reusing one
process turns a "1 second per point" sweep into "1 second, then fast".
"""

import atexit
import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import materials
from ._locate import OctaveError, OctaveNotFoundError, find_octave_cli

_PACKAGE_DIR = Path(__file__).resolve().parent
_RESOURCES_DIR = _PACKAGE_DIR / "_resources"
_ENGINE_DIR = _RESOURCES_DIR / "RETICOLO V7"

# RETICOLO is old MATLAB code (French comments, & instead of &&, etc.);
# these warnings are cosmetic noise, not real problems.
_SUPPRESS_WARNINGS = """
warning('off','Octave:possible-matlab-short-circuit-operator');
warning('off','Octave:legacy-function');
warning('off','Octave:num-to-str');
warning('off','octave:get_input:invalid_utf8');
warning('off','Octave:data-file-in-path');
"""

_RESULT_MARKER = "XRETICOLO_JSON:"

_ERROR_MARKER = "XRETICOLO_ERROR:"
_READY_MARKER = "XRETICOLO_READY:"


def _to_octave_literal(value):
    """Convert a Python value to an Octave/MATLAB literal for use in evaluated code."""
    if isinstance(value, np.ndarray):
        if value.ndim > 1:
            raise TypeError("only scalars and 1-D arrays can be passed to Octave")
        return _to_octave_literal(value.tolist())
    if isinstance(value, np.generic):
        return _to_octave_literal(value.item())
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(float(value))
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_to_octave_literal(v) for v in value) + "]"
    raise TypeError(f"unsupported argument type for Octave call: {type(value)!r}")


def _build_set_material_code(material):
    E_eV, n = materials.index_table(material)
    return (
        f"Blazr.set_material({_to_octave_literal(material)}, "
        f"{_to_octave_literal(E_eV.tolist())}, "
        f"{_to_octave_literal(n.real.tolist())}, "
        f"{_to_octave_literal(n.imag.tolist())});\n"
    )


def _setup_path_code():
    # _to_octave_literal quotes safely, e.g. a user folder with an apostrophe.
    # Octave runs in the package's _resources folder: no crash dump
    # (octave-workspace) there if the process is killed.
    return (
        "crash_dumps_octave_core(false);\n"
        f"addpath({_to_octave_literal(str(_RESOURCES_DIR))});\n"
        f"addpath(genpath({_to_octave_literal(str(_ENGINE_DIR))}));\n"
    )


def _build_call_code(method, args, nargout, setup_code=""):
    arg_list = ", ".join(_to_octave_literal(a) for a in args)
    return f"""
try
{setup_code}  call_args = {{{arg_list}}};
  outs = cell(1, {nargout});
  [outs{{:}}] = Blazr.{method}(call_args{{:}});
  result = struct();
  for i_out = 1:{nargout}
    result.(sprintf('out%d', i_out)) = outs{{i_out}};
  end
  printf('{_RESULT_MARKER}%s\\n', jsonencode(result));
catch err
  printf('{_ERROR_MARKER}%s\\n', strrep(err.message, "\\n", " "));
end
fflush(stdout);
"""


class OctaveSession:
    """A persistent octave-cli process that Blazr.* calls are piped to.

    Can be used as a context manager for explicit lifetime control:

        with OctaveSession() as session:
            eta = session.call("efficiency_lamellar", ...)

    Otherwise, `xreticolo.call(...)` lazily starts and reuses one shared
    session for the lifetime of the process.

    octave_cli: path to the octave-cli executable, or the folder containing
    it. If omitted, the XRETICOLO_OCTAVE environment variable, PATH and the
    standard install folders are searched; OctaveNotFoundError explains how
    to fix it if Octave is not found.
    """

    def __init__(self, octave_cli=None):
        self.octave_cli = find_octave_cli(octave_cli)
        # Octave found outside PATH (e.g. the default Windows install) still
        # needs its own folder on PATH to find its DLLs and helper programs.
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(
            [str(Path(self.octave_cli).parent), env.get("PATH", "")]
        )
        self._lock = threading.Lock()
        try:
            self._proc = subprocess.Popen(
                [self.octave_cli, "--no-gui", "--norc", "--quiet"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=_RESOURCES_DIR,
                env=env,
            )
        except OSError as err:
            raise OctaveError(
                f"found Octave at {self.octave_cli} but could not start it: {err}"
            ) from err
        # materials whose index table has been sent to this process
        self._registered_materials = set()
        self._check_startup()

    def _check_startup(self):
        """Fail now, with a useful message, if Octave can't run Blazr.m.

        Octave either dies at startup (e.g. missing DLLs) or runs but cannot
        see xreticolo's files (e.g. a sandboxed snap install).
        """
        try:
            self._proc.stdin.write(
                _SUPPRESS_WARNINGS
                + _setup_path_code()
                + f"printf('{_READY_MARKER}%d\\n', exist('Blazr'));\nfflush(stdout);\n"
            )
            self._proc.stdin.flush()
        except OSError:
            pass  # Octave already exited: its output, read below, says why
        output = []
        while True:
            line = self._proc.stdout.readline()
            if line == "":
                self.close()
                tail = "".join(output[-20:]).strip() or "(no output)"
                raise OctaveError(
                    f"Octave ({self.octave_cli}) exited while starting up. "
                    f"Its output:\n{tail}\n"
                    f"Check that this Octave works on its own, or point "
                    f"XRETICOLO_OCTAVE at another installation."
                )
            if line.startswith(_READY_MARKER):
                break
            output.append(line)
        if line[len(_READY_MARKER):].strip() == "0":
            self.close()
            raise OctaveError(
                f"Octave ({self.octave_cli}) started but cannot see xreticolo's "
                f"files in {_RESOURCES_DIR}. A sandboxed Octave (snap, flatpak) "
                f"may not be allowed to read that folder: use a native or conda "
                f"install of Octave, and point XRETICOLO_OCTAVE at it if needed."
            )

    def is_alive(self):
        return self._proc.poll() is None

    def call(self, method, *args, nargout=1):
        with self._lock:
            if not self.is_alive():
                raise OctaveError("octave process is no longer running")

            # Any string argument naming a material (e.g. "Au", "SiO2@2.2")
            # gets its index table computed and registered with Blazr.m
            # first, once per process.
            new_materials = {
                a for a in args
                if isinstance(a, str)
                and a not in self._registered_materials
                and materials.is_material(a)
            }
            setup_code = "".join(_build_set_material_code(m) for m in sorted(new_materials))

            self._proc.stdin.write(_build_call_code(method, args, nargout, setup_code))
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if line == "":
                    raise OctaveError(
                        f"octave process exited unexpectedly while running Blazr.{method}"
                    )
                if line.startswith(_ERROR_MARKER):
                    error = line[len(_ERROR_MARKER):].strip()
                    raise OctaveError(f"Blazr.{method} failed in Octave: {error}")
                if line.startswith(_RESULT_MARKER):
                    payload = line[len(_RESULT_MARKER):]
                    self._registered_materials |= new_materials
                    values = json.loads(payload)
                    outputs = [values[f"out{i}"] for i in range(1, nargout + 1)]
                    return outputs[0] if nargout == 1 else tuple(outputs)
                # anything else (warnings, stray output) is discarded

    def close(self):
        if self._proc.poll() is not None:
            return
        try:
            self._proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


_default_session = None
_default_session_lock = threading.Lock()


def _get_default_session():
    global _default_session
    with _default_session_lock:
        if _default_session is None or not _default_session.is_alive():
            _default_session = OctaveSession()
            atexit.register(_default_session.close)
        return _default_session


def call(method, *args, nargout=1):
    """Call Blazr.<method>(*args) in Octave.

    Uses a lazily-started, process-wide persistent Octave session, so only
    the first call pays Octave's startup cost.

    Returns the single output value if nargout == 1, otherwise a tuple of
    nargout values. Numeric outputs come back as Python floats or (nested)
    lists, matching however Blazr.<method> shapes them.
    """
    return _get_default_session().call(method, *args, nargout=nargout)
