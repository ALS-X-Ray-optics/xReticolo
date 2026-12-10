"""Finding the octave-cli executable.

Octave's Windows installer does not add Octave to PATH, and an IDE or
Jupyter server started before PATH was changed keeps the old one, so PATH
alone is not enough. Search order:

1. an explicit path (``OctaveSession(octave_cli=...)``),
2. the XRETICOLO_OCTAVE environment variable,
3. PATH,
4. the standard install folders for the platform, newest version first.

1 and 2 may name the executable itself or the folder containing it.
"""

import os
import re
import shutil
import sys
from pathlib import Path

OCTAVE_ENV_VAR = "XRETICOLO_OCTAVE"


class OctaveError(RuntimeError):
    """Raised when Octave cannot be started or a Blazr.m call fails inside it."""


class OctaveNotFoundError(OctaveError):
    """octave-cli could not be found. The message says how to fix it."""


def _exe_name(platform):
    return "octave-cli.exe" if platform == "win32" else "octave-cli"


def _version_key(path):
    """Octave-11.3.0 -> (11, 3, 0), so 11.x sorts after 9.x."""
    match = re.search(r"(\d+(?:\.\d+)*)", path.name)
    return tuple(int(x) for x in match.group(1).split(".")) if match else ()


def _newest_first(base, pattern):
    try:
        return sorted(Path(base).glob(pattern), key=_version_key, reverse=True)
    except OSError:
        return []


def standard_locations(platform=None, environ=None):
    """(folders to check, human-readable patterns) for the platform's usual installs."""
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ

    if platform == "win32":
        roots = []
        for var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
            if environ.get(var):
                roots.append(Path(environ[var]) / "GNU Octave")
        if environ.get("LOCALAPPDATA"):
            # "install for me only"
            roots.append(Path(environ["LOCALAPPDATA"]) / "Programs" / "GNU Octave")
        # installers before Octave 6 defaulted to C:\Octave
        roots.append(Path(environ.get("SystemDrive", "C:") + "\\") / "Octave")

        folders, patterns = [], []
        for root in dict.fromkeys(roots):  # dedupe, keep order
            patterns.append(str(root / "Octave-*" / "mingw64" / "bin"))
            folders += [v / "mingw64" / "bin" for v in _newest_first(root, "Octave-*")]
        return folders, patterns

    if platform == "darwin":
        folders = [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
        apps = _newest_first("/Applications", "Octave-*.app")
        folders += [a / "Contents" / "Resources" / "usr" / "bin" for a in apps]
        patterns = [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/Applications/Octave-*.app/Contents/Resources/usr/bin",
        ]
        return folders, patterns

    folders = [Path("/usr/bin"), Path("/usr/local/bin")]
    return folders, [str(f) for f in folders]


def _from_user_path(value, platform, source):
    """Resolve a user-given path (executable or its folder) or explain what is wrong."""
    path = Path(value).expanduser()
    if path.is_dir():
        path = path / _exe_name(platform)
    if path.is_file():
        return str(path)
    raise OctaveNotFoundError(
        f"{source} is set to {value!r}, but there is no octave-cli there.\n"
        f"Point it at the octave-cli executable or the folder that contains it"
        + (r", e.g. C:\Program Files\GNU Octave\Octave-11.3.0\mingw64\bin."
           if platform == "win32" else ".")
    )


def find_octave_cli(octave_cli=None, *, platform=None, environ=None):
    """Return the path to octave-cli, or raise OctaveNotFoundError with instructions."""
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ

    if octave_cli:
        return _from_user_path(octave_cli, platform, "octave_cli")
    if environ.get(OCTAVE_ENV_VAR):
        return _from_user_path(environ[OCTAVE_ENV_VAR], platform, OCTAVE_ENV_VAR)

    on_path = shutil.which("octave-cli", path=environ.get("PATH", ""))
    if on_path:
        return on_path

    folders, patterns = standard_locations(platform, environ)
    for folder in folders:
        candidate = folder / _exe_name(platform)
        if candidate.is_file():
            return str(candidate)

    raise OctaveNotFoundError(_not_found_message(platform, patterns))


def _not_found_message(platform, patterns):
    searched = "\n".join(f"  {p}" for p in ["PATH"] + patterns)

    if platform == "win32":
        return f"""\
GNU Octave (octave-cli.exe) was not found. xreticolo runs its calculations in Octave.

Searched:
{searched}

To fix:
  1. Install Octave from https://octave.org/download#ms-windows
     (the default install location is found automatically, no PATH change needed).
  2. If Octave is installed somewhere else, tell xreticolo where, before the
     first calculation:
         import os
         os.environ["{OCTAVE_ENV_VAR}"] = r"C:\\path\\to\\Octave-11.3.0\\mingw64\\bin"
     or set {OCTAVE_ENV_VAR} as a user environment variable.
If you just installed Octave or changed PATH, restart VS Code / Jupyter:
programs started earlier keep the old PATH."""

    if platform == "darwin":
        install = "brew install octave   (https://brew.sh)"
    else:
        install = ("sudo apt install octave   (Debian/Ubuntu)\n"
                   "     sudo dnf install octave   (Fedora/RHEL)")
    return f"""\
GNU Octave (octave-cli) was not found. xreticolo runs its calculations in Octave.

Searched:
{searched}

To fix:
  1. Install Octave:
     {install}
  2. If Octave is installed somewhere else, set {OCTAVE_ENV_VAR} to the
     octave-cli executable or its folder, before the first calculation:
         import os
         os.environ["{OCTAVE_ENV_VAR}"] = "/path/to/octave/bin"
If you just installed Octave or changed PATH, restart your terminal / IDE /
Jupyter: programs started earlier keep the old PATH."""
