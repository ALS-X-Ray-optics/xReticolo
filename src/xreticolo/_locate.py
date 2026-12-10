"""Finding the Octave executable.

PATH alone is not enough: Octave's Windows installer does not add Octave to
PATH, apps started from the macOS Dock do not see Homebrew's folder, a conda
environment's folders are only on PATH when it is activated, and an IDE or
Jupyter server started before PATH was changed keeps the old one.

Search order:

1. an explicit path (``OctaveSession(octave_cli=...)``),
2. the XRETICOLO_OCTAVE environment variable,
3. ``octave-cli`` on PATH, then in the standard folders: the running Python
   environment (e.g. conda), then the platform's usual install locations,
   newest version first,
4. the same for ``octave``, which behaves like octave-cli when run with
   --no-gui (snap, for instance, provides only ``octave``).

1 and 2 may name the executable itself or the folder containing it.
"""

import os
import re
import shutil
import sys
from pathlib import Path

OCTAVE_ENV_VAR = "XRETICOLO_OCTAVE"

_NAMES = ("octave-cli", "octave")


class OctaveError(RuntimeError):
    """Raised when Octave cannot be started or a Blazr.m call fails inside it."""


class OctaveNotFoundError(OctaveError):
    """Octave could not be found. The message says how to fix it."""


def _exe(name, platform):
    return name + ".exe" if platform == "win32" else name


def _version_key(path):
    """Octave-11.3.0 -> (11, 3, 0), so 11.x sorts after 9.x."""
    match = re.search(r"(\d+(?:\.\d+)*)", path.name)
    return tuple(int(x) for x in match.group(1).split(".")) if match else ()


def _newest_first(base, pattern):
    try:
        return sorted(Path(base).glob(pattern), key=_version_key, reverse=True)
    except OSError:
        return []


def _python_env_folders(platform, environ, python_prefix):
    """Folders of the running Python environment, and of an active conda env."""
    prefixes = [python_prefix, environ.get("CONDA_PREFIX")]
    folders = []
    for prefix in dict.fromkeys(p for p in prefixes if p):
        prefix = Path(prefix)
        if platform == "win32":
            folders += [prefix / "Library" / "bin", prefix / "Scripts", prefix]
        else:
            folders.append(prefix / "bin")
    return folders


def standard_locations(platform=None, environ=None, *, root="/", python_prefix=None):
    """(folders to check, human-readable list of where was looked).

    ``root`` relocates the absolute macOS/Linux folders, for tests.
    """
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ
    python_prefix = sys.prefix if python_prefix is None else python_prefix

    folders = _python_env_folders(platform, environ, python_prefix)
    described = [str(f) for f in folders]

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

        for base in dict.fromkeys(roots):  # dedupe, keep order
            described.append(str(base / "Octave-*" / "mingw64" / "bin"))
            folders += [v / "mingw64" / "bin" for v in _newest_first(base, "Octave-*")]
        return folders, described

    root = Path(root)
    if platform == "darwin":
        fixed = [
            "opt/homebrew/bin",  # Homebrew, Apple Silicon
            "usr/local/bin",     # Homebrew, Intel
            "opt/local/bin",     # MacPorts
        ]
        folders += [root / f for f in fixed]
        described += ["/" + f for f in fixed]
        # Octave.app bundles: the executable has lived in more than one place
        for app in _newest_first(root / "Applications", "Octave-*.app"):
            resources = app / "Contents" / "Resources" / "usr"
            folders.append(resources / "bin")
            folders += sorted(resources.glob("Cellar/*/*/bin"), reverse=True)
        described.append("/Applications/Octave-*.app")
        return folders, described

    fixed = [
        "usr/bin",        # apt, dnf, ...
        "usr/local/bin",  # built from source
        "snap/bin",       # snap
    ]
    folders += [root / f for f in fixed]
    described += ["/" + f for f in fixed]
    return folders, described


def _from_user_path(value, platform, source):
    """Resolve a user-given path (executable or its folder) or explain what is wrong."""
    path = Path(value).expanduser()
    if path.is_dir():
        for name in _NAMES:
            if (path / _exe(name, platform)).is_file():
                return str(path / _exe(name, platform))
    elif path.is_file():
        return str(path)
    raise OctaveNotFoundError(
        f"{source} is set to {value!r}, but there is no octave-cli there.\n"
        f"Point it at the octave-cli executable or the folder that contains it"
        + (r", e.g. C:\Program Files\GNU Octave\Octave-11.3.0\mingw64\bin."
           if platform == "win32" else ".")
    )


def find_octave_cli(octave_cli=None, *, platform=None, environ=None,
                    root="/", python_prefix=None):
    """Return the path to the Octave executable, or raise OctaveNotFoundError.

    ``platform``, ``environ``, ``root`` and ``python_prefix`` default to the
    running system; they exist for tests.
    """
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ

    if octave_cli:
        return _from_user_path(octave_cli, platform, "octave_cli")
    if environ.get(OCTAVE_ENV_VAR):
        return _from_user_path(environ[OCTAVE_ENV_VAR], platform, OCTAVE_ENV_VAR)

    folders, described = standard_locations(
        platform, environ, root=root, python_prefix=python_prefix
    )
    for name in _NAMES:
        on_path = shutil.which(name, path=environ.get("PATH", ""))
        if on_path:
            return on_path
        for folder in folders:
            candidate = folder / _exe(name, platform)
            if candidate.is_file():
                return str(candidate)

    raise OctaveNotFoundError(_not_found_message(platform, described))


def _not_found_message(platform, described):
    searched = "\n".join(f"  {p}" for p in ["PATH"] + described)
    restart = (
        "If you just installed Octave or changed PATH, restart {}:\n"
        "programs started earlier keep the old PATH."
    )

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
{restart.format("VS Code / Jupyter")}"""

    if platform == "darwin":
        install = """\
brew install octave                      (Homebrew, https://brew.sh)
     sudo port install octave                 (MacPorts)
     conda install -c conda-forge octave      (into this conda environment)"""
    else:
        install = """\
sudo apt install octave                  (Debian/Ubuntu)
     sudo dnf install octave                  (Fedora/RHEL)
     conda install -c conda-forge octave      (into this conda environment)
     (Octave installed with Flatpak is not supported.)"""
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
{restart.format("your terminal / IDE / Jupyter")}"""
