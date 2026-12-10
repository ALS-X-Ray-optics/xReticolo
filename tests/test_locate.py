"""Finding octave-cli. Uses fake install trees, so Octave is not needed."""

import sys

import pytest

from xreticolo import OctaveError, OctaveNotFoundError, OctaveSession, find_octave_cli
from xreticolo._locate import OCTAVE_ENV_VAR


def _fake_exe(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / name
    exe.write_text("")
    return exe


def test_windows_default_install_is_found_without_path(tmp_path):
    # the Windows installer does not add Octave to PATH
    root = tmp_path / "Program Files" / "GNU Octave"
    _fake_exe(root / "Octave-9.2.0" / "mingw64" / "bin", "octave-cli.exe")
    newest = _fake_exe(root / "Octave-11.3.0" / "mingw64" / "bin", "octave-cli.exe")
    environ = {"PATH": "", "ProgramFiles": str(tmp_path / "Program Files")}

    # 11.3.0 must win over 9.2.0 (numeric, not alphabetical, version order)
    assert find_octave_cli(platform="win32", environ=environ, python_prefix=str(tmp_path / "py")) == str(newest)


def test_windows_per_user_install_is_found(tmp_path):
    exe = _fake_exe(
        tmp_path / "Programs" / "GNU Octave" / "Octave-11.3.0" / "mingw64" / "bin",
        "octave-cli.exe",
    )
    environ = {"PATH": "", "LOCALAPPDATA": str(tmp_path)}
    assert find_octave_cli(platform="win32", environ=environ, python_prefix=str(tmp_path / "py")) == str(exe)


@pytest.mark.parametrize("give", ["file", "folder"])
def test_env_var_accepts_executable_or_its_folder(tmp_path, give):
    exe = _fake_exe(tmp_path / "custom" / "bin", "octave-cli.exe")
    value = exe if give == "file" else exe.parent
    environ = {"PATH": "", OCTAVE_ENV_VAR: str(value)}
    assert find_octave_cli(platform="win32", environ=environ, python_prefix=str(tmp_path / "py")) == str(exe)


def test_explicit_path_wins_over_env_var(tmp_path):
    explicit = _fake_exe(tmp_path / "a", "octave-cli")
    _fake_exe(tmp_path / "b", "octave-cli")
    environ = {"PATH": "", OCTAVE_ENV_VAR: str(tmp_path / "b")}
    found = find_octave_cli(explicit, platform="linux", environ=environ, root=tmp_path)
    assert found == str(explicit)


def test_wrong_env_var_is_reported_not_silently_ignored(tmp_path):
    environ = {"PATH": "", OCTAVE_ENV_VAR: str(tmp_path / "nowhere")}
    with pytest.raises(OctaveNotFoundError, match=OCTAVE_ENV_VAR):
        find_octave_cli(platform="win32", environ=environ, python_prefix=str(tmp_path / "py"))


def test_not_found_on_windows_explains_how_to_fix(tmp_path):
    environ = {"PATH": "", "ProgramFiles": str(tmp_path), "SystemDrive": str(tmp_path)}
    with pytest.raises(OctaveNotFoundError) as info:
        find_octave_cli(platform="win32", environ=environ, python_prefix=str(tmp_path / "py"))
    message = str(info.value)
    assert "https://octave.org/download#ms-windows" in message
    assert OCTAVE_ENV_VAR in message
    assert "restart" in message
    assert "GNU Octave" in message and "mingw64" in message  # where it looked
    assert "brew" not in message


def test_not_found_is_an_octave_error():
    # existing code catching OctaveError keeps working
    assert issubclass(OctaveNotFoundError, OctaveError)


# --- macOS and Linux (absolute folders relocated under tmp_path via root=) ---

def _find(tmp_path, platform, **environ):
    return find_octave_cli(
        platform=platform, environ={"PATH": "", **environ},
        root=tmp_path, python_prefix=str(tmp_path / "py"),
    )


@pytest.mark.parametrize("folder", ["opt/homebrew/bin", "usr/local/bin", "opt/local/bin"])
def test_macos_homebrew_and_macports_are_found_without_path(tmp_path, folder):
    # apps started from the Dock don't have /opt/homebrew/bin on PATH
    exe = _fake_exe(tmp_path / folder, "octave-cli")
    assert _find(tmp_path, "darwin") == str(exe)


@pytest.mark.parametrize("inner", [
    "usr/bin",
    "usr/Cellar/octave-octave-app@8.4.0/8.4.0/bin",
])
def test_macos_octave_app_is_found(tmp_path, inner):
    exe = _fake_exe(tmp_path / "Applications" / "Octave-8.4.0.app" / "Contents" / "Resources" / inner, "octave-cli")
    assert _find(tmp_path, "darwin") == str(exe)


def test_linux_snap_provides_only_octave(tmp_path):
    exe = _fake_exe(tmp_path / "snap" / "bin", "octave")
    assert _find(tmp_path, "linux") == str(exe)


def test_octave_cli_preferred_over_octave(tmp_path):
    _fake_exe(tmp_path / "usr" / "bin", "octave")
    cli = _fake_exe(tmp_path / "snap" / "bin", "octave-cli")
    assert _find(tmp_path, "linux") == str(cli)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_octave_in_this_python_env_is_found_first(tmp_path, platform):
    # conda install -c conda-forge octave, kernel started without activation
    _fake_exe(tmp_path / "usr" / "local" / "bin", "octave-cli")
    env_exe = _fake_exe(tmp_path / "py" / "bin", "octave-cli")
    assert _find(tmp_path, platform) == str(env_exe)


def test_active_conda_env_is_searched(tmp_path):
    exe = _fake_exe(tmp_path / "conda" / "envs" / "optics" / "bin", "octave-cli")
    assert _find(tmp_path, "linux", CONDA_PREFIX=str(tmp_path / "conda" / "envs" / "optics")) == str(exe)


def test_windows_conda_env_is_searched(tmp_path):
    exe = _fake_exe(tmp_path / "py" / "Library" / "bin", "octave-cli.exe")
    environ = {"PATH": ""}
    found = find_octave_cli(platform="win32", environ=environ, python_prefix=str(tmp_path / "py"))
    assert found == str(exe)


@pytest.mark.parametrize("platform, install", [
    ("darwin", "brew install octave"),
    ("linux", "sudo apt install octave"),
])
def test_not_found_on_macos_linux_explains_how_to_fix(tmp_path, platform, install):
    with pytest.raises(OctaveNotFoundError) as info:
        _find(tmp_path, platform)
    message = str(info.value)
    assert install in message
    assert "conda install -c conda-forge octave" in message
    assert OCTAVE_ENV_VAR in message
    assert "ms-windows" not in message


# --- startup check, with fake Octave executables (POSIX shell scripts) ---

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as fake Octave")


def _fake_octave(tmp_path, script):
    exe = tmp_path / "octave-cli"
    exe.write_text("#!/bin/sh\n" + script)
    exe.chmod(0o755)
    return exe


@posix_only
def test_octave_dying_at_startup_reports_its_output(tmp_path):
    exe = _fake_octave(tmp_path, 'echo "error: libsomething.dll not found"\nexit 1\n')
    with pytest.raises(OctaveError, match="(?s)exited while starting up.*libsomething.dll"):
        OctaveSession(octave_cli=exe)


@posix_only
def test_octave_dying_before_reading_input_reports_its_output(tmp_path):
    # Closes its input and exits at once, so xreticolo's setup write may hit
    # a closed pipe (timing-dependent). Either way the user must get Octave's
    # own output, not a bare BrokenPipeError.
    exe = _fake_octave(tmp_path, 'exec 0<&-\necho "fatal: cannot start"\nexit 1\n')
    with pytest.raises(OctaveError, match="(?s)exited while starting up.*cannot start"):
        OctaveSession(octave_cli=exe)


@posix_only
def test_octave_that_cannot_see_xreticolo_files_is_reported(tmp_path):
    # what a sandboxed Octave would answer to exist('Blazr')
    exe = _fake_octave(tmp_path, 'echo "XRETICOLO_READY:0"\ncat > /dev/null\n')
    with pytest.raises(OctaveError, match="cannot see xreticolo's files"):
        OctaveSession(octave_cli=exe)
