"""Finding octave-cli. Uses fake install trees, so Octave is not needed."""

import pytest

from xreticolo import OctaveError, OctaveNotFoundError, find_octave_cli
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
    assert find_octave_cli(platform="win32", environ=environ) == str(newest)


def test_windows_per_user_install_is_found(tmp_path):
    exe = _fake_exe(
        tmp_path / "Programs" / "GNU Octave" / "Octave-11.3.0" / "mingw64" / "bin",
        "octave-cli.exe",
    )
    environ = {"PATH": "", "LOCALAPPDATA": str(tmp_path)}
    assert find_octave_cli(platform="win32", environ=environ) == str(exe)


@pytest.mark.parametrize("give", ["file", "folder"])
def test_env_var_accepts_executable_or_its_folder(tmp_path, give):
    exe = _fake_exe(tmp_path / "custom" / "bin", "octave-cli.exe")
    value = exe if give == "file" else exe.parent
    environ = {"PATH": "", OCTAVE_ENV_VAR: str(value)}
    assert find_octave_cli(platform="win32", environ=environ) == str(exe)


def test_explicit_path_wins_over_env_var(tmp_path):
    explicit = _fake_exe(tmp_path / "a", "octave-cli")
    _fake_exe(tmp_path / "b", "octave-cli")
    environ = {"PATH": "", OCTAVE_ENV_VAR: str(tmp_path / "b")}
    found = find_octave_cli(explicit, platform="linux", environ=environ)
    assert found == str(explicit)


def test_wrong_env_var_is_reported_not_silently_ignored(tmp_path):
    environ = {"PATH": "", OCTAVE_ENV_VAR: str(tmp_path / "nowhere")}
    with pytest.raises(OctaveNotFoundError, match=OCTAVE_ENV_VAR):
        find_octave_cli(platform="win32", environ=environ)


def test_not_found_on_windows_explains_how_to_fix(tmp_path):
    environ = {"PATH": "", "ProgramFiles": str(tmp_path), "SystemDrive": str(tmp_path)}
    with pytest.raises(OctaveNotFoundError) as info:
        find_octave_cli(platform="win32", environ=environ)
    message = str(info.value)
    assert "https://octave.org/download#ms-windows" in message
    assert OCTAVE_ENV_VAR in message
    assert "restart" in message
    assert "GNU Octave" in message and "mingw64" in message  # where it looked
    assert "brew" not in message


def test_not_found_is_an_octave_error():
    # existing code catching OctaveError keeps working
    assert issubclass(OctaveNotFoundError, OctaveError)
