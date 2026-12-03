"""Lazy store directory resolution and named errors for invalid store paths.

A dangling symlink, a non-directory path, or an unwritable parent at
`~/.neurobrix/store` must never break module import or store-independent
commands (`--help`, `--version`), and any command that actually needs the
store must fail with a single actionable error naming the path, its symlink
target (when applicable), and the remedy — never an unhandled exception dump.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from neurobrix.core import paths as P

PY = sys.executable
SRC = str(Path(__file__).resolve().parents[3] / "src")


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE")
    }
    env.update(
        {
            "PYTHONPATH": SRC,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONNOUSERSITE": "1",
            "NEUROBRIX_NO_UPDATE_CHECK": "1",
        }
    )
    env.update(extra)
    return env


def _run_cli(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY, "-m", "neurobrix", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_import_cli_utils_does_not_touch_dangling_store_or_write_fs(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    missing_target = tmp_path / "removed-disk" / "store"
    store_link = home / "store"
    store_link.symlink_to(missing_target)

    p = subprocess.run(
        [PY, "-c", "import neurobrix.cli.utils; print(neurobrix.cli.utils.REGISTRY_URL)"],
        capture_output=True,
        text=True,
        env=_clean_env({"NEUROBRIX_HOME": str(home)}),
        timeout=60,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert store_link.is_symlink()
    assert not (home / "cache").exists(), "importing cli.utils must not create cache/"

    fresh_home = tmp_path / "fresh_user_home"
    fresh_home.mkdir()
    p2 = subprocess.run(
        [PY, "-c", "import neurobrix.cli.utils"],
        capture_output=True,
        text=True,
        env=_clean_env({"HOME": str(fresh_home)}),
        timeout=60,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert not (fresh_home / ".neurobrix").exists(), "importing cli.utils must not create ~/.neurobrix"


@pytest.mark.parametrize("argv", [["--help"], ["--version"]])
def test_help_and_version_succeed_with_dangling_store_and_zero_fs_writes(tmp_path, argv):
    home = tmp_path / "home"
    home.mkdir()
    missing_target = tmp_path / "unmounted-volume" / "store"
    store_link = home / "store"
    store_link.symlink_to(missing_target)

    p = _run_cli(argv, _clean_env({"NEUROBRIX_HOME": str(home)}))
    assert p.returncode == 0, p.stdout + p.stderr
    assert not p.stderr.strip(), p.stderr
    assert store_link.is_symlink()
    assert not (home / "cache").exists(), f"{argv} must not create cache/"


def test_dangling_store_symlink_fails_cleanly_by_name(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    missing_target = tmp_path / "gone-drive" / "store"
    store_link = home / "store"
    store_link.symlink_to(missing_target)

    for var in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))
    monkeypatch.setattr(P, "CONFIG_FILE", tmp_path / "paths.json")

    with pytest.raises(P.PathNotConfigured) as excinfo:
        P.store_dir()
    msg = str(excinfo.value)
    assert str(store_link) in msg
    assert str(missing_target) in msg
    assert "NEUROBRIX_HOME" in msg
    assert "recreate" in msg.lower()
    assert "remove" in msg.lower()

    p = _run_cli(["list"], _clean_env({"NEUROBRIX_HOME": str(home)}))
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
    err = p.stderr
    assert "most recent call last" not in err.lower(), err
    assert "FileExistsError" not in err, err
    assert str(store_link) in err, err
    assert str(missing_target) in err, err
    assert "NEUROBRIX_HOME" in err, err
    assert store_link.is_symlink() and os.readlink(store_link) == str(missing_target)


def test_store_symlink_to_regular_file_fails_cleanly(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    target_file = tmp_path / "not_a_dir.txt"
    target_file.write_text("hello")
    store_link = home / "store"
    store_link.symlink_to(target_file)

    for var in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))
    monkeypatch.setattr(P, "CONFIG_FILE", tmp_path / "paths.json")

    with pytest.raises(P.PathNotConfigured) as excinfo:
        P.store_dir()
    msg = str(excinfo.value)
    assert str(store_link) in msg
    assert str(target_file) in msg
    assert "not a directory" in msg.lower()
    assert "NEUROBRIX_HOME" in msg

    p = _run_cli(["list"], _clean_env({"NEUROBRIX_HOME": str(home)}))
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
    err = p.stderr
    assert "most recent call last" not in err.lower(), err
    assert "FileExistsError" not in err and "NotADirectoryError" not in err, err
    assert str(store_link) in err, err
    assert str(target_file) in err, err


def test_store_regular_file_fails_cleanly(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    store_file = home / "store"
    store_file.write_text("not a directory")

    for var in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))
    monkeypatch.setattr(P, "CONFIG_FILE", tmp_path / "paths.json")

    with pytest.raises(P.PathNotConfigured) as excinfo:
        P.store_dir()
    msg = str(excinfo.value)
    assert str(store_file) in msg
    assert "not a directory" in msg.lower()
    assert "NEUROBRIX_HOME" in msg

    p = _run_cli(["list"], _clean_env({"NEUROBRIX_HOME": str(home)}))
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
    err = p.stderr
    assert "most recent call last" not in err.lower(), err
    assert "FileExistsError" not in err, err
    assert str(store_file) in err, err


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="POSIX non-root permission check required",
)
def test_unwritable_parent_dir_fails_cleanly(tmp_path, monkeypatch):
    home = tmp_path / "locked_home"
    home.mkdir()
    os.chmod(home, stat.S_IRUSR | stat.S_IXUSR)
    try:
        for var in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("NEUROBRIX_HOME", str(home))
        monkeypatch.setattr(P, "CONFIG_FILE", tmp_path / "paths.json")

        with pytest.raises(P.PathNotConfigured) as excinfo:
            P.store_dir()
        msg = str(excinfo.value)
        assert str(home / "store") in msg
        assert "permission" in msg.lower()
        assert "NEUROBRIX_HOME" in msg

        p = _run_cli(["list"], _clean_env({"NEUROBRIX_HOME": str(home)}))
        assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
        err = p.stderr
        assert "most recent call last" not in err.lower(), err
        assert "PermissionError" not in err, err
        assert str(home / "store") in err, err
        assert "NEUROBRIX_HOME" in err, err
    finally:
        os.chmod(home, stat.S_IRWXU)


def test_valid_store_directory_and_valid_symlink_work_lazily(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for var in ("NEUROBRIX_HOME", "NEUROBRIX_CACHE", "NEUROBRIX_STORE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home))
    monkeypatch.setattr(P, "CONFIG_FILE", tmp_path / "paths.json")

    assert not (home / "store").exists()
    resolved = P.store_dir()
    assert resolved == home / "store"
    assert resolved.is_dir()

    home2 = tmp_path / "home2"
    home2.mkdir()
    real_store = tmp_path / "real_store"
    real_store.mkdir()
    (home2 / "store").symlink_to(real_store)
    monkeypatch.setenv("NEUROBRIX_HOME", str(home2))

    resolved2 = P.store_dir()
    assert resolved2 == home2 / "store"
    assert resolved2.is_dir()
