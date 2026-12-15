"""Parity and isolation tests for `neurobrix.cli.terminal` vs `nbxtensor.terminal`."""
from __future__ import annotations

import io
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from nbxtensor import terminal as lib_terminal
from neurobrix.cli import terminal as cli_terminal
from tests.unit.child_env import child_env

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"


@pytest.mark.parametrize("argv", [
    [],
    ["-v"],
    ["-vv"],
    ["-vvv"],
    ["--verbose"],
    ["--verbose", "-v"],
    ["--", "-vv"],
    ["run", "--model", "x", "-vv"],
    ["-q", "--json"],
])
def test_verbosity_matches_library(argv):
    assert cli_terminal.verbosity(argv) == lib_terminal.verbosity(argv)


@pytest.mark.parametrize("verbose", [0, 1, 2, 3])
@pytest.mark.parametrize("quiet_default", [False, True])
@pytest.mark.parametrize("env_val", [None, "", "debug", "DEBUG", "info", "warning", "error"])
def test_resolve_matches_library(verbose, quiet_default, env_val):
    env = {} if env_val is None else {"NBX_LOG": env_val}
    assert cli_terminal.resolve(verbose, env, quiet_default) == lib_terminal.resolve(verbose, env, quiet_default)


def test_invalid_log_level_raises_refused_in_both():
    with pytest.raises(cli_terminal.LogLevelRefused, match="NBX_LOG="):
        cli_terminal.resolve(0, {"NBX_LOG": "bogus"})
    with pytest.raises(lib_terminal.LogLevelRefused, match="NBX_LOG="):
        lib_terminal.resolve(0, {"NBX_LOG": "bogus"})


def test_configure_set_level_and_tracebacks_match_library(monkeypatch):
    buf_cli = io.StringIO()
    buf_lib = io.StringIO()
    root_logger = logging.getLogger()
    saved_handlers = root_logger.handlers[:]
    saved_level = root_logger.level
    monkeypatch.setattr(cli_terminal, "_HANDLER", None)
    monkeypatch.setattr(lib_terminal, "_HANDLER", None)
    try:
        cli_terminal.configure(logging.DEBUG, True, roots=("neurobrix.test_cli_term",), stream=buf_cli)
        assert cli_terminal.tracebacks() is True
        cli_terminal.set_level(logging.WARNING, ("neurobrix.test_cli_term",), tracebacks=False)
        assert cli_terminal.tracebacks() is False
        assert logging.getLogger("neurobrix.test_cli_term").level == logging.WARNING

        lib_terminal.configure(logging.DEBUG, True, roots=("nbxtensor.test_cli_term",), stream=buf_lib)
        assert lib_terminal.tracebacks() is True
        lib_terminal.set_level(logging.WARNING, ("nbxtensor.test_cli_term",), tracebacks=False)
        assert lib_terminal.tracebacks() is False
        assert logging.getLogger("nbxtensor.test_cli_term").level == logging.WARNING
    finally:
        root_logger.handlers[:] = saved_handlers
        root_logger.setLevel(saved_level)


def test_cli_imports_and_fails_cleanly_with_nbxtensor_blocked():
    probe = """
import importlib.abc
import sys

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "nbxtensor" or fullname.startswith("nbxtensor."):
            raise ImportError(f"blocked: {fullname}")
        return None

sys.meta_path.insert(0, _Block())
import neurobrix
from neurobrix import cli
from neurobrix.cli import terminal
assert terminal.verbosity(["-vv"]) == 2
assert terminal.resolve(2) == (10, True)
assert "nbxtensor" not in sys.modules
assert "torch" not in sys.modules
try:
    cli.fail(RuntimeError("boom"), trace=False)
except SystemExit as exc:
    assert exc.code == 1
else:
    raise AssertionError("cli.fail did not raise SystemExit")
assert "nbxtensor" not in sys.modules
print("CLI_OK")
"""
    env = child_env({"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""})
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "CLI_OK" in proc.stdout
