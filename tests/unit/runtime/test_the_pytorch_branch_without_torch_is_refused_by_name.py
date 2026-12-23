"""The PyTorch branch asked for where torch is not installed is refused by name, before anything is loaded; the
Triton branch is not asked for torch at all (Hocine Benkelaya, 2026-10-29 15:52: torch an optional dependency of the PyTorch
branch, the Triton engine on nbxtensor + triton + numpy).

"Not installed" is made in a child process the way the import system itself reads it: `sys.modules["torch"] = None`
makes `importlib.util.find_spec("torch")` answer None and every `import torch` raise - what an environment without the
package gives, without building one (the torchless environment of the landing proofs runs the same entry point for
real).

What this test would do if the code were wrong: a run that reaches the container load under --compiled with no torch
(red: the sentinel load is reached), a run with no mode flag and no torch refused instead of taken to the Triton engine
with its launch line (red), a refusal that does not name the branch and its install line (red), a Triton
mode refused for want of torch (red), base dependencies that still carry torch (red)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.child_env import child_env


@pytest.fixture(autouse=True)
def _a_gpu_machine(monkeypatch):
    """These tests describe a machine with a GPU in sight and its Triton backend installed, whatever runs them: the
    default engine and the backend gate are pinned to that (a CPU-only machine's default and refusal are
    tests/unit/runtime/test_a_cpu_only_machine_defaults_to_the_pytorch_engine.py)."""
    monkeypatch.setattr("neurobrix.core.runtime.engines.gpu_in_sight", lambda: True)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)

REPO = Path(__file__).resolve().parents[3]

#: the entry point's own run command, torch made absent, the model lookup and the container load replaced by sentinels:
#: the refusal must come between them
_DRIVER = r"""
import sys
sys.modules["torch"] = None
from nbxtensor import terminal
from neurobrix.cli import LOGGERS, create_parser
from neurobrix.cli.commands import run as R
import neurobrix.core.runtime.engines as engines            # the child describes a GPU machine too: the
import neurobrix.cli.engine_choice as engine_choice          # parent's autouse fixture does not reach it
engines.gpu_in_sight = lambda: True
engine_choice.triton_backend_refusal = lambda: None
terminal.configure(*terminal.resolve(0), roots=LOGGERS)     # the terminal the entry point installs
import neurobrix.nbx as N
R.find_model = lambda name: "/nonexistent/" + name
R._settle_before_any_work = lambda args: None
class _Loaded(Exception):
    pass
def _load(*a, **k):
    raise _Loaded("the container load was reached")
N.NBXContainer.load = staticmethod(_load)
args = create_parser().parse_args(["run", "--model", "M", "--prompt", "p", *sys.argv[1:]])
try:
    rc = R.cmd_run(args)
except _Loaded as exc:
    print("REACHED", exc)
    rc = 7
except SystemExit as exc:                  # a refusal may end the command by sys.exit: its code is the rc
    rc = exc.code
print("RC", rc)
sys.exit(rc or 0)                          # the child's exit status is the command's rc
"""


def _run(*flags):
    import tempfile
    with tempfile.TemporaryDirectory(prefix="nbx-no-torch-") as home:   # the child's engine home, removed after it
        env = child_env(PYTHONPATH=f"{REPO / 'src'}{os.pathsep}{REPO}", NEUROBRIX_HOME=home,
                        PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
        out = subprocess.run([sys.executable, "-c", _DRIVER, *flags], cwd=REPO, env=env, capture_output=True,
                             text=True, timeout=300)
    return out.stdout + out.stderr


@pytest.mark.parametrize("flags", [("--compiled",), ("--sequential",)])
def test_the_pytorch_branch_without_torch_stops_before_the_load(flags):
    text = _run(*flags)
    assert "RC 1" in text, text[-3000:]
    assert "REACHED" not in text, "the run went on to load the container without torch"
    assert "PyTorch engine" in text and "neurobrix setup --branch pytorch" in text and "--triton" in text, text[-3000:]
    assert "Traceback" not in text, text[-3000:]


def test_with_no_mode_flag_and_no_torch_the_run_takes_the_triton_engine_and_says_so():
    # the light install (`pip install neurobrix`) met a refusal at its first `neurobrix run` (the owner via the
    # supervisor, 2026-11-06 22:10): with no flag and no torch the run goes on, on the Triton engine, said on its line
    text = _run()
    assert "engine: triton (the default; --compiled or --sequential runs the PyTorch branch)" in text, text[-3000:]
    # the run goes on: the Triton branch's own gates answer for this card-less child (triton-cpu), else the container
    # load, else the serve daemon the run hands the model to (it then looks for model M in the child's empty home)
    assert "neurobrix setup --branch pytorch" not in text and "Traceback" not in text, text[-3000:]
    assert "REACHED" in text or "triton-cpu" in text or "Auto-starting daemon for M (mode=triton)" in text, \
        text[-3000:]


def test_with_no_mode_flag_the_run_takes_the_triton_engine_whether_torch_is_installed_or_not(monkeypatch):
    """On a machine with a GPU in sight the default engine is Triton (owner via the supervisor, 23/11/2026 16:00, orders
    row 251): torch installed or not, a run that names no mode takes `triton` and says so; the PyTorch branch runs on
    its flag. With no GPU the default is the PyTorch engine (the Triton branch
    computes on a device), tested in test_a_cpu_only_machine_defaults_to_the_pytorch_engine.py."""
    from neurobrix.core.runtime import engines
    import importlib.util as U
    real = U.find_spec
    said = ("triton", "engine: triton (the default; --compiled or --sequential runs the PyTorch branch)")
    monkeypatch.setattr(U, "find_spec",
                        lambda name, *a: object() if name == "torch" else real(name, *a))
    assert engines.default_mode() == said
    monkeypatch.setattr(U, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    assert engines.default_mode() == said


def test_a_mode_asked_by_its_flag_is_never_changed(monkeypatch):
    import argparse
    import logging
    from neurobrix.cli.engine_choice import choose_engine
    monkeypatch.setattr("neurobrix.core.runtime.engines.require_engine", lambda mode: None)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)
    monkeypatch.setattr("neurobrix.pytorch.torch_version.require_validated_torch", lambda: None)
    from neurobrix import branch_door
    for flag in ("compiled", "sequential", "triton", "triton_sequential"):
        branch_door._CHOSEN[0] = None                   # each flag as a new process: one process runs one branch
        args = argparse.Namespace(compiled=False, sequential=False, triton=False, triton_sequential=False)
        setattr(args, flag, True)
        assert choose_engine(args, logging.getLogger("t")) == flag


_MAIN = _DRIVER.replace(
    'args = create_parser().parse_args(["run", "--model", "M", "--prompt", "p", *sys.argv[1:]])\ntry:\n    rc = R.cmd_run(args)',
    'from neurobrix.cli import main\nsys.argv = ["neurobrix", "run", "--model", "M", "--prompt", "p", *sys.argv[1:]]\ntry:\n    rc = main()')


def test_through_the_entry_point_main_the_refusal_is_a_message_and_rc_1(tmp_path):
    assert _MAIN != _DRIVER
    env = child_env(PYTHONPATH=f"{REPO / 'src'}{os.pathsep}{REPO}", NEUROBRIX_HOME=str(tmp_path),
                    PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", _MAIN, "--compiled"], cwd=REPO, env=env, capture_output=True,
                         text=True, timeout=300)
    text = out.stdout + out.stderr
    assert out.returncode == 1 and "REACHED" not in text and "Traceback" not in text, text[-3000:]
    assert "neurobrix setup --branch pytorch" in text, text[-3000:]


def test_the_triton_branch_is_not_asked_for_torch():
    from neurobrix.core.runtime import engines
    for mode in engines.TRITON_MODES:
        engines.require_engine(mode)                    # no torch question asked: returns whatever is installed


def test_without_torch_every_pytorch_mode_is_refused(monkeypatch):
    from neurobrix.core.runtime import engines
    monkeypatch.setitem(sys.modules, "torch", None)
    for mode in engines.PYTORCH_MODES:
        with pytest.raises(engines.PyTorchBranchNotInstalledError, match="neurobrix setup --branch pytorch"):
            engines.require_engine(mode)
    for mode in engines.TRITON_MODES:
        engines.require_engine(mode)


def test_a_mode_no_engine_answers_is_refused():
    from neurobrix.core.runtime import engines
    with pytest.raises(ValueError, match="none of"):
        engines.require_engine("native")


def test_torch_is_the_pytorch_extra_not_a_base_dependency():
    try:
        import tomllib as T
    except ImportError:                       # Python 3.10
        import tomli as T
    project = T.loads((REPO / "pyproject.toml").read_text())["project"]
    from packaging.requirements import Requirement
    base = project["dependencies"]
    names = {Requirement(d).name for d in base}
    assert "torch" not in names, base
    assert {"nbxtensor", "triton", "numpy"} <= names, base
    assert any(d.startswith("torch") for d in project["optional-dependencies"]["pytorch"])
