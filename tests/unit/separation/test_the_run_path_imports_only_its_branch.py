"""`neurobrix run` imports only the branch it chose, and nothing of either branch before the choice.

The command line picks the branch by its flag and imports neither: `cli.main` only records a census request
(`kernels/census.request`), `run_command` and `cmd_run` import nothing branch-bound before the engine choice, and the
runtime (`NBXRuntimeLoader`, the chosen branch's `RuntimeExecutor`, the `GraphExecutor` it builds) is imported after
it. A census shadow is installed by the Triton branch's start-up, at the choice, never before it.

Each case drives the real command line (`neurobrix.cli.main`) in its own process on the CPU (no card in sight,
`CUDA_VISIBLE_DEVICES=`), against a cache entry that holds only its manifest and its flow; the run is stopped where it would plan the
container (`cli.commands.run.plan_container`, just after the choice and the executor import). The branch libraries
loaded are read off `sys.modules` at the choice's entry and return (`branch_door.choose`, wrapped) and at that stop.
The Triton case replaces the backend presence check only (`engine_choice.triton_backend_refusal`: a CPU-only host
has no triton-cpu), never an import.

Run: python -m pytest tests/unit/separation/test_the_run_path_imports_only_its_branch.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
BRANCH_LIBRARIES = ("torch", "nbxtensor", "triton", "neurobrix.triton", "neurobrix.pytorch")

DRIVER = r'''
import json, os, sys
BLOCK = %r
def loaded():
    return sorted({r for m in list(sys.modules) for r in BLOCK if m == r or m.startswith(r + ".")})
def modules(prefix):
    return sorted(m for m in sys.modules if m == prefix or m.startswith(prefix + "."))
from neurobrix import branch_door
from neurobrix.kernels import census
seen = {}
real_choose = branch_door.choose
def choose(mode):
    seen.setdefault("choose_entry", {"loaded": loaded(), "census_active": census.active()})
    side = real_choose(mode)
    seen.setdefault("choose_return", {"loaded": loaded(), "census_active": census.active()})
    return side
branch_door.choose = choose
import neurobrix.cli.commands.run as run
def plan_container(*args, **kwargs):
    seen["plan"] = {"loaded": loaded(), "executors": modules("neurobrix.triton.core.runtime.executor")
                    + modules("neurobrix.pytorch.core.runtime.executor")}
    print("SEEN " + json.dumps(seen), flush=True)
    os._exit(0)
run.plan_container = plan_container
if os.environ.get("NO_BACKEND_CHECK") == "1":
    import neurobrix.cli.engine_choice as engine_choice
    engine_choice.triton_backend_refusal = lambda: None
import atexit
atexit.register(lambda: print("SEEN " + json.dumps(dict(seen, exit={"loaded": loaded()})), flush=True))
from neurobrix.cli import main
sys.argv = ["neurobrix"] + sys.argv[1:]
main()
''' % (BRANCH_LIBRARIES,)


def _run(tmp_path: Path, *flags: str, env: dict = None) -> tuple:
    cache = tmp_path / "cache"
    (cache / "fake").mkdir(parents=True, exist_ok=True)
    (cache / "fake" / "manifest.json").write_text('{"model_name": "fake", "family": "llm"}')
    (cache / "fake" / "topology.json").write_text('{"flow": {"type": "autoregressive_generation"}}')
    (tmp_path / "home").mkdir(exist_ok=True)
    e = dict(os.environ)
    for k in ("NBX_CENSUS", "NBX_CENSUS_DEVICES", "NBX_KEY_RECORD", "NBX_PRISM_BUDGET_MB"):
        e.pop(k, None)
    e.update({"CUDA_VISIBLE_DEVICES": "", "NEUROBRIX_HOME": str(tmp_path / "home"), "NEUROBRIX_CACHE": str(cache),
              "NBX_EPHEMERAL": "1",
              "PYTHONPATH": os.pathsep.join([str(REPO / "src")] + [p for p in [e.get("PYTHONPATH")] if p])})
    e.update(env or {})
    r = subprocess.run([sys.executable, "-c", DRIVER, "run", "--model", "fake", "--prompt", "x", *flags],
                       env=e, cwd=str(tmp_path), capture_output=True, text=True, timeout=600)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("SEEN ")]
    assert lines, f"rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
    return r, json.loads(lines[-1][len("SEEN "):])


def _other(loaded: list, *names: str) -> list:
    return [m for m in loaded if m in names]


def test_a_triton_run_imports_no_pytorch_branch_and_no_torch(tmp_path):
    r, seen = _run(tmp_path, "--triton", env={"NO_BACKEND_CHECK": "1"})
    assert "plan" in seen, f"the run stopped before planning:\n{r.stderr[-3000:]}"
    assert seen["choose_entry"]["loaded"] == [], f"imported before the branch choice: {seen['choose_entry']}"
    assert _other(seen["plan"]["loaded"], "torch", "neurobrix.pytorch") == [], seen["plan"]
    assert seen["plan"]["executors"] == ["neurobrix.triton.core.runtime.executor"], seen["plan"]


def test_a_compiled_run_imports_no_triton_branch_and_no_nbxtensor(tmp_path):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("the PyTorch branch needs torch")
    r, seen = _run(tmp_path, "--compiled")
    assert "plan" in seen, f"the run stopped before planning:\n{r.stderr[-3000:]}"
    assert seen["choose_entry"]["loaded"] == [], f"imported before the branch choice: {seen['choose_entry']}"
    assert _other(seen["plan"]["loaded"], "nbxtensor", "triton", "neurobrix.triton") == [], seen["plan"]
    assert seen["plan"]["executors"] == ["neurobrix.pytorch.core.runtime.executor"], seen["plan"]


def test_a_census_shadow_is_installed_by_the_triton_start_up_after_the_choice(tmp_path):
    r, seen = _run(tmp_path, "--triton", "--hardware", "v100-16g", env={"NBX_CENSUS": "1", "NBX_CENSUS_DEVICES": "1"})
    assert "plan" in seen, f"the run stopped before planning:\n{r.stderr[-3000:]}"
    # cli.main recorded the request and imported no branch library: the choice is entered with none, no shadow yet
    assert seen["choose_entry"] == {"loaded": [], "census_active": False}, seen["choose_entry"]
    # the Triton branch's start-up installed the shadow when the choice returned
    assert seen["choose_return"]["census_active"] is True, seen["choose_return"]
    assert _other(seen["plan"]["loaded"], "torch", "neurobrix.pytorch") == [], seen["plan"]
    assert seen["plan"]["executors"] == ["neurobrix.triton.core.runtime.executor"], seen["plan"]


def test_several_engine_flags_are_refused_with_no_branch_read(tmp_path):
    r, seen = _run(tmp_path, "--triton", "--compiled")
    assert r.returncode == 1, (r.returncode, r.stderr[-3000:])
    assert "only one execution mode flag can be passed at a time" in r.stderr, r.stderr[-3000:]
    assert "choose_entry" not in seen and seen["exit"]["loaded"] == [], seen
