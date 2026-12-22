"""The Triton branch's executor runs the Triton modes only, and the scheduler it builds is the Triton branch's: a
PyTorch mode is refused by name at its entry, and building its scheduler module loads no torch and no module of the
PyTorch branch (the zero-torch rule of the Triton path; the mirror of `test_the_pytorch_branch_refuses_a_triton_mode`).

Before: the Triton executor's mode defaulted to `compiled` and nothing refused a PyTorch mode; its scheduler setup
then took `SchedulerFactory` from the shared module, which forwards to the PyTorch branch's factory, and the torch
scheduler modules came into a Triton process.

What this test does if the code is wrong: the Triton executor built for `compiled` / `sequential` does not raise the
ZERO FALLBACK refusal naming the mode, or it records a branch choice first (red); the executor's default mode is not a
Triton mode (red); its scheduler setup, run in a fresh process, loads torch or a `neurobrix.pytorch` module (red)."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from tests.unit.child_env import child_env
from tests.unit.scheduler.scheduler_configs import config

SRC = Path(__file__).resolve().parents[3] / "src"
FLOW = config("FlowMatchEulerDiscreteScheduler")


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_the_triton_executor_refuses_a_pytorch_mode_before_any_choice(monkeypatch, mode):
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    monkeypatch.setattr(branch_door, "_CHOSEN", [None])
    chosen = []
    monkeypatch.setattr(branch_door, "choose", lambda m: chosen.append(m) or branch_door.side_of(m))
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{mode}"):
        RuntimeExecutor(SimpleNamespace(root_path="unused.nbx"), SimpleNamespace(), mode=mode)
    assert chosen == [] and branch_door.chosen() is None


def test_the_triton_executor_defaults_to_a_triton_mode():
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    default = inspect.signature(RuntimeExecutor.__init__).parameters["mode"].default
    assert branch_door.side_of(default) == "triton", default


# A fresh process: the executor's scheduler setup at its default mode, for a flow scheduler declared the way a
# container declares one; the libraries loaded are read off sys.modules after it.
PROBE = r'''
import inspect, json, sys
from types import SimpleNamespace
from neurobrix.triton.core.runtime.executor import RuntimeExecutor
ex = RuntimeExecutor.__new__(RuntimeExecutor)
ex.mode = inspect.signature(RuntimeExecutor.__init__).parameters["mode"].default
ex.modules = {}
ex.pkg = SimpleNamespace(manifest={"model_name": "a-model-no-registry-names"}, modules={"scheduler": {
    "type": "scheduler",
    "config": json.loads(sys.argv[1])}})
ex._setup_modules()
print(json.dumps({"scheduler": type(ex.modules["scheduler"]).__module__,
                  "torch": sorted(m for m in sys.modules if m == "torch" or m.startswith("torch.")),
                  "pytorch_branch": sorted(m for m in sys.modules if m.startswith("neurobrix.pytorch"))}))
'''


def test_the_triton_executor_builds_its_scheduler_with_no_torch():
    out = subprocess.run([sys.executable, "-c", PROBE, json.dumps(FLOW)], capture_output=True, text=True, timeout=300,
                         env=child_env({"PYTHONPATH": os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")])),
                              "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""}))
    assert out.returncode == 0, f"the probe process failed:\n{out.stderr[-1500:]}"
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["scheduler"].startswith("neurobrix.triton."), seen
    assert seen["torch"] == [] and seen["pytorch_branch"] == [], seen
