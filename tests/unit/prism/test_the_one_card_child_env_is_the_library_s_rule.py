"""qa 1877a B1 (red line R34): the PyTorch Prism reads a card's runtime facts in a child that sees that card alone
(`facts_probe.card_facts_in_a_child`, taken at every first launch where torch counts other than one card: multi-card
hosts, and Intel's, where `torch.cuda` counts none). Its environment was built by the library
(`nbxtensor.backend.install_help.one_device_env`), so those launches loaded nbxtensor. It is now the PyTorch branch's
own rule (`neurobrix.pytorch.one_card_env`), held equal to the library's here.

What each test does if the code is wrong:
1. the PyTorch child's environment loads nbxtensor (red at f272302e0: the import refused, the call fails);
2. the branch's rule and the library's give a different environment, or one refuses where the other does not, for
   CUDA's and ROCm's variables over a table of environments (red on any drift, either side);
3. an Intel build is narrowed by another variable than Level Zero's, or a build of no such runtime is shown every card.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"
#: the variable the environments below narrow. No process here opens a card: the child's torch build is named CUDA by
#: hand and its own child (`subprocess.run`) is replaced, so the ordinals are table entries, never a card a child takes.
CUDA = "CUDA_VISIBLE_DEVICES"

_CHILD = r"""
import json, subprocess, sys, types
class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name == "nbxtensor" or name.startswith("nbxtensor.") or name.startswith("neurobrix.triton"):
            raise ImportError("refused R34: " + name)
sys.meta_path.insert(0, Refuse())
host = types.ModuleType("neurobrix._nbxtensor_host")
host.install = lambda: None            # `import neurobrix` installs the library host: a separate row
sys.modules["neurobrix._nbxtensor_host"] = host
import torch
torch.version.cuda, torch.version.hip = "12.6", None
from neurobrix.pytorch.prism import facts_probe as P
seen = []
def run(argv, **kw):
    seen.append(kw["env"].get("CUDA_VISIBLE_DEVICES"))
    return subprocess.CompletedProcess(argv, 0, 'CARD_FACTS {"runtime_total_mb": 16151, "runtime_context_mb": 306}\n', "")
subprocess.run = run
facts = P.card_facts_in_a_child(1)
loaded = sorted(m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor.") or m.startswith("neurobrix.triton"))
print("R34 " + json.dumps({"facts": facts, "seen": seen, "loaded": loaded}))
"""


def test_the_pytorch_card_child_env_loads_no_library():
    env = {"PYTHONPATH": str(SRC), CUDA: "1,3", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, f"R34: the PyTorch card child failed with nbxtensor refused:\n{r.stderr[-2000:]}"
    said = json.loads(next(line[4:] for line in r.stdout.splitlines() if line.startswith("R34 ")))
    assert said["loaded"] == [], said["loaded"]
    assert said["seen"] == ["3"] and said["facts"] == {"runtime_total_mb": 16151, "runtime_context_mb": 306}, said


#: environments over CUDA's and ROCm's variables: unset, set, empty, narrowed, the HIP/CUDA alternatives
_ENVS = [{}, {CUDA: "1,3"}, {CUDA: ""}, {CUDA: "2"},
         {"ROCR_VISIBLE_DEVICES": "0,1"}, {"ROCR_VISIBLE_DEVICES": "0,1", "HIP_VISIBLE_DEVICES": "1,0"},
         {"HIP_VISIBLE_DEVICES": "", CUDA: "2,3"}, {"HIP_VISIBLE_DEVICES": "3,2", CUDA: "0"},
         {"ROCR_VISIBLE_DEVICES": "4,5,6"}, {CUDA: " 5 , 7 "}]


def _outcome(fn):
    try:
        return "env", fn()
    except RuntimeError:
        return "refused", None


@pytest.mark.parametrize("runtime", ["cuda", "hip"])
def test_the_branch_s_one_card_env_is_the_library_s(monkeypatch, runtime):
    from nbxtensor.backend import install_help, runtime as RT
    from neurobrix.pytorch import one_card_env as O
    table = RT._GPU_BACKENDS[runtime]
    assert O.VISIBLE_ENV[runtime] == (tuple(table["visible_env"]), tuple(table.get("visible_env_either") or ()))
    monkeypatch.setattr(RT, "backend_table", lambda: table)
    monkeypatch.setattr(RT, "gpu_backend", lambda: runtime)
    for env in _ENVS:
        for device in (0, 1, 2):
            ours = _outcome(lambda: O.one_device_env(device, env, runtime))
            theirs = _outcome(lambda: install_help.one_device_env(device, env))
            assert ours == theirs, (runtime, env, device, ours, theirs)


def test_an_intel_build_is_narrowed_by_level_zero_and_a_build_of_none_is_refused(monkeypatch):
    import torch
    from neurobrix.pytorch import one_card_env as O
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "xpu", "20250101", raising=False)
    assert O.torch_runtime() == "xpu"
    assert O.one_device_env(1, {"ZE_AFFINITY_MASK": "0,2"}, O.torch_runtime())["ZE_AFFINITY_MASK"] == "2"
    assert O.one_device_env(1, {}, O.torch_runtime())["ZE_AFFINITY_MASK"] == "1"
    monkeypatch.setattr(torch.version, "xpu", None, raising=False)
    with pytest.raises(RuntimeError, match="built for no runtime that hides cards"):
        O.torch_runtime()
    with pytest.raises(RuntimeError, match="the metal runtime names no variable that hides devices"):
        O.one_device_env(0, {}, "metal")
