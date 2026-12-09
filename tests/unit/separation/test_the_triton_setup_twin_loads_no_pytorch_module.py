"""The Triton branch's setup twin loads no module of the PyTorch branch, and a setup plan for the Triton branch is made
without one.

The Triton twin (`neurobrix.triton.core.runtime.setup_resolver`) imported `neurobrix.pytorch.torch_version` at its top
for the validated torch release. The common `setup_resolver` forwards every name it does not define to the twin of the
branch the process runs, so a Triton run that read one such name imported the PyTorch branch: the census records of
nine models named `pytorch/__init__.py` and `pytorch/torch_version.py` among the code their Triton jobs ran. A plan for
the PyTorch branch is the PyTorch twin's: the common `resolve_runtime_plan` asks it when the Triton twin answers that
the other branch plans this one.

What this test does if the code is wrong: the import, or a Triton plan, lists the PyTorch modules it loaded, red."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

_PROBE = r"""
import json, sys
{body}
print(json.dumps(sorted(m for m in sys.modules if m == "neurobrix.pytorch" or m.startswith("neurobrix.pytorch."))))
"""


def _pytorch_modules_after(body: str) -> list:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
           "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run([sys.executable, "-c", _PROBE.format(body=body)], env=env, capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_importing_the_triton_twin_loads_no_pytorch_module():
    assert _pytorch_modules_after("import neurobrix.triton.core.runtime.setup_resolver") == []


def test_a_name_the_common_resolver_forwards_on_a_triton_run_loads_no_pytorch_module():
    body = ("from neurobrix import branch_door\n"
            "import neurobrix.core.runtime.setup_resolver as R\n"
            "branch_door.choose('triton')\n"               # a Triton run, by name: no default depends on a card in sight
            "assert branch_door.side() == 'triton'\n"
            "R._resolve_triton_plan")                       # a name only the twin defines: read through the forward
    assert _pytorch_modules_after(body) == []


def test_a_setup_plan_for_the_triton_branch_loads_no_pytorch_module():
    body = ("from neurobrix.core.runtime.setup_resolver import HardwareProbe, DetectedDevice, resolve_runtime_plan\n"
            "card = DetectedDevice(vendor='nvidia', name='Tesla V100-SXM2-32GB', arch='sm_70', driver_version='570.86')\n"
            "probe = HardwareProbe(os_name='linux', machine='x86_64', python_version='3.12', devices=(card,))\n"
            "plan = resolve_runtime_plan(probe, requested_branch='triton')\n"
            "assert plan.target_branch == 'triton', plan")
    assert _pytorch_modules_after(body) == []
