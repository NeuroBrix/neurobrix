"""The census tools execute the Prism twin of the branch their jobs run: the derivation runs Triton modes only
(tools/derived_census.py MODE_FLAGS, tools/certified_census.py MODES), so its own processes read the hardware profile,
the memory ladder, the runtime widths and the sliced stretches from `neurobrix.triton.prism`.

Why: the input record (tools/census_inputs.py) names every unit of code the derivation EXECUTED. With the tools
importing `neurobrix.pytorch.prism`, each model derived again wrote the PyTorch side's units into its record (four
models of each table at 61104a6e7, 120 units each): a change to the Triton twin the plans really ran would not mark
those models moved, and a PyTorch-only change would.

What it would do if the claim were wrong: a fresh interpreter recording the tools' profile calls lists a
`repo:src/neurobrix/pytorch/` unit, red; an import of `neurobrix.pytorch` left in either tool is named, red."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TOOLS = ("tools/derived_census.py", "tools/certified_census.py")
PROFILE = "c4140-4xv100-16GB-nvlink"          # a committed profile (src/neurobrix/config/hardware/)

_RECORD = f"""
import json, sys
import census_inputs as CI
CI.install()
import certified_census as CC
import derived_census as DC
from neurobrix.triton.prism.loader import load_profile
CC.census_memory_class({PROFILE!r}); CC.rungs_for({PROFILE!r}); CC._device_count({PROFILE!r})
units, _ = CI.units_and_files(CI.take())
print(json.dumps(sorted(units)))
"""


def test_a_recorded_profile_call_names_only_the_triton_twin(tmp_path):
    # the tools' import reads workshop roles (tools/atelier.py) at module level: each pinned to a directory of this test,
    # never created, so the child needs no workshop configuration (as tests/unit/workshop_configuration.py does in-process);
    # the parent's PYTHONPATH follows, so the child finds the library where this process found it
    roles = ("campaigns", "cache", "engine_home", "triton_cache", "triton_msl_cache", "communication", "hf_snapshots",
             "tmp", "registres", "models")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", **{f"NBX_ATELIER_{r.upper()}": str(tmp_path / r) for r in roles},
               PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO / "tools"),
                                           *filter(None, [os.environ.get("PYTHONPATH")])]))
    out = subprocess.run([sys.executable, "-c", _RECORD], cwd=REPO, env=env, capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    units = json.loads(out.stdout.strip().splitlines()[-1])
    assert any(u.startswith("repo:src/neurobrix/triton/prism/loader.py::") for u in units), "the profile was not read"
    other = [u for u in units if u.startswith("repo:src/neurobrix/pytorch/")]
    assert not other, (len(other), other[:5])


def test_no_census_tool_imports_the_pytorch_twin():
    found = []
    for rel in TOOLS:
        for node in ast.walk(ast.parse((REPO / rel).read_text(encoding="utf-8"))):
            names = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                     else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            found += [f"{rel}:{node.lineno} {n}" for n in names if n.startswith("neurobrix.pytorch")]
    assert not found, found
