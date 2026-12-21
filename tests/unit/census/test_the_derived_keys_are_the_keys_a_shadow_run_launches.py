"""Every key a Triton run of a fused model launches is a key the census derives for it, at the op that launches it.

The acceptance of the census against the run itself: TinyLlama (RMSNorm, SwiGLU, RoPE - every fusion of the
sequence but adaLN and GeGLU fires on it) run as a census SHADOW (`certified_census.shadow`: the engine's own entry
point, its sequence compiled with every graph rewrite, no device, every autotuned key recorded with the op that
formed it), then derived (`derived_census.derive_keys`) for the same request, profile and mode. On the loaded graph
the derivation missed the fused norm's three keys (prefill, decode, the first decode layer's mixed widths), the GEMVs
reading the norm's narrower output and the prefill attention at the cache's dtype (the KV interceptor aligns Q, K and
V to it): 9 of the run's 24 keys on the V100 class.

The element-wise class rows are compared as keys only: the census attributes each class to the op holding the
component's largest tensor, the shadow to the first op that launched it.

What this test would do if the code were wrong: a derivation walking the graph as loaded misses the fused norm's
keys - red; a prefill attention keyed at the graph's fp32 widths - red; a fused norm keyed with its output at the
widest operand - red on the first decode layer's pair.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
MODEL = "TinyLlama-1.1B-Chat-v1.0"
PROFILE = "default-v100-16g"
FIXTURE = Path(__file__).with_name(f"{PROFILE}.yml")

_CHILD = """
import json, sys
from pathlib import Path
sys.path.insert(0, {tools!r}); sys.path.insert(0, {src!r})
import certified_census as CC
import derived_census as D
from container_request import derived_request
from neurobrix import branch_door
branch_door.choose("triton")
model, hw, logs = {model!r}, {hw!r}, Path({logs!r})
req = CC.census_requests(model, CC._family(model), [], None)[0]
run = CC.shadow(model, req, "triton", hw, CC._device_count(hw), 1200, logs)
assert run["rc"] == 0, run["error"]
derived, _plan, _p, unhandled = D.derive_keys(model, hw, "triton", None, derived_request(model))
walked = D.walked_pairs(logs, model, "triton", None)
keys = {{(q, k) for _u, q, k in derived}}
from nbxtensor.ops.launch_keys import ELEMENTWISE as ew
print(json.dumps({{"walked": len({{(q, k) for _u, q, k in walked}}),
                  "missed_keys": sorted({{f"{{q}}::{{k}}" for _u, q, k in walked if (q, k) not in keys}}),
                  "missed_pairs": sorted({{f"{{u}} {{q}}::{{k}}" for u, q, k in walked
                                          if u is not None and q != ew and (u, q, k) not in derived}}),
                  "unhandled": dict(unhandled)}}))
"""


def test_the_shadow_runs_keys_are_derived_at_their_ops(workshop_configuration, tmp_path):
    from neurobrix.core.paths import cache_dir
    root = cache_dir(create=False) / MODEL
    if not (root / "topology.json").exists():
        pytest.skip(f"needs {MODEL}'s container at {root} (`neurobrix import {MODEL}`, or NEUROBRIX_CACHE naming a "
                    f"catalogue that holds it): absent here")
    home = tmp_path / "home"
    (home / "config" / "hardware").mkdir(parents=True)
    shutil.copyfile(FIXTURE, home / "config" / "hardware" / FIXTURE.name)
    code = _CHILD.format(tools=str(REPO / "tools"), src=str(REPO / "src"), model=MODEL, hw=PROFILE,
                         logs=str(tmp_path))
    r = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=1800,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "NEUROBRIX_HOME": str(home),
                            "NEUROBRIX_CACHE": str(root.parent),
                            "PYTHONPATH": os.pathsep.join(
                                [str(REPO / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p])})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["walked"] > 0
    assert not got["unhandled"], got["unhandled"]
    assert got["missed_keys"] == [], got["missed_keys"]
    assert got["missed_pairs"] == [], got["missed_pairs"][:20]
