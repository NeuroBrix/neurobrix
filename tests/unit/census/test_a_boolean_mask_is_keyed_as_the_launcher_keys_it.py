"""An attention under a boolean mask is derived at the key its launch forms: the bias in the dtype the wrapper builds.

The library turns a boolean mask into an additive bias in Q's dtype before any route runs; the derivation reads the
graph's mask, whose dtype is `bool`. Here the same call is launched under the census shadow and derived from its shapes,
for the matrix unit's flash and for the one-query kernel, at the two dtypes Q arrives in and with the mask spelled per query and one
row for all of them.

What this file does if the code were wrong: a derivation that keys the mask at its own dtype names a `bool` bias, one
that keys it at fp32 an fp32 bias under an fp16 Q - RED on every fp16 case.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PROFILE = "default-v100-16g"
FIXTURE = Path(__file__).with_name(f"{PROFILE}.yml")

CHILD = r'''
import collections, json, os, sys
from pathlib import Path
from neurobrix.triton import census
census.install()
census._bind_target(sys.argv[1], None)
import nbxtensor
from nbxtensor import DType, tuning
from nbxtensor.ops import launch_keys as LK
import derived_census as D
from neurobrix.triton.prism.runtime_widths import conservative_contract
rec, got = Path(os.environ["NBX_KEY_RECORD"]), []
b = tuning.sdpa_math_budget(0)
for H, Tq, Tk, W in ((16, 5120, 5120, 64), (16, 1, 300, 40)):
    for name in ("float16", "float32"):
        for rows in sorted({Tq, 1}):
            dt = getattr(DType, name)
            q, k = (nbxtensor.empty((1, H, n, W), dtype=name, device=0) for n in (Tq, Tk))
            mask = nbxtensor.empty((1, 1, rows, Tk), dtype="bool", device=0)
            rec.write_text(""); census._RECORDED.clear()  # each case records its own launches, whole
            nbxtensor.nn.functional.scaled_dot_product_attention(q, k, k, attn_mask=mask)
            run = sorted(l for l in set(rec.read_text().splitlines()) if not l.startswith("elementwise."))  # the mask's own conversion
            shapes = {"q": [1, H, Tq, W], "k": [1, H, Tk, W], "v": [1, H, Tk, W], "m": [1, 1, rows, Tk]}
            dts = {"q": dt, "k": dt, "v": dt, "m": DType.bool_}
            left = collections.Counter()
            op = {"op_type": "aten::scaled_dot_product_attention", "attributes": {"args": [{"type": "tensor", "tensor_id": i} for i in "qkvm"]},
                  "input_tensor_ids": list("qkvm")}
            out = D._op_launches(op["op_type"], "sdpa::0", op, list("qkvm"), shapes.get, dts.get, LK,
                                 conservative_contract("a boolean mask"), name, False, b.scores_budget_bytes or 0,
                                 b.min_chunk_rows, b.max_chunks, 1 << 30, left)
            got.append({"case": [Tq, name, rows], "run": run, "left": dict(left),
                        "derived": sorted({f"{n}::{key}" for n, key in out})})
print(json.dumps(got))
'''


@pytest.mark.cardless
@pytest.mark.needs_gpu_runtime
def test_the_derived_bias_is_the_bias_the_launcher_keys(tmp_path):
    home = tmp_path / "home" / "config" / "hardware"
    home.mkdir(parents=True)
    shutil.copyfile(FIXTURE, home / FIXTURE.name)
    path = [str(REPO / "src"), str(REPO / "tools")] + [p for p in [os.environ.get("PYTHONPATH")] if p]
    r = subprocess.run([sys.executable, "-c", CHILD, PROFILE], check=False, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "NBX_CENSUS": "1", "NBX_CENSUS_DEVICES": "4",
                            "NBX_KEY_RECORD": str(tmp_path / "keys"), "NEUROBRIX_HOME": str(tmp_path / "home"),
                            "PYTHONPATH": os.pathsep.join(path)})
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert len(got) == 6
    for c in got:
        assert c["run"] and not c["left"], c
        assert c["derived"] == c["run"], c
    kernels = {k.split("::")[0] for c in got for k in c["run"]}
    assert {"attention.flash_m8n8k4", "decode_attn_vec.split"} <= kernels, kernels
