"""A component whose ops all fit the card, but which carries a large residual add, plans.

`PrismSolver._compute_memory` prices a component twice when its first pass finds an op that outgrows
the card: the second pass hands the profiler the convs it runs in bands (`conv_tiles`). When no op
outgrows the card it still re-prices the component with its in-place residual adds - and handed the
profiler a `conv_tiles` that only the overflow branch assigned. Z-Image-Turbo's VAE at 1536x1536 on
a 32 GB V100 is that case (no op over the card, large merge adds): its plan was refused with
`activation profiling failed for component 'vae' (UnboundLocalError: ... 'conv_tiles' ...)`, in
both engine branches. No op outgrows the card there, so no conv runs in bands: `conv_tiles` is empty.

SEEN RED on main a75eb5577: both parametrizations refused with PlanNotComputable (UnboundLocalError
on `conv_tiles`).

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. python -m pytest -q \
     tests/unit/prism/test_a_vae_plans_at_every_supported_size.py
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from neurobrix import branch_door
from neurobrix.nbx import NBXContainer
from tests.unit.prism._graph import as_graph
from tests.unit.prism._pinned_machine import (
    V100_32GB,
    pin_dedicated_card,
    pin_host,
    pin_no_calibration,
    profile,
)

SHAPE = [1, 128, 4096, 4096]   # 4 GiB per tensor in float16: an in-place add candidate, no op over 32 GB


def _make_vae_with_a_large_add(root: Path) -> Path:
    """A minimal extracted v0.2 image container: one `vae` whose two activations meet at a residual add."""
    cdir = root / "Synth-Residual-VAE"
    comp = cdir / "components" / "vae"
    (comp / "weights").mkdir(parents=True)
    (cdir / "runtime").mkdir(parents=True)
    (cdir / "manifest.json").write_text(json.dumps({
        "nbx_container_version": "0.2",
        "model_name": "Synth-Residual-VAE",
        "family": "image",
        "dtype": "float16",
        "components": {"vae": {"type": "neural", "backbone": "vae", "blocks": 0, "globals": 1}},
    }))
    (cdir / "topology.json").write_text(json.dumps({
        "flow": {"type": "iterative_process", "pre_loop": [], "loop": {"components": []}, "post_loop": ["vae"]},
    }))
    (cdir / "runtime" / "variables.json").write_text("{}")
    (cdir / "runtime" / "defaults.json").write_text("{}")

    t = {"shape": SHAPE, "dtype": "float16"}

    def op(uid, op_type, ins, outs):
        attrs = {"args": [], "kwargs": {"alpha": 1}} if op_type == "aten::add" else {"args": [], "kwargs": {}}
        return {"op_uid": uid, "op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": outs,
                "input_shapes": [SHAPE] * len(ins), "output_shapes": [SHAPE], "attributes": attrs}
    dag = as_graph({
        "tensors": {k: dict(t) for k in ("x", "a", "b", "out")},
        "ops": {
            "aten.relu::0": op("aten.relu::0", "aten::relu", ["x"], ["a"]),
            "aten.neg::0": op("aten.neg::0", "aten::neg", ["x"], ["b"]),
            "aten.add::0": op("aten.add::0", "aten::add", ["a", "b"], ["out"]),
        },
        "execution_order": ["aten.relu::0", "aten.neg::0", "aten.add::0"],
        "input_tensor_ids": ["x"],
        "output_tensor_ids": ["out"],
    })
    (comp / "graph.json").write_text(json.dumps(dag))
    (comp / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "float16"}}))
    (comp / "runtime.json").write_text("{}")
    (comp / "neurotax_map.json").write_text("{}")
    (comp / "weights_index.json").write_text(json.dumps({"tensors": {}}))
    return cdir


@pytest.mark.parametrize("branch, mode", [("pytorch", "compiled"), ("triton", "triton")])
def test_a_component_with_no_overflowing_op_and_a_large_add_plans(branch, mode, monkeypatch, tmp_path):
    pin_dedicated_card(monkeypatch, 32501, 306, "v100-32gb card")
    pin_host(monkeypatch, 257530, 200000, "dell host")
    pin_no_calibration(monkeypatch)
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])   # the branch's process reads its vendor files on its side
    PrismSolver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver
    InputConfig = importlib.import_module(f"neurobrix.{branch}.prism.profiler").InputConfig

    solver = PrismSolver()
    assert solver._identify_inplace_add_candidates_static(
        json.loads((_make_vae_with_a_large_add(tmp_path) / "components/vae/graph.json").read_text())), \
        "the fixture must carry an in-place add candidate, or it does not reach the path under test"
    container = NBXContainer.load(str(tmp_path / "Synth-Residual-VAE"))
    plan = solver.solve_smart(container, profile(V100_32GB), InputConfig(batch_size=1, height=1536, width=1536),
                              mode=mode)
    vae = plan.component_memory["vae"]
    assert vae.activation_profiled is True
    assert getattr(solver, "_conv_tiles", {}).get("vae") == {}, "no op outgrows the card: no conv runs in bands"
