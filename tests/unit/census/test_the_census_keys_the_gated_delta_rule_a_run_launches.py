"""The census applies the gated delta rule fusion the executor applies at load, and keys the fused op as the library
launches it.

`GraphExecutor.__init__` fuses each unrolled `chunk_gated_delta_rule` into one `custom::gated_delta_rule` op
(`run_moe_and_gdr_fusion`, every mode), which runs `nbxtensor.nn.functional.gated_delta_rule`: the serial scan or the
chunked passes, autotuned. A census walking the graph before that fusion keyed the unrolled ops and never the op's
own kernels, so a model using the rule met its first run's sweeps.

What this test would do if the code were wrong: a census whose runtime graph skips the fusion keeps the unrolled op
(first cell); a census that does not key the fused op answers None (second cell); a call in no census cell of the
library derived anyway instead of named (third cell).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

import derived_census as D

MODEL, COMP = "synthetic-gdr", "model"


def _gdr_op(B=1, L=1, Hk=2, Hv=4, dk=8, dv=8):
    t = {"q": [B, L, Hk, dk], "k": [B, L, Hk, dk], "v": [B, L, Hv, dv], "g": [B, L, Hv], "beta": [B, L, Hv]}
    return {"op_type": "custom::gated_delta_rule", "input_tensor_ids": list(t), "output_tensor_ids": ["out"],
            "attributes": {}}, t


def test_the_runtime_graph_carries_the_fused_rule_the_executor_runs(tmp_path, monkeypatch):
    from neurobrix.core.runtime.graph import gated_delta_rule_fusion as F
    root = tmp_path / MODEL
    (root / "components" / COMP).mkdir(parents=True)
    g = {"tensors": {"input::x": {"shape": [1, 4], "dtype": "float32"}}, "ops": {}, "execution_order": [],
         "input_tensor_ids": ["input::x"], "output_tensor_ids": ["input::x"], "component_name": COMP}
    (root / "components" / COMP / "graph.json").write_text(json.dumps(g))
    (root / "manifest.json").write_text(json.dumps({"family": "llm"}))
    monkeypatch.setattr(D, "CACHE", tmp_path)
    monkeypatch.setattr(D, "_RUNTIME_GRAPHS", {})

    def fuse(dag):
        dag["ops"]["custom.gated_delta_rule::0"] = {"op_type": "custom::gated_delta_rule"}
        return dag
    monkeypatch.setattr(F, "detect_and_fuse_gated_delta_rule", fuse)
    ops = D.runtime_graph(MODEL, COMP)["ops"]
    assert [o["op_type"] for o in ops.values()] == ["custom::gated_delta_rule"], "the census skipped the fusion"


def test_the_fused_rule_is_keyed_as_the_library_launches_it():
    from nbxtensor import DType
    from nbxtensor.ops import launch_keys as LK
    o, shapes = _gdr_op()
    dts = {"q": DType.bfloat16, "k": DType.bfloat16, "v": DType.bfloat16, "g": DType.float32, "beta": DType.bfloat16}
    got = D._op_launches(o["op_type"], "custom.gated_delta_rule::0", o, o["input_tensor_ids"], shapes.__getitem__,
                         dts.__getitem__, LK, SimpleNamespace(safe=False), "bfloat16", True, 0, 0, 0, 0, Counter())
    assert got and got == LK.gated_delta_rule_op_launches(1, 1, 2, 4, 8, 8, *(dts[n] for n in o["input_tensor_ids"]))


def test_a_call_in_no_census_cell_is_named_not_keyed():
    from nbxtensor import DType
    from nbxtensor.ops import launch_keys as LK
    o, shapes = _gdr_op(L=64, Hk=3, Hv=3, dk=24, dv=24)
    unhandled = Counter()
    got = D._op_launches(o["op_type"], "custom.gated_delta_rule::0", o, o["input_tensor_ids"], shapes.__getitem__,
                         lambda t: DType.float32 if t == "g" else DType.bfloat16, LK, SimpleNamespace(safe=False),
                         "bfloat16", True, 0, 0, 0, 0, unhandled)
    assert got == [] and any("no census cell" in w for w in unhandled), unhandled


def test_an_island_casts_nothing_the_rule_reads():
    """The rule manages its own dtypes and the sequences call it unwrapped: an fp32 contract island over its uid
    (`dt` widening every half operand) leaves its key at the dtypes the operands arrive in (`loaded_dt`)."""
    from nbxtensor import DType
    from nbxtensor.ops import launch_keys as LK
    o, shapes = _gdr_op()
    arrived = {"q": DType.float16, "k": DType.float16, "v": DType.float16, "g": DType.float32, "beta": DType.float16}
    island = lambda t: DType.float32
    got = D._op_launches(o["op_type"], "custom.gated_delta_rule::0", o, o["input_tensor_ids"], shapes.__getitem__,
                         island, LK, SimpleNamespace(safe=False), "float16", True, 0, 0, 0, 0, Counter(),
                         loaded_dt=arrived.__getitem__)
    assert got == LK.gated_delta_rule_op_launches(1, 1, 2, 4, 8, 8, *(arrived[n] for n in o["input_tensor_ids"]))
