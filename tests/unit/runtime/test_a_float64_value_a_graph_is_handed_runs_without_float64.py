"""A float64 input or stored constant on a chip that holds none: each mode of the PyTorch branch computes with it in the
dtype the chip keeps it in. Before, the sequential mode asked the chip for the graph's float64 again at the operation that
reads it, and Metal refused it."""
import base64
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

VALUES = np.array([1.5, 2.5, 3.5])


def _graph(handed):
    dtypes = {"input::x": "float64" if handed == "input" else "float32", "product": "float64", "y": "float32"}
    tensors = {t: {"shape": [3], "dtype": d} for t, d in dtypes.items()}
    tensors["input::x"].update(is_input=True, input_name="x")
    other = {"type": "scalar", "value": 2.0}
    if handed == "constant":
        tensors["param::c"] = {"shape": [3], "dtype": "float64", "is_parameter": True, "constant": True, "weight_name": "c",
                               "constant_inline": base64.b64encode(VALUES.tobytes()).decode()}
        other = {"type": "tensor", "tensor_id": "param::c"}
    ops = {}
    for uid, args, kwargs, out in (
            ("aten.mul::0", [{"type": "tensor", "tensor_id": "input::x"}, other], {}, "product"),
            ("aten._to_copy::0", [{"type": "tensor", "tensor_id": "product"}],
             {"dtype": {"type": "dtype", "value": "torch.float32"}}, "y")):
        tensors[out]["producer_op_uid"] = uid
        ops[uid] = {"op_type": uid.split("::")[0].replace(".", "::"), "attributes": {"args": args, "kwargs": kwargs},
                    "input_tensor_ids": [a["tensor_id"] for a in args if a["type"] == "tensor"],
                    "output_tensor_ids": [out], "output_dtypes": [dtypes[out]]}
    return {"format": "tensor_dag", "version": "0.1", "component_name": "transformer", "torch_dtype": "float32",
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"], "tensors": tensors, "ops": ops,
            "execution_order": list(ops)}


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the chips without float64 the engine runs on are Apple's")
@pytest.mark.parametrize("handed", ["input", "constant"])
@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_a_float64_value_is_read_in_the_dtype_the_chip_keeps(tmp_path, mode, handed):
    from neurobrix import branch_door
    branch_door.choose(mode)
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"position_table": "device"}}))
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"transformer": {}}}))
    ex = GraphExecutor(family="video", vendor="apple", arch="apple_silicon", device="mps:0", dtype="float32", mode=mode)
    ex._cache_path = str(tmp_path)
    ex._weights = {}
    ex.load_graph_from_dict(_graph(handed))
    got = next(iter(ex.run({"x": torch.tensor([1.0, 2.0, 3.0]).to("mps")}).values())).cpu()
    assert got.dtype == torch.float32
    assert got.tolist() == ([2.0, 4.0, 6.0] if handed == "input" else [1.5, 5.0, 10.5])


@pytest.mark.parametrize("holds,wanted", [(True, torch.float64), (False, torch.float32)])
def test_the_resolver_asks_what_the_chip_keeps(holds, wanted):
    from neurobrix.core.runtime.graph.execution_context import ExecutionContext
    from neurobrix.pytorch import torch_dtypes
    from neurobrix.pytorch.core.runtime.graph.tensor_resolver import TensorResolver
    ctx = ExecutionContext(dag=_graph("constant"), device="cpu", dtype=torch.float32, weights={"c": torch.ones(3)},
                           storage_dtype=lambda d: getattr(torch, torch_dtypes.storage_dtype(d, holds)))
    assert TensorResolver(ctx).resolve_normalized("param::c").dtype == wanted


@pytest.mark.parametrize("holds,wanted", [(True, torch.float64), (False, torch.float32)])
def test_the_executor_hands_each_run_the_rule_of_its_dtype_engine(tmp_path, monkeypatch, holds, wanted):
    """The same wiring without a card: the context a run reads its tensors through narrows as this chip's engine does."""
    from neurobrix.core.runtime import graph_executor as G
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"position_table": "device"}}))
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"transformer": {}}}))
    made = []
    monkeypatch.setattr(G, "ExecutionContext", lambda _of=G.ExecutionContext, **k: made.append(_of(**k)) or made[-1])
    ex = G.GraphExecutor(family="video", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="sequential")
    ex._cache_path = str(tmp_path)
    ex._weights = {}
    ex.load_graph_from_dict(_graph("constant"))
    ex._dtype_engine.device_has_fp64 = holds
    ex.run({"x": torch.tensor([1.0, 2.0, 3.0])})
    assert made and all(ctx.storage_dtype(torch.float64) == wanted for ctx in made)
    assert all(ctx.storage_dtype(torch.complex128) == (torch.complex128 if holds else torch.complex64) for ctx in made)
