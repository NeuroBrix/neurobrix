"""The scale of an adapter is an input of the graph of its language model (contract 2.7.3): x W + scale (x A) B. A request
without a sound runs that graph at 0.0 and gets, bit for bit, what the graph without the adapter gives; at 2.0 it does not."""
from __future__ import annotations

import os

import numpy as np
import pytest


def _graph(adapted: bool) -> dict:
    """x W, and beside it the adapter's two products times `scale` when `adapted`."""
    shapes = {"x": [1, 5, 8], "W": [8, 6], **({"A": [8, 2], "B": [2, 6], "scale": [1]} if adapted else {})}
    steps = [("matmul", ("x", "W"), [1, 5, 6])]
    if adapted:
        steps += [("matmul", ("x", "A"), [1, 5, 2]), ("matmul", (1, "B"), [1, 5, 6]), ("mul", (2, "scale"), [1, 5, 6]),
                  ("add", (0, 3), [1, 5, 6])]
    out = [f"aten.{kind}::{i}::out_0" for i, (kind, _, _) in enumerate(steps)]
    tensors, ops = {}, {}

    def tensor(tid, shape, **more):
        tensors[tid] = {"tensor_id": tid, "shape": shape, "dtype": "float32", "device": "cpu", "producer_op_uid": None,
                        "output_index": None, "consumer_op_uids": [], "is_parameter": False, "is_input": False,
                        "weight_name": None, "input_name": None, "output_name": None, **more}
    for name, shape in shapes.items():
        tensor(f"input::{name}", shape, is_input=True, input_name=name)
    for i, (kind, read, shape) in enumerate(steps):
        uid, ids = f"aten.{kind}::{i}", [out[r] if isinstance(r, int) else f"input::{r}" for r in read]
        tensor(out[i], shape, producer_op_uid=uid, output_index=0, output_name="out" if i == len(steps) - 1 else None)
        for tid in ids:
            tensors[tid]["consumer_op_uids"].append(uid)
        kw = {"alpha": 1} if kind == "add" else {}
        ops[uid] = {"op_uid": uid, "op_type": f"aten::{kind}", "input_tensor_ids": ids, "output_tensor_ids": [out[i]],
                    "attributes": {"args": [{"type": "tensor", "tensor_id": tid} for tid in ids], "kwargs": kw}}
    return {"component_name": "lm", "format": "tensor_dag", "version": "0.1", "torch_dtype": "float32",
            "input_names": list(shapes), "tensors": tensors, "ops": ops, "execution_order": list(ops),
            "input_tensor_ids": [f"input::{name}" for name in shapes], "output_tensor_ids": [out[-1]]}


ON_A_CARD = pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")


@pytest.mark.parametrize("mode", ["compiled", pytest.param("triton_sequential", marks=ON_A_CARD)])
def test_a_scale_of_zero_leaves_the_model_bit_for_bit(mode, request):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    device = "cpu" if mode == "compiled" else "cuda"
    if mode == "compiled":
        torch = pytest.importorskip("torch")
    else:
        request.getfixturevalue("declared_profile")
    draw = np.random.default_rng(3)
    given = {"x": draw.normal(size=(1, 5, 8)), "W": draw.normal(size=(8, 6)), "A": draw.normal(size=(8, 2)),
             "B": draw.normal(size=(2, 6))}

    def run(adapted, scale=None):
        executor = GraphExecutor(family="audio_llm", vendor="nvidia", arch="volta", device=device, dtype="float32", mode=mode)
        graph = _graph(adapted)
        executor.load_graph_from_dict(graph)
        executor._component_name = "lm"
        values = {**given, "scale": np.array([scale])} if adapted else given
        values = {name: values[name].astype(np.float32) for name in graph["input_names"]}
        if mode == "compiled":
            return executor.run({name: torch.from_numpy(v) for name, v in values.items()})["out"].detach().numpy()
        from nbxtensor import Tensor
        return executor.run({name: Tensor.from_numpy(v).to("cuda") for name, v in values.items()})["out"].numpy()

    alone = run(False)
    assert alone.shape == (1, 5, 6) and np.array_equal(run(True, 0.0), alone)
    wanted = given["x"] @ given["W"] + 2.0 * (given["x"] @ given["A"] @ given["B"])
    assert np.allclose(run(True, 2.0), wanted, atol=1e-5) and not np.allclose(wanted, alone, atol=1e-2)
