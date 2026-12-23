"""A graph input built WIDER than the graph's own parameters enters at its built width; one at their width enters at the compute dtype.
(The first form of the rule measured against the compute dtype and made orpheus-3b, built float32 throughout and run at fp16,
feed a float32 input to its fp16 lm_head: gate red 2026-10-18 15:02. A graph without a floating parameter is measured
against the compute dtype.)

Both engines cast every runtime input through one sentence of the DtypeEngine
(`TritonDtypeEngine._target_dtype_for_input`; `tensor_resolver.get_input_dtype` + `DtypeEngine.storage_dtype` on the ATen
branch), and Prism prices the seed with the same sentence (`runtime_widths`). The sentence used to be "a floating input →
the compute dtype": a float64 timestep fed to a bf16 component on Metal entered as bf16, which holds integers exactly only
to 256 - 777 became 776, the sinusoidal embedding was another timestep's, and Allegro rendered its halo (the Mac's
block-0 comparison of 2026-10-18). fp16 holds integers to 2048, so the V100 never showed it. The two CFG engines also
cast the timestep to the state's dtype before the executor; they now hand it in the scheduler's dtype.

What these tests would do if the code were wrong: the rule tests read fp16 for an fp32 input (red); the executed door
feeds 2049.0 and 4097.0 in float32 to an fp16 component - exact in fp32, rounded to 2048 and 4096 by an fp16 entry - and
reads them back negated (red at 2048).
"""
from __future__ import annotations

import pytest
import torch

from neurobrix.pytorch.prism.runtime_widths import conservative_contract, runtime_dtypes as _pt_dtypes
from neurobrix.triton.prism.runtime_widths import runtime_dtypes as _tr_dtypes


def runtime_dtypes(dag, c, engine, *a, **kw):
    return (_tr_dtypes if engine in ("triton", "triton_sequential") else _pt_dtypes)(dag, c, engine, *a, **kw)

NONE = conservative_contract("test: no contract")


def _meta(dtype, params=None, shape=(2, 8)):
    """The input `t` (a value per position, unless `shape` says one per row) and, when given, the graph's parameters built at `params`: the width the input is measured
    against (core/dtype/entry_width); without parameters the compute dtype is the measure."""
    meta = {"input::t": {"dtype": dtype, "shape": list(shape), "is_input": True, "input_name": "t"}}
    if params:
        meta["param::w"] = {"dtype": params, "shape": [2, 2], "is_parameter": True}
    return meta


@pytest.mark.parametrize("built,params,compute,shape,wide", [(*c[:3], (2, 8), c[3]) for c in [
    ("float32", "bfloat16", "bfloat16", True),    # Allegro's timestep: wider than the bf16 weights
    ("float32", "float32", "float16", False),     # orpheus: built float32 throughout, run at fp16 - the model's width
    ("float64", "float32", "float16", True),      # wider than fp32 weights
    ("float16", "float32", "float16", False),
]] + [
    ("float32", "float32", "float16", (2,), True),      # PixArt's, Sana's step: 987.3 entered fp16 as 987.5
    ("float32", "float32", "bfloat16", (), True),
    ("float32", "float32", "float32", (2,), False),
    ("float16", "float32", "float16", (2,), False),
    ("float32", "bfloat16", "bfloat16", (2,), True),
])
def test_wider_means_wider_than_the_graph_s_own_parameters(built, params, compute, shape, wide):
    from neurobrix.core.dtype.entry_width import enters_at_built_width, built_parameter_width
    from nbxtensor.dtype.itemsize import itemsize
    meta = _meta(built, params, shape)
    from neurobrix.pytorch.torch_dtypes import itemsize as torch_itemsize
    for reader in (itemsize, torch_itemsize):      # each branch hands in its own width reader: one answer
        assert built_parameter_width(meta, reader) == reader(params)
        assert enters_at_built_width(reader(built), reader(compute), meta, reader, meta["input::t"]) is wide
    # the compiled resolver hands the built dtype (the executor stores it through the DtypeEngine); the Triton
    # engine hands the dtype as its branch stores it (no fp64 here)
    from neurobrix.core.runtime.graph.execution_context import ExecutionContext
    from neurobrix.pytorch.core.runtime.graph.tensor_resolver import TensorResolver
    ctx = ExecutionContext(dag={"tensors": meta}, device="cpu", dtype=getattr(torch, compute))
    assert TensorResolver(ctx).get_input_dtype("t") == getattr(torch, built if wide else compute)
    pytest.importorskip("triton")
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine
    eng = TritonDtypeEngine(DType[compute], has_native_bf16=True, graph_dtype=compute, stores_fp64=False)
    stored = {"float64": "float32"}.get(built, built)
    assert eng._target_dtype_for_input("input::t", meta) == DType[stored if wide else compute]


@pytest.mark.parametrize("shape,expected", [((2, 8), "float16"), ((2,), "float32")])
@pytest.mark.parametrize("engine", ["compiled", "triton"])
def test_prism_prices_the_orpheus_input_at_the_compute_dtype(engine, shape, expected):
    """A model built float32 throughout and run at fp16: its input seed is fp16, as its weights are; a step, one
    number per row, stays float32."""
    meta = _meta("float32", "float32", shape)
    dag = {"tensors": {**meta, "o": {"dtype": "float32", "shape": [2]}},
           "ops": {"neg::0": {"op_type": "aten::neg", "input_tensor_ids": ["input::t"], "output_tensor_ids": ["o"],
                              "attributes": {"args": [{"type": "tensor", "tensor_id": "input::t"}]}}},
           "execution_order": ["neg::0"], "input_tensor_ids": ["input::t"], "output_tensor_ids": ["o"], "torch_dtype": "float32"}
    got = runtime_dtypes(dag, "float16", engine, attention_operands="narrowest", has_native_bf16=False, contract=NONE,
                         stores_fp64=False)
    assert got["input::t"] == expected


@pytest.mark.parametrize("built,compute,stores_fp64,expected", [
    ("float32", "float16", False, "float32"),       # wider: enters at its width
    ("float64", "float16", False, "float32"),       # wider, the branch holds no fp64: its storage form
    ("float64", "float16", True, "float64"),
    ("float16", "bfloat16", False, "bfloat16"),     # at the compute width: the compute dtype (as before)
    ("float16", "float16", False, "float16"),
    ("int64", "float16", False, "int64"),           # non-floating: the graph's own
])
def test_the_triton_engine_s_entry_rule(built, compute, stores_fp64, expected):
    pytest.importorskip("triton")
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine
    eng = TritonDtypeEngine(DType[compute], has_native_bf16=True, graph_dtype=compute, stores_fp64=stores_fp64)
    assert eng._target_dtype_for_input("input::t", _meta(built)) == DType[expected]


@pytest.mark.parametrize("built,compute,expected", [
    ("float32", torch.float16, torch.float32), ("float64", torch.float16, torch.float64),
    ("float16", torch.bfloat16, torch.bfloat16), ("float16", torch.float16, torch.float16),
    ("int64", torch.float16, torch.int64),
])
def test_the_compiled_resolver_s_entry_rule(built, compute, expected):
    from neurobrix.core.runtime.graph.execution_context import ExecutionContext
    from neurobrix.pytorch.core.runtime.graph.tensor_resolver import TensorResolver
    ctx = ExecutionContext(dag={"tensors": _meta(built)}, device="cpu", dtype=compute)
    assert TensorResolver(ctx).get_input_dtype("t") == expected


@pytest.mark.parametrize("engine", ["compiled", "sequential", "triton", "triton_sequential"])
@pytest.mark.parametrize("built,stores_fp64,expected", [
    ("float32", False, "float32"), ("float64", False, "float32"), ("float64", True, "float64"), ("float16", False, "float16")])
def test_prism_prices_the_seed_by_the_same_rule(engine, built, stores_fp64, expected):
    dag = {"tensors": {**_meta(built), "o": {"dtype": built, "shape": [2]}},
           "ops": {"neg::0": {"op_type": "aten::neg", "input_tensor_ids": ["input::t"], "output_tensor_ids": ["o"],
                              "attributes": {"args": [{"type": "tensor", "tensor_id": "input::t"}]}}},
           "execution_order": ["neg::0"], "input_tensor_ids": ["input::t"], "output_tensor_ids": ["o"], "torch_dtype": "float16"}
    got = runtime_dtypes(dag, "float16", engine, attention_operands="narrowest", has_native_bf16=False, contract=NONE,
                         stores_fp64=stores_fp64)
    assert got["input::t"] == expected


# --- the executed door -------------------------------------------------------------------------------------------
def _tensor(tid, **extra):
    base = {"tensor_id": tid, "shape": [2], "dtype": "float32", "device": "cpu", "producer_op_uid": None,
            "output_index": None, "consumer_op_uids": [], "is_parameter": False, "is_input": False,
            "weight_name": None, "input_name": None, "output_name": None}
    base.update(extra)
    return base


def _graph():
    """neg(t): an fp32 input [2] into an fp16 component; `neg` is in no precision class, so it runs at its operand's width."""
    tensors = {"input::t": _tensor("input::t", is_input=True, input_name="t", consumer_op_uids=["aten.neg::0"]),
               "aten.neg::0::out_0": _tensor("aten.neg::0::out_0", producer_op_uid="aten.neg::0", output_index=0,
                                             output_name="out")}
    ops = {"aten.neg::0": {"op_uid": "aten.neg::0", "op_type": "aten::neg", "input_tensor_ids": ["input::t"],
                           "output_tensor_ids": ["aten.neg::0::out_0"],
                           "attributes": {"args": [{"type": "tensor", "tensor_id": "input::t"}], "kwargs": {}}}}
    return {"component_name": "transformer", "format": "tensor_dag", "version": "0.1", "torch_dtype": "float16",
            "input_names": ["t"], "tensors": tensors, "ops": ops, "execution_order": ["aten.neg::0"],
            "input_tensor_ids": ["input::t"], "output_tensor_ids": ["aten.neg::0::out_0"]}


def _cuda() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# On the host the engines place fp16 components in fp32, so a CPU run cannot narrow the input and the door would be
# green whatever the rule: it runs on a card only (seen red on 738bfb137: -2048, -4096 in every CUDA mode).
MODES = [("compiled", "cuda"), ("triton", "cuda"), ("triton_sequential", "cuda")]


@pytest.mark.skipif(not _cuda(), reason="the entry narrowing happens on a card: the host places fp16 components in fp32")
@pytest.mark.parametrize("mode,device", MODES)
def test_an_fp32_input_value_survives_the_entry_of_an_fp16_component(mode, device, declared_profile):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    ex = GraphExecutor(family="video", vendor="nvidia", arch="volta", device=device, dtype="float16", mode=mode)
    ex.load_graph_from_dict(_graph())
    ex._component_name = "transformer"
    x = torch.tensor([2049.0, 4097.0], dtype=torch.float32)      # exact in fp32, 2048 / 4096 in fp16
    if mode.startswith("triton"):
        from nbxtensor import Tensor
        t = Tensor.from_numpy(x.numpy())
    else:
        t = x.to(device)
    out = ex.run({"t": t})["out"]
    got = torch.from_numpy(out.numpy()).float() if mode.startswith("triton") else out.detach().float().cpu()
    assert got.tolist() == [-2049.0, -4097.0], f"{mode}/{device}: the input was narrowed at entry: {got.tolist()}"
