"""An op the build ran in float64 (the frequencies of a rotary or sine position table) keeps the widest float each
branch holds, whatever its autocast class, its graph's dtype or the precision record: float64 on the PyTorch branch,
float32 on the Triton one. `div`, `pow` and `reciprocal` of Z-Image's, Flex.1-alpha's, PixArt's and Sana 4K's tables
were retyped by class: bf16 on bf16 hardware, fp16 under a calibrated record on the Triton branch.

What this test would do if the code were wrong: the engine's own wrappers hand the kernel a half operand (or store a
half result), the angles leave the float64 ones by 0.1 rad and more, and the width model prices another dtype."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from neurobrix.core.dtype.built_island import is_built_fp64
from neurobrix.pytorch.core.dtype.engine import DtypeEngine
from neurobrix.pytorch.prism import runtime_widths as PW
from neurobrix.triton.prism import runtime_widths as TW

F64 = {"input_dtypes": ["float64"], "output_dtypes": ["float64"]}
AXIS, THETA, POSITIONS = 48, 256.0, 512                 # Z-Image's image axis


def _op(uid, kind, ins, outs, in_dtypes, out_dtypes):
    return {"op_uid": uid, "op_type": kind, "input_tensor_ids": list(ins), "output_tensor_ids": list(outs),
            "input_dtypes": list(in_dtypes), "output_dtypes": list(out_dtypes),
            "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in ins], "kwargs": {}}}


def _table(graph):
    n = AXIS // 2
    ops = [_op("div::0", "aten::div", ["input::a"], ["e"], ["float64"], ["float64"]),
           _op("pow::0", "aten::pow", ["e"], ["p"], ["float64"], ["float64"]),
           _op("reciprocal::0", "aten::reciprocal", ["p"], ["f"], ["float64"], ["float64"]),
           _op("mul::0", "aten::mul", ["input::n", "f"], ["g"], ["float32", "float64"], ["float64"]),
           _op("div::1", "aten::div", ["input::x"], ["y"], [graph], [graph])]
    T = {"input::a": "float64", "input::n": "float32", "input::x": graph, "e": "float64", "p": "float64",
         "f": "float64", "g": "float64", "y": graph}
    return {"tensors": {t: {"shape": [POSITIONS, 1] if t == "input::n" else [n], "dtype": d} for t, d in T.items()},
            "ops": {o["op_uid"]: o for o in ops}, "execution_order": [o["op_uid"] for o in ops],
            "input_tensor_ids": ["input::a", "input::n", "input::x"], "output_tensor_ids": ["g", "y"],
            "torch_dtype": graph}


def test_the_predicate():
    assert is_built_fp64(F64) and is_built_fp64({"input_dtypes": ["float32", "torch.float64"], "output_dtypes": ["double"]})
    assert not is_built_fp64(None) and not is_built_fp64({})
    assert not is_built_fp64({"input_dtypes": ["float64"], "output_dtypes": ["float32"]})     # the cast out
    assert not is_built_fp64({"input_dtypes": ["float64"], "output_dtypes": ["bool"]})        # a comparison
    assert is_built_fp64({"input_dtypes": [], "output_dtypes": ["float64"]})                  # torch.arange(..., float64)
    assert is_built_fp64({"input_dtypes": ["int64"], "output_dtypes": ["float64"]})
    assert is_built_fp64({"input_dtypes": ["float64"], "output_dtypes": ["int64", "float64"]})
    assert not is_built_fp64({"input_dtypes": ["float64"], "output_dtypes": ["float32", "float64"]})


def _angles(run):
    a = torch.arange(0, AXIS, 2, dtype=torch.float64)
    n = torch.arange(POSITIONS, dtype=torch.float32)[:, None]
    f = run("reciprocal::0", torch.reciprocal, run("pow::0", lambda e: torch.pow(THETA, e),
                                                  run("div::0", lambda x: torch.div(x, AXIS), a)))
    return run("mul::0", torch.mul, n, f)


@pytest.mark.parametrize("graph", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("compute", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("sequential", [False, True])
def test_the_pytorch_branch_computes_the_table_as_its_creator(graph, compute, safe, sequential):
    ops = _table(graph)["ops"]
    everyone = frozenset(ops)
    for pins in (frozenset(), everyone):
        e = DtypeEngine(compute, graph_dtype=getattr(torch, graph), activations_fp16_safe=safe, narrow_op_uids=everyone,
                        fp32_op_uids=pins)

        def run(uid, func, *args):
            o = ops[uid]
            if not sequential:
                return e.compile_op(o["op_type"], func, o, uid)(*args)
            out = func(*e.amp_cast_inputs(o["op_type"], list(args), op_uid=uid, op_record=o))
            return e.amp_cast_result(o["op_type"], out, op_uid=uid, op_record=o)
        assert torch.equal(_angles(run), _angles(lambda _uid, func, *args: func(*args)))


@pytest.mark.parametrize("compute", ["bfloat16", "float16"])
@pytest.mark.parametrize("kind", ["div", "pow", "reciprocal", "mul", "mm", "cat", "sum"])
def test_the_triton_branch_wraps_it_at_the_widest_float_it_holds(compute, kind, monkeypatch):
    from nbxtensor import DType
    from neurobrix.triton.dtype import TritonDtypeEngine
    for holds, expected in ((False, "fp32"), (True, "floor")):
        e = TritonDtypeEngine(DType[compute], graph_dtype=compute, stores_fp64=holds)
        e.set_precision_contract(True, narrow_op_uids=("u",))
        e.set_store_contract(True)
        monkeypatch.setattr(e, "_wrap_fp32", lambda f: "fp32")
        monkeypatch.setattr(e, "_wrap_complex_output", lambda f: "floor")
        assert e.wrap_op(kind, lambda *a: None, op_uid="u", op_record=F64) == expected
        assert e.store_half("u", F64) is False
        half = {"input_dtypes": [compute], "output_dtypes": [compute]}
        assert e.wrap_op(kind, lambda *a: None, op_uid="u", op_record=half) not in ("fp32", "floor")
        whole = TritonDtypeEngine(DType.float32, graph_dtype=compute, stores_fp64=holds)      # nothing to protect
        assert whole.wrap_op(kind, fn := (lambda *a: None), op_uid="u", op_record=F64) is fn


@pytest.mark.parametrize("kind", ["masked_fill", "where"])
def test_a_fill_in_double_writes_its_scalar_whole(kind):
    """Its target is float32 or float64 in each branch: 1e6 is written, not a half dtype's largest value."""
    import numpy as np
    from nbxtensor import DType, Tensor
    from neurobrix.triton.dtype import TritonDtypeEngine
    seen = []
    e = TritonDtypeEngine(DType.float16, graph_dtype="float16", stores_fp64=False)
    x = Tensor.from_numpy(np.ones(2, dtype=np.float32))
    args = (x, None, 1e6) if kind == "masked_fill" else (None, x, 1e6)
    e.wrap_op(kind, lambda *a: seen.append(a), op_uid="u", op_record=F64)(*args)
    assert seen[0][2] == 1e6
    p = DtypeEngine(torch.float16, graph_dtype=torch.float16)
    t = torch.ones(2, dtype=torch.float64)
    mask = torch.tensor([True, False])
    args = (t, mask, 1e6) if kind == "masked_fill" else (mask, torch.full((2,), 1e6, dtype=torch.float64), t)
    out = p.compile_op(f"aten::{kind}", getattr(torch, kind), {**F64, "attributes": {}}, "u")(*args)
    assert out.dtype == torch.float64 and out.tolist() == [1e6, 1.0]


@pytest.mark.parametrize("graph", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("compute", ["bfloat16", "float16"])
@pytest.mark.parametrize("mod,engine,holds,expected", [
    (PW, "compiled", True, "float64"), (PW, "compiled", False, "float32"), (PW, "sequential", True, "float64"),
    (TW, "triton", False, "float32"), (TW, "triton_sequential", False, "float32"), (TW, "triton", True, "float64"),
    (TW, "compiled", True, "float64")])
def test_the_width_model_says_what_the_engines_do(graph, compute, mod, engine, holds, expected):
    dag = _table(graph)
    everyone = frozenset(dag["ops"])
    none = mod.conservative_contract("test: no contract")
    for contract in (none, dataclasses.replace(none, safe=True, narrow_op_uids=everyone),
                     dataclasses.replace(none, fp32_op_uids=everyone)):
        w = mod.runtime_widths(dag, compute, engine, has_native_bf16=compute == "bfloat16", stores_fp64=holds,
                               attention_operands="narrowest", contract=contract, tiling=None)
        assert {w.dtypes[t] for t in ("e", "p", "f", "g")} == {expected}, (contract, w.dtypes)
        assert not {u: c for u, c in w.casts.items() if u != "div::1"}, w.casts    # no operand is copied to another dtype


@pytest.mark.parametrize("mod,engine", [(PW, "compiled"), (TW, "triton"), (TW, "compiled")])
def test_a_half_operand_of_such_an_op_is_raised_and_priced(mod, engine):
    dag = _table("float16")
    dag["tensors"]["input::n"]["dtype"] = "float16"
    dag["ops"]["mul::0"]["input_dtypes"] = ["float16", "float64"]
    w = mod.runtime_widths(dag, "float16", engine, has_native_bf16=False, stores_fp64=engine != "triton",
                           attention_operands="narrowest", contract=mod.conservative_contract("t"), tiling=None)
    assert w.casts["mul::0"] == [("input::n", 4)]            # one fp32 copy


def test_the_census_reads_it_as_the_launcher_wraps_it():
    from derived_census import built_island_uids
    ops = {"d": _op("d", "aten::div", ["a"], ["b"], ["float64"], ["float64"]),
           "m": _op("m", "aten::mm", ["a"], ["b"], ["float64"], ["float64"]),
           "w": _op("w", "aten::where", ["a"], ["b"], ["float64"], ["float64"]),
           "s": _op("s", "aten::masked_fill", ["a"], ["b"], ["float64"], ["float64"]),
           "h": _op("h", "aten::div", ["a"], ["b"], ["float16"], ["float16"])}
    assert built_island_uids(ops, "float32", "bfloat16") == built_island_uids(ops, "float16", "float16") == {"d", "m", "w", "s"}
    assert built_island_uids(ops, "float16", "float32") == frozenset()
