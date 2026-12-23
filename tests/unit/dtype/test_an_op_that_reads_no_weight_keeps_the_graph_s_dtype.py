"""The creator's tables (a step's sinusoid, T5's position buckets, a sound's lengths) read no weight, no image and no
cached state: their ops stay in the dtype the graph states, in both branches and in the width model, whatever the
compute dtype and whether or not a precision record exists.

What this test would do if the code were wrong: the exponent of the step's sinusoid is divided in bf16 (angles off by
1 rad on Sana, Wan and PixArt), the engine's wrapper hands back a half result, and Prism prices another dtype than the
engine stores."""
from __future__ import annotations

import pytest
import torch

from neurobrix.core.dtype import calibration as cal
from neurobrix.core.dtype.op_classes import autocast_class
from neurobrix.core.dtype.weight_free import one_number_a_row, weight_free_op_uids
from neurobrix.core.runtime import precision_contract as pc
from neurobrix.pytorch.core.dtype.engine import DtypeEngine
from neurobrix.pytorch.prism import runtime_widths as PW
from neurobrix.triton.prism import runtime_widths as TW


BYTES = {"constant": True, "constant_inline": ""}


def _dag(tensors, ops, graph="float32"):
    """tensors: {tid: (dtype, shape, extra)}; ops: [(uid, type, inputs, output)]."""
    T = {t: {"dtype": d, "shape": list(s), **x} for t, (d, s, x) in tensors.items()}
    return {"tensors": T, "execution_order": [u for u, *_ in ops], "torch_dtype": graph,
            "input_tensor_ids": [t for t in T if t.startswith("input::")], "output_tensor_ids": [ops[-1][3]],
            "ops": {u: {"op_uid": u, "op_type": k, "input_tensor_ids": list(i), "output_tensor_ids": [o],
                        "input_dtypes": [T[t]["dtype"] for t in i], "output_dtypes": [T[o]["dtype"]],
                        "attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in i], "kwargs": {}}}
                    for u, k, i, o in ops}}


def _step(graph="float32"):
    """A step's sinusoid and its first projection, beside a layer of the image."""
    f, n = "float32", (8,)
    return _dag({"input::t": (f, (2,), {"is_input": True}), "input::x": (graph, (2, 8), {"is_input": True}),
                 "param::w": (graph, (8, 8), {"is_parameter": True}), "half": (f, (), BYTES),
                 "r": (f, n, {}), "e": (f, n, {}), "g": (f, n, {}), "a": (f, (2, 8), {}), "s": (f, (2, 8), {}),
                 "p": (graph, (2, 8), {}), "y": (graph, (2, 8), {}), "z": (graph, (2, 8), {}), "b": (f, n, {}),
                 "v": (graph, n, {})},
                [("arange", "aten::arange", [], "r"), ("div", "aten::div", ["r", "half"], "e"),
                 ("exp", "aten::exp", ["e"], "g"), ("mul", "aten::mul", ["input::t", "g"], "a"),
                 ("sin", "aten::sin", ["a"], "s"), ("mm", "aten::mm", ["s", "param::w"], "p"),
                 ("table", "aten::exp", ["e"], "b"), ("project", "aten::mv", ["param::w", "b"], "v"),
                 ("div_x", "aten::div", ["input::x", "half"], "y"), ("pow", "aten::pow", ["y"], "z")], graph)


TABLE = {"div", "exp", "table"}              # `arange`, `mul`, `sin` belong to no retyped class: they keep what they read


def test_the_table_is_found_and_the_layer_is_not():
    assert "div" in autocast_class("lower") and "exp" in autocast_class("float32")
    found = weight_free_op_uids(_step())
    assert TABLE <= found and not found & {"mm", "div_x", "pow"}
    assert found - TABLE <= {"sin"} and ("sin" in found) == ("sin" in autocast_class("float32") | autocast_class("lower"))
    assert weight_free_op_uids(None) == weight_free_op_uids({}) == frozenset()


@pytest.mark.parametrize("source,free", [
    (("int64", (2, 8), {"is_input": True}), True),            # token positions
    (("bool", (2, 8), {"is_input": True}), True),
    (("float32", (2,), {"is_input": True}), True),            # one number per row
    (("float32", (), {"is_input": True}), True),
    (("float32", (2, 8), {"is_input": True}), False),         # an image
    (("complex64", (2, 8), {"is_input": True}), False),
    (("float32", (8,), {"is_parameter": True}), False),       # a weight, whatever its rank
    (("float32", (4, 8), {"constant": True, "constant_key": "k"}), True),
    (("float32", (4, 8), {"constant": True}), False),         # its bytes are in the shards: a weight
    (("float32", (4, 8), {"constant": True, "constant_key": "k", "is_computable": True}), False),
    ((None, (2, 8), {"is_input": True}), False),              # an input of no stated dtype
    (("int64", (2, 8), {}), False),                           # a piece's seam: nothing in the graph explains it
])
@pytest.mark.parametrize("built", ["float32", "float64", "bfloat16", "float16", "int64"])
def test_what_a_table_may_read(source, free, built):
    dag = _dag({"src": source, "o": (built, (2, 8), {})}, [("div", "aten::div", ["src"], "o")])
    assert weight_free_op_uids(dag) == ({"div"} if free and built in ("float32", "float64") else frozenset())
    dag["input_tensor_ids"] = ["src"] if source[2].get("is_input") else []
    dag["tensors"]["src"].pop("is_input", None)               # an input named by the graph's list alone
    assert bool(weight_free_op_uids(dag)) is (free and built in ("float32", "float64"))


@pytest.mark.parametrize("made,free", [("ones_like", True), ("zeros_like", True), ("new_ones", True), ("full_like", True),
                                       ("randn_like", False), ("rand", False), ("neg", False)])
def test_a_creation_reads_a_shape_and_a_draw_is_data(made, free):
    """PixArt's grid is the running count of `ones_like(image)`: it reads no pixel."""
    f = "float32"
    dag = _dag({"input::x": (f, (2, 8), {"is_input": True}), "m": (f, (2, 8), {}), "o": (f, (2, 8), {})},
               [("make", f"aten::{made}", [] if made == "rand" else ["input::x"], "m"), ("div", "aten::div", ["m"], "o")])
    assert weight_free_op_uids(dag) == ({"div"} if free else frozenset())


def test_one_number_a_row():
    assert one_number_a_row({"shape": []}) and one_number_a_row({"shape": [4]})
    assert not one_number_a_row({"shape": [4, 1]}) and not one_number_a_row({})


def _pins(branch, c, dag, monkeypatch, record=None):
    monkeypatch.setattr(pc, "load_calibration", lambda *_a, **_k: record)
    k = branch.plan_time_contract(None, "denoiser", dag, c)
    return k.safe, k.fp32_op_uids, k.narrow_op_uids


@pytest.mark.parametrize("branch", [PW, TW], ids=["pytorch", "triton"])
@pytest.mark.parametrize("env", [None, "0", "1"])
@pytest.mark.parametrize("prefer", [None, {}, {"card": "conservative"}])
def test_the_plan_and_the_run_keep_it_in_every_case(branch, env, prefer, monkeypatch):
    """bf16, conservative fp16, the forced switch, a record that applies and one that prefers the conservative path."""
    dag = _step()
    monkeypatch.setattr(cal, "hardware_arch_key", lambda: "card")
    monkeypatch.delenv(pc.FLAG_ENV, raising=False)
    if env is not None:
        monkeypatch.setenv(pc.FLAG_ENV, env)
    record = None
    if prefer is not None:
        record = cal.CalibrationRecord(model_name="m", component="denoiser", max_abs={u: 1.0 for u in dag["ops"]}, passes=1,
                                       graph_signature=cal.graph_signature(dag), prefer=prefer)
    pins = cal.fp32_contract_op_uids(dag)
    assert TABLE <= pins and "table" in pc.narrowable_op_uids(dag)          # only a projection reads it: kept all the same
    for c in ("float16", "bfloat16", "float32"):
        plan = _pins(branch, c, dag, monkeypatch, record)
        assert plan == pc.resolve(None, "denoiser", dag, compute_dtype=c)
        assert plan[1] == (frozenset() if c == "float32" else pins) and not plan[2] & pins


def _exponent(run):
    r = torch.arange(128, dtype=torch.float32)
    return run("exp", torch.exp, -9.21034 * run("div", torch.div, r, torch.tensor(128.0)))


@pytest.mark.parametrize("compute", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("graph", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("sequential", [False, True])
def test_the_pytorch_branch_divides_the_exponent_as_its_creator(compute, graph, sequential, monkeypatch):
    dag = _step(graph)
    monkeypatch.setattr(pc, "load_calibration", lambda *_a, **_k: None)
    safe, pins, narrow = pc.resolve(None, "denoiser", dag, compute_dtype=str(compute))
    e = DtypeEngine(compute, graph_dtype=getattr(torch, graph), activations_fp16_safe=safe, narrow_op_uids=narrow,
                    fp32_op_uids=pins)

    def run(uid, func, *args):
        o = dag["ops"][uid]
        if not sequential:
            return e.compile_op(o["op_type"], func, o, uid)(*args)
        return e.amp_cast_result(o["op_type"], func(*e.amp_cast_inputs(o["op_type"], list(args), op_uid=uid, op_record=o)),
                                 op_uid=uid, op_record=o)
    assert torch.equal(_exponent(run), _exponent(lambda _u, func, *args: func(*args)))


@pytest.mark.parametrize("branch,engine", [(PW, "compiled"), (PW, "sequential"), (TW, "triton"), (TW, "triton_sequential"),
                                           (TW, "compiled")])
@pytest.mark.parametrize("compute", ["bfloat16", "float16"])
@pytest.mark.parametrize("graph", ["float32", "bfloat16", "float16"])
def test_the_width_model_says_so(branch, engine, compute, graph, monkeypatch):
    dag = _step(graph)
    monkeypatch.setattr(pc, "load_calibration", lambda *_a, **_k: None)
    w = branch.runtime_widths(dag, compute, engine, has_native_bf16=compute == "bfloat16", stores_fp64=False,
                              attention_operands="narrowest", contract=branch.plan_time_contract(None, "d", dag, compute),
                              tiling=None)
    assert {w.dtypes[t] for t in ("input::t", "half", "r", "e", "g", "a")} == {"float32"}
    assert not {"div", "exp", "mul"} & set(w.casts)
