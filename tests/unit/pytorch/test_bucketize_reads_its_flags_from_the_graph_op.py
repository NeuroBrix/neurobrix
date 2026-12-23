"""`aten::bucketize` runs on the compiled branch (compiled and sequential) with the flags its graph op records, in
whichever form the build recorded them, and equals `torch.bucketize`.

The schema makes `out_int32` and `right` keyword-only: a build that records them positionally used to be refused by
torch ("takes 2 positional argument(s) but 4 were given"), and one carried only as the op's named attribute was dropped
silently (the generic path reads only `kwargs`), so `right=True` answered `right=False`'s index at every exact boundary
hit. The flags are read once per op by `neurobrix.core.runtime.op_arguments` (schema position, then kwargs, then named
attribute). The output keeps its index dtype (int64, int32 under out_int32) under a half compute dtype.

The graph is invented (values on both sides of the boundaries and on each boundary), never a vendor's output.

What these tests do if the code is wrong: a flag read from one form only, or a float cast of the output, is red on
the matching cell; a non-bool flag let through is red on the refusal cell.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.op_arguments import bucketize_flags, op_argument  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher  # noqa: E402

X = [[-1.0, 0.0, 0.5, 1.0, 1.5], [2.0, 2.5, 3.0, 4.0, 9.0]]   # below, on, between, on, above the boundaries
BOUNDARIES = [0.0, 1.0, 2.0, 4.0]
FLAGS = [(False, False), (False, True), (True, False), (True, True)]


def _scalar(v):
    return {"type": "scalar", "value": v}


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _attrs(form, out_int32, right):
    """The op's attributes with its flags recorded in `form`: kwargs, positional args, or named attributes only."""
    args = [_t("input::x"), _t("input::b")]
    if form == "kwargs":
        return {"args": args, "kwargs": {"out_int32": _scalar(out_int32), "right": _scalar(right)}}
    if form == "positional":
        return {"args": args + [_scalar(out_int32), _scalar(right)], "kwargs": {}}
    return {"args": args, "kwargs": {}, "out_int32": out_int32, "right": right}


def _dag(attrs, out_int32, x_dtype="float32"):
    ops = {"aten::bucketize::0": {"op_type": "aten::bucketize", "attributes": attrs,
                                  "input_tensor_ids": ["input::x", "input::b"], "output_tensor_ids": ["t::y"]}}
    return {"component_name": "toy", "torch_dtype": x_dtype, "input_tensor_ids": ["input::x", "input::b"],
            "output_tensor_ids": ["t::y"], "symbolic_context": {"symbols": {}},
            "tensors": {"input::x": {"shape": [2, 5], "dtype": x_dtype},
                        "input::b": {"shape": [4], "dtype": x_dtype},
                        "t::y": {"shape": [2, 5], "dtype": "int32" if out_int32 else "int64"}},
            "ops": ops, "execution_order": list(ops)}


def _compiled(attrs, out_int32, compute_dtype=torch.float32):
    x, b = torch.tensor(X), torch.tensor(BOUNDARIES)
    seq = CompiledSequence(_dag(attrs, out_int32), torch.device("cpu"), compute_dtype)
    seq.compile()
    seq.bind_weights({})
    seq.bind_inputs({"input::x": x, "input::b": b})
    seq.run()
    return seq.gather_outputs(["t::y"])["t::y"]


def test_the_reader_takes_position_then_kwargs_then_the_named_attribute():
    attrs = {"args": [1, 2, _scalar(True)], "kwargs": {"out_int32": False, "right": _scalar(False)},
             "out_int32": False, "right": True}
    assert op_argument(attrs, "out_int32", 2, op="aten::bucketize") is True              # position wins
    assert op_argument(attrs, "right", 3, op="aten::bucketize") is False                 # then kwargs
    assert op_argument({"right": True}, "right", 3, op="aten::bucketize", when_none=False) is True
    assert op_argument({"kwargs": {"right": _scalar(None)}}, "right", 3, op="aten::bucketize", when_none=False) is False
    with pytest.raises(match="out_int32"):
        bucketize_flags({"args": [1, 2]})


def test_a_flag_that_is_not_a_bool_is_refused_by_name():
    with pytest.raises(ValueError, match="bucketize's right is 1, not a bool"):
        bucketize_flags({"kwargs": {"out_int32": False, "right": 1}})


@pytest.mark.parametrize("form", ["kwargs", "positional", "named"])
@pytest.mark.parametrize("out_int32,right", FLAGS)
def test_the_compiled_engine_equals_torch_bucketize(form, out_int32, right):
    y = _compiled(_attrs(form, out_int32, right), out_int32)
    ref = torch.bucketize(torch.tensor(X), torch.tensor(BOUNDARIES), out_int32=out_int32, right=right)
    assert y.dtype == (torch.int32 if out_int32 else torch.int64)
    assert torch.equal(y, ref), (y, ref)


@pytest.mark.parametrize("form", ["kwargs", "positional", "named"])
@pytest.mark.parametrize("out_int32,right", FLAGS)
def test_the_sequential_engine_equals_torch_bucketize(form, out_int32, right):
    x, b = torch.tensor(X), torch.tensor(BOUNDARIES)
    attrs = _attrs(form, out_int32, right)
    inputs = [x, b] + ([out_int32, right] if form == "positional" else [])
    y = NativeATenDispatcher(device="cpu").dispatch("aten::bucketize", inputs, attrs)
    assert torch.equal(y, torch.bucketize(x, b, out_int32=out_int32, right=right))
    assert y.dtype == (torch.int32 if out_int32 else torch.int64)


def test_exact_boundary_hits_answer_each_side():
    """The flag the build recorded decides an exact hit: right=False counts the boundaries strictly below."""
    left = _compiled(_attrs("named", False, False), False)
    right = _compiled(_attrs("named", False, True), False)
    assert left.tolist() == [[0, 0, 1, 1, 2], [2, 3, 3, 3, 4]]
    assert right.tolist() == [[0, 1, 1, 2, 2], [3, 3, 3, 4, 4]]


@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16])
def test_under_a_half_compute_dtype_the_index_keeps_its_dtype(compute_dtype):
    for out_int32 in (False, True):
        y = _compiled(_attrs("kwargs", out_int32, True), out_int32, compute_dtype)
        assert y.dtype == (torch.int32 if out_int32 else torch.int64)
        assert torch.equal(y.long(), torch.bucketize(torch.tensor(X), torch.tensor(BOUNDARIES), right=True))
