"""`aten::bucketize` runs on the Triton branch (compiled and sequential) through the tensor library's public
`nbxtensor.functional.bucketize`, with the flags its graph op records in whichever form the build recorded them.

The flags are read once per op by `neurobrix.core.runtime.graph.op_arguments` (schema position, then kwargs, then named
attribute): before, the generic name lookup read only `kwargs`, so a flag carried only as the op's named attribute was
dropped and `right=True` answered `right=False`'s index at every exact boundary hit.

Card-free cells: both engines hand the library function the recorded flags (the function replaced by a recorder).
Card cells: the compiled sequence on an invented graph equals the reference index (numpy's searchsorted, side "left"
for right=False, "right" for right=True), int64 or int32 under out_int32, under a half compute dtype too. On a host
with no card they are skipped by name (tests/conftest.py).

What these tests do if the code is wrong: a flag read from one form only is red on the matching cell; a float cast
of the index is red on the dtype cells.
"""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor import DType

X = np.array([[-1.0, 0.0, 0.5, 1.0, 1.5], [2.0, 2.5, 3.0, 4.0, 9.0]], dtype=np.float32)
BOUNDARIES = np.array([0.0, 1.0, 2.0, 4.0], dtype=np.float32)
FLAGS = [(False, False), (False, True), (True, False), (True, True)]
FORMS = ["kwargs", "positional", "named"]


def _scalar(v):
    return {"type": "scalar", "value": v}


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _attrs(form, out_int32, right):
    """The op's attributes with its flags recorded in `form`: kwargs, positional args, or named attributes only."""
    args = [_t("x"), _t("b")]
    if form == "kwargs":
        return {"args": args, "kwargs": {"out_int32": _scalar(out_int32), "right": _scalar(right)}}
    if form == "positional":
        return {"args": args + [_scalar(out_int32), _scalar(right)], "kwargs": {}}
    return {"args": args, "kwargs": {}, "out_int32": out_int32, "right": right}


def _dag(attrs, out_int32):
    return {"component_name": "toy",
            "tensors": {"x": {"shape": [2, 5], "dtype": "float32"}, "b": {"shape": [4], "dtype": "float32"},
                        "y": {"shape": [2, 5], "dtype": "int32" if out_int32 else "int64", "is_output": True}},
            "ops": {"bk": {"op_type": "aten::bucketize", "input_tensor_ids": ["x", "b"], "output_tensor_ids": ["y"],
                           "attributes": attrs}},
            "execution_order": ["bk"], "output_tensor_ids": ["y"]}


@pytest.fixture
def recorded(monkeypatch):
    """The library function replaced by a recorder of the flags it is handed."""
    import nbxtensor.functional as functional
    calls = []
    monkeypatch.setattr(functional, "bucketize", lambda x, b, **kw: (calls.append(kw), "index")[1])
    return calls


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("out_int32,right", FLAGS)
def test_the_compiled_sequence_hands_the_library_the_recorded_flags(recorded, form, out_int32, right):
    from neurobrix.triton.sequence import TritonSequence
    seq = TritonSequence(_dag(_attrs(form, out_int32, right), out_int32), device_idx=0,
                         compute_dtype=DType.float16, stores_fp64=False)
    seq.compile()
    extra = [out_int32, right] if form == "positional" else []
    assert seq._ops[0].func("x", "b", *extra) == "index"
    assert recorded == [{"out_int32": out_int32, "right": right}]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("out_int32,right", FLAGS)
def test_the_sequential_dispatcher_hands_the_library_the_recorded_flags(recorded, form, out_int32, right):
    from neurobrix.triton.sequential import TritonSequentialDispatcher
    dispatcher = TritonSequentialDispatcher(device_idx=0, compute_dtype=DType.float16, stores_fp64=False)
    inputs = ["x", "b"] + ([out_int32, right] if form == "positional" else [])
    assert dispatcher.dispatch("aten::bucketize", inputs, _attrs(form, out_int32, right)) == "index"
    assert recorded == [{"out_int32": out_int32, "right": right}]


def _declare_profile():
    from neurobrix.triton.dtype import declare_hardware_profile
    from neurobrix.triton.prism import load_profile
    from neurobrix.triton.prism.autodetect import get_or_create_default_profile
    declare_hardware_profile(load_profile(get_or_create_default_profile()))


@pytest.mark.parametrize("compute_dtype", [DType.float32, DType.float16])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("out_int32,right", FLAGS)
def test_on_a_card_the_compiled_sequence_equals_the_reference_index(form, out_int32, right, compute_dtype):
    import nbxtensor
    from neurobrix.triton.sequence import TritonSequence
    inputs = {"x": nbxtensor.from_numpy(X).to("cuda"), "b": nbxtensor.from_numpy(BOUNDARIES).to("cuda")}
    _declare_profile()
    seq = TritonSequence(_dag(_attrs(form, out_int32, right), out_int32), device_idx=0,
                         compute_dtype=compute_dtype, stores_fp64=False)
    seq.compile()
    seq.bind_inputs(inputs)
    seq.run()
    y = seq._arena[seq._tid_to_slot["y"]]
    assert y.nbx_dtype == (DType.int32 if out_int32 else DType.int64)
    ref = np.searchsorted(BOUNDARIES, X, side="right" if right else "left")
    np.testing.assert_array_equal(y.numpy(), ref)


def test_bucketize_is_classified_as_a_triton_op():
    """The classification table names bucketize, so a graph carrying it is routed to its kernel, not refused as unknown."""
    from neurobrix.kernels.classification import OpExecution, get_execution_type
    assert get_execution_type("aten::bucketize") is OpExecution.TRITON
