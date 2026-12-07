"""The PyTorch branch reads its dtype rules from its own module (`neurobrix/pytorch/torch_dtypes`, computed with
torch) and the Triton branch from its tensor library; a plan and a run of either branch must price and compute one
model the same way, so the two sets of rules are held EQUAL here, over every value.

What this test does if the code is wrong:
1. a dtype's name, width, safetensors code or storage narrowing differs between the two, or one branch reads a
   safetensors code of the format that the other refuses: red, the dtype named;
2. two dtypes promote to different results where torch promotes them, or the PyTorch rule answers a pair torch
   itself refuses (unsigned 16/32/64-bit mixes, the 8-bit floats, the float32 compute format): red;
3. a contraction's accumulator, an attention's operand alignment, an op's float32 cast-back or a built output's
   reading differs for any input: red;
4. an op is in a class on one branch and not on the other, or the DtypeEngine computes with other classes than the
   rules' data: red;
5. the op-name readers both branches share (`core/aten_names`) answer differently from the Triton classification
   they were moved out of: red.

Run: python -m pytest tests/unit/dtype/test_the_pytorch_dtype_rules_equal_the_other_branch_s.py
"""
from __future__ import annotations

import itertools

import pytest
import torch

from nbxtensor.dtype import itemsize as LIB
from nbxtensor.dtype import operands as LIB_OPERANDS
from nbxtensor.dtype import outputs as LIB_OUTPUTS
from nbxtensor.dtype import policy as LIB_POLICY
from nbxtensor.dtype import promotion as LIB_PROMOTION
from neurobrix.pytorch import torch_dtypes as PT

NAMES = LIB.known_dtypes()
FLOATS = ("float16", "bfloat16", "float32", "float64")
#: dtypes torch promotes with no other dtype (it refuses the pair): no PyTorch run computes such a pair
NOT_PROMOTED_BY_TORCH = {"uint16", "uint32", "uint64", "float8_e4m3fn", "float8_e5m2", "tfloat32"}
TORCH_DTYPE_NAMES = sorted(n for n in dir(torch) if isinstance(getattr(torch, n), torch.dtype))
#: every dtype code the safetensors format writes in a header (its `Dtype`, the whole list)
SAFETENSORS_CODES = ("BOOL", "F4", "F6_E2M3", "F6_E3M2", "U8", "I8", "F8_E5M2", "F8_E4M3", "F8_E8M0",
                     "F8_E4M3FNUZ", "F8_E5M2FNUZ", "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "C64", "F64",
                     "I64", "U64")


def _answer(fn, *args):
    """What a rule answers: its value, or the word "refused" when it refuses by name."""
    try:
        return fn(*args)
    except (ValueError, TypeError, KeyError):
        return "refused"


def test_every_dtype_has_one_name_and_one_width():
    assert PT.known_dtypes() == NAMES
    assert PT.itemsize_table() == LIB.itemsize_table()
    for name in NAMES:
        assert PT.itemsize(name) == LIB.itemsize(name), name
        assert PT.itemsize("torch." + name) == LIB.itemsize("torch." + name), name
        assert PT.canonical_name(name) == LIB.canonical_name(name) == name
    # a spelling neither table carries (torch's alternate ones, a dtype no weight is stored in) has no width on either
    for name in sorted(set(TORCH_DTYPE_NAMES) - set(NAMES)) + ["nonsense", ""]:
        assert _answer(PT.itemsize, name) == _answer(LIB.itemsize, name) == "refused", name


def test_every_safetensors_code_names_one_dtype():
    codes = {entry["safetensors"] for entry in LIB.dtype_table()["dtypes"].values() if "safetensors" in entry}
    assert codes and codes <= set(SAFETENSORS_CODES)
    for code in codes:
        assert PT.from_safetensors(code) == LIB.from_safetensors(code), code
    # every code of the format, carried or not: one answer on both branches (a name, or a refusal by name)
    for code in SAFETENSORS_CODES + ("nonsense", ""):
        assert _answer(PT.from_safetensors, code) == _answer(LIB.from_safetensors, code), code


@pytest.mark.parametrize("stores_fp64", [True, False])
def test_every_dtype_is_stored_alike(stores_fp64):
    for name in NAMES:
        assert PT.storage_dtype(name, stores_fp64) == LIB.storage_dtype(name, stores_fp64), name


def test_every_pair_torch_promotes_gives_one_result():
    seen = 0
    for a, b in itertools.product(NAMES, repeat=2):
        ours = _answer(PT.binary_result, a, b)
        if ours == "refused":
            # torch itself promotes no result here: the pair holds a dtype it computes with no other, or a signed
            # integer with uint64 (which the other branch refuses too)
            assert (a != b and {a, b} & NOT_PROMOTED_BY_TORCH) or a == "tfloat32", (a, b)
            continue
        assert ours == LIB_PROMOTION.binary_result(a, b), (a, b)
        seen += 1
    assert seen > 100


def test_every_pair_the_width_pass_meets_is_promoted():
    """The planner's width pass names only these dtypes (`runtime_widths._KNOWN`): every pair of them the table
    carries has one result on both branches."""
    from neurobrix.pytorch.prism.runtime_widths import _KNOWN
    carried = sorted(set(_KNOWN) & set(NAMES))
    assert len(carried) >= 12
    for a, b in itertools.product(carried, repeat=2):
        assert PT.binary_result(a, b) == LIB_PROMOTION.binary_result(a, b), (a, b)


def test_a_contraction_accumulates_alike():
    for name in list(NAMES) + ["half", "complex32", "nonsense"]:
        assert (_answer(PT.contraction_accumulator_dtype, name)
                == _answer(LIB_OPERANDS.contraction_accumulator_dtype, name)), name
    for width in range(0, 33):
        assert (_answer(PT.contraction_accumulator_bytes, width)
                == _answer(LIB_OPERANDS.contraction_accumulator_bytes, width)), width
    for name in FLOATS:
        assert PT.contraction_accumulator_bytes(PT.itemsize(name)) == PT.itemsize(PT.contraction_accumulator_dtype(name))


def test_attention_operands_are_aligned_alike():
    assert PT.ATTENTION_OPERAND_ALIGNMENTS == LIB_OPERANDS.ATTENTION_OPERAND_ALIGNMENTS
    for said in (None, "narrowest", "widest", "first", ""):
        for profile in ({"architecture": "x", "precision": {"attention_operands": said}}, {"precision": None}, {}):
            assert (_answer(PT.attention_operand_alignment, profile)
                    == _answer(LIB_OPERANDS.attention_operand_alignment, profile)), profile
    operands = FLOATS + ("int64", "complex64", "half")
    for q, k, v in itertools.product(operands, repeat=3):
        for alignment in ("narrowest", "widest", "first"):
            for q_round in (None,) + FLOATS + ("int64",):
                args = (q, k, v, alignment, q_round)
                assert (_answer(PT.attention_operand_dtypes, *args)
                        == _answer(LIB_OPERANDS.attention_operand_dtypes, *args)), args


def test_an_op_computed_in_float32_is_cast_back_alike():
    graphs = (None, "") + FLOATS + ("int64", "complex64")
    builts = (None,) + FLOATS + ("int64",)
    for compute in FLOATS + ("int64", None):
        for graph, safe, narrowed, built in itertools.product(graphs, (False, True), (False, True), builts):
            args = (compute, graph, safe, narrowed, built)
            assert (_answer(PT.amp_fp32_output_dtype, *args)
                    == _answer(LIB_OUTPUTS.amp_fp32_output_dtype, *args)), args


def test_a_built_output_is_read_alike():
    names = sorted(set(TORCH_DTYPE_NAMES) | set(NAMES) | set(LIB_OUTPUTS.COMPLEX_DTYPE_NAMES) | {"nonsense"})
    records = [None, {}, "float32", {"output_dtypes": []}, {"output_dtypes": None},
               {"attributes": {"output_dtypes": ["complex64"]}}]
    for name in names:
        for spelled in (name, "torch." + name):
            records += [{"output_dtypes": [spelled]}, {"output_dtypes": ["float32", spelled]}]
    for record in records:
        assert PT.built_output_dtype_name(record) == LIB_OUTPUTS.built_output_dtype_name(record), record
        assert PT.built_output_is_complex(record) == LIB_OUTPUTS.built_output_is_complex(record), record
    assert PT.built_output_is_complex({"output_dtypes": [torch.complex64]}) is True
    assert PT.COMPLEX_DTYPE_NAMES == LIB_OUTPUTS.COMPLEX_DTYPE_NAMES
    for name in PT.COMPLEX_DTYPE_NAMES:               # each is a complex dtype torch itself defines
        assert getattr(torch, name).is_complex, name
    assert PT.built_output_dtype_name({"output_dtypes": [torch.bfloat16]}) == "bfloat16"


def test_a_graph_dtype_is_named_alike():
    from neurobrix.core.dtype.config import graph_dtype_name    # the one reader, which both branches import
    from neurobrix.triton.dtype import graph_dtype_name as triton_graph_dtype_name
    assert triton_graph_dtype_name is graph_dtype_name and not hasattr(PT, "graph_dtype_name")
    for name in list(NAMES) + ["half"]:
        for value in (name, "torch." + name):
            assert graph_dtype_name(value) == name
    assert graph_dtype_name(None) is None and graph_dtype_name("") is None
    assert graph_dtype_name(torch.bfloat16) == "bfloat16"
    for name in NAMES:                                # the built-output reader names every dtype as the engine's reader
        for value in (name, "torch." + name, getattr(torch, name, None)):
            if value is not None:
                assert PT.built_output_dtype_name({"output_dtypes": [value]}) == graph_dtype_name(value) == name


def test_every_op_class_holds_the_same_ops():
    ours, theirs = PT.op_classes(), LIB_POLICY.default_classes()
    assert tuple(PT.OP_CLASSES) == tuple(LIB_POLICY.CLASSES)
    assert set(ours) == set(theirs)
    for name in theirs:
        assert ours[name] == theirs[name], (name, sorted(ours[name] ^ theirs[name]))
        assert ours[name], name


def test_the_dtype_engine_computes_with_the_rules_classes():
    from neurobrix.pytorch.core.dtype import engine as E
    classes = PT.op_classes()
    assert E.AMP_FP32_OPS == classes["float32"]
    assert E.AMP_FP16_OPS == classes["lower"]
    assert E.AMP_PROMOTE_OPS == classes["promote"]
    assert E._FP32_OPS_HALF_IO == classes["float32_half_io"]
    assert E.AMP_SCALAR_FILL_OPS == classes["scalar_fill"]
    assert E.AMP_CREATION_FILL_OPS == classes["creation_fill"]


def test_the_dtype_engine_stores_and_accumulates_by_the_rules():
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    engine = DtypeEngine(torch.float16)
    for name in FLOATS:
        dtype = getattr(torch, name)
        assert engine.accumulation_dtype(dtype) == getattr(torch, LIB_OPERANDS.contraction_accumulator_dtype(name))
        assert engine.storage_dtype(dtype) == getattr(torch, LIB.storage_dtype(name, engine.device_has_fp64))


def test_the_shared_op_names_answer_as_the_classification_they_left():
    from neurobrix.core import aten_names
    from neurobrix.kernels import classification as K
    assert K.canonical_aten is aten_names.canonical_aten
    bare = sorted({key.split("::", 1)[1] for key in K.ATEN_CLASSIFICATION} | set(aten_names.ATEN_ALIASES)
                  | {"nonsense"})
    assert len(bare) > 150

    def classified_metadata(op_name):
        try:
            return K.get_execution_type(op_name) == K.OpExecution.METADATA
        except KeyError:
            return False

    for name in bare:
        for spelled in (name, "aten::" + name, "custom::" + name):
            assert aten_names.is_metadata_op(spelled) == classified_metadata(spelled), spelled
    for key in K.ATEN_CLASSIFICATION:
        assert aten_names.is_metadata_op(key) == classified_metadata(key), key
