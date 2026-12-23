"""A contraction split over the axis it reduces is summed where the DtypeEngine says, in both engines.

A stretch run in slices of a token axis (`pytorch/strategies/chunked_piece`) sums the partials of a
contraction over the slices. The dtype of that sum is a dtype decision, so it belongs to the
DtypeEngine (`accumulation_dtype`), never to the pass dtype the partials arrive in: float32 for a
half partial, the dtype itself for float32 and float64, the sum stored once in the op's own dtype.

The rule is one pure function per engine module (`contraction_accumulator_dtype`, torch-free twins
in pytorch/core/dtype/engine.py and triton/dtype.py) plus its width form for Prism
(`contraction_accumulator_bytes`); the executor answers with the engine its mode runs; Prism prices
the accumulator at that width.

Injections (seen red, then restored green - STATE.md of the op_tiler campaign, 2026-10-05):
  A. the Triton twin returns the dtype itself for a half dtype -> the twin test red.
  B. `LayerPartitioner._accumulator_bytes` prices the store width -> the pricing test red.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from neurobrix.pytorch.core.dtype import engine as DE
from nbxtensor import DType
from neurobrix.triton import dtype as TD
from nbxtensor.dtype import operands as OP   # the Triton branch's rule
from neurobrix.pytorch import torch_dtypes as PT   # the PyTorch branch's, which its DtypeEngine reads

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

FLOATS = ("float16", "bfloat16", "float32", "float64")
WIDTH = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}


def test_the_two_engines_hold_one_rule():
    for name in FLOATS:
        assert PT.contraction_accumulator_dtype(name) == OP.contraction_accumulator_dtype(name), name
        assert OP.contraction_accumulator_bytes(WIDTH[name]) == WIDTH[
            OP.contraction_accumulator_dtype(name)], name
    assert OP.contraction_accumulator_dtype("float16") == "float32"
    assert OP.contraction_accumulator_dtype("bfloat16") == "float32"
    for bad in ("int64", "bool", "complex64"):
        for f in (PT.contraction_accumulator_dtype, OP.contraction_accumulator_dtype):
            with pytest.raises(ValueError, match=bad):
                f(bad)
    with pytest.raises(ValueError, match="1-byte"):
        OP.contraction_accumulator_bytes(1)


def test_each_engine_answers_in_its_own_dtype_type():
    aten = DE.DtypeEngine(torch.float16)
    tri = TD.TritonDtypeEngine(DType.float16, has_native_bf16=False, stores_fp64=False)
    for name in FLOATS:
        a = aten.accumulation_dtype(getattr(torch, name))
        t = tri.accumulation_dtype(getattr(DType, name))
        assert isinstance(a, torch.dtype) and isinstance(t, DType)
        assert str(a).replace("torch.", "") == t.name == OP.contraction_accumulator_dtype(name)


@pytest.mark.parametrize("mode", ["sequential", "compiled", "triton", "triton_sequential"])
def test_the_executor_asks_the_engine_its_mode_runs(mode):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prism"))
    import test_a_stretch_over_the_rung_runs_in_slices_of_its_token_axis as S
    ex = S._CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cpu",
                        dtype="bfloat16", mode=mode)
    ex.load_graph_from_dict(S._graph())
    half = DType.bfloat16 if mode.startswith("triton") else torch.bfloat16
    got = ex.accumulation_dtype(half)
    want = DType.float32 if mode.startswith("triton") else torch.float32
    assert got == want and type(got) is type(want), (mode, got)


@pytest.mark.parametrize("mode", ["sequential", "compiled", "triton", "triton_sequential"])
def test_the_widths_a_run_stores_are_prism_s_asked_under_the_executor_s_own_contract(mode, monkeypatch):
    """`GraphExecutor.stored_dtypes`: the width pass that prices the plan, given this component's islands and the
    operand rule of the executor's own hardware profile, answered in the dtype type of the engine the mode runs."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prism"))
    import test_a_stretch_over_the_rung_runs_in_slices_of_its_token_axis as S
    from neurobrix.pytorch.prism import runtime_widths as PW
    from neurobrix.triton.prism import runtime_widths as TW
    from neurobrix.core.config.loader import get_vendor_config
    triton = mode.startswith("triton")
    ex = S._CpuExecutor(family="image", vendor="nvidia", arch="volta", device="cpu", dtype="float16", mode=mode)
    ex.load_graph_from_dict(S._graph())
    monkeypatch.setattr(type(ex), "precision_contract", lambda self, compute: (True, {"aten.bmm::0"}, {"aten.add::0"}))
    if not triton:
        ex._dtype_engine.set_precision_contract(True, {"aten.bmm::0"}, {"aten.add::0"})
    asked = []

    def widths(dag, compute, engine, **k):
        asked.append((dag, compute, engine, k))
        return {"t": "float16"}
    module = TW if triton else PW
    monkeypatch.setattr(module, "runtime_dtypes", widths)
    monkeypatch.setattr(PW if triton else TW, "runtime_dtypes", None)        # the other branch's is never asked
    shape_of = lambda tid: [1]
    got = ex.stored_dtypes(shape_of, {"input::x": "float16"})
    assert got == {"t": DType.float16 if triton else torch.float16}
    (dag, _compute, engine, k), = asked
    assert dag == ex._dag and engine == mode and k["shape_of"] is shape_of and k["seams"] == {"input::x": "float16"}
    contract = k["contract"]
    assert (contract.safe, set(contract.fp32_op_uids), set(contract.narrow_op_uids)) == (
        True, {"aten.bmm::0"}, {"aten.add::0"})
    assert k["attention_operands"] == get_vendor_config("nvidia", "volta")["precision"]["attention_operands"]
    # asked again after the plan pinned an op and a compile rewrote the graph: of both as they were
    as_it_was = copy.deepcopy(ex._dag)
    monkeypatch.undo()
    monkeypatch.setattr(module, "runtime_dtypes", widths)
    ex.pin_fp32_ops({"aten.add::0"})
    ex._dag["ops"].pop("aten.add::0")
    ex.stored_dtypes(shape_of, {})
    dag, _compute, _engine, k = asked[1]
    assert dag == as_it_was and k["contract"].fp32_op_uids == contract.fp32_op_uids
    assert set(k["contract"].narrow_op_uids) == {"aten.add::0"}


@pytest.mark.parametrize("yes", [False, True])
def test_the_widths_are_asked_with_what_the_card_and_the_flow_say(yes, monkeypatch):
    """float64 kept in 64 bits, bfloat16 native, and AMP off: each the engine's own, in its branch."""
    from neurobrix.pytorch.prism import runtime_widths as PW
    from neurobrix.triton.prism import runtime_widths as TW
    from neurobrix.triton.dtype import TritonDtypeEngine
    asked = []
    for module in (PW, TW):
        monkeypatch.setattr(module, "runtime_dtypes", lambda *a, **k: asked.append(k) or {})
    torch_engine = DE.DtypeEngine(torch.float16)
    torch_engine.device_has_fp64 = torch_engine.amp_enabled = yes
    torch_engine.stored_dtypes({}, (True, frozenset(), frozenset()), "sequential", None, {})
    triton_engine = TritonDtypeEngine(DType.float16, has_native_bf16=yes, stores_fp64=not yes)
    triton_engine.set_precision_contract(True)
    triton_engine.stored_dtypes({}, "triton", None, {}, None)
    assert (asked[0]["stores_fp64"], asked[0]["contract"].amp) == (yes, yes)
    assert (asked[1]["stores_fp64"], asked[1]["has_native_bf16"]) == (not yes, yes)


def test_an_engine_placed_on_no_hardware_profile_names_no_operand_rule(monkeypatch):
    from neurobrix.pytorch.prism import runtime_widths as PW
    asked = []
    monkeypatch.setattr(PW, "runtime_dtypes", lambda *a, **k: asked.append(k["attention_operands"]) or {})
    assert DE.DtypeEngine(torch.float16).stored_dtypes({}, (True, (), ()), "sequential", None, {}) == {} and asked == [None]


def test_prism_prices_the_accumulator_at_the_engine_s_width():
    """K^T V of the linear-attention block, [B, D, D], at a 2-byte compute dtype: the running sum
    and its replacement in float32 (4 bytes each) plus the partial cast to float32."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prism"))
    import test_a_stretch_over_the_rung_runs_in_slices_of_its_token_axis as S
    from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
    sm = {"s0": S.B, "s1": 4096}
    p = LayerPartitioner(S._half_graph_of(S._graph, "float16"), {w: S.D * 2 for w in S.WEIGHTS},
                         symbol_map=sm, compute_dtype_bytes=2)
    numel = S.B * S.D * S.D
    assert p._accumulator_bytes("aten.bmm::0::out_0", sm) == numel * (4 + 4 + 4)
    p4 = LayerPartitioner(S._graph(), {w: S.D * 4 for w in S.WEIGHTS}, symbol_map=sm,
                          compute_dtype_bytes=4)
    assert p4._accumulator_bytes("aten.bmm::0::out_0", sm) == numel * (4 + 4)
