"""Prism refuses, at plan time and by name, a unified expert store whose experts are not stored in
a dtype their engine's store reads.

A unified expert store (0a90722c) binds each routed expert to a view of its STORED bytes. The copy into a
cache slot converts one pair, BF16 computed in FP16 (same size), and the load refuses an expert stored in
any other dtype than the one its engine holds it in (core/runtime/expert_files.py `bind_views`). Prism checked nothing of the
kind: the plan was accepted and the run died at load. The plan now reads the same rule
(`expert_files.held_dtype`, which both engines' views call) from the same two sources - the stored
dtype from the component's weights index, the compute dtype from the plan's per-component dtype -
under the engine the plan is for.

What these tests would do if the code were wrong: with no plan-time check, `_zero3_resident_budgets`
grants the store and returns (the refusal cells go red); a check that compared against a constant
or ignored the engine would refuse fp16-stored experts under the triton engine at an fp32 plan, or
accept them under the compiled one (the engine cell goes red either way); a check that also ran on a
discrete card, whose experts the loader converts into pinned host memory, refuses it (red).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")            # the plans below are the PyTorch branch's Prism

from neurobrix.core.runtime.expert_files import held_dtype
from nbxtensor import DType
from tests.unit.prism.test_a_unified_device_holds_a_routed_component_as_an_expert_store import (
    _Container, _device, _indexed, _model_mem, _solver,
)


def _plan_store(tmp_path, *, stored, plan_dtype, mode, device="mps:0", unified=True):
    """Plan the Qwen3-30B-A3B-sized routed component as the unified store fixture does, its experts
    stored `stored` and the plan's dtype `plan_dtype`, under `mode`, then grant it."""
    s = _solver()
    s._mode = mode
    profile, dev = _device(device, unified=unified)
    s._lm_component_name = "model"
    s._estimate_kv_cache_bytes = lambda c: 0
    s._get_component_dtype = lambda c, n: plan_dtype
    s._loads_on_demand = lambda strat: False
    placed = s._place_component(_Container(), "model", _model_mem(), [dev], {}, profile)
    assert placed is not None
    s._parse_blocks = lambda c, n: {"blocks": {}, "block_sizes": {0: 1300.0}}
    plan = s._build_plan({"model": placed}, {"model": _model_mem()}, [dev], {"model": plan_dtype},
                         profile, "lazy_sequential")
    plan.kv_cache_plan = SimpleNamespace(memory_bytes=0)
    s._zero3_resident_budgets(_indexed(tmp_path, stored), plan, [dev], profile)
    return plan.components["model"]


@pytest.mark.parametrize("mode", ["compiled", "triton", "triton_sequential"])
def test_experts_stored_in_the_compute_dtype_are_held_as_a_store(tmp_path, mode):
    a = _plan_store(tmp_path, stored="bfloat16", plan_dtype="bfloat16", mode=mode)
    assert a.strategy == "expert_store" and a.expert_files and a.expert_cache_mb > 0


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_experts_stored_bf16_under_an_fp16_plan_are_served_from_the_files(tmp_path, mode):
    a = _plan_store(tmp_path, stored="bfloat16", plan_dtype="float16", mode=mode)
    assert a.strategy == "expert_store" and a.expert_files and a.expert_cache_mb > 0


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_experts_stored_fp16_under_a_bf16_plan_are_refused_by_name(tmp_path, mode):
    with pytest.raises(RuntimeError) as e:
        _plan_store(tmp_path, stored="float16", plan_dtype="bfloat16", mode=mode)
    msg = str(e.value)
    assert "'model'" in msg and "stored float16 held as bfloat16" in msg, msg
    assert "block.0.ffn.expert.0." in msg and "or from BF16 to FP16" in msg, msg


def test_the_rule_is_the_engines_not_a_constant(tmp_path):
    """fp16 experts under an fp32 plan: the compiled loader converts every floating weight to the
    placement dtype (a view cannot), the triton loader keeps a half weight half under fp32
    (`stored_dtype_in_compute`) - so the compiled plan is refused and the triton plan is not."""
    with pytest.raises(RuntimeError, match="stored float16 held as float32"):
        _plan_store(tmp_path, stored="float16", plan_dtype="float32", mode="compiled")
    from neurobrix.triton.prism.solver import PrismSolver as TritonSolver     # the Triton planner, its loader's rule
    t = TritonSolver.__new__(TritonSolver)
    t._mode, t._expert_topology = "triton", _solver()._expert_topology
    t._refuse_unheld_expert_files(_indexed(tmp_path, "float16"), "model", SimpleNamespace(device="mps:0", dtype="float32"))


def test_the_plan_reads_the_rule_the_load_reads():
    """`held_dtype` is what both engines' views call (graph_executor `_expert_file_views`); on the
    triton engine it IS the loader's `stored_dtype_in_compute`, pair by pair."""
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader as pt_expert_dtype_reader
    from neurobrix.triton.strategies.expert_store import expert_dtype_reader as tr_expert_dtype_reader
    from neurobrix.triton.weight_loader import stored_dtype_in_compute
    pt_reader = pt_expert_dtype_reader()
    tr_reader = tr_expert_dtype_reader()
    floats = [DType.float16, DType.bfloat16, DType.float32, DType.float64]
    for st in floats + [DType.int8]:
        for c in floats:
            assert held_dtype(st, c, tr_reader) == stored_dtype_in_compute(st, c)
            expected_pt = pt_reader.parse(c.name) if st in floats else pt_reader.parse(st.name)
            assert held_dtype(st.name, c.name, pt_reader) == expected_pt


def test_an_index_that_cannot_be_read_is_refused(tmp_path):
    s = _solver()
    alloc = SimpleNamespace(device="mps:0", dtype="bfloat16")
    with pytest.raises(RuntimeError, match="weights index cannot be read"):
        s._refuse_unheld_expert_files(SimpleNamespace(cache_path=tmp_path), "model", alloc)
    with pytest.raises(RuntimeError, match="weights index cannot be read"):
        s._refuse_unheld_expert_files(None, "model", alloc)


def test_an_expert_the_index_does_not_record_is_refused(tmp_path):
    s = _solver()
    container = _indexed(tmp_path)
    path = tmp_path / "components" / "model" / "weights_index.json"
    tensors = json.loads(path.read_text())["tensors"]
    tensors.pop("block.3.ffn.expert.7.up.weight")
    path.write_text(json.dumps({"tensors": tensors}))
    with pytest.raises(RuntimeError, match=r"'block\.3\.ffn\.expert\.7\.up\.weight' has no stored dtype"):
        s._refuse_unheld_expert_files(container, "model", SimpleNamespace(device="mps:0", dtype="bfloat16"))


def test_a_discrete_cards_store_is_not_held_to_it(tmp_path):
    """On a discrete card the experts are LOADED into pinned host memory, converted by the loader
    like any weight: the stored dtype may differ from the compute dtype there."""
    a = _plan_store(tmp_path, stored="bfloat16", plan_dtype="float16", mode="compiled",
                    device="cuda:0", unified=False)
    assert not a.expert_files
    assert a.strategy in ("zero3", "expert_store")
