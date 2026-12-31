"""Card #4070: Declared MoE components outside family `llm` (`lm_config` and
`flow.speech.talker_moe`) are fused at executor construction and stay fused
across replan (`_take_plan` -> `expert_store`), `reload_from_source_graph`,
`reload_component_contract`, `normalize_for_container`, and Prism planning.
"""
from __future__ import annotations

import copy
import importlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.dtype import calibration as cal
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.core.runtime.factory import ExecutorFactory
from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.core.runtime.lm_facts import (
    declared_component_moe,
    declared_component_moe_at_cache,
    declared_moe_components,
)
from neurobrix.core.runtime.replan import reload_component_contract

MODEL_NAME = "demo_multimodal_moe"
DECODER = "model.model"
TALKER = "talker.backbone"
VISION = "vision.encoder"
B, S, H, F, E, K = 1, 2, 8, 4, 4, 2
T = B * S


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _available_branches():
    out = ["triton"]
    if _has_torch():
        out.insert(0, "pytorch")
    return out


def _mode_for(branch: str) -> str:
    return "compiled" if branch == "pytorch" else "triton"


def _t(tid: str) -> Dict[str, Any]:
    return {"type": "tensor", "tensor_id": tid}


def _s(v: Any) -> Dict[str, Any]:
    return {"type": "scalar", "value": v}


def _l(v: Any) -> Dict[str, Any]:
    return {"type": "list", "value": v}


def _toy_moe_dag(comp_name: str, *, renorm: bool = True, dtype: str = "float16") -> Dict[str, Any]:
    """Minimal unfused MoE DAG (softmax-first stacked experts) with optional top-k renorm."""
    tensors: Dict[str, Any] = {}
    ops: Dict[str, Any] = {}
    order = []

    def tensor(tid: str, shape, dt: str = dtype, param: bool = False) -> str:
        tensors[tid] = {
            "tensor_id": tid,
            "shape": list(shape),
            "dtype": dt,
            "is_parameter": param,
            "weight_name": tid[len("param::"):] if param else None,
        }
        return tid

    def op(uid: str, op_type: str, args, outs, kwargs=None, parent: str = "block.0.ffn") -> None:
        ins = [a["tensor_id"] for a in args if a.get("type") == "tensor"]
        ops[uid] = {
            "op_uid": uid,
            "op_type": op_type,
            "input_tensor_ids": ins,
            "output_tensor_ids": list(outs),
            "attributes": {"args": args, "kwargs": kwargs or {}},
            "parent_module": parent,
        }
        order.append(uid)

    tensor("input::h", [B, S, H])
    tensor("input::res", [B, S, H])
    w_r = tensor("param::block.0.ffn.router.weight", [E, H], param=True)
    w_in = tensor("param::block.0.ffn.expert.gate_up_proj", [E, H, 2 * F], param=True)
    w_out = tensor("param::block.0.ffn.expert.down", [E, F, H], param=True)
    w_tail = tensor("param::tail.proj.weight", [H, H], param=True)

    op("view.a", "aten::view", [_t("input::h"), _l([-1, H])], [tensor("va", [T, H])])
    op("t.r", "aten::t", [_t(w_r)], [tensor("tr", [H, E])], parent="block.0.ffn.router")
    op("mm.r", "aten::mm", [_t("va"), _t("tr")], [tensor("logits", [T, E])], parent="block.0.ffn.router")
    op("cast.r", "aten::_to_copy", [_t("logits")], [tensor("l32", [T, E], "float32")],
       kwargs={"dtype": {"type": "dtype", "value": "torch.float32"}})
    op("softmax", "aten::_softmax", [_t("l32"), _s(-1), _s(False)], [tensor("probs", [T, E], "float32")])
    op("topk", "aten::topk", [_t("probs"), _s(K), _s(-1), _s(True), _s(True)],
       [tensor("scores", [T, K], "float32"), tensor("idx", [T, K], "int64")])
    if renorm:
        op("sum.0", "aten::sum", [_t("scores"), _l([-1]), _s(True)], [tensor("ssum", [T, 1], "float32")])
        op("div.0", "aten::div", [_t("scores"), _t("ssum")], [tensor("sdiv", [T, K], "float32")])
        score_tid = "sdiv"
    else:
        score_tid = "scores"
    op("cast.w", "aten::_to_copy", [_t(score_tid)], [tensor("wcast", [T, K], dtype)],
       kwargs={"dtype": {"type": "dtype", "value": f"torch.{dtype}"}})
    op("zeros", "aten::zeros_like", [_t("logits")], [tensor("z", [T, E], dtype)])
    op("scatter", "aten::scatter", [_t("z"), _s(1), _t("idx"), _t("wcast")], [tensor("R", [T, E], dtype)])
    op("view.b", "aten::view", [_t("va"), _l([B, -1, H])], [tensor("hb", [B, S, H])])
    op("view.c", "aten::view", [_t("hb"), _l([-1, H])], [tensor("hc", [T, H])], parent="block.0.ffn.expert")
    op("repeat", "aten::repeat", [_t("hc"), _l([E, 1])], [tensor("hrep", [E * T, H])], parent="block.0.ffn.expert")
    op("view.d", "aten::view", [_t("hrep"), _l([E, -1, H])], [tensor("hd", [E, T, H])], parent="block.0.ffn.expert")
    op("bmm.u", "aten::bmm", [_t("hd"), _t(w_in)], [tensor("gu", [E, T, 2 * F])], parent="block.0.ffn.expert")
    op("split", "aten::split", [_t("gu"), _s(F), _s(-1)],
       [tensor("p0", [E, T, F]), tensor("p1", [E, T, F])], parent="block.0.ffn.expert")
    op("act", "aten::silu", [_t("p0")], [tensor("ag", [E, T, F])], parent="block.0.ffn.expert.act_fn")
    op("mul.a", "aten::mul", [_t("p1"), _t("ag")], [tensor("am", [E, T, F])], parent="block.0.ffn.expert")
    op("bmm.d", "aten::bmm", [_t("am"), _t(w_out)], [tensor("dn", [E, T, H])], parent="block.0.ffn.expert")
    op("view.e", "aten::view", [_t("dn"), _l([E, B, S, H])], [tensor("de", [E, B, S, H])], parent="block.0.ffn.expert")
    op("transpose", "aten::transpose", [_t("R"), _s(0), _s(1)], [tensor("Rt", [E, T], dtype)], parent="block.0.ffn.expert")
    op("view.f", "aten::view", [_t("Rt"), _l([E, B, -1])], [tensor("Rv", [E, B, S], dtype)], parent="block.0.ffn.expert")
    op("unsqueeze", "aten::unsqueeze", [_t("Rv"), _s(3)], [tensor("Ru", [E, B, S, 1], dtype)], parent="block.0.ffn.expert")
    op("mul.c", "aten::mul", [_t("de"), _t("Ru")], [tensor("wsum_in", [E, B, S, H])], parent="block.0.ffn.expert")
    op("sum.1", "aten::sum", [_t("wsum_in"), _l([0])], [tensor("moe_out", [B, S, H])], parent="block.0.ffn.expert")
    op("add", "aten::add", [_t("input::res"), _t("moe_out"), _s(1)], [tensor("mid", [B, S, H])], parent="block.0")
    op("view.tail", "aten::view", [_t("mid"), _l([-1, H])], [tensor("mid2", [T, H])], parent="tail")
    op("mm.tail", "aten::mm", [_t("mid2"), _t(w_tail)], [tensor("out", [T, H])], parent="tail")

    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": comp_name,
        "torch_dtype": dtype,
        "symbolic_context": {},
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "input_tensor_ids": ["input::h", "input::res"],
        "output_tensor_ids": ["out"],
    }


def _unrecognized_topk_dag(comp_name: str) -> Dict[str, Any]:
    """A graph with a wide topk router that no MoE matcher recognises."""
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": comp_name,
        "torch_dtype": "float16",
        "symbolic_context": {},
        "tensors": {
            "input::x": {"tensor_id": "input::x", "shape": [2, 8], "dtype": "float32", "is_parameter": False, "weight_name": None},
            "vals": {"tensor_id": "vals", "shape": [2, 2], "dtype": "float32", "is_parameter": False, "weight_name": None},
            "idx": {"tensor_id": "idx", "shape": [2, 2], "dtype": "int64", "is_parameter": False, "weight_name": None},
        },
        "ops": {
            "stray.topk": {
                "op_uid": "stray.topk",
                "op_type": "aten::topk",
                "input_tensor_ids": ["input::x"],
                "output_tensor_ids": ["vals", "idx"],
                "attributes": {"args": [_t("input::x"), _s(2), _s(-1), _s(True), _s(True)], "kwargs": {}},
                "parent_module": "weird.router",
            }
        },
        "execution_order": ["stray.topk"],
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["vals"],
    }


def _make_multimodal_container(
    tmp_path: Path,
    *,
    decoder_moe: Dict[str, Any] | None = None,
    talker_moe: Dict[str, Any] | None = None,
    decoder_dag: Dict[str, Any] | None = None,
    talker_dag: Dict[str, Any] | None = None,
) -> tuple[Path, Dict[str, Any], Dict[str, Any]]:
    cdir = tmp_path / MODEL_NAME
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "manifest.json").write_text(
        json.dumps({"model_name": MODEL_NAME, "family": "multimodal"}), encoding="utf-8"
    )
    speech: Dict[str, Any] = {"components": {"backbone": TALKER}}
    if talker_moe is not None:
        speech["talker_moe"] = talker_moe
    topology: Dict[str, Any] = {
        "components": {DECODER: {}, TALKER: {}, VISION: {}},
        "flow": {
            "type": "vlm",
            "generation": {"lm_component": DECODER, "head_component": None},
            "speech": speech,
        },
    }
    defaults: Dict[str, Any] = {}
    if decoder_moe is not None:
        defaults["lm_config"] = decoder_moe
    (cdir / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (cdir / "runtime").mkdir(exist_ok=True)
    (cdir / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    for comp, dag in ((DECODER, decoder_dag), (TALKER, talker_dag)):
        if dag is not None:
            gdir = cdir / "components" / comp
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "graph.json").write_text(json.dumps(dag), encoding="utf-8")
    return cdir, topology, defaults


def _alloc(strategy: str = "single_gpu", device: str = "cpu") -> SimpleNamespace:
    return SimpleNamespace(
        strategy=strategy,
        device=device,
        architecture="x86_64",
        vendor="cpu",
        dtype="float16",
        shard_map={},
        expert_cache_mb=16.0,
        expert_files=False,
        expert_host_pinned_mb=None,
        expert_host_homes=None,
        expert_frequency=None,
    )


def _fused_ops(dag: Dict[str, Any]):
    return [op for op in (dag.get("ops") or {}).values() if op.get("op_type") == "custom::moe_fused"]


# --- 1. Single source of truth in lm_facts & derived_census ---

def test_declared_moe_components_reads_both_lm_config_and_talker_moe(tmp_path):
    cdir, topo, defaults = _make_multimodal_container(
        tmp_path,
        decoder_moe={"num_experts": 8, "norm_topk_prob": False},
        talker_moe={"num_experts": 4, "norm_topk_prob": True},
    )
    assert declared_moe_components(topo, defaults) == {DECODER: False, TALKER: True}
    assert declared_component_moe(topo, defaults, DECODER) is False
    assert declared_component_moe(topo, defaults, TALKER) is True
    assert declared_component_moe(topo, defaults, VISION) is None
    assert declared_component_moe_at_cache(str(cdir), DECODER) is False
    assert declared_component_moe_at_cache(str(cdir), TALKER) is True
    assert declared_component_moe_at_cache(str(cdir), VISION) is None
    assert declared_component_moe_at_cache(str(tmp_path / "missing"), DECODER) is None


def test_declared_moe_components_refuses_missing_norm_topk_prob(tmp_path):
    _, topo, defaults = _make_multimodal_container(
        tmp_path,
        decoder_moe={"num_experts": 8},
    )
    with pytest.raises(ContractRefusal, match="norm_topk_prob"):
        declared_moe_components(topo, defaults)

    _, topo2, defaults2 = _make_multimodal_container(
        tmp_path,
        talker_moe={"num_experts": 8},
    )
    with pytest.raises(ContractRefusal, match="norm_topk_prob"):
        declared_moe_components(topo2, defaults2)


# --- 2. Fused at construction + zero REFUSED RECORD + component named on unrecognized router ---

@pytest.mark.parametrize("branch", _available_branches())
def test_factory_and_build_executor_fuse_declared_moe_at_construction(tmp_path, monkeypatch, caplog, branch):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "cal")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False)
    dec_dag = _toy_moe_dag(DECODER, renorm=False)
    talk_dag = _toy_moe_dag(TALKER, renorm=True)
    cdir, topo, defaults = _make_multimodal_container(
        tmp_path,
        decoder_moe={"num_experts": E, "norm_topk_prob": False},
        talker_moe={"num_experts": E, "norm_topk_prob": True},
        decoder_dag=dec_dag,
        talker_dag=talk_dag,
    )

    # Write a calibration record measured on the FUSED decoder graph.
    tokens = importlib.import_module(f"neurobrix.{branch}.neurotax").moe_tokens()
    fused_ref = detect_and_fuse_moe(copy.deepcopy(dec_dag), "multimodal", norm_topk_prob=False, declared=True, tokens=tokens)
    rec = cal.CalibrationRecord.build(
        MODEL_NAME, DECODER, fused_ref,
        {uid: (50000.0 if uid == "mm.r" else 1.0) for uid in fused_ref["ops"]},
        stimulus={"prompt": "demo"}, passes=1, reference="conservative",
    )
    rec.save(cal.store_path(MODEL_NAME, DECODER, branch))

    mode = _mode_for(branch)
    with caplog.at_level(logging.WARNING):
        ex_dec = ExecutorFactory.create(DECODER, _alloc(), str(cdir), copy.deepcopy(dec_dag), mode=mode)
        ex_talk = ExecutorFactory.create(TALKER, _alloc(), str(cdir), copy.deepcopy(talk_dag), mode=mode)

    assert "REFUSED RECORD" not in caplog.text
    f_dec = _fused_ops(ex_dec._dag)
    f_talk = _fused_ops(ex_talk._dag)
    assert len(f_dec) == 1 and bool(f_dec[0]["attributes"]["norm_topk_prob"]) is False
    assert len(f_talk) == 1 and bool(f_talk[0]["attributes"]["norm_topk_prob"]) is True
    assert ex_dec._moe_declared is True and ex_dec._moe_norm_topk_prob is False
    assert ex_talk._moe_declared is True and ex_talk._moe_norm_topk_prob is True

    # Unrecognised router under declared MoE must raise RuntimeError naming the component.
    bad_dag = _unrecognized_topk_dag(DECODER)
    with pytest.raises(RuntimeError, match=DECODER):
        ExecutorFactory.create(DECODER, _alloc(), str(cdir), bad_dag, mode=mode)


# --- 3. _take_plan (OOM replan to expert_store) keeps custom::moe_fused ---

@pytest.mark.parametrize("branch", _available_branches())
def test_take_plan_rebuilds_declared_moe_executor_fused_for_expert_store(tmp_path, monkeypatch, branch):
    dec_dag = _toy_moe_dag(DECODER, renorm=False)
    cdir, topo, defaults = _make_multimodal_container(
        tmp_path,
        decoder_moe={"num_experts": E, "norm_topk_prob": False},
        decoder_dag=dec_dag,
    )
    mode = _mode_for(branch)
    exec_mod = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor")
    es_mod = importlib.import_module(f"neurobrix.{branch}.strategies.expert_store")

    rt = exec_mod.RuntimeExecutor.__new__(exec_mod.RuntimeExecutor)
    rt.mode = mode
    rt._nbx_path_str = str(cdir)
    rt.pkg = SimpleNamespace(topology=topo, defaults=defaults, cache_path=str(cdir))
    rt._persistent_mode = True
    rt.quantize_weights = None
    rt.drop_original_weights = False
    rt._graph_io = {}
    rt.executors = {}
    rt.plan = SimpleNamespace(components={DECODER: _alloc(strategy="expert_store")})
    rt._load_graph = lambda comp: copy.deepcopy(dec_dag)

    # Simulate _take_plan rebuilding the executor after an OOM without re-entering vlm._configure_moe.
    rebuilt = rt._build_executor(DECODER)
    assert len(_fused_ops(rebuilt._dag)) == 1
    assert bool(_fused_ops(rebuilt._dag)[0]["attributes"]["norm_topk_prob"]) is False

    # Convert fused op to per-expert discrete weight ids (as Ming-Lite-Omni-1.5 has)
    # and prove build_expert_store_state succeeds past the ZERO FALLBACK guard without
    # re-running vlm._configure_moe.
    fused_op = _fused_ops(rebuilt._dag)[0]
    attrs = fused_op["attributes"]
    attrs.pop("stacked_experts", None)
    attrs["expert_gate_weight_ids"] = [f"param::l0.e{i}.gate" for i in range(E)]
    attrs["expert_up_weight_ids"] = [f"param::l0.e{i}.up" for i in range(E)]
    attrs["expert_down_weight_ids"] = [f"param::l0.e{i}.down" for i in range(E)]
    attrs["num_experts"] = E
    attrs["top_k"] = K
    rebuilt._expert_files = False
    rebuilt.expert_host_pinned_mb = None
    rebuilt.expert_host_homes = None
    rebuilt.expert_frequency = None
    from nbxtensor import DType
    rebuilt._weights = {
        tid: SimpleNamespace(shape=(H, F), dtype="float16", nbx_dtype=DType.float16, nbytes=H * F * 2, element_size=lambda: 2, numel=lambda: H * F)
        for tid in (attrs["expert_gate_weight_ids"] + attrs["expert_up_weight_ids"] + attrs["expert_down_weight_ids"])
    }
    monkeypatch.setattr(es_mod, "expert_cache_mb", lambda *_a, **_kw: 16.0)
    monkeypatch.setattr(es_mod, "_attach_routing_record", lambda *_a, **_kw: None)
    fake_store = SimpleNamespace(slots=2, register_layer=lambda *a, **kw: None, pin=lambda *a, **kw: None, enable_device_decode=lambda *a, **kw: None)
    monkeypatch.setattr(es_mod, "_hold_experts_on_cards", lambda *a, **kw: {})
    monkeypatch.setattr(es_mod, "_setup_host_and_cache", lambda *a, **kw: 0)
    monkeypatch.setattr(es_mod, "card_residency_applies", lambda *a, **kw: False)
    if branch == "pytorch":
        import neurobrix.pytorch.core.runtime.graph.expert_store as _pt_es
        monkeypatch.setattr(_pt_es, "TorchExpertStore", lambda *a, **kw: fake_store)
    else:
        import neurobrix.triton.expert_store as _tr_es
        from tests.unit.runtime.stated_hardware import state_the_cards_rates
        monkeypatch.setattr(_tr_es, "NBXExpertStore", lambda *a, **kw: fake_store)
        state_the_cards_rates(monkeypatch.setattr)
    fake_z3 = SimpleNamespace(
        exec_device="cpu",
        context=SimpleNamespace(allocations={DECODER: {"expert_cache_mb": 16.0}}),
        _ratchet={},
        _snapshot_cpu_originals=lambda ex, blks: {
            tid: ex._weights[tid] for e in blks.values() for tid in e.get("weight_tensor_ids", []) if tid in ex._weights
        },
        _host_bytes=lambda entry, originals: sum(originals[t].nbytes for t in entry.get("weight_tensor_ids", []) if t in originals),
        _resident_budget_mb=lambda _c: 64.0,
        _prefetch_block=lambda *a, **kw: None,
        _wait_for_block=lambda *a, **kw: None,
        _install_block_on_arena=lambda *a, **kw: None,
    )
    state = es_mod.build_expert_store_state(fake_z3, DECODER, rebuilt, SimpleNamespace(), branch == "triton", {}, 0, 0, None)
    assert state is not None and state["expert_store"] is fake_store


# --- 4. reload_from_source_graph & reload_component_contract & normalize_for_container ---

@pytest.mark.parametrize("branch", _available_branches())
def test_reload_from_source_graph_and_reload_component_contract_preserve_fusion(tmp_path, monkeypatch, branch):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "cal")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False)
    dec_dag = _toy_moe_dag(DECODER, renorm=False)
    cdir, topo, defaults = _make_multimodal_container(
        tmp_path,
        decoder_moe={"num_experts": E, "norm_topk_prob": False},
        decoder_dag=dec_dag,
    )
    mode = _mode_for(branch)
    norm_mod = importlib.import_module(f"neurobrix.{branch}.core.optim.passes.normalize")
    tokens = importlib.import_module(f"neurobrix.{branch}.neurotax").moe_tokens()

    # Plan-time fingerprint (as PrismSolver._normalized_for_cut computes it on the fused graph).
    fused_ref = detect_and_fuse_moe(copy.deepcopy(dec_dag), "declared", norm_topk_prob=False, declared=True, tokens=tokens)
    pkg = SimpleNamespace(topology=topo, defaults=defaults, cache_path=str(cdir))
    planned_fp = graph_fingerprint(
        norm_mod.normalize_for_container(fused_ref, mode, "", pkg, DECODER, "float16")
    )
    # normalize_for_container on RAW source graph resolves declared_moe from container -> identical fingerprint!
    reloaded_fp = graph_fingerprint(
        norm_mod.normalize_for_container(copy.deepcopy(dec_dag), mode, "multimodal", pkg, DECODER, "float16")
    )
    assert reloaded_fp == planned_fp

    # Executor built via factory: reload_component_contract must NOT trigger a spurious replan and must stay fused.
    ex = ExecutorFactory.create(DECODER, _alloc(), str(cdir), copy.deepcopy(dec_dag), mode=mode)
    replan_called = []
    rt = SimpleNamespace(
        executors={DECODER: ex},
        replan=SimpleNamespace(solve=lambda: replan_called.append(True)),
        plan=SimpleNamespace(layer_stream_graph={DECODER: planned_fp}, operation_split={}),
        mode=mode,
        family="multimodal",
        pkg=pkg,
        refresh_component_tiling=lambda c: None,
    )
    reload_component_contract(rt, DECODER, norm_mod.normalize_for_container)
    assert replan_called == []
    f_after = _fused_ops(ex._dag)
    assert len(f_after) == 1 and bool(f_after[0]["attributes"]["norm_topk_prob"]) is False

    # Standalone GraphExecutor (outside factory) configured via set_moe_config also stays fused across reload_from_source_graph.
    standalone = GraphExecutor(family="multimodal", vendor="cpu", arch="x86_64", device="cpu", dtype="float16", mode=mode)
    standalone.load_graph_from_dict(copy.deepcopy(dec_dag))
    assert _fused_ops(standalone._dag) == []
    standalone.set_moe_config(norm_topk_prob=False)
    assert len(_fused_ops(standalone._dag)) == 1
    standalone.reload_from_source_graph()
    f_standalone = _fused_ops(standalone._dag)
    assert len(f_standalone) == 1 and bool(f_standalone[0]["attributes"]["norm_topk_prob"]) is False


# --- 5. PrismSolver._moe_declaration & _graph_as_executed for talker_moe and non-decoder components ---

@pytest.mark.parametrize("branch", _available_branches())
def test_prism_moe_declaration_handles_talker_moe_and_isolates_non_decoder(tmp_path, branch):
    solver_mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    solver = solver_mod.PrismSolver.__new__(solver_mod.PrismSolver)

    dec_dag = _toy_moe_dag(DECODER, renorm=False)
    talk_dag = _toy_moe_dag(TALKER, renorm=True)
    vis_dag = _toy_moe_dag(VISION, renorm=True)

    # Case A: dense lm_config, MoE talker_moe (norm_topk_prob=True)
    cdir_a, _, _ = _make_multimodal_container(
        tmp_path / "case_a",
        decoder_moe={"num_experts": None},
        talker_moe={"num_experts": E, "norm_topk_prob": True},
    )
    cont_a = SimpleNamespace(cache_path=cdir_a)
    assert solver._moe_declaration(dec_dag, cont_a) is None
    assert solver._moe_declaration(talk_dag, cont_a) is True
    assert solver._moe_declaration(vis_dag, cont_a) is None
    exec_talk = solver._graph_as_executed(SimpleNamespace(graph=talk_dag, name=TALKER), cont_a)
    assert len(_fused_ops(exec_talk.graph)) == 1
    assert bool(_fused_ops(exec_talk.graph)[0]["attributes"]["norm_topk_prob"]) is True

    # Case B: MoE decoder (norm_topk_prob=False) + MoE talker (norm_topk_prob=True) + vision with topk
    cdir_b, _, _ = _make_multimodal_container(
        tmp_path / "case_b",
        decoder_moe={"num_experts": E, "norm_topk_prob": False},
        talker_moe={"num_experts": E, "norm_topk_prob": True},
    )
    cont_b = SimpleNamespace(cache_path=cdir_b)
    assert solver._moe_declaration(dec_dag, cont_b) is False
    assert solver._moe_declaration(talk_dag, cont_b) is True
    assert solver._moe_declaration(vis_dag, cont_b) is None

    # Case C: missing norm_topk_prob in talker_moe or lm_config -> explicit refusal
    cdir_c, _, _ = _make_multimodal_container(
        tmp_path / "case_c",
        decoder_moe={"num_experts": E},
        talker_moe={"num_experts": E},
    )
    cont_c = SimpleNamespace(cache_path=cdir_c)
    with pytest.raises((ContractRefusal, RuntimeError), match="norm_topk_prob"):
        solver._moe_declaration(dec_dag, cont_c)
    with pytest.raises((ContractRefusal, RuntimeError), match="norm_topk_prob"):
        solver._moe_declaration(talk_dag, cont_c)
