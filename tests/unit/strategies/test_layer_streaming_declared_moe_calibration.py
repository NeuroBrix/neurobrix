"""Declared MoE late fusion (set_moe_config) precision-contract re-resolution,
LayerStreamingStrategy alignment under declared_moe, and explicit errors for
missing drop_op_uid_interceptors (card #4015, A1-A6).
"""
from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from neurobrix import branch_door
from neurobrix.core.dtype import calibration as cal
from neurobrix.core.optim.passes.normalize import graph_fingerprint
from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.core.runtime.precision_contract import measured_by_this_run
from neurobrix.core.runtime.sequence_steps import SEQUENCE_KEYS

COMP = "model.language_model"
MODEL_NAME = "demo_moe_vlm"
B, S, H, F, E, K = 1, 2, 8, 4, 4, 2
T = B * S


def _t(tid: str) -> Dict[str, Any]:
    return {"type": "tensor", "tensor_id": tid}


def _s(v: Any) -> Dict[str, Any]:
    return {"type": "scalar", "value": v}


def _l(v: Any) -> Dict[str, Any]:
    return {"type": "list", "value": v}


def _toy_moe_dag(dtype: str = "float16") -> Dict[str, Any]:
    """Minimal unfused MoE DAG (softmax-first stacked experts + trailing mm) that
    detect_and_fuse_moe fuses for real into custom::moe_fused when declared=True."""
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
    op("sum.0", "aten::sum", [_t("scores"), _l([-1]), _s(True)], [tensor("ssum", [T, 1], "float32")])
    op("div.0", "aten::div", [_t("scores"), _t("ssum")], [tensor("sdiv", [T, K], "float32")])
    op("cast.w", "aten::_to_copy", [_t("sdiv")], [tensor("wcast", [T, K], dtype)],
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
        "component_name": COMP,
        "torch_dtype": dtype,
        "symbolic_context": {},
        "tensors": tensors,
        "ops": ops,
        "execution_order": order,
        "input_tensor_ids": ["input::h", "input::res"],
        "output_tensor_ids": ["out"],
    }


def _make_container(tmp_path: Path, dag: Dict[str, Any]) -> Path:
    cdir = tmp_path / MODEL_NAME
    gdir = cdir / "components" / COMP
    gdir.mkdir(parents=True, exist_ok=True)
    (cdir / "manifest.json").write_text(json.dumps({"model_name": MODEL_NAME}), encoding="utf-8")
    (gdir / "graph.json").write_text(json.dumps(dag), encoding="utf-8")
    return cdir


def _fused_dag_for(branch: str, raw_dag: Dict[str, Any]) -> Dict[str, Any]:
    tokens = importlib.import_module(f"neurobrix.{branch}.neurotax").moe_tokens()
    return detect_and_fuse_moe(copy.deepcopy(raw_dag), "multimodal", norm_topk_prob=True, declared=True, tokens=tokens)


def _save_fused_record(branch: str, fused_dag: Dict[str, Any]) -> Path:
    # mm.r exceeds fp16 island bound -> pinned fp32; mm.tail stays narrowable fp16.
    max_abs = {uid: (50000.0 if uid == "mm.r" else 1.0) for uid in fused_dag["ops"]}
    rec = cal.CalibrationRecord.build(
        MODEL_NAME, COMP, fused_dag, max_abs,
        stimulus={"prompt": "demo"}, passes=1, reference="conservative",
    )
    path = cal.store_path(MODEL_NAME, COMP, branch)
    rec.save(path)
    return path


@pytest.fixture(autouse=True)
def _isolated_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "cal_store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False)
    cal._DECODING.clear()
    for env_key in ("NBX_FP16_ACTIVATIONS", "NBX_PRECISION_HEADROOM_BITS", "NBX_PRECISION_ISLANDS"):
        monkeypatch.delenv(env_key, raising=False)
    yield
    cal._ACTIVE = None
    cal._EVERY = False
    cal._DECODING.clear()


def _new_executor(cdir: Path, dag: Dict[str, Any], mode: str, dtype: str = "float16") -> GraphExecutor:
    ex = GraphExecutor(
        device="cuda:0",
        dtype=dtype,
        mode=mode,
        family="multimodal",
        vendor="nvidia",
        arch="volta",
    )
    ex._component_name = COMP
    ex._cache_path = str(cdir)
    ex.load_graph_from_dict(copy.deepcopy(dag))
    return ex


def test_pytorch_set_moe_config_discards_unfused_census_and_resolves_calibrated(tmp_path):
    pytest.importorskip("torch")
    branch_door.choose("compiled")
    raw = _toy_moe_dag("float16")
    cdir = _make_container(tmp_path, raw)
    fused_ref = _fused_dag_for("pytorch", raw)
    rec_path = _save_fused_record("pytorch", fused_ref)
    rec_bytes_before = rec_path.read_bytes()

    ex = _new_executor(cdir, raw, mode="compiled", dtype="float16")
    # Initial unfused load refused the fused record -> conservative + enrolled unfused census.
    assert ex._dtype_engine.precision_contract()[0] is False
    assert cal.census_exists(COMP, str(cdir)) is True

    # Seed what a compile of the unfused graph leaves in it, a compiled sequence, and contract caches from unfused graph (A2/A3).
    dropped_slots = []
    ex._dag.update({key: {"stale": True} for key in SEQUENCE_KEYS})
    ex._compiled_seq = SimpleNamespace(drop_slots=lambda weights=False: dropped_slots.append(weights))
    ex._contract_at_first_compile = {str(ex._dtype_engine.compute_dtype): (True, frozenset({"stale.op"}), frozenset())}
    ex._unpinned = (raw, (False, frozenset(), frozenset()))
    ex._contract_is_short = True

    ex.set_moe_config(norm_topk_prob=True)

    safe, fp32_uids, narrow_uids = ex._dtype_engine.precision_contract()
    assert safe is True
    assert "mm.r" in fp32_uids
    assert "mm.tail" not in fp32_uids
    assert "moe_fused::block.0" in narrow_uids
    assert cal.census_exists(COMP, str(cdir)) is False
    assert rec_path.read_bytes() == rec_bytes_before
    assert not set(SEQUENCE_KEYS) & set(ex._dag)
    assert dropped_slots == [True] and ex._compiled_seq is None
    # The contract of the fused graph is kept: asked again once a compile has rewritten the graph, it is the same.
    assert "stale.op" not in fp32_uids
    whole = ex._dag
    ex._dag = {**whole, "ops": {}, "execution_order": []}
    assert ex.precision_contract(ex._dtype_engine.compute_dtype, measure=True) == (safe, fp32_uids, narrow_uids)
    ex._dag = whole
    assert "_unpinned" not in ex.__dict__
    assert ex._contract_is_short is False

    # Second set_moe_config is an idempotent no-op (A5): does not drop a newly built sequence.
    second_drops = []
    sentinel_seq = SimpleNamespace(drop_slots=lambda weights=False: second_drops.append(weights))
    ex._compiled_seq = sentinel_seq
    ex.set_moe_config(norm_topk_prob=True)
    assert ex._compiled_seq is sentinel_seq
    assert second_drops == []
    assert ex._dtype_engine.precision_contract() == (safe, fp32_uids, narrow_uids)


def test_pytorch_set_moe_config_without_record_enrolls_fused_census(tmp_path):
    pytest.importorskip("torch")
    branch_door.choose("compiled")
    raw = _toy_moe_dag("float16")
    cdir = _make_container(tmp_path, raw)
    fused_ref = _fused_dag_for("pytorch", raw)

    ex = _new_executor(cdir, raw, mode="compiled", dtype="float16")
    unfused_sig = cal.active_census(COMP, str(cdir)).signature
    assert unfused_sig == cal.graph_signature(raw)

    ex.set_moe_config(norm_topk_prob=True)

    assert ex._dtype_engine.precision_contract()[0] is False
    assert cal.census_exists(COMP, str(cdir)) is True
    fused_census = cal.active_census(COMP, str(cdir))
    assert fused_census.signature == cal.graph_signature(fused_ref)
    assert fused_census.signature != unfused_sig


def test_pytorch_set_moe_config_preserves_preexisting_census(tmp_path):
    pytest.importorskip("torch")
    branch_door.choose("compiled")
    raw = _toy_moe_dag("float16")
    cdir = _make_container(tmp_path, raw)
    fused_ref = _fused_dag_for("pytorch", raw)
    _save_fused_record("pytorch", fused_ref)

    assert cal.enroll(str(cdir), COMP, raw) is True
    preexisting = cal.active_census(COMP, str(cdir))

    ex = _new_executor(cdir, raw, mode="compiled", dtype="float16")
    ex.set_moe_config(norm_topk_prob=True)

    assert cal.census_exists(COMP, str(cdir)) is True
    assert cal.active_census(COMP, str(cdir)) is preexisting
    assert ex._dtype_engine.precision_contract()[0] is False


def test_pytorch_set_moe_config_preserves_calibration_session(tmp_path):
    pytest.importorskip("torch")
    branch_door.choose("compiled")
    raw = _toy_moe_dag("float16")
    cdir = _make_container(tmp_path, raw)
    fused_ref = _fused_dag_for("pytorch", raw)
    _save_fused_record("pytorch", fused_ref)

    cal.begin_calibration()
    ex = _new_executor(cdir, raw, mode="compiled", dtype="float16")
    ex.set_moe_config(norm_topk_prob=True)

    assert cal.calibrating() is True
    assert cal.active_census(COMP, str(cdir)).signature == cal.graph_signature(fused_ref)
    assert ex._dtype_engine.precision_contract()[0] is False


def test_triton_set_moe_config_drops_precompiled_sequence_and_caches(tmp_path, monkeypatch):
    branch_door.choose("triton")
    raw = _toy_moe_dag("float16")
    cdir = _make_container(tmp_path, raw)
    fused_ref = _fused_dag_for("triton", raw)
    rec_path = _save_fused_record("triton", fused_ref)
    rec_bytes_before = rec_path.read_bytes()

    ex = _new_executor(cdir, raw, mode="triton", dtype="float16")
    assert ex._dtype_engine is None
    # Simulate an early compile before set_moe_config on the unfused graph.
    assert ex.precision_contract("float16", measure=True, at_compile=True)[0] is False
    assert cal.census_exists(COMP, str(cdir)) is True

    dropped_triton = []
    ex._triton_seq = SimpleNamespace(slot_store=None)
    monkeypatch.setattr(ex, "_drop_triton_sequence", lambda: (dropped_triton.append(True), setattr(ex, "_triton_seq", None)))
    ex._unpinned = (raw, (False, frozenset(), frozenset()))
    ex._dag.update({key: {"stale": True} for key in SEQUENCE_KEYS})

    ex.set_moe_config(norm_topk_prob=True)

    assert dropped_triton == [True] and ex._triton_seq is None
    assert "_contract_at_first_compile" not in ex.__dict__
    assert "_unpinned" not in ex.__dict__
    assert ex._contract_is_short is None
    assert not set(SEQUENCE_KEYS) & set(ex._dag)
    assert cal.census_exists(COMP, str(cdir)) is False
    assert rec_path.read_bytes() == rec_bytes_before

    safe, fp32_uids, narrow_uids = ex.precision_contract("float16", measure=True, at_compile=True)
    assert safe is True
    assert "mm.r" in fp32_uids
    assert "mm.tail" not in fp32_uids
    assert "moe_fused::block.0" in narrow_uids


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_layer_streaming_declared_moe_aligns_cut_and_segments_calibration(tmp_path, monkeypatch, branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    mode = "compiled" if branch == "pytorch" else "triton"

    raw = _toy_moe_dag("float16")
    cdir = _make_container(tmp_path, raw)
    fused_ref = _fused_dag_for(branch, raw)
    rec_path = _save_fused_record(branch, fused_ref)
    rec_bytes_before = rec_path.read_bytes()

    norm_mod = importlib.import_module(f"neurobrix.{branch}.core.optim.passes.normalize")
    ls_mod = importlib.import_module(f"neurobrix.{branch}.strategies.layer_streaming")
    pkg = SimpleNamespace(cache_path=str(cdir))

    # Plan-time cut (Prism solver fuses declared MoE BEFORE normalize_for_container).
    planned_dag = norm_mod.normalize_for_container(
        copy.deepcopy(fused_ref), mode, "multimodal", pkg, COMP, "float16"
    )
    planned_fp = graph_fingerprint(planned_dag)
    order = list(planned_dag["execution_order"])
    # Split into 2 segments: MoE block up to add, then tail view + mm.
    add_idx = order.index("add")
    bounds = [(order[0], order[add_idx]), (order[add_idx + 1], order[-1])]

    base = _new_executor(cdir, raw, mode=mode, dtype="float16")
    ctx = SimpleNamespace(
        component_executors={COMP: base},
        layer_segments={COMP: bounds},
        layer_graphs={COMP: planned_fp},
        layer_moe={COMP: True},
        layer_chunks={},
        layer_resident={},
        layer_swapped=frozenset(),
        layer_host_held={},
        topology={},
        cache_path=str(cdir),
        nbx_path=str(cdir),
    )
    strat = ls_mod.LayerStreamingStrategy(ctx, "layer_streaming")
    monkeypatch.setattr(strat, "_nbx_path", lambda _n: str(cdir))
    monkeypatch.setattr(strat, "_ensure_flow_reads", lambda *a: None)

    assert strat.install_for_executor(COMP, base) is True
    pieces = strat._installed_pieces[COMP]
    assert len(pieces) == 2

    # Base DAG is now fused, no unfused census left, cut matches Prism fingerprint.
    assert cal.census_exists(COMP, str(cdir)) is False
    assert measured_by_this_run(str(cdir), COMP, base._dag, "float16") is False
    assert graph_fingerprint(strat._graph_prism_cut(COMP, base)) == planned_fp
    assert rec_path.read_bytes() == rec_bytes_before

    # Whole component and every segment executor share the exact calibrated contract.
    whole_contract = base.precision_contract("float16", at_compile=True)
    assert whole_contract[0] is True
    assert "mm.r" in whole_contract[1]
    assert "mm.tail" not in whole_contract[1]
    assert "moe_fused::block.0" in whole_contract[2]
    for seg in pieces:
        assert seg._contract_from is base
        assert seg.precision_contract("float16", at_compile=True) == whole_contract
        if branch == "pytorch":
            assert seg._dtype_engine.precision_contract() == whole_contract

    # Flow's subsequent set_moe_config(True) is idempotent.
    base_dag_ops_before = list(base._dag["execution_order"])
    base.set_moe_config(norm_topk_prob=True)
    assert list(base._dag["execution_order"]) == base_dag_ops_before
    assert base.precision_contract("float16", at_compile=True) == whole_contract


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_missing_drop_op_uid_interceptors_raises_explicit_error(branch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    ls_mod = importlib.import_module(f"neurobrix.{branch}.strategies.layer_streaming")
    cp_mod = importlib.import_module(f"neurobrix.{branch}.strategies.chunked_piece")

    class _NoDropPiece:
        def __init__(self):
            self._dag = {"execution_order": ["sdpa::0"]}
        def register_op_uid_interceptors(self, *a, **kw):
            pass

    base = GraphExecutor.__new__(GraphExecutor)
    base._op_uid_interceptors = {}
    base._op_uid_groups = []
    base._op_uid_planned = set()
    base._op_uid_followers = {}
    base._op_uid_drop_followers = {}
    base._op_followers = {}
    base._triton_followers = {}
    base._pending_triton_uid_interceptors = {}
    base._compiled_seq = None
    base._triton_seq = None

    ls_mod.LayerStreamingStrategy._forward_operation_split("dec", base, [_NoDropPiece()])
    base.register_op_uid_interceptors({"sdpa::0": lambda: None})
    with pytest.raises(RuntimeError, match="_NoDropPiece.*drop_op_uid_interceptors"):
        base.drop_op_uid_interceptors(["sdpa::0"])

    class _NoDropHolder:
        pass

    cp = object.__new__(cp_mod.ChunkedPiece)
    cp._axis = SimpleNamespace(order=["in::0", "out::0"])
    cp._first = 0
    cp._last = 0
    cp._holder = _NoDropHolder()
    with pytest.raises(RuntimeError, match="_NoDropHolder.*drop_op_uid_interceptors"):
        cp.drop_op_uid_interceptors(["out::0"])


def test_triton_drop_uid_owner_missing_method_raises_explicit_error():
    from neurobrix.triton.core.runtime.executor import _drop_triton_uid_owner

    class _Owner:
        def hook(self):
            pass

    class _NoDropExecutor:
        pass

    owner = _Owner()
    ex = _NoDropExecutor()
    ex._op_uid_interceptors = {"sdpa::0": owner.hook}
    with pytest.raises(RuntimeError, match="_NoDropExecutor.*drop_op_uid_interceptors"):
        _drop_triton_uid_owner(ex, ex.__dict__, owner)
