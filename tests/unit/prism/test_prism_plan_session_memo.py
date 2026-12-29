"""Session-scoped memoization for PrismSolver (both branches, zero global cache).

Covers:
- Exact call counting (1 call per graph/component) across multi-attempt `solve` / `solve_smart`
  and multi-rung `keeps_fusions=True` sessions for:
  * `liveness.last_uses` (via `profiler.dag_last_uses`)
  * `calibration.fp32_contract_op_uids` (via `runtime_widths.plan_time_contract`)
  * `lm_facts.cross_attention_uids` (via `ActivationProfiler._cross_attention_uids`)
  * `weight_presence.read_weights_index` (via `expert_topology.can_read_discrete_expert_files`)
  * `block_parser.parse_blocks` / `parse_blocks_from_index` (via `PrismSolver._parse_blocks`)
  * `runtime/defaults.json` reads (via `PrismSolver._read_defaults`)
  * `speech_model.topology_as_asked` (via `PrismSolver._flow_topology`)
  * `weights_index.json` reads in `_stored_dtypes_by_component` and `_weight_sizes_by_component`
- Complete purge of `_declared_plan_memo` on exit of `solve` / `solve_smart` when `keeps_fusions=False`
  (normal exit and exception), leaving zero strong references to graphs.
- Zero global caching outside an active session (`active_plan_memo() is None`): in-place graph
  mutations and on-disk JSON edits are immediately observed.
- Preservation of `AbsentWeightError` in `can_read_discrete_expert_files` (never cached).
- Downstream live evaluation in `plan_time_contract` (`compute_dtype`, env var, `flow`).
"""
from __future__ import annotations

import copy
import gc
import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest


def _branch_modules(branch: str):
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.prism import expert_topology as et_mod
        from neurobrix.pytorch.prism import plan_cache as pc_mod
        from neurobrix.pytorch.prism import profiler as prof_mod
        from neurobrix.pytorch.prism import runtime_widths as rw_mod
        from neurobrix.pytorch.prism import solver as solver_mod
        from neurobrix.pytorch.prism import block_parser as bp_mod
        return {
            "et_mod": et_mod,
            "pc_mod": pc_mod,
            "prof_mod": prof_mod,
            "rw_mod": rw_mod,
            "solver_mod": solver_mod,
            "bp_mod": bp_mod,
            "engine": "compiled",
        }
    from neurobrix.triton.prism import expert_topology as et_mod
    from neurobrix.triton.prism import plan_cache as pc_mod
    from neurobrix.triton.prism import profiler as prof_mod
    from neurobrix.triton.prism import runtime_widths as rw_mod
    from neurobrix.triton.prism import solver as solver_mod
    from neurobrix.triton.prism import block_parser as bp_mod
    return {
        "et_mod": et_mod,
        "pc_mod": pc_mod,
        "prof_mod": prof_mod,
        "rw_mod": rw_mod,
        "solver_mod": solver_mod,
        "bp_mod": bp_mod,
        "engine": "triton",
    }


def _make_dag() -> Dict[str, Any]:
    return {
        "component_name": "model",
        "input_tensor_ids": ["x"],
        "output_tensor_ids": ["y"],
        "execution_order": ["op_0", "op_1"],
        "tensors": {
            "x": {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False},
            "w0": {"shape": [8, 8], "dtype": "float16", "is_weight": True, "weight_key": "layers.0.w"},
            "h": {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False},
            "w1": {"shape": [8, 8], "dtype": "float16", "is_weight": True, "weight_key": "layers.1.w"},
            "y": {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False},
        },
        "ops": {
            "op_0": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["x", "w0"],
                "output_tensor_ids": ["h"],
                "args": [],
                "kwargs": {},
            },
            "op_1": {
                "op_type": "aten::linear",
                "input_tensor_ids": ["h", "w1"],
                "output_tensor_ids": ["y"],
                "args": [],
                "kwargs": {},
            },
        },
    }


def _make_container_dir(tmp_path: Path, *, dtype: str = "float16") -> Path:
    comp_dir = tmp_path / "components" / "model"
    comp_dir.mkdir(parents=True)
    idx = {
        "tensors": {
            "layers.0.experts.0.w": {"dtype": dtype, "size_bytes": 1024, "file": "model.safetensors"},
            "layers.0.w": {"dtype": dtype, "size_bytes": 512, "file": "model.safetensors"},
        }
    }
    (comp_dir / "weights_index.json").write_text(json.dumps(idx), encoding="utf-8")
    rt_dir = tmp_path / "runtime"
    rt_dir.mkdir(parents=True)
    (rt_dir / "defaults.json").write_text(json.dumps({"boundary_ratio": 0.5, "nested": {"a": 1}}), encoding="utf-8")
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"kind": "autoregressive", "phases": [["model"]]}}), encoding="utf-8")
    return tmp_path


def _make_topo(et_mod):
    from neurobrix.triton.prism.expert_topology import RoutedLayer
    layer = RoutedLayer(op_uid="moe_fused::0", block=0, n_experts=1, top_k=1, norm_topk_prob=True, expert_bytes=1,
                        shared_bytes=0, key="layers.0", expert_weight_names=("layers.0.experts.0.w",))
    return SimpleNamespace(component="model", layers=(layer,))


class _TrackableDag(dict):
    """Dict subclass supporting weakref to verify zero retained graph references after purge."""


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_session_memo_counts_and_purge_on_solve_and_solve_smart(branch, tmp_path, monkeypatch):
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    prof_mod = mods["prof_mod"]
    rw_mod = mods["rw_mod"]
    et_mod = mods["et_mod"]
    bp_mod = mods["bp_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver

    from neurobrix.core.dtype import calibration as cal_mod
    from neurobrix.core.runtime import liveness as liv_mod
    from neurobrix.core.runtime import lm_facts as lmf_mod
    from neurobrix.core.runtime import speech_model as sm_mod
    from neurobrix.nbx import weight_presence as wp_mod

    counts = {k: 0 for k in ("last_uses", "fp32", "cross_attn", "weights_index", "parse_blocks", "topology")}

    orig_last_uses = liv_mod.last_uses
    orig_fp32 = cal_mod.fp32_contract_op_uids
    orig_cross = lmf_mod.cross_attention_uids
    orig_rwi = wp_mod.read_weights_index
    orig_topo = sm_mod.topology_as_asked

    def spy_last_uses(*a, **kw):
        counts["last_uses"] += 1
        return orig_last_uses(*a, **kw)

    def spy_fp32(*a, **kw):
        counts["fp32"] += 1
        return orig_fp32(*a, **kw)

    def spy_cross(*a, **kw):
        counts["cross_attn"] += 1
        return orig_cross(*a, **kw)

    def spy_rwi(*a, **kw):
        counts["weights_index"] += 1
        return orig_rwi(*a, **kw)

    def spy_parse_blocks(*a, **kw):
        counts["parse_blocks"] += 1
        return {"blocks": {0: ["layers.0.w"]}, "block_sizes": {0: 1.0}, "key_sizes": {"layers.0.w": 512}}

    def spy_topo(*a, **kw):
        counts["topology"] += 1
        return orig_topo(*a, **kw)

    monkeypatch.setattr(liv_mod, "last_uses", spy_last_uses)
    monkeypatch.setattr(cal_mod, "fp32_contract_op_uids", spy_fp32)
    monkeypatch.setattr(lmf_mod, "cross_attention_uids", spy_cross)
    monkeypatch.setattr(wp_mod, "read_weights_index", spy_rwi)
    monkeypatch.setattr(bp_mod, "parse_blocks", spy_parse_blocks)
    monkeypatch.setattr(sm_mod, "topology_as_asked", spy_topo)
    monkeypatch.setattr(et_mod, "can_drop_pages", lambda: True)

    base = _make_container_dir(tmp_path)
    container = SimpleNamespace(cache_path=base, has_preloaded_plan_metadata=False,
                                get_component=lambda name: SimpleNamespace(graph={"ops": {}}))
    topo = _make_topo(et_mod)
    dag = _TrackableDag(_make_dag())
    dag_ref = weakref.ref(dag)

    solver = PrismSolver()
    assert pc_mod.active_plan_memo() is None

    # Simulate nested solve_smart -> solve reentrancy (as in real planning)
    with pc_mod.use_plan_session_memo(solver):
        assert pc_mod.active_plan_memo() is not None
        with pc_mod.use_plan_session_memo(solver):
            # 1. dag_last_uses: 3 calls -> 1 underlying last_uses; caller mutation isolated
            lu1 = prof_mod.dag_last_uses(dag)
            lu1["injected"] = "bad"
            lu2 = prof_mod.dag_last_uses(dag)
            assert "injected" not in lu2
            assert prof_mod.dag_last_uses(dag) == lu2

            # 2. fp32_contract_op_uids via plan_time_contract: 3 calls -> 1 underlying call
            c1 = rw_mod.plan_time_contract(base, "model", dag, "float16")
            c2 = rw_mod.plan_time_contract(base, "model", dag, "bfloat16")
            c3 = rw_mod.plan_time_contract(base, "model", dag, "float32")
            assert c1.fp32_op_uids == c2.fp32_op_uids
            assert c3.fp32_op_uids == frozenset()

            # 3. cross_attention_uids across distinct ActivationProfiler instances
            p1 = prof_mod.ActivationProfiler(dag)
            p2 = prof_mod.ActivationProfiler(dag)
            assert p1._cross_attention_uids() == p2._cross_attention_uids()

            # 4. can_read_discrete_expert_files -> read_weights_index called once
            assert (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"])) is True
            assert (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"])) is True

            # 5. _parse_blocks called 3 times -> 1 underlying parse_blocks; top-level mutation isolated
            b1 = solver._parse_blocks(container, "model")
            b1["injected"] = True
            b2 = solver._parse_blocks(container, "model")
            assert "injected" not in b2

            # 6. _read_defaults + deepcopy isolation
            d1 = solver._read_defaults(container)
            d1["nested"]["a"] = 999
            d2 = solver._read_defaults(container)
            assert d2["nested"]["a"] == 1

            # 7. _flow_topology: one value shared by every reader, refused to a writer at any depth
            t1 = solver._flow_topology(container)
            assert solver._flow_topology(container) is t1
            with pytest.raises(TypeError, match="shared by every reader"):
                t1["injected"] = True
            with pytest.raises(TypeError, match="shared by every reader"):
                t1["flow"]["phases"][0].append("injected")
            own = copy.deepcopy(t1)
            own["flow"]["phases"][0].append("injected")
            assert t1["flow"]["phases"] == [["model"]]

            # 8. _stored_dtypes_by_component & _weight_sizes_by_component isolation
            sd1 = solver._stored_dtypes_by_component(container)
            sd1["model"].add("float64")
            sd2 = solver._stored_dtypes_by_component(container)
            assert "float64" not in sd2["model"]

            ws1 = solver._weight_sizes_by_component(container)
            ws1["model"]["extra"] = 123
            ws2 = solver._weight_sizes_by_component(container)
            assert "extra" not in ws2["model"]

        # After inner context exits, outer session is STILL active and NOT purged yet
        assert pc_mod.active_plan_memo() is not None
        assert "_declared_plan_memo" in solver.__dict__
        prof_mod.dag_last_uses(dag)
        (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"]))

    # After outer context exits, session is inactive and _declared_plan_memo is purged
    assert pc_mod.active_plan_memo() is None
    assert "_declared_plan_memo" not in solver.__dict__
    assert "_plan_memo_depth" not in solver.__dict__

    for k, v in counts.items():
        assert v == 1, f"{branch}: expected 1 call for {k}, got {v}"

    # Verify zero strong references retained to dag after session exit
    del p1, p2, dag
    gc.collect()
    assert dag_ref() is None, f"{branch}: dag was retained after session exit"


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_kept_plan_memo_reused_across_rungs_and_purged_on_exception(branch, tmp_path, monkeypatch):
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    prof_mod = mods["prof_mod"]
    rw_mod = mods["rw_mod"]
    et_mod = mods["et_mod"]
    bp_mod = mods["bp_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver

    from neurobrix.core.dtype import calibration as cal_mod
    from neurobrix.core.runtime import liveness as liv_mod
    from neurobrix.core.runtime import lm_facts as lmf_mod
    from neurobrix.core.runtime import speech_model as sm_mod
    from neurobrix.nbx import weight_presence as wp_mod

    counts = {k: 0 for k in ("last_uses", "fp32", "cross_attn", "weights_index", "parse_blocks", "topology")}

    orig_last_uses = liv_mod.last_uses
    orig_fp32 = cal_mod.fp32_contract_op_uids
    orig_cross = lmf_mod.cross_attention_uids
    orig_rwi = wp_mod.read_weights_index
    orig_topo = sm_mod.topology_as_asked

    monkeypatch.setattr(liv_mod, "last_uses", lambda *a, **kw: (counts.__setitem__("last_uses", counts["last_uses"] + 1) or orig_last_uses(*a, **kw)))
    monkeypatch.setattr(cal_mod, "fp32_contract_op_uids", lambda *a, **kw: (counts.__setitem__("fp32", counts["fp32"] + 1) or orig_fp32(*a, **kw)))
    monkeypatch.setattr(lmf_mod, "cross_attention_uids", lambda *a, **kw: (counts.__setitem__("cross_attn", counts["cross_attn"] + 1) or orig_cross(*a, **kw)))
    monkeypatch.setattr(wp_mod, "read_weights_index", lambda *a, **kw: (counts.__setitem__("weights_index", counts["weights_index"] + 1) or orig_rwi(*a, **kw)))
    monkeypatch.setattr(bp_mod, "parse_blocks", lambda *a, **kw: (counts.__setitem__("parse_blocks", counts["parse_blocks"] + 1) or {"blocks": {}}))
    monkeypatch.setattr(sm_mod, "topology_as_asked", lambda *a, **kw: (counts.__setitem__("topology", counts["topology"] + 1) or orig_topo(*a, **kw)))
    monkeypatch.setattr(et_mod, "can_drop_pages", lambda: True)

    base = _make_container_dir(tmp_path)
    container = SimpleNamespace(cache_path=base, has_preloaded_plan_metadata=False)
    topo = _make_topo(et_mod)
    dag = _make_dag()

    # Multi-rung solver (keeps_fusions=True, as in served_prefill.solve_served)
    solver = PrismSolver()
    solver.keeps_fusions = True
    for _rung in range(4):
        with pc_mod.use_plan_session_memo(solver):
            prof_mod.dag_last_uses(dag)
            rw_mod.plan_time_contract(base, "model", dag, "float16")
            prof_mod.ActivationProfiler(dag)._cross_attention_uids()
            (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"]))
            solver._parse_blocks(container, "model")
            solver._read_defaults(container)
            solver._flow_topology(container)
        assert pc_mod.active_plan_memo() is None

    assert "_kept_plan_memo" in solver.__dict__
    for k, v in counts.items():
        assert v == 1, f"{branch}: expected 1 call across 4 kept rungs for {k}, got {v}"

    # Exception inside keeps_fusions=False session must still purge _declared_plan_memo
    ephemeral = PrismSolver()
    with pytest.raises(RuntimeError, match="boom"):
        with pc_mod.use_plan_session_memo(ephemeral):
            prof_mod.dag_last_uses(dag)
            raise RuntimeError("boom")
    assert pc_mod.active_plan_memo() is None
    assert "_declared_plan_memo" not in ephemeral.__dict__
    assert "_plan_memo_depth" not in ephemeral.__dict__


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_no_global_cache_outside_active_session(branch, tmp_path, monkeypatch):
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    prof_mod = mods["prof_mod"]
    rw_mod = mods["rw_mod"]
    et_mod = mods["et_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver

    assert pc_mod.active_plan_memo() is None

    # 1. In-place mutation of dag is immediately seen by dag_last_uses outside a session
    dag = _make_dag()
    lu_before = prof_mod.dag_last_uses(dag)
    assert "z" not in lu_before
    dag["tensors"]["z"] = {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False}
    dag["ops"]["op_2"] = {
        "op_type": "aten::relu",
        "input_tensor_ids": ["y"],
        "output_tensor_ids": ["z"],
        "attributes": {"args": [{"type": "tensor", "tensor_id": "y"}], "kwargs": {}},
    }
    dag["execution_order"].append("op_2")
    lu_after = prof_mod.dag_last_uses(dag)
    assert lu_after["y"] == "op_2"
    assert lu_after["z"] == "op_2"

    # 2. In-place mutation of dag is immediately seen by plan_time_contract outside a session
    from neurobrix.core.runtime import precision_contract as pcon_mod
    monkeypatch.setenv(pcon_mod.FLAG_ENV, "1")
    base = _make_container_dir(tmp_path)
    c_before = rw_mod.plan_time_contract(base, "model", dag, "float16")
    dag["ops"]["op_3"] = {
        "op_type": "aten::add",
        "input_tensor_ids": ["z", "z"],
        "output_tensor_ids": ["z2"],
        "args": [],
        "kwargs": {},
    }
    dag["ops"]["op_4"] = {
        "op_type": "custom::gated_delta_rule",
        "input_tensor_ids": ["z", "z", "z", "z2", "z", "z"],
        "output_tensor_ids": ["z3"],
        "args": [],
        "kwargs": {},
    }
    dag["tensors"]["z2"] = {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False}
    dag["tensors"]["z3"] = {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False}
    dag["execution_order"].extend(["op_3", "op_4"])
    c_after = rw_mod.plan_time_contract(base, "model", dag, "float16")
    assert "op_3" not in c_before.fp32_op_uids and "op_3" in c_after.fp32_op_uids

    # 3. On-disk defaults.json / weights_index.json edits are immediately seen outside a session
    solver = PrismSolver()
    container = SimpleNamespace(cache_path=base, has_preloaded_plan_metadata=False)
    assert solver._read_defaults(container)["boundary_ratio"] == 0.5
    (base / "runtime" / "defaults.json").write_text(json.dumps({"boundary_ratio": 0.75}), encoding="utf-8")
    assert solver._read_defaults(container)["boundary_ratio"] == 0.75

    monkeypatch.setattr(et_mod, "can_drop_pages", lambda: True)
    topo = _make_topo(et_mod)
    assert (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"])) is True
    (base / "components" / "model" / "weights_index.json").write_text(
        json.dumps({"tensors": {"layers.0.experts.0.w": {"dtype": "float32", "size_bytes": 2048}}}),
        encoding="utf-8",
    )
    assert (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"])) is False


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_can_read_discrete_expert_files_preserves_absent_weight_error(branch, tmp_path, monkeypatch):
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    et_mod = mods["et_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver
    from neurobrix.nbx.weight_presence import AbsentWeightError

    comp_dir = tmp_path / "components" / "model"
    comp_dir.mkdir(parents=True)
    # Create a shard file under weights/ WITHOUT weights_index.json -> read_weights_index raises AbsentWeightError
    (comp_dir / "weights").mkdir(parents=True)
    (comp_dir / "weights" / "model.safetensors").write_bytes(b"")

    monkeypatch.setattr(et_mod, "can_drop_pages", lambda: True)
    container = SimpleNamespace(cache_path=tmp_path)
    topo = _make_topo(et_mod)
    solver = PrismSolver()

    with pc_mod.use_plan_session_memo(solver):
        with pytest.raises(AbsentWeightError):
            (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"]))
        # Second call in the same session must still raise AbsentWeightError (not cached)
        with pytest.raises(AbsentWeightError):
            (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"]))
        # Once the index is written, a subsequent call succeeds
        (comp_dir / "weights_index.json").write_text(
            json.dumps({"tensors": {"layers.0.experts.0.w": {"dtype": "float16", "size_bytes": 1024}}}),
            encoding="utf-8",
        )
        assert (et_mod.can_read_discrete_expert_files(topo, container, "float16") if branch == "pytorch" else et_mod.can_read_discrete_expert_files(topo, container, "float16", mods["engine"])) is True


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_plan_time_contract_still_evaluates_env_and_flow_live(branch, tmp_path, monkeypatch):
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    rw_mod = mods["rw_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver
    from neurobrix.core.dtype import calibration as cal_mod
    from neurobrix.core.runtime import precision_contract as pcon_mod

    fp32_calls = []
    orig_fp32 = cal_mod.fp32_contract_op_uids
    monkeypatch.setattr(cal_mod, "fp32_contract_op_uids", lambda dag: (fp32_calls.append(1) or orig_fp32(dag)))

    base = _make_container_dir(tmp_path)
    dag = _make_dag()
    solver = PrismSolver()

    with pc_mod.use_plan_session_memo(solver):
        monkeypatch.setenv(pcon_mod.FLAG_ENV, "0")
        c_off = rw_mod.plan_time_contract(base, "model", dag, "float16")
        assert c_off.safe is False

        monkeypatch.setenv(pcon_mod.FLAG_ENV, "1")
        c_on = rw_mod.plan_time_contract(base, "model", dag, "float16")
        assert c_on.safe is True

        flow_no_amp = SimpleNamespace(head_runs_without_amp=lambda name: name == "model")
        c_head = rw_mod.plan_time_contract(base, "model", dag, "float16", flow=flow_no_amp)
        assert c_head.amp is False

    assert len(fp32_calls) == 1


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_solve_and_solve_smart_activate_and_purge_session_memo(branch, monkeypatch):
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    prof_mod = mods["prof_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver
    from neurobrix.core.runtime import liveness as liv_mod

    calls = []
    orig_last_uses = liv_mod.last_uses
    monkeypatch.setattr(liv_mod, "last_uses", lambda *a, **kw: (calls.append(1) or orig_last_uses(*a, **kw)))

    dag = _make_dag()
    seen_active = []

    def fake_solve_at_rung(self, container, profile, input_config=None, serve_mode=False, mode="compiled"):
        seen_active.append(pc_mod.active_plan_memo() is not None)
        prof_mod.dag_last_uses(dag)
        prof_mod.dag_last_uses(dag)
        return SimpleNamespace(strategy="single_gpu", execution_door=None, host_footprint={})

    solver = PrismSolver()
    monkeypatch.setattr(PrismSolver, "_solve_at_rung", fake_solve_at_rung)
    profile = SimpleNamespace(devices=[])
    container = SimpleNamespace(cache_path=None)

    assert pc_mod.active_plan_memo() is None
    solver.solve(container, profile, mode=mods["engine"])
    assert seen_active == [True]
    assert len(calls) == 1
    assert pc_mod.active_plan_memo() is None
    assert "_declared_plan_memo" not in solver.__dict__

    # solve_smart also activates reentrant session memo and purges on exit
    calls.clear()
    seen_active.clear()
    solver.solve_smart(container, profile, mode=mods["engine"])
    assert seen_active == [True]
    assert len(calls) == 1
    assert pc_mod.active_plan_memo() is None
    assert "_declared_plan_memo" not in solver.__dict__


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_session_memo_keys_counts_and_solve_smart_decorator(branch, tmp_path, monkeypatch):
    """QA #4038 dues: hold every memo key (component, asked, dag identity/length), count defaults/stored/sizes,
    and verify solve_smart owns its own @with_plan_session_memo across multiple solve() calls."""
    mods = _branch_modules(branch)
    pc_mod = mods["pc_mod"]
    prof_mod = mods["prof_mod"]
    et_mod = mods["et_mod"]
    bp_mod = mods["bp_mod"]
    PrismSolver = mods["solver_mod"].PrismSolver
    from neurobrix.core.runtime import liveness as liv_mod
    from neurobrix.core.runtime import speech_model as sm_mod
    from neurobrix.nbx import weight_presence as wp_mod

    base = _make_container_dir(tmp_path)
    # Second component with different stored dtype so index_comp & blocks_comp distinguish components
    comp2 = base / "components" / "other"
    comp2.mkdir(parents=True)
    (comp2 / "weights_index.json").write_text(
        json.dumps({"tensors": {"layers.0.experts.0.w": {"dtype": "float32", "size_bytes": 4096}}}),
        encoding="utf-8",
    )
    container = SimpleNamespace(cache_path=base, has_preloaded_plan_metadata=False)
    topo_a = _make_topo(et_mod)
    topo_b = SimpleNamespace(component="other", layers=topo_a.layers)

    counts = {"parse_blocks": 0, "weights_index": 0, "topology": 0, "last_uses": 0, "json_loads": 0}
    orig_rwi = wp_mod.read_weights_index
    orig_topo = sm_mod.topology_as_asked
    orig_lu = liv_mod.last_uses
    orig_json_loads = json.loads

    monkeypatch.setattr(bp_mod, "parse_blocks", lambda c, name, *_a: (counts.__setitem__("parse_blocks", counts["parse_blocks"] + 1) or {"comp": name, "blocks": {}}))
    monkeypatch.setattr(wp_mod, "read_weights_index", lambda comp, cdir: (counts.__setitem__("weights_index", counts["weights_index"] + 1) or orig_rwi(comp, cdir)))
    monkeypatch.setattr(sm_mod, "topology_as_asked", lambda cp, asked: (counts.__setitem__("topology", counts["topology"] + 1) or {"flow": {}, "asked_seen": dict(asked or {})}))
    monkeypatch.setattr(liv_mod, "last_uses", lambda *a, **kw: (counts.__setitem__("last_uses", counts["last_uses"] + 1) or orig_lu(*a, **kw)))
    monkeypatch.setattr(et_mod, "can_drop_pages", lambda: True)

    solver = PrismSolver()
    with pc_mod.use_plan_session_memo(solver):
        # 1a. _parse_blocks key holds comp_name
        assert solver._parse_blocks(container, "model")["comp"] == "model"
        assert solver._parse_blocks(container, "other")["comp"] == "other"
        assert solver._parse_blocks(container, "model")["comp"] == "model"
        assert counts["parse_blocks"] == 2

        # 1b. weights_index key holds component
        if branch == "pytorch":
            r_a = et_mod.can_read_discrete_expert_files(topo_a, container, "float16")
            r_b = et_mod.can_read_discrete_expert_files(topo_b, container, "float16")
            r_a2 = et_mod.can_read_discrete_expert_files(topo_a, container, "float16")
        else:
            r_a = et_mod.can_read_discrete_expert_files(topo_a, container, "float16", mods["engine"])
            r_b = et_mod.can_read_discrete_expert_files(topo_b, container, "float16", mods["engine"])
            r_a2 = et_mod.can_read_discrete_expert_files(topo_a, container, "float16", mods["engine"])
        assert r_a is True and r_b is False and r_a2 is True
        assert counts["weights_index"] == 2

        # 1c. _flow_topology key holds asked
        solver._input_config = SimpleNamespace(flow=SimpleNamespace(asked={"voice": "a"}))
        t_a = solver._flow_topology(container)
        solver._input_config = SimpleNamespace(flow=SimpleNamespace(asked={"voice": "b"}))
        t_b = solver._flow_topology(container)
        solver._input_config = SimpleNamespace(flow=SimpleNamespace(asked={"voice": "a"}))
        t_a2 = solver._flow_topology(container)
        assert t_a["asked_seen"] == {"voice": "a"} and t_b["asked_seen"] == {"voice": "b"} and t_a2 == t_a
        assert counts["topology"] == 2
        solver._input_config = None

        # 1d. dag_last_uses holds identity and execution_order length
        dag = _make_dag()
        lu1 = prof_mod.dag_last_uses(dag)
        assert "z" not in lu1 and counts["last_uses"] == 1
        # Mutate execution_order length in place (same dag id, same order list id, different length)
        dag["tensors"]["z"] = {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False}
        dag["ops"]["op_2"] = {
            "op_type": "aten::relu",
            "input_tensor_ids": ["y"],
            "output_tensor_ids": ["z"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": "y"}], "kwargs": {}},
        }
        dag["execution_order"].append("op_2")
        lu2 = prof_mod.dag_last_uses(dag)
        assert lu2["z"] == "op_2" and counts["last_uses"] == 2
        # Change execution_order length WITHOUT changing len(ops) so hit[2] == len(order) is specifically held
        dag["execution_order"].pop()
        lu2b = prof_mod.dag_last_uses(dag)
        assert "z" not in lu2b and counts["last_uses"] == 3
        # Distinct dag object at same length must also miss
        dag_other = _make_dag()
        dag_other["tensors"]["w2"] = {"shape": [1, 4, 8], "dtype": "float16", "is_weight": False}
        dag_other["ops"]["op_w"] = {
            "op_type": "aten::relu",
            "input_tensor_ids": ["y"],
            "output_tensor_ids": ["w2"],
            "attributes": {"args": [{"type": "tensor", "tensor_id": "y"}], "kwargs": {}},
        }
        dag_other["execution_order"].append("op_w")
        lu3 = prof_mod.dag_last_uses(dag_other)
        assert "w2" in lu3 and counts["last_uses"] == 4

        # 3. Count underlying reads for defaults, stored_dtypes_by_component, weight_sizes_by_component
        def spy_loads(text, *a, **kw):
            counts["json_loads"] += 1
            return orig_json_loads(text, *a, **kw)
        monkeypatch.setattr(json, "loads", spy_loads)
        counts["json_loads"] = 0
        solver._read_defaults(container)
        solver._read_defaults(container)
        assert counts["json_loads"] == 1, f"{branch}: _read_defaults not memoized ({counts['json_loads']})"

        counts["json_loads"] = 0
        solver._stored_dtypes_by_component(container)
        c_first = counts["json_loads"]
        solver._stored_dtypes_by_component(container)
        assert c_first >= 1 and counts["json_loads"] == c_first, f"{branch}: _stored_dtypes_by_component not memoized"

        counts["json_loads"] = 0
        solver._weight_sizes_by_component(container)
        c_first = counts["json_loads"]
        solver._weight_sizes_by_component(container)
        assert c_first >= 1 and counts["json_loads"] == c_first, f"{branch}: _weight_sizes_by_component not memoized"
        monkeypatch.setattr(json, "loads", orig_json_loads)

    # 2. solve_smart decorator alone must keep one session memo active across two solve() calls
    solver2 = PrismSolver()
    dag2 = _make_dag()
    counts["last_uses"] = 0
    memo_active_in_solve = []

    def fake_solve(self, container, profile, input_config=None, serve_mode=False, mode="compiled"):
        memo_active_in_solve.append(pc_mod.active_plan_memo() is not None)
        prof_mod.dag_last_uses(dag2)
        return SimpleNamespace(strategy="single_gpu", execution_door=None, host_footprint={})

    monkeypatch.setattr(PrismSolver, "solve", fake_solve)
    # Call solve_smart: if @with_plan_session_memo is removed from solve_smart, active_plan_memo() is None inside fake_solve
    solver2.solve_smart(container, SimpleNamespace(devices=[]), mode=mods["engine"])
    assert memo_active_in_solve == [True], f"{branch}: solve_smart did not activate session memo before solve()"
    assert counts["last_uses"] == 1
    assert pc_mod.active_plan_memo() is None
    assert "_declared_plan_memo" not in solver2.__dict__


def _reference_fixpoint_narrowable_op_uids(dag):
    """Original forward-order fixpoint implementation of narrowable_op_uids (reference oracle)."""
    from neurobrix.core.dtype import calibration as _cal
    from neurobrix.core.runtime import precision_contract as _pc

    ops = (dag or {}).get("ops") or {}
    consumers = {}
    for uid, op in ops.items():
        for idx, tid in enumerate(op.get("input_tensor_ids") or []):
            consumers.setdefault(tid, []).append((uid, idx))

    def kind(uid, input_idx=None):
        t = ops[uid].get("op_type", "")
        n = t[6:] if t.startswith("aten::") else t
        if input_idx is not None:
            slots = _cal.FP32_INPUT_SLOT_CONSUMERS.get(t) or _cal.FP32_INPUT_SLOT_CONSUMERS.get(n)
            if slots and input_idx in slots:
                return "precision"
        if n in _pc._PRECISION_CONSUMERS:
            return "precision"
        if t in _pc._CASTING_CONSUMERS or n in _pc._CASTING_CONSUMERS:
            return "casting"
        return "passthrough"

    island = set()
    for uid, op in ops.items():
        outs = op.get("output_tensor_ids") or []
        cons = [(c, idx) for tid in outs for c, idx in consumers.get(tid, [])]
        if not outs or not cons:
            island.add(uid)
            continue
        if any(kind(c, idx) == "precision" for c, idx in cons):
            island.add(uid)
    changed = True
    while changed:
        changed = False
        for uid, op in ops.items():
            if uid in island:
                continue
            cons = [(c, idx) for tid in (op.get("output_tensor_ids") or [])
                    for c, idx in consumers.get(tid, [])]
            if any(kind(c, idx) == "passthrough" and c in island for c, idx in cons):
                island.add(uid)
                changed = True
    return frozenset(uid for uid in ops if uid not in island)


def test_narrowable_op_uids_matches_fixpoint_reference_on_varied_graphs():
    """Backward O(V+E) worklist in narrowable_op_uids matches fixpoint oracle set-for-set."""
    from neurobrix.core.runtime.precision_contract import narrowable_op_uids

    # 1. None and empty dags
    assert narrowable_op_uids(None) == _reference_fixpoint_narrowable_op_uids(None) == frozenset()
    assert narrowable_op_uids({}) == _reference_fixpoint_narrowable_op_uids({}) == frozenset()

    # 2. Deep forward-order passthrough chain ending in a precision consumer
    chain_ops = {}
    for i in range(400):
        chain_ops[f"add_{i}"] = {
            "op_type": "aten::add",
            "input_tensor_ids": [f"t_{i}"],
            "output_tensor_ids": [f"t_{i + 1}"],
        }
    chain_ops["sin_end"] = {
        "op_type": "aten::sin",
        "input_tensor_ids": ["t_400"],
        "output_tensor_ids": ["t_401"],
    }
    chain_ops["mm_sink"] = {
        "op_type": "aten::mm",
        "input_tensor_ids": ["t_401"],
        "output_tensor_ids": ["t_out"],
    }
    chain_dag = {"ops": chain_ops}
    got_chain = narrowable_op_uids(chain_dag)
    ref_chain = _reference_fixpoint_narrowable_op_uids(chain_dag)
    assert got_chain == ref_chain
    assert got_chain == frozenset({"sin_end"})

    # 3. Casting vs passthrough bifurcation, multi-output, dead op, multi-producer (in-place),
    #    duplicate inputs, cycle, and FP32_INPUT_SLOT_CONSUMERS (slot 3/5 vs slot 0/1/2)
    complex_dag = {
        "ops": {
            # Producers feeding casting op (narrowable)
            "p_cast": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tc"]},
            "c_cast": {"op_type": "aten::mm", "input_tensor_ids": ["tc"], "output_tensor_ids": ["tc2"]},
            "c_cast2": {"op_type": "aten::silu", "input_tensor_ids": ["tc2"], "output_tensor_ids": ["tc3"]},
            "c_end": {"op_type": "aten::mm", "input_tensor_ids": ["tc3"], "output_tensor_ids": ["t_sink"]},
            # Bifurcation: p_bif feeds both casting (mm) and passthrough->precision (add->cos)
            "p_bif": {"op_type": "aten::mul", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tb"]},
            "bif_cast": {"op_type": "aten::mm", "input_tensor_ids": ["tb"], "output_tensor_ids": ["tbc"]},
            "bif_pass": {"op_type": "aten::add", "input_tensor_ids": ["tb", "tb"], "output_tensor_ids": ["tbp"]},
            "bif_prec": {"op_type": "aten::cos", "input_tensor_ids": ["tbp"], "output_tensor_ids": ["tb_out"]},
            # Multi-output op: one output consumed by casting, second output unconsumed (still has a consumer)
            "multi_out_cast": {"op_type": "aten::split", "input_tensor_ids": ["x0"], "output_tensor_ids": ["mo1", "mo2"]},
            "mo_cast_cons": {"op_type": "aten::mm", "input_tensor_ids": ["mo1"], "output_tensor_ids": ["mo_out"]},
            # Multi-output op: one output consumed by casting, other by precision
            "multi_out_prec": {"op_type": "aten::split", "input_tensor_ids": ["x0"], "output_tensor_ids": ["mp1", "mp2"]},
            "mp_cast_cons": {"op_type": "aten::mm", "input_tensor_ids": ["mp1"], "output_tensor_ids": ["mp_out"]},
            "mp_prec_cons": {"op_type": "aten::sin", "input_tensor_ids": ["mp2"], "output_tensor_ids": ["mp_pout"]},
            # Dead op (no consumers), op with empty outputs, and multi-output op with ALL outputs unconsumed
            "dead_op": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["t_dead"]},
            "empty_out_op": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": []},
            "p_md": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["t_md_in"]},
            "multi_out_dead": {"op_type": "aten::split", "input_tensor_ids": ["t_md_in"], "output_tensor_ids": ["md1", "md2"]},
            # Multiple producers writing the same tensor_id (in-place write) consumed by passthrough->island
            "inplace_1": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["t_shared"]},
            "inplace_2": {"op_type": "aten::mul", "input_tensor_ids": ["x0"], "output_tensor_ids": ["t_shared"]},
            "inplace_pass": {"op_type": "aten::add", "input_tensor_ids": ["t_shared"], "output_tensor_ids": ["t_shared_out"]},
            # Cycle of passthrough ops feeding a casting op
            "cyc_a": {"op_type": "aten::add", "input_tensor_ids": ["t_cyc_b"], "output_tensor_ids": ["t_cyc_a"]},
            "cyc_b": {"op_type": "aten::add", "input_tensor_ids": ["t_cyc_a"], "output_tensor_ids": ["t_cyc_b"]},
            "cyc_sink": {"op_type": "aten::mm", "input_tensor_ids": ["t_cyc_b"], "output_tensor_ids": ["t_cyc_out"]},
            # FP32_INPUT_SLOT_CONSUMERS: custom::gated_delta_rule (slots 3 and 5 are precision, slots 0/1/2/4 are casting)
            "gdr_q": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tq"]},
            "gdr_k": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tk"]},
            "gdr_v": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tv"]},
            "gdr_g_pre": {"op_type": "aten::mul", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tg0"]},
            "gdr_g": {"op_type": "aten::add", "input_tensor_ids": ["tg0"], "output_tensor_ids": ["tg"]},
            "gdr_beta": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tbeta"]},
            "gdr_state": {"op_type": "aten::add", "input_tensor_ids": ["x0"], "output_tensor_ids": ["tstate"]},
            "gdr_op": {
                "op_type": "custom::gated_delta_rule",
                "input_tensor_ids": ["tq", "tk", "tv", "tg", "tbeta", "tstate"],
                "output_tensor_ids": ["t_gdr_out"],
            },
            # Final casting consumers for outputs that should not be component-output islands
            "final_sink": {
                "op_type": "aten::mm",
                "input_tensor_ids": ["tbc", "tb_out", "mo_out", "mp_out", "mp_pout", "t_cyc_out", "t_gdr_out"],
                "output_tensor_ids": ["t_final"],
            },
        }
    }
    got = narrowable_op_uids(complex_dag)
    ref = _reference_fixpoint_narrowable_op_uids(complex_dag)
    assert got == ref
    # Spot-check key semantics:
    assert "p_cast" in got and "c_cast" in got
    assert "p_bif" not in got and "bif_pass" not in got
    assert "multi_out_cast" in got and "multi_out_prec" not in got
    assert "dead_op" not in got and "empty_out_op" not in got
    assert "multi_out_dead" not in got and "p_md" not in got
    assert "inplace_1" not in got and "inplace_2" not in got
    assert "gdr_q" in got and "gdr_k" in got and "gdr_v" in got and "gdr_beta" in got
    assert "gdr_g" not in got and "gdr_g_pre" not in got and "gdr_state" not in got


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_plan_time_contract_session_memo_and_invalidation(branch, tmp_path, monkeypatch):
    """plan_time_contract is memoized within use_plan_session_memo, invalidates on any input/env/file/census/
    component/cache_path/dtype/dag-mutation change, never reads ops when dag is None, and purges cleanly outside."""
    from neurobrix.core.dtype import calibration as cal_mod
    from neurobrix.core.runtime import precision_contract as pc_mod

    mods = _branch_modules(branch)
    pc_cache = mods["pc_mod"]
    rw_mod = mods["rw_mod"]

    import os

    cache_dir = tmp_path / "model_cache_a"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text(json.dumps({"model_name": "synth_model_a"}), encoding="utf-8")

    cache_dir_2 = tmp_path / "model_cache_b"
    cache_dir_2.mkdir()
    (cache_dir_2 / "manifest.json").write_text(json.dumps({"model_name": "synth_model_b"}), encoding="utf-8")

    # Graph with a non-empty fp32_contract_op_uids (op_gdr_g feeds gated_delta_rule slot 3) so bfloat16 vs float32 differ
    dag = {
        "tensors": {
            "x": {"shape": [1, 4], "dtype": "float16", "is_weight": False},
            "w": {"shape": [4, 4], "dtype": "float16", "is_weight": True},
            "y": {"shape": [1, 4], "dtype": "float32", "is_weight": False},
            "z": {"shape": [1, 4], "dtype": "float32", "is_weight": False},
            "tg": {"shape": [1, 4], "dtype": "float32", "is_weight": False},
            "t_gdr": {"shape": [1, 4], "dtype": "float32", "is_weight": False},
        },
        "ops": {
            "op_a": {"op_type": "aten::add", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["y"]},
            "op_b": {"op_type": "aten::mm", "input_tensor_ids": ["y", "w"], "output_tensor_ids": ["z"]},
            "op_gdr_g": {"op_type": "aten::add", "input_tensor_ids": ["x", "w"], "output_tensor_ids": ["tg"]},
            "op_gdr": {
                "op_type": "custom::gated_delta_rule",
                "input_tensor_ids": ["x", "x", "x", "tg", "x", "x"],
                "output_tensor_ids": ["t_gdr"],
            },
        },
    }
    pins = cal_mod.fp32_contract_op_uids(dag)
    assert len(pins) > 0

    cal_store = tmp_path / "cal_store"
    cal_store.mkdir(parents=True)

    fixed_ns = 1_700_000_000_000_000_000

    def _write_cal(max_val: float, model_name: str = "synth_model_a", component: str = "comp_a",
                   target_dag=None, pin_mtime: bool = False):
        g = dag if target_dag is None else target_dag
        rec = cal_mod.CalibrationRecord(
            model_name=model_name,
            component=component,
            graph_signature=cal_mod.graph_signature(g),
            passes=1,
            max_abs={"op_a": max_val, "op_b": 1.0, "op_gdr_g": 1.0, "op_gdr": 1.0},
            prefer={},
        )
        out = cal_store / f"{model_name}_{component}.json"
        rec.save(out)
        if pin_mtime:
            os.utime(out, ns=(fixed_ns, fixed_ns))
        return out

    # Equal-size, equal-mtime calibration files isolate component_name and cache_path in memo_key
    # (cal_stat is identical across all three files).
    f_a = _write_cal(1.000001, "synth_model_a", "comp_a", pin_mtime=True)
    f_b = _write_cal(100000.0, "synth_model_a", "comp_b", pin_mtime=True)
    f_2 = _write_cal(100000.0, "synth_model_b", "comp_a", pin_mtime=True)
    assert f_a.stat().st_size == f_b.stat().st_size == f_2.stat().st_size
    monkeypatch.setattr(
        cal_mod,
        "store_path",
        lambda model_name, component, branch=None: cal_store / f"{model_name}_{component}.json",
    )
    census_state = {"on": False}
    monkeypatch.setattr(cal_mod, "census_exists", lambda *a, **k: census_state["on"])
    monkeypatch.delenv(pc_mod.FLAG_ENV, raising=False)
    monkeypatch.delenv(pc_mod.HEADROOM_ENV, raising=False)

    counts = {"load_cal": 0, "islands": 0, "narrowable": 0}
    orig_load_cal = pc_mod.load_calibration
    orig_islands = cal_mod.islands_from_calibration
    orig_narrowable = pc_mod.narrowable_op_uids

    def spy_load_cal(*a, **kw):
        counts["load_cal"] += 1
        return orig_load_cal(*a, **kw)

    def spy_islands(*a, **kw):
        counts["islands"] += 1
        return orig_islands(*a, **kw)

    def spy_narrowable(*a, **kw):
        counts["narrowable"] += 1
        return orig_narrowable(*a, **kw)

    monkeypatch.setattr(pc_mod, "load_calibration", spy_load_cal)
    monkeypatch.setattr(cal_mod, "islands_from_calibration", spy_islands)
    monkeypatch.setattr(pc_mod, "narrowable_op_uids", spy_narrowable)

    solver = SimpleNamespace(keeps_fusions=False)

    # Outside session: no global cache, every call recomputes
    c_out1 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
    c_out2 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
    assert c_out1 == c_out2 and c_out1.safe is True
    assert counts["load_cal"] == 2 and counts["islands"] == 2 and counts["narrowable"] == 2

    # Inside session: memo hits on repeated calls and torch.float16 normalization
    counts["load_cal"] = counts["islands"] = counts["narrowable"] = 0
    with pc_cache.use_plan_session_memo(solver):
        c1 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        c2 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        c3 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "torch.float16")
        assert c1 == c2 == c3 and c1.safe is True and "op_a" not in c1.fp32_op_uids
        assert counts["load_cal"] == 1 and counts["islands"] == 1 and counts["narrowable"] == 1

        # Invalidation on HEADROOM_ENV change
        monkeypatch.setenv(pc_mod.HEADROOM_ENV, "4")
        c_hr = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert counts["islands"] == 2
        assert rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16") == c_hr
        assert counts["islands"] == 2
        monkeypatch.delenv(pc_mod.HEADROOM_ENV)

        # Invalidation on FLAG_ENV change
        monkeypatch.setenv(pc_mod.FLAG_ENV, "0")
        c_f0 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert c_f0.safe is False and f"{pc_mod.FLAG_ENV}=0" in c_f0.why
        monkeypatch.delenv(pc_mod.FLAG_ENV)

        # Invalidation on census_exists toggle (False -> True -> False)
        # Tested on both a calibrated component and an uncalibrated one (where cal_stat is None in both states).
        census_state["on"] = False
        c_uncal_off = rw_mod.plan_time_contract(cache_dir, "uncal_comp", dag, "float16")
        assert c_uncal_off.safe is False and c_uncal_off.unmeasured is True
        census_state["on"] = True
        c_uncal_on = rw_mod.plan_time_contract(cache_dir, "uncal_comp", dag, "float16")
        assert c_uncal_on.safe is False and "census" in c_uncal_on.why.lower() and c_uncal_on != c_uncal_off
        c_census = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert c_census.safe is False and "census" in c_census.why.lower()
        census_state["on"] = False
        c_uncal_back = rw_mod.plan_time_contract(cache_dir, "uncal_comp", dag, "float16")
        assert c_uncal_back == c_uncal_off and c_uncal_back.unmeasured is True
        c_after_census = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert c_after_census == c1 and c_after_census.safe is True

        # Invalidation on component_name change for same (cache_path, dag)
        c_other_comp = rw_mod.plan_time_contract(cache_dir, "comp_b", dag, "float16")
        assert c_other_comp.safe is True and "op_a" in c_other_comp.fp32_op_uids
        assert c_other_comp != c1

        # Invalidation on cache_path change (two distinct dirs + None) for same (component_name, dag)
        c_other_cache = rw_mod.plan_time_contract(cache_dir_2, "comp_a", dag, "float16")
        assert c_other_cache.safe is True and "op_a" in c_other_cache.fp32_op_uids
        assert c_other_cache != c1
        c_none_cache = rw_mod.plan_time_contract(None, "comp_a", dag, "float16")
        assert c_none_cache.safe is False and c_none_cache.unmeasured is True

        # Distinction between bfloat16 (fp32_op_uids == pins) and float32 (fp32_op_uids == frozenset())
        c_bf16 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "bfloat16")
        assert c_bf16.safe is False and "bfloat16" in c_bf16.why and c_bf16.fp32_op_uids == pins
        c_fp32 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float32")
        assert c_fp32.safe is False and "float32" in c_fp32.why and c_fp32.fp32_op_uids == frozenset()
        assert c_bf16 != c_fp32

        # Invalidation on head_runs_without_amp
        flow_no_amp = SimpleNamespace(head_runs_without_amp=lambda name: name == "comp_a")
        c_no_amp = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16", flow=flow_no_amp)
        assert c_no_amp.amp is False

        # Invalidation when calibration file on disk changes (mtime/size)
        before_disk_loads = counts["load_cal"]
        _write_cal(1e12, "synth_model_a", "comp_a")
        c_new_cal = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert counts["load_cal"] == before_disk_loads + 1
        assert "op_a" in c_new_cal.fp32_op_uids

        # Invalidation on distinct dag object (id(dag2) != id(dag))
        before_dag2_loads = counts["load_cal"]
        dag2 = {
            "tensors": dict(dag["tensors"]),
            "ops": dict(dag["ops"]),
        }
        c_dag2 = rw_mod.plan_time_contract(cache_dir, "comp_a", dag2, "float16")
        assert c_dag2 == c_new_cal
        assert counts["load_cal"] == before_dag2_loads + 1

        # Invalidation on in-place mutation of dag["ops"] changing len(dag["ops"]) (hit[2] == dag_ops_len)
        before_mut_loads = counts["load_cal"]
        dag["ops"]["op_extra"] = {"op_type": "aten::cos", "input_tensor_ids": ["x"], "output_tensor_ids": ["e"]}
        c_mut_len = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert counts["load_cal"] == before_mut_loads + 1
        assert c_mut_len.safe is False and c_mut_len.unmeasured is True
        del dag["ops"]["op_extra"]
        c_restored = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert c_restored == c_new_cal and c_restored.safe is True

        # Invalidation on replacing dag["ops"] with a new dict of equal length on same dag (hit[1] is dag_ops)
        before_rep_loads = counts["load_cal"]
        orig_ops = dag["ops"]
        dag["ops"] = {
            "op_a": dict(orig_ops["op_a"]),
            "op_b": {"op_type": "aten::cos", "input_tensor_ids": ["y"], "output_tensor_ids": ["z"]},
            "op_gdr_g": dict(orig_ops["op_gdr_g"]),
            "op_gdr": dict(orig_ops["op_gdr"]),
        }
        assert len(dag["ops"]) == len(orig_ops)
        c_replaced_ops = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert counts["load_cal"] == before_rep_loads + 1
        assert c_replaced_ops.safe is False and c_replaced_ops.unmeasured is True
        dag["ops"] = orig_ops

        # dag=None must not read ops or crash
        c_none = rw_mod.plan_time_contract(cache_dir, "comp_a", None, "float16")
        assert isinstance(c_none, rw_mod.PrecisionContract)

    # Complete purge on exit of use_plan_session_memo
    assert pc_cache.active_plan_memo() is None
    assert "_declared_plan_memo" not in solver.__dict__
    before_exit_loads = counts["load_cal"]
    rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
    assert counts["load_cal"] == before_exit_loads + 1


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_plan_time_contract_session_memo_matches_live_multistep(branch, tmp_path, monkeypatch):
    """Deterministic multi-step randomized probe verifying exact equality between memoized
    and unmemoized plan_time_contract across all invalidation axes on both branches."""
    import os
    import random
    from neurobrix import branch_door
    from neurobrix.core.dtype import calibration as cal_mod
    from neurobrix.core.runtime import precision_contract as pc_mod

    mods = _branch_modules(branch)
    pc_cache = mods["pc_mod"]
    rw_mod = mods["rw_mod"]
    monkeypatch.setattr(branch_door, "side", lambda *a, **k: branch, raising=False)

    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setattr(cal_mod, "store_path", lambda m, c, branch=None: store / f"{m}_{c}.json")
    monkeypatch.setattr(pc_mod, "registry_model_name", lambda cp: os.path.basename(str(cp)) if cp else None)
    census = {"on": False}
    monkeypatch.setattr(cal_mod, "census_exists", lambda *a, **k: census["on"])
    monkeypatch.delenv(pc_mod.FLAG_ENV, raising=False)
    monkeypatch.delenv(pc_mod.HEADROOM_ENV, raising=False)

    def _make_dag(tail: str):
        ops = {
            f"u{i}": {
                "op_type": "aten::linear" if i % 2 else "aten::add",
                "input_tensor_ids": [f"t{i}"],
                "output_tensor_ids": [f"t{i + 1}"],
            }
            for i in range(8)
        }
        ops["z"] = {"op_type": tail, "input_tensor_ids": ["t8"], "output_tensor_ids": ["end"]}
        return {"ops": ops, "tensors": {}}

    graphs = [_make_dag("aten::sin"), _make_dag("aten::linear")]

    def _write(m: str, c: str, d: Dict[str, Any], mag: float):
        rec = cal_mod.CalibrationRecord(
            model_name=m,
            component=c,
            graph_signature=cal_mod.graph_signature(d),
            max_abs={u: mag for u in d["ops"]},
            passes=3,
        )
        rec.save(store / f"{m}_{c}.json")

    solver = SimpleNamespace(keeps_fusions=True)
    rng = random.Random(5)
    seen = set()

    with pc_cache.use_plan_session_memo(solver):
        assert pc_cache.plan_memo_bucket("plan_time_contract") is not None
        for step in range(1500):
            k = rng.random()
            if k < 0.06:
                _write(rng.choice("mn"), rng.choice("ab"), rng.choice(graphs), rng.choice([1.0, 3000.0, 60000.0]))
            elif k < 0.10:
                v = rng.choice([None, "0", "1"])
                if v is None:
                    monkeypatch.delenv(pc_mod.FLAG_ENV, raising=False)
                else:
                    monkeypatch.setenv(pc_mod.FLAG_ENV, v)
            elif k < 0.14:
                v = rng.choice([None, "1", "4", "8"])
                if v is None:
                    monkeypatch.delenv(pc_mod.HEADROOM_ENV, raising=False)
                else:
                    monkeypatch.setenv(pc_mod.HEADROOM_ENV, v)
            elif k < 0.17:
                census["on"] = not census["on"]
            elif k < 0.19:
                d = rng.choice(graphs)
                n = len(d["ops"])
                d["ops"][f"x{n}"] = {
                    "op_type": "aten::cos",
                    "input_tensor_ids": [f"t{n % 8}"],
                    "output_tensor_ids": [f"y{n}"],
                }
            elif k < 0.21:
                d = rng.choice(graphs)
                d["ops"] = {
                    u: dict(o, op_type=rng.choice(["aten::add", "aten::linear", "aten::sin"]))
                    for u, o in d["ops"].items()
                }
            args = (
                rng.choice(["/c/m", "/c/n", None]),
                rng.choice("ab"),
                rng.choice(graphs),
                rng.choice(["float16", "torch.float16", "bfloat16", "float32"]),
            )
            got = rw_mod.plan_time_contract(*args)
            with monkeypatch.context() as mp:
                mp.setattr(pc_cache, "plan_memo_bucket", lambda name: None)
                live = rw_mod.plan_time_contract(*args)
            assert got == live, (step, args[0], args[1], args[3], got, live)
            seen.add((got.safe, got.why[:25], len(got.narrow_op_uids)))

    assert len(seen) > 6


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_plan_time_contract_invalidates_on_mtime_at_constant_size(branch, tmp_path, monkeypatch):
    """Anti-mutant test: replacing st.st_mtime_ns with 0 in _calibration_file_stat must fail.

    Rewrites the calibration file in place with strictly identical byte size (st_size unchanged)
    and an explicitly advanced st_mtime_ns inside the same use_plan_session_memo session.
    """
    import os
    from neurobrix.core.dtype import calibration as cal_mod
    from neurobrix.core.runtime import precision_contract as pc_mod

    mods = _branch_modules(branch)
    pc_cache = mods["pc_mod"]
    rw_mod = mods["rw_mod"]

    cache_dir = tmp_path / "model_cache_mtime"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text(
        json.dumps({"model_name": "synth_model_mtime"}), encoding="utf-8"
    )
    cal_store = tmp_path / "cal_store_mtime"
    cal_store.mkdir()

    dag = {
        "tensors": {
            "x": {"shape": [1, 4], "dtype": "float16"},
            "y": {"shape": [1, 4], "dtype": "float16"},
            "z": {"shape": [1, 4], "dtype": "float16"},
        },
        "ops": {
            "op_a": {"op_type": "aten::linear", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]},
            "op_b": {"op_type": "aten::add", "input_tensor_ids": ["y"], "output_tensor_ids": ["z"]},
        },
    }
    sig = cal_mod.graph_signature(dag)
    cal_file = cal_store / "synth_model_mtime_comp_a.json"

    def _write(max_val: float) -> None:
        rec = cal_mod.CalibrationRecord(
            model_name="synth_model_mtime",
            component="comp_a",
            graph_signature=sig,
            passes=1,
            max_abs={"op_a": max_val, "op_b": 1.0},
            prefer={},
        )
        rec.save(cal_file)

    monkeypatch.setattr(
        cal_mod,
        "store_path",
        lambda model_name, component, branch=None: cal_store / f"{model_name}_{component}.json",
    )
    monkeypatch.setattr(cal_mod, "census_exists", lambda *a, **k: False)
    monkeypatch.delenv(pc_mod.FLAG_ENV, raising=False)
    monkeypatch.delenv(pc_mod.HEADROOM_ENV, raising=False)

    load_calls = 0
    orig_load_cal = pc_mod.load_calibration

    def spy_load_cal(*a, **kw):
        nonlocal load_calls
        load_calls += 1
        return orig_load_cal(*a, **kw)

    monkeypatch.setattr(pc_mod, "load_calibration", spy_load_cal)

    solver = SimpleNamespace(keeps_fusions=False)
    with pc_cache.use_plan_session_memo(solver):
        _write(100.001)
        st1 = cal_file.stat()
        res_a = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert res_a.safe is True
        assert "op_a" not in res_a.fp32_op_uids
        assert load_calls == 1

        _write(50000.0)
        os.utime(cal_file, ns=(st1.st_atime_ns, st1.st_mtime_ns + 1_000_000))
        st2 = cal_file.stat()
        assert st2.st_size == st1.st_size
        assert st2.st_mtime_ns != st1.st_mtime_ns

        res_b = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert res_b != res_a
        assert res_b.safe is True
        assert "op_a" in res_b.fp32_op_uids
        assert load_calls == 2

        res_c = rw_mod.plan_time_contract(cache_dir, "comp_a", dag, "float16")
        assert res_c == res_b
        assert load_calls == 2


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_what_the_flow_holds_and_never_loads_is_derived_once_per_request(branch, tmp_path, monkeypatch):
    """The zero3 budget search asks both of every budget it tries: one derivation while the request stays the same, a new
    one for another request or a served session, and a value no caller can change."""
    from neurobrix.core.flow import base as flow_mod
    mods = _branch_modules(branch)
    calls = {"phases": 0, "unloaded": 0}

    def phases(_topology, _engine, served=False):
        calls["phases"] += 1
        return [{"model", "vocoder"}] if served else [{"model"}, {"vocoder"}]

    def unloaded(_topology, mode, _served, inputs):
        calls["unloaded"] += 1
        return {"vocoder"} if mode == "text" and "audio" not in inputs else set()

    monkeypatch.setattr(flow_mod, "resident_together", phases)
    monkeypatch.setattr(flow_mod, "unloaded_by_request", unloaded)
    container = SimpleNamespace(cache_path=_make_container_dir(tmp_path), has_preloaded_plan_metadata=False)
    solver = mods["solver_mod"].PrismSolver()
    with mods["pc_mod"].use_plan_session_memo(solver):
        solver._input_config = SimpleNamespace(mode="text", inputs=frozenset({"image"}), flow=None)
        for _ in range(3):
            assert solver._flow_phases(container) == (frozenset({"model"}), frozenset({"vocoder"}))
            assert solver._unloaded_by_request(container) == frozenset({"vocoder"})
        assert calls == {"phases": 1, "unloaded": 1}
        solver._input_config = SimpleNamespace(mode="text", inputs=frozenset({"audio"}), flow=None)
        assert solver._unloaded_by_request(container) == frozenset()
        solver._serve_requested = True
        assert solver._flow_phases(container) == (frozenset({"model", "vocoder"}),)
        assert calls == {"phases": 2, "unloaded": 2}
