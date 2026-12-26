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
    layer = SimpleNamespace(key="layers.0", n_experts=1, expert_weight_names=("layers.0.experts.0.w",))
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
    container = SimpleNamespace(cache_path=base, has_preloaded_plan_metadata=False)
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

            # 7. _flow_topology + deepcopy isolation
            t1 = solver._flow_topology(container)
            t1["injected"] = True
            t2 = solver._flow_topology(container)
            assert "injected" not in t2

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

    monkeypatch.setattr(bp_mod, "parse_blocks", lambda c, name, *_a: (counts.__setitem__("parse_blocks", counts["parse_blocks"] + 1) or {"comp": name}))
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
