"""Regression tests for #3907:
1. Triton next_token_diffusion with max_tokens=null traverses the real chain
   _generate_kv -> _create_session -> _setup_kv_interceptor -> _get_or_create_kv_cache -> session_kv_params
   with decode_budget=max_steps (killing mutants at autoregressive.py:687 and :719), and most_spoken_steps
   forwards plan and global.active_window to window_bound on both branches.
2. Triton RuntimeExecutor constructed via its real __init__ (where _flow_ctx is None and
   _input_synthesizer is None before the first request) runs replan_between_requests cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.audio_utils import most_spoken_steps
from neurobrix.core.runtime_values import MissingRuntimeValue


def test_most_spoken_steps_forwards_plan_and_active_window_across_prompt_lengths():
    defaults = {
        "max_tokens": None,
        "max_length_times": 3,
        "lm_config": {"max_position_embeddings": 1000},
    }
    assert most_spoken_steps({}, defaults, 20) == 60
    assert most_spoken_steps({}, defaults, 60) == 180
    assert most_spoken_steps({"global.active_window": 100}, defaults, 60) == 40
    plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=90))
    assert most_spoken_steps({}, defaults, 60, plan=plan) == 30


def test_triton_ntd_real_chain_propagates_decode_budget_to_kv_cache(tmp_path: Path, monkeypatch):
    import neurobrix.triton.flow.autoregressive as ta
    from neurobrix.triton.flow.next_token_diffusion import TritonNextTokenDiffusionEngine

    lm_config = {
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 4,
        "head_dim": 16,
        "hidden_size": 64,
        "max_position_embeddings": 1000,
    }
    defaults = {"max_tokens": None, "max_length_times": 2, "lm_config": lm_config}
    topology = {
        "components": {"language_model": {"type": "neural"}},
        "flow": {"type": "next_token_diffusion", "generation": {"lm_component": "language_model", "head_component": None}},
    }
    dag = {
        "input_tensor_ids": ["input::inputs_embeds", "input::position_ids"],
        "output_tensor_ids": ["t::out"],
        "tensors": {"input::position_ids": {"shape": [1, 4], "dtype": "int64"}},
        "ops": {
            "sdpa0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["o"],
                "attributes": {"args": [], "kwargs": {}},
            }
        },
        "execution_order": ["sdpa0"],
    }
    lm_dir = tmp_path / "components" / "language_model"
    lm_dir.mkdir(parents=True)
    (lm_dir / "graph.json").write_text(json.dumps(dag), encoding="utf-8")

    fake_ex = SimpleNamespace(dag=dag, graph=dag, _dag=dag)
    ctx = SimpleNamespace(
        mode="triton",
        primary_device="cuda:0",
        kv_quant="none",
        kv_session=None,
        executors={"language_model": fake_ex},
        variable_resolver=SimpleNamespace(resolved={}),
        pkg=SimpleNamespace(defaults=defaults, topology=topology, cache_path=tmp_path),
        plan=SimpleNamespace(kv_cache_plan=None),
    )

    # First prove that calling _create_session WITHOUT decode_budget on max_tokens=null fails with MissingRuntimeValue
    ar = ta.TritonAutoregressiveHandler(ctx, lambda *a, **k: None, lambda *a, **k: None, lambda *a, **k: None)
    with pytest.raises(MissingRuntimeValue):
        ar._create_session()

    # Now traverse the REAL chain: _generate_kv -> _create_session -> _setup_kv_interceptor -> _get_or_create_kv_cache
    seen_budgets = []

    class _StopAfterKvParams(Exception):
        pass

    def _capture_kv_params(kv_plan, window, decode_budget):
        seen_budgets.append(decode_budget)
        raise _StopAfterKvParams()

    monkeypatch.setattr(ta, "session_kv_params", _capture_kv_params)
    ntd = TritonNextTokenDiffusionEngine.__new__(TritonNextTokenDiffusionEngine)
    ntd.ctx = ctx
    ntd._execute_component = lambda *a, **k: None
    ntd._ensure_weights_loaded = lambda *a, **k: None
    ntd._unload_component_weights = lambda *a, **k: None

    for plen in (25, 80):
        steps = most_spoken_steps({}, defaults, plen, plan=ctx.plan)
        with pytest.raises(_StopAfterKvParams):
            ntd._generate_kv(
                SimpleNamespace(ids=list(range(plen))), 1, 2, 3, 4, None,
                steps, 5, 1.0, 64, 1.0, 0.0, None, None,
            )

    assert seen_budgets == [50, 160]


@pytest.mark.parametrize("branch,mode", [("triton", "triton"), ("pytorch", "compiled")])
def test_replan_between_requests_before_first_request_real_init(branch, mode, tmp_path: Path, monkeypatch):
    import importlib
    if branch == "pytorch":
        pytest.importorskip("torch")
    tex = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor")

    manifest = {"nbx_container_version": "0.2", "model_name": "toy", "family": "tts"}
    topo = {"components": {}, "connections": [], "flow": {"type": "next_token_diffusion"}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    pkg = SimpleNamespace(
        root_path=tmp_path,
        cache_path=tmp_path,
        topology=topo,
        defaults={"max_tokens": None},
        manifest=manifest,
        components={},
        variables={},
    )
    plan0 = SimpleNamespace(strategy="standard", primary_device="cuda:0", component_tiling={}, op_tiling={}, allocations={})
    ex = tex.RuntimeExecutor(pkg, plan0, mode=mode)
    assert ex._flow_ctx is None
    assert ex._input_synthesizer is None
    assert ex._tiling_autodetect_cache is None

    monkeypatch.setattr(tex, "_release_device_memory", lambda *a, **k: None)
    ex._init_strategy = lambda: setattr(ex, "strategy", "one_pass_strat")
    # Do NOT stub _apply_plan_tiling: the real chain must succeed when _tiling_autodetect_cache is None

    plan1 = SimpleNamespace(strategy="one_pass", primary_device="cuda:0", component_tiling={}, op_tiling={}, allocations={})
    changed = ex.replan_between_requests(lambda: plan1, lambda p: True)
    assert changed == []
    assert ex.plan is plan1
    assert ex._strategy_name == "one_pass"
    assert ex._input_synthesizer is None
    assert ex._tiling_autodetect_cache is None
