"""Unit tests for PyTorch AudioEngine stage unloading under eager, lifecycle-transient, lazy, and persistent modes."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from neurobrix.pytorch.core.flow import audio as pt_audio
from neurobrix.pytorch.core.runtime import executor as pt_exec


def _make_pt_audio_flow(loading_mode: str, persistent_mode: bool = False, transient_components=(), comp: str = "decoder"):
    unloads = []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode, transient_components=transient_components),
        connections_index={comp: {"x": ["x"]}},
        variable_resolver=SimpleNamespace(resolved={"x": torch.zeros(1)}),
        pkg=SimpleNamespace(topology={"components": {comp: {"inputs": [{"name": "x"}]}}}),
        executors={comp: SimpleNamespace()},
    )
    flow = pt_audio.AudioEngine.__new__(pt_audio.AudioEngine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda c: None
    flow._execute_component = lambda c, m, s: None
    flow._store_stage_output = lambda c: None
    flow._reshape_output_for_connections = lambda c: None
    flow._unload_component_weights = lambda c: unloads.append(c)
    flow._try_chunked_forward = lambda c: False
    return flow, unloads


def test_pytorch_audio_residency_modes(monkeypatch):
    # Eager non-transient stays resident.
    flow_eager, unloads_eager = _make_pt_audio_flow("eager")
    flow_eager._execute_forward_stage({"component": "decoder"})
    assert unloads_eager == []

    # Eager lifecycle transient component MUST be unloaded to stay within Prism lifecycle budget.
    flow_transient, unloads_transient = _make_pt_audio_flow(
        "eager", transient_components=("encoder",), comp="encoder"
    )
    flow_transient._execute_forward_stage({"component": "encoder"})
    assert unloads_transient == ["encoder"]

    # Lazy unloads and releases device memory once via RuntimeExecutor._unload_component_weights.
    releases = []
    monkeypatch.setattr(pt_exec, "_release_device_memory", lambda dev: releases.append(dev))
    rt = pt_exec.RuntimeExecutor.__new__(pt_exec.RuntimeExecutor)
    rt.strategy = None
    comp_exec = SimpleNamespace(_weights_loaded=True, _persistent=False, device="cuda:0", unload_weights=lambda: None)
    rt.executors = {"decoder": comp_exec}

    flow_lazy, unloads_lazy = _make_pt_audio_flow("lazy")
    flow_lazy._unload_component_weights = rt._unload_component_weights
    flow_lazy._execute_forward_stage({"component": "decoder"})
    assert comp_exec._weights_loaded is False
    assert releases == ["cuda:0"]

    # Persistent mode skips unload even in lazy mode.
    flow_persist, unloads_persist = _make_pt_audio_flow("lazy", persistent_mode=True)
    flow_persist._execute_forward_stage({"component": "decoder"})
    assert unloads_persist == []
