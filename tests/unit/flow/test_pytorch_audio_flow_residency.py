"""Unit tests for PyTorch AudioEngine stage unloading under eager, lazy, and persistent modes."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from neurobrix.pytorch.core.flow import audio as pt_audio


def _make_pt_audio_flow(loading_mode: str, persistent_mode: bool = False):
    unloads = []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode),
        connections_index={"decoder": {"x": ["x"]}},
        variable_resolver=SimpleNamespace(resolved={"x": torch.zeros(1)}),
        pkg=SimpleNamespace(topology={"components": {"decoder": {"inputs": [{"name": "x"}]}}}),
        executors={"decoder": SimpleNamespace()},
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


def test_pytorch_audio_residency_modes():
    assert not hasattr(pt_audio, "release_flow_memory")

    flow_eager, unloads_eager = _make_pt_audio_flow("eager")
    flow_eager._execute_forward_stage({"component": "decoder"})
    assert unloads_eager == []

    flow_lazy, unloads_lazy = _make_pt_audio_flow("lazy")
    flow_lazy._execute_forward_stage({"component": "decoder"})
    assert unloads_lazy == ["decoder"]

    flow_persist, unloads_persist = _make_pt_audio_flow("lazy", persistent_mode=True)
    flow_persist._execute_forward_stage({"component": "decoder"})
    assert unloads_persist == []
