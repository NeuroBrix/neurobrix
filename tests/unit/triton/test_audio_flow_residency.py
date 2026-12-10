"""Card-less unit tests for TritonAudioEngine eager residency and deduplicated release."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.triton.flow.audio import TritonAudioEngine


def _make_audio_flow(loading_mode: str, persistent_mode: bool = False):
    unloads = []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode),
        connections_index={"decoder": {"x": ["x"]}},
        variable_resolver=SimpleNamespace(resolved={"x": object()}),
        pkg=SimpleNamespace(topology={"components": {"decoder": {"inputs": [{"name": "x"}]}}}),
        executors={"decoder": SimpleNamespace()},
    )
    flow = TritonAudioEngine.__new__(TritonAudioEngine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda c: None
    flow._execute_component = lambda c, m, s: None
    flow._unload_component_weights = lambda c: unloads.append(c)
    return flow, unloads


def test_audio_flow_skips_unload_when_eager(monkeypatch):
    import neurobrix.triton.flow.audio as audio_mod
    monkeypatch.setattr(audio_mod, "_is_tensor", lambda v: True)

    flow_eager, unloads_eager = _make_audio_flow("eager")
    flow_eager._try_chunked_forward = lambda c: False
    flow_eager._execute_forward_stage({"component": "decoder"})
    assert unloads_eager == []

    flow_lazy, unloads_lazy = _make_audio_flow("lazy")
    flow_lazy._try_chunked_forward = lambda c: False
    flow_lazy._execute_forward_stage({"component": "decoder"})
    assert unloads_lazy == ["decoder"]
