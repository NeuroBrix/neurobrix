"""Card-less unit tests for TritonAudioEngine stage unloading under eager, lazy, and persistent modes."""
from __future__ import annotations

from types import SimpleNamespace

import neurobrix.triton.flow.audio as audio_mod


def _make_audio_flow(loading_mode: str, persistent_mode: bool = False, transient_components=None):
    unloads = []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode, transient_components=[] if transient_components is None else transient_components),
        connections_index={"decoder": {"x": ["x"]}},
        variable_resolver=SimpleNamespace(resolved={"x": object()}),
        pkg=SimpleNamespace(topology={"components": {"decoder": {"inputs": [{"name": "x"}]}}}),
        executors={"decoder": SimpleNamespace()},
    )
    flow = audio_mod.TritonAudioEngine.__new__(audio_mod.TritonAudioEngine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda c: None
    flow._execute_component = lambda c, m, s: None
    flow._unload_component_weights = lambda c: unloads.append(c)
    flow._try_chunked_forward = lambda c: False
    return flow, unloads


def test_audio_flow_residency_modes(monkeypatch):
    monkeypatch.setattr(audio_mod, "_is_tensor", lambda v: True)
    assert not hasattr(audio_mod, "release_flow_memory")

    flow_eager, unloads_eager = _make_audio_flow("eager")
    flow_eager._execute_forward_stage({"component": "decoder"})
    assert unloads_eager == []

    flow_lazy, unloads_lazy = _make_audio_flow("lazy")
    flow_lazy._execute_forward_stage({"component": "decoder"})
    assert unloads_lazy == ["decoder"]

    flow_persist, unloads_persist = _make_audio_flow("lazy", persistent_mode=True)
    flow_persist._execute_forward_stage({"component": "decoder"})
    assert unloads_persist == []

    flow_transient, unloads_transient = _make_audio_flow("eager", transient_components=["decoder"])
    flow_transient._execute_forward_stage({"component": "decoder"})
    assert unloads_transient == ["decoder"]

    flow_transient_persist, unloads_transient_persist = _make_audio_flow(
        "eager", persistent_mode=True, transient_components=["decoder"]
    )
    flow_transient_persist._execute_forward_stage({"component": "decoder"})
    assert unloads_transient_persist == []
