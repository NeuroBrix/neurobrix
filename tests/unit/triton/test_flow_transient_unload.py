"""Unit tests for transient_components unloading under eager Prism plans."""
from types import SimpleNamespace
from neurobrix.triton.flow.audio import TritonAudioEngine
from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler


def test_audio_flow_unloads_transient_component_under_eager_plan(monkeypatch):
    flow = TritonAudioEngine.__new__(TritonAudioEngine)
    t = object()
    flow.ctx = SimpleNamespace(
        persistent_mode=False,
        plan=SimpleNamespace(loading_mode="eager", transient_components={"encoder"}),
        executors={"encoder": SimpleNamespace(_dag={"tensors": {"t0": {"input_name": "x"}}}), "decoder": SimpleNamespace(_dag={"tensors": {"t0": {"input_name": "x"}}})},
        connections_index={},
        variable_resolver=SimpleNamespace(resolved={"encoder.x": t, "decoder.x": t}),
        pkg=SimpleNamespace(
            topology={
                "components": {
                    "encoder": {"interface": {"inputs": ["x"]}},
                    "decoder": {"interface": {"inputs": ["x"]}},
                }
            }
        ),
    )
    unloaded = []
    monkeypatch.setattr("neurobrix.triton.flow.audio._is_tensor", lambda v: v is t)
    monkeypatch.setattr(flow, "_ensure_weights_loaded", lambda name: None, raising=False)
    monkeypatch.setattr(flow, "_try_chunked_forward", lambda name: False, raising=False)
    monkeypatch.setattr(flow, "_execute_component", lambda name, fn, args: None, raising=False)
    monkeypatch.setattr(flow, "_unload_component_weights", lambda name: unloaded.append(name), raising=False)

    flow._execute_forward_stage({"component": "encoder"})
    flow._execute_forward_stage({"component": "decoder"})
    assert unloaded == ["encoder"]


def test_iterative_process_unloads_transient_component_under_eager_plan(monkeypatch):
    handler = TritonIterativeProcessHandler.__new__(TritonIterativeProcessHandler)
    handler.ctx = SimpleNamespace(
        persistent_mode=False,
        plan=SimpleNamespace(loading_mode="eager", transient_components={"text_encoder"}),
        executors={"text_encoder": object(), "unet": object()},
        primary_device="cuda:0",
    )
    unloaded = []
    monkeypatch.setattr("neurobrix.triton.flow.audio._is_tensor", lambda v: v is t)
    monkeypatch.setattr(handler, "_unload_component_weights", lambda name: unloaded.append(name), raising=False)
    monkeypatch.setattr(
        "neurobrix.triton.flow.iterative_process.release_flow_memory",
        lambda dev: None,
    )

    handler._unload_component("text_encoder", force=False)
    handler._unload_component("unet", force=False)
    assert unloaded == ["text_encoder"]
