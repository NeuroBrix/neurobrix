"""Unit tests for transient_components unloading under eager Prism plans."""
from types import SimpleNamespace
from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler


def test_iterative_process_unloads_transient_component_under_eager_plan(monkeypatch):
    handler = TritonIterativeProcessHandler.__new__(TritonIterativeProcessHandler)
    handler.ctx = SimpleNamespace(
        persistent_mode=False,
        plan=SimpleNamespace(loading_mode="eager", transient_components={"text_encoder"}),
        executors={"text_encoder": object(), "unet": object()},
        primary_device="cuda:0",
    )
    unloaded = []
    monkeypatch.setattr(handler, "_unload_component_weights", lambda name: unloaded.append(name), raising=False)
    monkeypatch.setattr(
        "neurobrix.triton.flow.iterative_process.release_flow_memory",
        lambda dev: None,
    )

    handler._unload_component("text_encoder", force=False)
    handler._unload_component("unet", force=False)
    assert unloaded == ["text_encoder"]
