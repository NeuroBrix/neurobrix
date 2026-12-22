"""The name a daemon serves is the one of the artefact its engine LOADED: read again by `load`, then kept. No card: the
real `InferenceEngine.load` on a container directory, its planner, package and executor stand-ins.

What this test does if the code is wrong: a name asked before the load, then changed on disk, still served after the
load (the name bound to what was read first, not to what was loaded): red; a name changed on disk after the load read by
the ready record the launcher shows, while requests are admitted under the loaded one: red."""
import json
from types import SimpleNamespace as NS

import pytest

from neurobrix import branch_door


def _called(directory, name):
    (directory / "manifest.json").write_text(json.dumps({"model_name": name, "family": "image"}))


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_the_name_is_read_at_the_load_and_kept_after_it(tmp_path, monkeypatch, mode):
    import neurobrix.cli.commands.run as run
    import neurobrix.cli.utils as utils
    import neurobrix.nbx as nbx
    import neurobrix.processors as processors
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.server import ServingDaemon
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"height": 64, "width": 64}))
    (tmp_path / "components" / "vae").mkdir(parents=True)
    (tmp_path / "components" / "vae" / "profile.json").write_text(json.dumps({"config": {"vae_scale_factor": 8}}))
    branch_door.choose(mode)
    profile = NS(cpu=None, device_count=1)
    monkeypatch.setattr(utils, "find_model", lambda name: tmp_path)
    monkeypatch.setattr(nbx.NBXContainer, "load", staticmethod(lambda p: NS(
        _cache_path=tmp_path, cache_path=tmp_path, has_preloaded_plan_metadata=False,
        get_manifest=lambda: {"family": "image", "model_name": "an image model"}, get_neural_components=lambda: [])))
    monkeypatch.setattr("neurobrix.core.runtime.loader.NBXRuntimeLoader", lambda: NS(load=lambda path: NS()))
    monkeypatch.setattr(processors, "open_declared", lambda *a, **k: None)
    monkeypatch.setattr(run, "growth_baseline", lambda *a: None)
    monkeypatch.setattr(branch_door.module("prism", "loader"), "launch_profile", lambda *a, **k: profile)
    if mode == "triton":
        monkeypatch.setattr(branch_door.module("dtype", mode="triton"), "declare_hardware_profile", lambda hw: None)
    for method, answer in (("_plan_and_gate_slow", lambda self, hw, ic: (NS(primary_device="cpu", strategy="single_gpu"), ic)),
                           ("_resolve_warm_serving", lambda self, *a: False), ("_maybe_prewarm", lambda self: None),
                           ("_build_serving_executor", lambda self, cls: NS(setup=lambda: None)),
                           ("_build_kv_tier", lambda self, *a: (None, "")), ("holds_decode_session", lambda self: False)):
        monkeypatch.setattr(InferenceEngine, method, answer)

    _called(tmp_path, "Before")
    engine = InferenceEngine(str(tmp_path), "any-profile", mode)
    daemon = ServingDaemon("x", "none", engine=engine)
    assert daemon.served_name() == "Before"
    _called(tmp_path, "Loaded")
    engine.load()
    assert daemon.served_name() == "Loaded", "the name served is not the one of the artefact loaded"
    _called(tmp_path, "Renamed-After")
    assert daemon.served_name() == daemon._ready_record()["name"] == "Loaded"
