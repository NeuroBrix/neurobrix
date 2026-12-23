"""`sound_inputs` of both branches' plan bindings: the shape a request's sound enters the first listening stage at, on
the input the container connects it to, and nothing for any other component or request."""
import importlib
import importlib.util
from types import SimpleNamespace

import pytest

from neurobrix.core.module.audio import mel_dsp


def _bindings(branch, tmp_path, monkeypatch, **over):
    if branch == "pytorch" and importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed: the PyTorch branch's Prism is not importable on this host")
    B = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    rule = next(c.__dict__["sound_inputs"] for c in vars(B).values() if isinstance(c, type) and "sound_inputs" in c.__dict__)
    monkeypatch.setattr(mel_dsp, "audio_front_end", lambda folder: {"type": "whisper_mel", "folder": folder})
    monkeypatch.setattr(mel_dsp, "features_extent", lambda front, clip, dims: (1, 80, 3000))
    me = SimpleNamespace(**{**dict(
        flow={"audio": {"input": {"modality": "audio", "variable": "global.sound"},
                        "stages": [{"component": "ear"}, {"component": "mouth"}]}},
        sound_path=tmp_path / "a.wav", cache_path=tmp_path, _sound=None, graph=lambda comp: {"tensors": {}, "ops": {}},
        topology={"connections": [{"from": "global.sound", "to": "ear.features"},
                                  {"from": "global.sound", "to": "mouth.voice"},
                                  {"from": "global.tokens", "to": "ear.tokens"}]}), **over})
    monkeypatch.setattr("neurobrix.core.runtime.input_extents.first_input_dims", lambda graph: (1, 80, 3000))
    return lambda comp: rule(me, comp)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_first_stage_receives_the_sound_on_its_connected_input_alone(branch, tmp_path, monkeypatch):
    sized = _bindings(branch, tmp_path, monkeypatch)
    assert sized("ear") == {"features": (1, 80, 3000)}
    assert sized("mouth") == {}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("over", [
    {"sound_path": None}, {"cache_path": None}, {"flow": {}},
    {"flow": {"audio": {"input": {"modality": "text", "variable": "global.sound"}, "stages": [{"component": "ear"}]}}},
], ids=["no sound", "no container files", "no listening flow", "a speaking flow"])
def test_any_other_request_receives_none(branch, over, tmp_path, monkeypatch):
    assert _bindings(branch, tmp_path, monkeypatch, **over)("ear") == {}


@pytest.mark.parametrize("pads, extent", [(None, (1, 80, 90)), ([0, 0, 10], (1, 80, 100))])
def test_the_extent_counts_the_zeros_a_frozen_time_asks_for(pads, extent, monkeypatch):
    import numpy as np
    monkeypatch.setattr(mel_dsp, "extract_features_np", lambda *a: (np.zeros((1, 80, 90)), 90))
    monkeypatch.setattr(mel_dsp, "frozen_dim_padding", lambda *a: pads)
    assert mel_dsp.features_extent({"type": "whisper_mel"}, "a.wav", None) == extent
