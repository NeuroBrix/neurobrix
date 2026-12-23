"""Each component that reads the request's sound, or the voice it asks for, is planned at the largest pass the run gives it
(core/runtime/heard_sounds.py), on both branches: the towers that read Whisper's log-mel, whose lengths are handed as
values, and the encoders a voice to imitate goes through. The sizes are the creators' (chatterbox-tts 0.1.7,
minicpmo-utils 1.0.6, and the towers' own formulas), not read back from the engine."""
from __future__ import annotations

import copy
import importlib
import json

import numpy as np
import pytest

from tests.unit.flow._vlm_walk import AUDIO, GRAPHS, LM, TOWER_COUNTS, VISION
from tests.unit.sound_facts import OMNI_VOICE, TTS_VOICE, voice_sound
from tests.unit.vlm_container import front_end, graph_of

sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
TURN = {"condition_type": "hidden_text_merge", "reference_turn": {"before": "", "after": ""}}


def _bindings(branch, root, flow, graphs, defaults=None, **request):
    if branch == "pytorch":
        pytest.importorskip("torch")
    members = {f"components/{name}/graph.json": graph_of(inputs) for name, inputs in graphs.items()}
    for place, held in {**members, "runtime/defaults.json": defaults or {}}.items():
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        (root / place).write_text(json.dumps(held))
    topology = {"flow": flow, "components": dict.fromkeys(graphs, {})}
    return importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(topology, root, "m", **request)


def _sound(root, name, samples, rate=16000):
    path = root / f"{name}.wav"
    sf.write(path, np.sin(np.arange(samples) / 9).astype(np.float32), rate)
    return str(path)


def _seeing(branch, root, creator, speech=None, **request):
    front_end(root, creator)
    flow = {"type": "vlm", "vlm": {"vision_component": VISION, "audio_component": AUDIO}, "speech": speech,
            "generation": {"lm_component": LM, "head_component": None}}
    return _bindings(branch, root, flow, GRAPHS[creator], {"lm_config": TOWER_COUNTS[creator]}, **request)


def _told(inputs):
    return {name: value.tolist() if hasattr(value, "dtype") else value for name, value in inputs.items()}


@BRANCHES
@pytest.mark.parametrize("creator,samples,inputs", [
    ("qwen3_omni", 48000, {"input_features": (128, 300), "feature_lens": [300], "aftercnn_lens": [39]}),
    ("ming", 48000, {"x": (1, 300, 128)}),
    ("minicpm", 48000, {"input_features": (1, 80, 300), "attention_mask": (1, 1, 150, 150)}),
    ("minicpm", 700000, {"input_features": (1, 80, 3000), "attention_mask": (1, 1, 1500, 1500)})])
def test_a_tower_is_sized_at_the_longest_pass_of_the_sound(branch, creator, samples, inputs, tmp_path):
    bindings = _seeing(branch, tmp_path, creator, sound_path=_sound(tmp_path, "a", samples))
    assert _told(bindings.sound_inputs(AUDIO)) == inputs
    assert bindings.sound_inputs(LM) == bindings.sound_inputs(VISION) == {}
    without = _seeing(branch, tmp_path, creator)
    (tmp_path / "runtime" / "defaults.json").unlink()                 # a request with no sound asks no fact of one
    assert without.sound_inputs(AUDIO) == {}


@BRANCHES
@pytest.mark.parametrize("voice,sound,frames", [(48000, None, 300), (48000, 16000, 300), (16000, 48000, 300)])
def test_the_tower_of_a_model_that_hears_its_voice_is_sized_on_it_too(branch, voice, sound, frames, tmp_path):
    said = {"global.mode": "audio", "global.reference_audio": _sound(tmp_path, "v", voice)}
    heard = None if sound is None else _sound(tmp_path, "a", sound)
    sized = lambda voice: _seeing(branch, tmp_path, "minicpm", TURN, sound_path=heard, voice=voice).sound_inputs(AUDIO)   # noqa: E731
    assert sized(said)["input_features"] == (1, 80, frames)
    if sound is None:
        assert sized({**said, "global.mode": "text"}) == {}


ENCODERS = {"ve": {"mels": ("float32", ["N", 160, 40])}, "spk": {"fbank": ("float32", [1, "T", 80])},
            "tok": {"mel": ("float32", [1, 128, "T"]), "mel_len": ("int64", [1])}}


def _speaking(branch, root, kind, given=True, **changed):
    rate, seconds = (24000, 11.3) if kind == "tts" else (16000, 33.0)
    path = root / "voice.wav"
    sf.write(path, voice_sound(rate, seconds), rate, subtype="FLOAT")
    speech = {**copy.deepcopy(TTS_VOICE if kind == "tts" else OMNI_VOICE), **changed}
    flow = {"speech": speech, **({"type": "tts_llm", "stages": [
        {"component": "ve", "role": "speaker_embedding"}, {"component": "t3", "role": "speech_lm"}]}
        if kind == "tts" else {"type": "vlm"})}
    if kind == "omni":
        front_end(root, "minicpm")
    return _bindings(branch, root, flow, ENCODERS, voice={"global.reference_audio": str(path)} if given else {})


@BRANCHES
@pytest.mark.parametrize("kind,sizes", [
    ("tts", {"ve": {"mels": (12, 160, 40)}, "spk": {"fbank": (1, 998, 80)}, "tok": {"mel": (1, 128, 1000), "mel_len": [1000]}}),
    ("omni", {"ve": {}, "spk": {"fbank": (1, 3298, 80)}, "tok": {"mel": (1, 128, 3000), "mel_len": [3000]}})])
def test_the_encoders_of_a_voice_are_sized_at_it(branch, kind, sizes, tmp_path):
    bindings = _speaking(branch, tmp_path, kind)
    assert {name: _told(bindings.sound_inputs(name)) for name in sizes} == sizes
    assert bindings.sound_inputs("t3") == {}
    assert all(_speaking(branch, tmp_path, kind, given=False).sound_inputs(name) == {} for name in sizes)


@BRANCHES
def test_the_tokenizer_of_a_voice_is_sized_at_the_longer_of_its_two_uses(branch, tmp_path):
    """The speech model hears six seconds of the voice; the sound engine is left three here."""
    sized = _speaking(branch, tmp_path, "tts", s3gen_reference_max_seconds=3).sound_inputs("tok")
    assert _told(sized) == {"mel": (1, 128, 600), "mel_len": [600]}


@BRANCHES
def test_a_length_handed_as_a_value_binds_the_symbol_that_reads_it(branch, tmp_path):
    bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings") if branch == "triton" or \
        pytest.importorskip("torch") else None
    sized = _speaking(branch, tmp_path, "tts").sound_inputs("tok")
    context = {"symbols": {"s0": {"source": "input::mel::dim_2", "trace_value": 8},
                           "s1": {"source": "input::mel_len::val_0", "trace_value": 8}}}
    bound = bindings.bind_from_shapes({"symbolic_context": context}, sized)
    assert {bound[s] for s in ("s0", "s1")} == {1000}
