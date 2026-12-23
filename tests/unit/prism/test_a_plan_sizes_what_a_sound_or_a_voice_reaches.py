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

from tests.unit.flow._vlm_walk import APROJ, AUDIO, GRAPHS, LM, TOWER_COUNTS, VISION
from tests.unit.sound_facts import OMNI_VOICE, TTS_VOICE, WHOLE_PROMPT_VOICE, voice_sound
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
    return _bindings(branch, root, flow, GRAPHS[creator], {"lm_config": TOWER_COUNTS.get(creator, {})}, **request)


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


def _with_a_projection(branch, root, creator, speech=None, rank=3, **request):
    """The container of `creator`, its tower's graph telling the length of its vectors, [1, N, 4] or [N, 4], from the
    frames it is fed: half of them, rounded up, as the convolution of stride 2 of the three towers makes."""
    bindings = _seeing(branch, root, creator, speech, **request)
    bindings.flow["vlm"]["audio_projection_component"] = APROJ
    fed, axis = {"minicpm": ("input_features", 2), "ming": ("x", 1), "gemma": ("input_features", 1)}[creator]
    half = {"type": "floordiv", "left": {"type": "add", "left": {"type": "symbol", "id": "s0", "trace": 8}, "right": 1,
                                         "trace": 9}, "right": 2, "trace": 4}
    graph = graph_of(GRAPHS[creator][AUDIO])
    graph["tensors"].update({"made": {"shape": [1, 4, 4][-rank:], "symbolic_shape": {"dims": [1, half, 4][-rank:]}},
                             "mask": {"shape": [1, 9]}})
    context = {"symbols": {"s0": {"name": "seq_len", "source": f"input::{fed}::dim_{axis}", "trace_value": 8}}}
    (root / "components" / AUDIO / "graph.json").write_text(json.dumps(
        {**graph, "output_tensor_ids": ["made", "mask"], "symbolic_context": context}))
    return bindings


@BRANCHES
@pytest.mark.parametrize("rank", [3, 2])
@pytest.mark.parametrize("creator,samples,name,vectors", [
    ("ming", 48000, "audio_feats", 150), ("minicpm", 48000, "audio_features", 150),
    ("minicpm", 700000, "audio_features", 1500), ("gemma", 48000, "y", 150)])
def test_the_projection_after_a_tower_is_sized_at_the_vectors_the_tower_makes(branch, creator, samples, name, vectors,
                                                                            rank, tmp_path):
    heard = _sound(tmp_path, "a", samples)
    bindings = _with_a_projection(branch, tmp_path, creator, rank=rank, sound_path=heard)
    assert bindings.sound_inputs(APROJ) == {name: (1, vectors, 4)}
    assert set(bindings.sound_inputs(AUDIO)) == set(GRAPHS[creator][AUDIO])
    assert _with_a_projection(branch, tmp_path, creator, rank=rank).sound_inputs(APROJ) == {}


@BRANCHES
@pytest.mark.parametrize("voice,sound", [(48000, None), (48000, 16000), (16000, 48000)])
def test_the_projection_is_sized_on_the_voice_the_tower_hears_too(branch, voice, sound, tmp_path):
    said = {"global.mode": "audio", "global.reference_audio": _sound(tmp_path, "v", voice)}
    heard = None if sound is None else _sound(tmp_path, "a", sound)
    bindings = _with_a_projection(branch, tmp_path, "minicpm", TURN, sound_path=heard, voice=said)
    assert bindings.sound_inputs(APROJ) == {"audio_features": (1, 150, 4)}


@BRANCHES
def test_a_tower_whose_graph_does_not_tell_its_length_is_refused_by_name(branch, tmp_path):
    bindings = _with_a_projection(branch, tmp_path, "ming", sound_path=_sound(tmp_path, "a", 48000))
    place = tmp_path / "components" / AUDIO / "graph.json"
    place.write_text(json.dumps({**json.loads(place.read_text()), "symbolic_context": {}}))
    with pytest.raises(ValueError, match="dimension 1 of tensor 'made'.*follows the symbol s0"):
        bindings.sound_inputs(APROJ)


ENCODERS = {"ve": {"mels": ("float32", ["N", 160, 40])}, "spk": {"fbank": ("float32", [1, "T", 80])},
            "tok": {"mel": ("float32", [1, 128, "T"]), "mel_len": ("int64", [1])}}


def _speaking(branch, root, kind, given=True, **changed):
    rate, seconds = (24000, 11.3) if kind == "tts" else (16000, 33.0)
    path = root / "voice.wav"
    speech = {**copy.deepcopy({"tts": TTS_VOICE, "omni": OMNI_VOICE, "whole prompt": WHOLE_PROMPT_VOICE}[kind]), **changed}
    seconds = 29.0 if kind == "whole prompt" else seconds
    sf.write(path, voice_sound(rate, seconds), rate, subtype="FLOAT")
    flow = {"speech": speech, **({"type": "tts_llm", "stages": [
        {"component": "ve", "role": "speaker_embedding"}, {"component": "t3", "role": "speech_lm"}]}
        if kind == "tts" else {"type": "vlm"})}
    if kind == "omni":
        front_end(root, "minicpm")
    return _bindings(branch, root, flow, ENCODERS, voice={"global.reference_audio": str(path)} if given else {})


@BRANCHES
@pytest.mark.parametrize("kind,sizes", [
    ("tts", {"ve": {"mels": (12, 160, 40)}, "spk": {"fbank": (1, 998, 80)}, "tok": {"mel": (1, 128, 1000), "mel_len": [1000]}}),
    ("omni", {"ve": {}, "spk": {"fbank": (1, 3298, 80)}, "tok": {"mel": (1, 128, 3000), "mel_len": [3000]}}),
    ("whole prompt", {"ve": {}, "spk": {"fbank": (1, 2898, 80)}, "tok": {"mel": (1, 128, 2900), "mel_len": [2900]}})])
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


@BRANCHES
def test_what_an_input_not_given_binds_is_left_to_whoever_gives_it(branch, caplog):
    """A plan states a graph's lengths part by part. Before: each part said, one line a symbol, that the others' inputs
    were not among its own, thousands of lines before the plan of a video."""
    if branch == "pytorch":
        pytest.importorskip("torch")
    bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    dag = {"symbolic_context": {"symbols": {"s0": {"source": "input::mel::dim_2"}, "s1": {"source": "input::mel_len::val_0"},
                                            "s2": {"source": "op::aten.nonzero::0::out_0::dim_0"}}}}
    with caplog.at_level("WARNING"):
        assert bindings.bind_from_shapes(dag, {}) == {} and bindings.bind_from_shapes({}, {"mel": [1, 80, 9]}) == {}
        assert bindings.bind_from_shapes(dag, {"mel": [1, 80, 9]}) == {"s0": 9}
    assert not caplog.records
