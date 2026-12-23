"""Each component of a voice is planned at what the flow hands it: the text and the codes of the longest answer, the voice
spoken in, the sound latent of one step (core/runtime/spoken_lengths), and the vectors a language model splices itself
(core/runtime/prompt_rows.spliced_vectors).

Before: a request states none of these lengths, and each component was priced at the extent its graph was captured at.
The numbers here are counted by hand from the lengths the container of the cell declares; every graph is built at a batch of
five, that no request runs. Both branches, no card."""
import copy
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.speech_cfm import backbone_extent, backbone_rows, speaker_key
from neurobrix.core.runtime import heard_sounds
from neurobrix.core.runtime.spoken_lengths import spoken_shapes
from tests.unit.decoder_facts import NEXT_TOKEN_PARTS, decoding, table
from tests.unit.sound_facts import OMNI_VOICE, TTS_VOICE, voice_sound
from tests.unit.triton.test_speech_cfm_causal_bucketing import _causal_softmax_dag
from tests.unit.vlm_container import front_end

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
MEL, SAID, MOST = 80, 8, 20                                 # the request's tokens of text, the creator's most codes
VOICES = {"Ana": (3, 6), "Bob": (5, 10)}                    # codes, mel frames


def _graph(out=None, **inputs):
    """A component whose every input axis is a symbol; `out`: the dims of its output."""
    symbols, tensors = {}, {}
    for name, shape in inputs.items():
        tensors[f"input::{name}"] = {"input_name": name, "is_input": True, "dtype": "float32", "shape": shape}
        for axis in range(len(shape)):
            symbols[f"{name}{axis}"] = {"name": f"d{len(symbols)}", "source": f"input::{name}::dim_{axis}",
                                        "trace_value": shape[axis]}
    if out:
        tensors["made"] = {"shape": [d if isinstance(d, int) else d["trace"] for d in out], "symbolic_shape": {"dims": out}}
    return {"tensors": tensors, "input_tensor_ids": [f"input::{n}" for n in inputs],
            "output_tensor_ids": ["made"] if out else [], "symbolic_context": {"symbols": symbols}}


def _times(symbol, built, n):
    return {"type": "mul", "left": {"type": "symbol", "id": symbol, "trace": built}, "right": n, "trace": built * n}


PARTS = {"text_embedding": "say", "hidden_projection": "bridge", "backbone": "draw", "codec_head": "head",
         "codec_embedding": "codes", "flow_encoder": "encode", "flow_decoder": "solve", "vocoder": "sound",
         "speaker_encoder": "hear", "speech_tokenizer": "tok"}
QUARTER = {"type": "floordiv", "left": {"type": "symbol", "id": "mel2", "trace": 8}, "right": 4, "trace": 2}
GRAPHS = {
    "say": _graph(input=[5, 4]), "bridge": _graph(x=[4, 16]), "draw": _graph(inputs_embeds=[5, 9, 16], position_ids=[5, 9]),
    "head": _graph(x=[5, 9, 16]), "codes": _graph(input=[5, 9]),
    "encode": _graph([1, _times("token1", 7, 2), MEL], token=[5, 7], embedding=[5, 192], prompt_feat=[5, 4, MEL]),
    "solve": _graph([2, MEL, _times("x2", 14, 1)], x=[5, MEL, 14], t=[5], spks=[5, MEL]), "sound": _graph(speech_feat=[5, MEL, 9]),
    "hear": _graph(fbank=[5, 9, 80]), "tok": _graph([1, QUARTER], mel=[5, 128, 8], mel_len=[5]),
}


def _bindings(branch, root, graphs, topology, voice=None, defaults=None, sound=None):
    if branch == "pytorch":
        pytest.importorskip("torch")
    for name, graph in graphs.items():
        (root / "components" / name).mkdir(parents=True)
        (root / "components" / name / "graph.json").write_text(json.dumps({"component_name": name, **graph}))
    (root / "runtime").mkdir()
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults or {}))
    return importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(
        {"connections": [], **topology}, root, "m", voice=voice or {}, sound_path=sound)


#: a language model that draws the codes, behind the encoder of the voice it copies
DRAWS = {"type": "tts_llm", "stages": [{"component": "ve", "role": "speaker_embedding"}, {"component": "t3", "role": "speech_lm"}]}


@pytest.fixture
def speaking(tmp_path):
    """A model that answers aloud, or (`draws`) one whose language model draws the codes."""
    from safetensors.numpy import save_file

    def made(branch, voice=None, tokens=SAID, draws=False, vocoder=None, defaults=None, graphs=GRAPHS, **speech):
        topology = {"components": dict.fromkeys(graphs, {}), "flow": {**(DRAWS if draws else {"type": "vlm"}), "speech": {
            "components": PARTS, "speaker_constants": "voices", "default_speaker": None, "max_new_token": MOST,
            "vocoder": {"finalize": True, "pre_lookahead_len": 3, "up_rate": 2, **(vocoder or {})}, **speech}}}
        held = _bindings(branch, tmp_path, graphs, topology, voice, defaults)
        save_file({f"voices.{name}.{what}": np.zeros(shape, np.float32) for name, (codes, mel) in VOICES.items()
                   for what, shape in (("prompt_tokens", (1, codes)), ("prompt_mel", (mel, MEL)), ("xvector", (1, 192)))},
                  str(tmp_path / "runtime" / "speech_constants.safetensors"), metadata={"format": "np"})
        asked = SimpleNamespace(decode_tokens=tokens)

        def shape(comp):
            got = held._received(comp, held.graph(comp), asked)
            return {t["input_name"]: [got.get(f"{t['input_name']}{axis}") for axis in range(len(t["shape"]))]
                    for t in held.graph(comp)["tensors"].values() if t.get("input_name")}
        shape.held = held
        return shape
    return made


@BRANCHES
def test_the_text_of_the_answer_and_its_codes_are_counted_at_their_longest(branch, speaking):
    shape = speaking(branch, {"global.mode": "audio", "global.speaker": "ana"})
    assert shape("say") == {"input": [1, SAID]} and shape("bridge") == {"x": [SAID, 16]}
    drawn = SAID + 2 + MOST - 1                              # the text, the two tokens that close it, the codes but the last
    assert shape("draw") == {"inputs_embeds": [1, drawn, 16], "position_ids": [1, drawn]}
    assert shape("head") == {"x": [1, 1, 16]} and shape("codes") == {"input": [1, 1]}
    assert shape("hear") == {"fbank": [None] * 3}, "the encoder of a voice to copy reads no answer"


@BRANCHES
@pytest.mark.parametrize("voice,trim,codes,mel", [
    ({"global.speaker": "ana"}, 0, 3, 6), ({"global.speaker": "Bob"}, 0, 5, 10), ({}, 0, 5, 10), ({"global.speaker": "ana"}, 6, 3, 6)],
    ids=["ana", "bob", "the longest where none is named", "look-ahead cut"])
def test_the_sound_is_sized_by_the_voice_spoken_in_and_the_codes_of_the_answer(branch, voice, trim, codes, mel, speaking):
    shape = speaking(branch, {"global.mode": "audio", **voice}, vocoder={"finalize": not trim})
    frames = 2 * (codes + MOST) - trim
    assert shape("encode") == {"token": [1, codes + MOST], "embedding": [1, 192], "prompt_feat": [1, mel, MEL]}
    assert shape("solve") == {"x": [2, MEL, frames], "t": [2], "spks": [2, MEL]}, "both guidance passes at once"
    assert shape("sound") == {"speech_feat": [1, MEL, frames - mel]}, "the frames of the voice are not said"


@BRANCHES
def test_a_component_is_given_the_shape_of_each_of_its_inputs_and_of_nothing_else(branch, speaking):
    held = speaking(branch, {"global.speaker": "ana"}).held
    assert spoken_shapes(held.topology, held.cache_path, "encode", held.graph, held.voice, SAID, None) == {
        "token": [1, 3 + MOST], "embedding": [1, 192], "prompt_feat": [1, 6, MEL]}


@BRANCHES
@pytest.mark.parametrize("kind,rate,seconds,codes,mel", [("tts", 24000, 11.3, 250, 500), ("omni", 16000, 33.0, 825, 1650)])
def test_a_voice_to_copy_is_counted_at_the_codes_and_the_frames_of_its_sound(branch, kind, rate, seconds, codes, mel, speaking, tmp_path):
    """One code for four frames of a hundred a second, on ten seconds of the sound where the language model draws the codes;
    else on windows of 3000 and 700 frames, whose 750 and 175 codes lose 50 at each inner end."""
    pytest.importorskip("soxr")
    path, facts = tmp_path / "voice.wav", copy.deepcopy(TTS_VOICE if kind == "tts" else OMNI_VOICE)
    pytest.importorskip("soundfile").write(path, voice_sound(rate, seconds), rate, subtype="FLOAT")
    front_end(tmp_path, "minicpm")
    del facts["components"]
    shape = speaking(branch, {"global.reference_audio": str(path)}, draws=kind == "tts", tokens=MOST, vocoder=facts.pop("vocoder"), **facts)
    frames = 2 * (codes + MOST)
    assert shape("encode") == {"token": [1, codes + MOST], "embedding": [1, 192], "prompt_feat": [1, mel, MEL]}
    assert shape("solve")["x"] == [2, MEL, frames] and shape("sound") == {"speech_feat": [1, MEL, frames - mel]}


@BRANCHES
def test_the_container_s_own_voice_is_taken_where_the_request_names_none(branch, speaking):
    assert speaking(branch, default_speaker="Ana")("encode")["token"] == [1, 3 + MOST]


@BRANCHES
@pytest.mark.parametrize("tokens,defaults,text", [(None, {}, MOST), (None, {"max_tokens": 6}, 6), (500, {}, MOST)],
                         ids=["no bound", "the container's bound", "past the voice's end"])
def test_an_answer_is_never_longer_than_the_voice_that_says_it(branch, tokens, defaults, text, speaking):
    shape = speaking(branch, {"global.mode": "audio", "global.speaker": "ana"}, tokens=tokens, defaults=defaults)
    assert shape("say") == {"input": [1, text]} and shape("encode")["token"] == [1, 3 + MOST]


@BRANCHES
@pytest.mark.parametrize("mode", [{}, {"global.mode": "tts"}], ids=["no mode", "its own mode"])
def test_a_model_whose_language_model_draws_the_codes_is_sized_by_the_request_s_tokens(branch, mode, speaking):
    shape = speaking(branch, {"global.speaker": "ana", **mode}, draws=True, tokens=12)
    assert shape("encode")["token"] == [1, 3 + 12] and shape("sound") == {"speech_feat": [1, MEL, 2 * 15 - 6]}


@BRANCHES
def test_codes_no_one_bounds_are_refused_by_the_name_of_their_bound(branch, speaking):
    with pytest.raises(RuntimeError, match="max_tokens"):
        speaking(branch, {"global.speaker": "ana"}, draws=True, tokens=None)("encode")


@BRANCHES
@pytest.mark.parametrize("mode,speech", [("text", {}), ("audio", {"condition_type": "prompt_embeds_plus_hidden"})],
                         ids=["a text answer", "a talker of the whole question, sized by its text"])
def test_an_answer_that_is_not_said_sizes_no_voice(branch, mode, speech, speaking):
    shape = speaking(branch, {"global.mode": mode}, **speech)
    assert all(set(sum(shape(comp).values(), [])) == {None} for comp in GRAPHS)


@BRANCHES
def test_a_causal_decoder_of_codes_is_planned_at_the_power_of_two_it_is_filled_to(branch, speaking):
    causal = {**GRAPHS, "draw": {**GRAPHS["draw"], **_causal_softmax_dag()}}
    rows = backbone_rows(causal["draw"], SAID + 2 + MOST - 1)
    assert rows > SAID + 2 + MOST - 1 and rows & (rows - 1) == 0
    assert speaking(branch, {"global.speaker": "ana"}, graphs=causal)("draw")["inputs_embeds"] == [1, rows, 16]


def test_a_voice_is_found_whatever_its_letters_case_and_keeps_its_own_name():
    names, speech = [f"voices.{name}.xvector" for name in VOICES], {"speaker_constants": "voices", "default_speaker": None}
    assert speaker_key(speech, {"global.speaker": "bOB"}, names) == ("voices.Bob", "Bob")
    with pytest.raises(RuntimeError, match="unknown speaker 'Carl'"):
        speaker_key(speech, {"global.speaker": "Carl"}, names)


@pytest.mark.parametrize("rows,causal,known,at", [(9, True, None, 32), (33, True, 64, 64), (33, True, 63, 33), (9, False, 4, 9)])
def test_a_context_is_filled_up_to_a_power_of_two_its_decoder_knows(rows, causal, known, at):
    assert backbone_extent(rows, causal, known) == at


def test_a_causal_decoder_is_filled_up_to_the_positions_of_its_own_table():
    learned = _causal_softmax_dag({"positions": {"op_type": "aten::embedding", "input_tensor_ids": ["table", "input::position_ids"],
                                                "output_tensor_ids": ["rows"]}})
    learned["tensors"] = {"table": {"shape": [40, 16]}}
    assert (backbone_rows(learned, 9), backbone_rows(learned, 33), backbone_rows(_causal_softmax_dag(), 33)) == (32, 33, 64)


def test_the_shapes_of_the_voices_are_read_from_the_container_s_file(tmp_path):
    from neurobrix.core.flow.speech_cfm import constant_shapes
    with pytest.raises(ContractRefusal, match="speech_constants"):
        constant_shapes(tmp_path)


# -- a next-token diffusion: one latent a step ---------------------------------------------------------------------------

STEP = {
    "diffusion_head": (_graph(noisy=[5, 64], when=[5]), {"noisy": [2, 64], "when": [2]}),
    "acoustic_tokenizer": (_graph([1, 1, _times("latents2", 23, 3200)], latents=[5, 64, 23]), {"latents": [1, 64, 1]}),
    "semantic_tokenizer": (_graph(wave=[5, 1, 73600]), {"wave": [1, 1, 3200]}),
    "acoustic_connector": (_graph(features=[2, 23, 64]), {"features": [1, 1, 64]}),
    "semantic_connector": (_graph(features=[2, 23, 128]), {"features": [1, 1, 128]}),
}


@BRANCHES
def test_the_parts_of_a_next_token_diffusion_are_planned_at_one_latent_a_step(branch, tmp_path):
    held = _bindings(branch, tmp_path, {**{NEXT_TOKEN_PARTS[part]: graph for part, (graph, _) in STEP.items()}, "lm": _graph(x=[1, 23, 8])},
                     decoding("next_token_diffusion", "lm"))
    for part, (graph, handed) in STEP.items():
        got = held._received(NEXT_TOKEN_PARTS[part], held.graph(NEXT_TOKEN_PARTS[part]), SimpleNamespace(decode_tokens=9))
        assert got == {f"{name}{axis}": n for name, shape in handed.items() for axis, n in enumerate(shape)}, part
    assert held._received("lm", held.graph("lm"), SimpleNamespace(decode_tokens=9)) == {}


# -- a language model that places the vectors itself ---------------------------------------------------------------------

@BRANCHES
@pytest.mark.parametrize("seen,heard,rows", [(None, (), (1, 1)), (7, (), (7, 1)), (7, (3, 2), (7, 5))],
                         ids=["neither", "an image", "an image and two sounds"])
def test_a_model_that_splices_its_vectors_is_planned_at_their_count(branch, seen, heard, rows, tmp_path, monkeypatch):
    monkeypatch.setattr(heard_sounds, "tower_vectors", lambda *_a: list(heard))
    lm = _graph([1, 9, 8], inputs_embeds=[1, 9, 16], vision_hidden_states=[64, 16], audio_hidden_states=[50, 16])
    held = _bindings(branch, tmp_path, {"lm": lm, "other": lm}, decoding("vlm", "lm", vlm={"vision_component": None}, rows=table("lm"),
                                                                          components=("other",)))
    held._visual = None if seen is None else SimpleNamespace(count=seen, passes=())
    monkeypatch.setattr(held, "sound_inputs", lambda comp: {})
    got = held._received("lm", held.graph("lm"), SimpleNamespace(decode_tokens=9))
    assert got == {"vision_hidden_states0": rows[0], "vision_hidden_states1": 16, "audio_hidden_states0": rows[1],
                   "audio_hidden_states1": 16}
    assert held._received("other", held.graph("other"), SimpleNamespace(decode_tokens=9)) == {}
    held._graphs["lm"] = _graph(inputs_embeds=[1, 9, 16])
    assert held._received("lm", held.graph("lm"), SimpleNamespace(decode_tokens=9)) == {}, "its vectors stand in its rows"


# -- a language model that speaks in the tokens of a codec ---------------------------------------------------------------

@BRANCHES
def test_the_codec_of_audio_tokens_is_planned_at_one_window(branch, tmp_path):
    codes = {"codebook_size": 9, "layout": {"c0": [0], "c1": [1, 4], "c2": [2, 3, 5, 6]}, "window_frames": 4, "keep_samples": [1, 2]}
    topology = decoding("autoregressive_generation", "lm", components=("codec",),
                        audio={"stages": [{"component": "lm"}, {"component": "codec", "audio_codes": codes}]})
    held = _bindings(branch, tmp_path, {"lm": _graph(x=[1, 9, 8]), "codec": _graph(c0=[1, 9], c1=[1, 9], c2=[1, 9])}, topology,
                     defaults={"audio_output_type": "snac_codec", "audio_token_start": 5})
    got = held._received("codec", held.graph("codec"), SimpleNamespace(decode_tokens=9))
    assert got == {"c00": 1, "c01": 4, "c10": 1, "c11": 8, "c20": 1, "c21": 16}
    assert held._received("lm", held.graph("lm"), SimpleNamespace(decode_tokens=9)) == {}
    (tmp_path / "runtime" / "defaults.json").write_text("{}")
    assert held._received("codec", held.graph("codec"), SimpleNamespace(decode_tokens=9)) == {}, "no token of this one is a sound"
