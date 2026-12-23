"""A text of several speakers is spoken in a voice for each of them (contract amendment 47, `core/flow/speaker_voices`).

Before: the whole text was one line of a speaker 0, no voice was given to the model, `--reference-audio` was refused and
`--speaker` changed nothing. The numbers here are counted by hand from the facts of `voice_facts` and from what the creator's
processor writes (vibevoice-community/VibeVoice, processor/vibevoice_processor.py `_parse_script`, `_create_voice_prompt`,
demo/inference_from_file.py `parse_txt_script`). Both branches, no card."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import speaker_voices as SV
from tests.unit.decoder_facts import NEXT_TOKEN_PARTS, decoding
from tests.unit.run_draws import Stream, unarmed  # noqa: F401
from tests.unit.voice_facts import DEFAULTS, END, HELD, RATE, ROW, START, Words, speaking, write_wave

TOPOLOGY = decoding("next_token_diffusion", "lm")


# -- the lines -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("prompt,lines", [
    ("Speaker 1: Hello.\nSpeaker 2: Hi.", [(0, "Hello."), (1, "Hi.")]),
    ("speaker  0 : a\nSPEAKER 1:b", [(0, "a"), (1, "b")]),                       # a zero: the numbers stand as written
    ("Speaker 2: a\nSpeaker 5: b", [(1, "a"), (4, "b")]),                        # all above zero: one less each
    ("Speaker 1: a: b\n\n  and more \nSpeaker 2:\nlater", [(0, "a: b and more"), (1, "later")]),
    ("  one line  ", [(0, "one line")]),
    ("first\n\nsecond", [(0, "first"), (0, "second")]),                          # no speaker: one, line by line
    ("before\nSpeaker 2: a", [(0, "before"), (1, "a")]),
    ("Speaker 1: a\nSpeaker 2:", [(0, "a")]),                                    # nothing to say: no turn
])
def test_a_text_is_cut_into_the_turns_of_its_speakers(prompt, lines):
    assert SV.script_lines(prompt) == lines


def test_the_creator_s_replacements_are_made_before_the_cut():
    assert SV.script_lines("Speaker\u20191: it\u2019s", [["\u2019", " "]]) == [(0, "it s")]


@pytest.mark.parametrize("prompt", ["", " \n ", "Speaker 1:"])
def test_a_text_that_says_nothing_is_refused(prompt):
    with pytest.raises(RuntimeError, match="nobody a word"):
        SV.script_lines(prompt)


# -- the voices ---------------------------------------------------------------------------------------------------------

def _voices(root, speakers=(0,), **asked):
    held = SV.voices_of(TOPOLOGY, root, DEFAULTS, {f"global.{k}": v for k, v in asked.items()}, list(speakers))
    return {speaker: [round(float(x), 5) for x in sound] for speaker, sound in held}


ANA, BOB = [0.05623, -0.05623] * 5, [0.06887, 0.0, -0.06887]


def test_a_speaker_without_a_voice_asked_has_the_container_s_own(tmp_path):
    speaking(tmp_path)
    assert _voices(tmp_path) == {0: ANA}
    assert _voices(tmp_path, (0, 3), speaker="en-Bob_man") == {0: BOB, 3: ANA}


@pytest.mark.parametrize("name", ["en-Bob_man", "Bob", "bob", "bob_MAN"])
def test_a_voice_is_named_whole_or_in_part(name, tmp_path):
    assert _voices(speaking(tmp_path), speaker=name) == {0: BOB}


def test_a_whole_name_wins_over_a_longer_one_that_holds_it():
    assert SV._known_voice("Bob", ["Bobby", "Bob"]) == "Bob" and SV._known_voice("bo", ["Bobby", "Bob"]) == "Bobby"


def test_a_voice_is_found_as_its_creator_finds_it(tmp_path, caplog):
    speaking(tmp_path)
    with caplog.at_level("INFO"):
        assert _voices(tmp_path, speaker="en-Bob_man_v2") == {0: BOB}           # the name given holds the voice's
        assert not caplog.records
        assert _voices(tmp_path, (0, 1), speaker=["Bob", "Carl"]) == {0: BOB, 1: ANA}        # else the first, said
        assert "called 'Carl' (en-Ana_woman, en-Bob_man): en-Ana_woman speaks" in caplog.text


def test_the_speakers_given_no_voice_are_said(tmp_path, caplog):
    speaking(tmp_path)
    with caplog.at_level("INFO"):
        assert _voices(tmp_path, (0, 1, 2)) == {0: ANA, 1: ANA, 2: ANA} and not caplog.records      # none was given
        assert _voices(tmp_path, (0, 1, 2), speaker="Bob") == {0: BOB, 1: ANA, 2: ANA}
        assert "no voice is given for speaker 2, 3: en-Ana_woman speaks for each" in caplog.text


def test_the_nth_voice_is_the_nth_speaker_s_sounds_before_names(tmp_path, caplog):
    speaking(tmp_path)
    sound = tmp_path / "me.wav"
    write_wave(sound, [16384, 16384, -16384, -16384], RATE)
    mine = [0.05623, 0.05623, -0.05623, -0.05623]
    with caplog.at_level("INFO"):
        assert _voices(tmp_path, (0, 1), reference_audio=str(sound), speaker="Bob") == {0: mine, 1: BOB}
        assert _voices(tmp_path, (0, 1), speaker=["Bob", "Ana"]) == {0: BOB, 1: ANA}
        assert not caplog.records
        assert _voices(tmp_path, (1,), speaker=["Bob", "Ana", "Bob"]) == {1: ANA}
    assert "voice 1, 3 of the request" in caplog.text


def test_no_voice_is_given_when_the_request_wants_none(tmp_path):
    assert _voices(speaking(tmp_path), (0, 1), no_voice=True) == {}


def test_a_voice_too_loud_after_its_level_is_brought_under_one(tmp_path):
    speaking(tmp_path, processor={"target_dB_FS": 0})
    assert _voices(tmp_path, speaker="Bob") == {0: [1.0, 0.0, -1.0]}
    speaking(tmp_path, processor={"db_normalize": False})
    assert _voices(tmp_path, speaker="Bob") == {0: [0.5, 0.0, -0.5]}


def test_the_creator_s_epsilon_is_in_both_divisions(tmp_path):
    speaking(tmp_path, processor={"target_dB_FS": 20, "db_normalize_eps": 0.5})
    level = 0.5 * 10 / ((0.5 / 3) ** 0.5 + 0.5)
    first, middle, last = _voices(tmp_path, speaker="Bob")[0]
    assert (first, middle, last) == (pytest.approx(level / (level + 0.5), abs=1e-5), 0.0, -first)


# -- the prompt ---------------------------------------------------------------------------------------------------------

def _script(root, prompt, **asked):
    tok = Words()
    return tok, SV.spoken_script(tok, TOPOLOGY, root, DEFAULTS, {"global.prompt": prompt, **{f"global.{k}": v for k, v in asked.items()}})


def test_the_prompt_holds_the_voices_then_the_lines(tmp_path):
    tok, script = _script(speaking(tmp_path), "Speaker 1: It\u2019s me.\nSpeaker 2: Hi.\nSpeaker 1: Bye.", speaker=["Ana", "Bob"])
    assert tok.pieces == [" system words\n", " Voice input:\n", " Speaker 0:", "\n", " Speaker 1:", "\n", " Text input:\n",
                          " Speaker 0: It's me.\n", " Speaker 1: Hi.\n", " Speaker 0: Bye.\n", " Speech output:\n"]
    assert script.ids == [0, 1, 2, 3, START, ROW, ROW, ROW, END, 4, 5, START, ROW, END, 6, 7, 8, 9, 10, 11, START]
    assert script.frames == (3, 1) and script.places == [5, 6, 7, 12]            # ten samples, then three, by fours
    assert script.sounds.shape == (2, 1, 10) and script.sounds.dtype == np.float32
    assert np.round(script.sounds[1, 0], 5).tolist() == pytest.approx([*BOB, *[0.0] * 7])


def test_a_prompt_without_a_voice_has_no_voice_section(tmp_path):
    tok, script = _script(speaking(tmp_path), "Hi.", no_voice=True)
    assert tok.pieces == [" system words\n", " Text input:\n", " Speaker 0: Hi.\n", " Speech output:\n"]
    assert script == SV.SpokenScript([0, 1, 2, 3, 4, START], None, (), [])


@pytest.mark.parametrize("key", ["tts_system_prompt", "tts_voice_header", "tts_voice_line", "tts_text_header",
                                 "tts_speaker_line", "tts_speech_header", "text_replacements", "voices", "voice"])
def test_a_fact_the_container_lacks_is_refused_by_its_name(key, tmp_path):
    held = {k: v for k, v in DEFAULTS.items() if k != key}
    with pytest.raises(ContractRefusal, match=key):
        SV.spoken_script(Words(), TOPOLOGY, speaking(tmp_path), held, {"global.prompt": "a"})


@pytest.mark.parametrize("key,text", [("tts_voice_line", " Speaker {speaker}:\n"), ("tts_speaker_line", " Speaker 0:\n")])
def test_a_line_without_its_place_is_refused(key, text, tmp_path):
    with pytest.raises(ContractRefusal, match=key):
        SV.spoken_script(Words(), TOPOLOGY, speaking(tmp_path), {**DEFAULTS, key: text}, {"global.prompt": "a"})


def test_the_encoder_is_planned_at_the_longest_of_the_voices(tmp_path):
    speaking(tmp_path)
    shape = lambda **asked: SV.voices_shape(TOPOLOGY, tmp_path, {f"global.{k}": v for k, v in asked.items()})  # noqa: E731
    assert shape() == (1, 10, 3)                                                 # no request yet: the container's own voice
    assert shape(prompt="Speaker 1: a\nSpeaker 2: b\nSpeaker 1: c", speaker=["Bob", "Bob"]) == (2, 3, 1)
    assert shape(prompt="a", no_voice=True) == (0, 0, 0)


# -- the rows the flows put in the prompt --------------------------------------------------------------------------------

VAE, WIDTH, SCALING, BIAS, FAR = 2, 4, 0.5, 0.25, 0.5


def _flow(branch, root, fed):
    """The flow of `branch` with an encoder that answers one row for four samples and a connector that doubles a row."""
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.next_token_diffusion as module
        engine, up, read = module.NextTokenDiffusionEngine, torch.from_numpy, lambda t: t.float().numpy()
    else:
        import neurobrix.triton.flow.next_token_diffusion as module
        engine, up, read = module.TritonNextTokenDiffusionEngine, module.Tensor.from_numpy, module._to_numpy
    encoder = NEXT_TOKEN_PARTS["acoustic_encoder"]
    (root / "components" / encoder).mkdir(parents=True)
    (root / "components" / encoder / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "bfloat16"}}))

    def encode(inputs):
        fed.update({name: read(value) for name, value in inputs.items()})
        voices, _, samples = fed["input_values"].shape
        rows = -(-samples // 4)
        return {"output_0": up(np.arange(voices * rows * VAE, dtype=np.float32).reshape(voices, rows, VAE))}
    flow = engine.__new__(engine)
    dag = {"tensors": {"input::x": {"input_name": "input_values", "is_input": True, "shape": [1, 1, 8]}}, "input_tensor_ids": ["input::x"]}
    flow.ctx = SimpleNamespace(pkg=SimpleNamespace(topology=TOPOLOGY, cache_path=root), compute_dtype=lambda _c: torch.float32, plan=None,
                               executors={encoder: SimpleNamespace(run=encode, _dag=dag)})

    def connect(name, x, *_device):
        assert name == NEXT_TOKEN_PARTS["acoustic_connector"]
        x = np.asarray(x if isinstance(x, np.ndarray) else read(x))
        return up(np.concatenate([x, 2 * x], -1).astype(np.float32))
    flow._connector = connect
    return flow, up, read


@pytest.mark.parametrize("voices, frames", [(["Bob", "Ana"], (1, 3)), (["Ana", "Bob"], (3, 1))])      # three samples, ten
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_voice_is_drawn_around_its_mean_and_stands_in_its_places(branch, voices, frames, tmp_path, unarmed):
    import torch
    speaking(tmp_path)
    _, script = _script(tmp_path, "Speaker 1: a\nSpeaker 2: b", speaker=voices)
    Stream(branch).arm(7)
    fed = {}
    flow, up, read = _flow(branch, tmp_path, fed)
    table = np.full((1, len(script.ids), WIDTH), -9.0, np.float32)
    got = read(flow._with_the_voices(script, lambda: up(table.copy()), SCALING, BIAS))
    assert np.array_equal(fed["input_values"], script.sounds)
    drawn = torch.Generator().manual_seed(7)                                      # the creator's order, in its own dtype
    far = torch.randn(2, generator=drawn, dtype=torch.bfloat16).float().numpy() * FAR
    noise = torch.randn(2, 3, VAE, generator=drawn, dtype=torch.bfloat16).float().numpy()
    latents = (np.arange(12).reshape(2, 3, VAE) + far[:, None, None] * noise + BIAS) * SCALING
    rows = np.concatenate([latents[0, :frames[0]], latents[1, :frames[1]]])
    want = table.copy()
    want[0, script.places] = np.concatenate([rows, 2 * rows], -1)
    np.testing.assert_allclose(got, want, rtol=1e-5)
    assert np.array_equal(table, np.full_like(table, -9.0))


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_prompt_without_a_voice_draws_nothing_and_runs_no_encoder(branch, tmp_path):
    flow, _, _ = _flow(branch, tmp_path, {})
    flow.ctx.executors = {}
    asked = lambda: pytest.fail("the prompt's rows were read")  # noqa: E731
    assert flow._with_the_voices(SV.SpokenScript([START], None, (), []), asked, SCALING, BIAS) is None
    encoder = NEXT_TOKEN_PARTS["acoustic_encoder"]
    assert encoder not in flow._components(False) and encoder in flow._components(True) and encoder in flow._components()


@pytest.mark.parametrize("sounds", [None, np.zeros((1, 1, 4), np.float32)])
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_request_loads_the_encoder_of_the_voices_when_it_speaks_in_some(branch, sounds, tmp_path, monkeypatch):
    import sys

    from neurobrix.core.module.tokenizer import contract
    flow, _, _ = _flow(branch, tmp_path, {})
    module, loaded = sys.modules[type(flow).__module__], []

    class Ready(Exception):
        """Every component is loaded: the streams are asked for."""

    def ready(*_):
        raise Ready
    monkeypatch.setattr(contract, "facts_of", lambda *_: SimpleNamespace(require_one=lambda _k: 1, bos_token_id=None))
    monkeypatch.setattr(module, "speech_latent_facts", lambda *_: (VAE, SCALING, BIAS))
    monkeypatch.setattr(module, "spoken_script", lambda *_: SV.SpokenScript([START], sounds, (1,), [0]))
    monkeypatch.setattr(module, "most_spoken_steps", lambda *_, **_kw: 1)
    if branch == "triton":
        monkeypatch.setattr(module, "control_token_ids", lambda *_: (1, 2, 3, 4, [1, 2, 3, 4]))
        monkeypatch.setattr(module, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    flow.ctx.modules, flow.ctx.primary_device, flow.ctx.open_stream = {"tokenizer": Words()}, "cuda:0", ready
    flow.ctx.pkg.defaults, flow.ctx.pkg.manifest = {**DEFAULTS, "num_inference_steps": 2, "guidance_scale": 1.0}, {"model_name": "m"}
    flow.ctx.variable_resolver = SimpleNamespace(resolved={"global.prompt": "a"})
    flow._ensure_weights_loaded = loaded.append
    with pytest.raises(Ready):
        flow.execute()
    assert (NEXT_TOKEN_PARTS["acoustic_encoder"] in loaded) is (sounds is not None) and NEXT_TOKEN_PARTS["acoustic_tokenizer"] in loaded


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_prefill_reads_the_prompt_s_own_rows_its_last_one_again_past_the_end(branch):
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession as Session
        up, read = torch.from_numpy, lambda t: t.numpy()
    else:
        from nbxtensor import Tensor
        from neurobrix.triton.session import TritonLMSession as Session
        up, read = Tensor.from_numpy, lambda t: t.numpy()
    session = Session.__new__(Session)
    session.uses_embeds, session._embed_from_ids = True, lambda ids: "the table's"
    embeds = up(np.arange(10, dtype=np.float32).reshape(1, 5, 2))
    ids = up(np.zeros((1, 4), np.int64))
    assert session._prompt_rows(ids, None) == "the table's"
    assert read(session._prompt_rows(ids, embeds))[0, :, 0].tolist() == [0, 2, 4, 6]
    assert read(session._prompt_rows(ids, embeds, 3))[0, :, 0].tolist() == [6, 8, 8, 8]
    session.uses_embeds = False
    with pytest.raises(RuntimeError, match="token ids alone"):
        session._prompt_rows(ids, embeds)


# -- what a request says --------------------------------------------------------------------------------------------------

def _model(root, topology=TOPOLOGY, defaults=DEFAULTS):
    from neurobrix.core.runtime.request_options import Model
    return Model("m", "tts", root, topology, defaults)


def test_a_model_of_several_speakers_reads_every_voice(tmp_path):
    from neurobrix.core.runtime.request_options import settle
    asked = {"prompt": "a", "speaker": ["Ana", "Bob"], "reference_audio": ["a.wav", "b.wav"]}
    settled = settle(_model(tmp_path), asked)
    assert (settled.unread, settled.said, settled.runs_as) == ((), None, {})
    settled = settle(_model(tmp_path), {**asked, "no_voice": True})
    assert settled.unread == ("speaker", "reference_audio") and "--speaker, --reference-audio are not read" in settled.said


def test_a_model_of_one_voice_reads_the_first_and_says_so(tmp_path):
    from neurobrix.core.runtime.request_options import settle
    speech = {"components": {"speaker_encoder": "ve", "speech_tokenizer": "tok"}, "speakers": ["Ana"]}
    one = _model(tmp_path, {"components": {"ve": {}, "tok": {}}, "flow": {"type": "tts_llm", "speech": speech}}, {})
    settled = settle(one, {"prompt": "a", "speaker": ["Ana", "Bob"], "reference_audio": ["a.wav", "b.wav"], "no_voice": True})
    assert settled.runs_as == {"speaker": "Ana", "reference_audio": "a.wav"} and settled.unread == ("no_voice",)
    assert "the first --speaker and the first --reference-audio is read" in settled.said
    settled = settle(one, {"prompt": "a", "speaker": ["Ana"]})
    assert settled.runs_as == {"speaker": "Ana"} and settled.said is None


def test_the_command_line_takes_a_voice_for_each_speaker():
    import argparse

    from neurobrix import cli
    parser = argparse.ArgumentParser()
    cli._add_audio_speech_flags(parser)
    read = lambda *argv: vars(parser.parse_args(argv))  # noqa: E731
    assert (read()["speaker"], read()["reference_audio"], read()["no_voice"]) == (None, None, None)
    assert read("--speaker", "a")["speaker"] == "a"
    assert read("--speaker", "a", "--voice", "b", "--speaker", "c")["speaker"] == ["a", "b", "c"]
    assert read("--no-voice")["no_voice"] is True


def test_a_record_names_every_sound_of_its_request_without_its_place():
    from neurobrix.core.dtype.calibration import stimulus_of_inputs
    assert stimulus_of_inputs({"global.reference_audio": ["/x/a.wav", "/y/b.wav"], "global.speaker": ["Ana"], "global.image": np.zeros(2)}) \
        == {"reference_audio": ["a.wav", "b.wav"], "speaker": ["Ana"]}
