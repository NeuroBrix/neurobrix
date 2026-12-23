"""The leg of a talker conditioned on the whole question, on both branches: what its backbone reads, what its sound engine
is handed, how the pieces of a text become one sound. The components are numpy stand-ins; a row a table embeds holds its
id, then one, so that a row added to another is seen."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.flow import test_the_speech_cfm_leg_speaks_a_tts_llm_s_codes_from_the_container_s_keys as cfm
from tests.unit.talker_facts import END, OFFSET, SPEECH, VOICES, Words, noise, write_constants, write_module

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
COMPONENTS = {"backbone": "talker", "codec_head": "head", "codec_embedding": "table", "hidden_projection": "from_hidden",
              "speaker_projection": "from_print", "speaker_encoder": "spk", "speech_tokenizer": "tok",
              "flow_encoder": "encoder", "flow_decoder": "decoder", "vocoder": "vocoder"}
WIDTH, VOCAB = 4, 32
A, B, C = OFFSET + 6, OFFSET + 2, OFFSET + 4         # the tokens of the codes [0, 0, 1], [2] and [4]


class Leg:
    """The leg of `branch` saying a text; `drawn` holds the tokens the head prefers (or the two it does, or the set it likes the same),
    one list a piece."""

    def __init__(self, branch, monkeypatch, root, drawn, **changed):
        make = cfm._torch_leg if branch == "pytorch" else cfm._triton_leg
        _, self.np, self.tensor, dtype, _ = make(monkeypatch)
        import importlib
        door = importlib.import_module("neurobrix.pytorch.core.flow.speech_talker" if branch == "pytorch"
                                       else "neurobrix.triton.flow.speech_talker")
        if branch == "triton":
            monkeypatch.setattr(door, "Tensor", cfm._T)
        speech = {**SPEECH, "components": COMPONENTS, **changed}
        self.engine, self.calls = cfm._engine(root, speech, self.np, self.tensor, dtype)
        write_constants(root)
        write_module(root)
        self.resolved = self.engine.ctx.variable_resolver.resolved
        self.resolved["global.seed"] = 3
        self.engine.ctx.modules = {"speech_text": Words()}
        self.engine.ctx.executors.update({name: None for name in ("talker", "head", "table", "from_hidden", "from_print")})
        self.read, self.lines = [], [list(line) for line in drawn]
        self._sound, self.engine._execute_component = self.engine._execute_component, self._execute
        self.leg, self.device = door.TalkerLeg(self.engine), "cpu" if branch == "pytorch" else 0

    def _execute(self, component, *_a):
        if component in ("encoder", "decoder", "vocoder"):
            return self._sound(component)
        read = {k.split(".", 1)[1]: self.np(v) for k, v in self.resolved.items() if k.startswith(component + ".") and "output_" not in k}
        if component == "table":
            out = np.ones((*read["input"].shape, WIDTH), np.float32)
            out[..., 0] = read["input"]
        elif component == "from_hidden":
            out = read["input"] * 2
        elif component == "from_print":
            assert read["input"].shape == (1, 192, 1)
            self.printed = read["input"]
            out = np.full((1, 1, WIDTH), -read["input"].mean(), np.float32)
        elif component == "talker":
            self.read.append(read["inputs_embeds"][0])
            out = read["inputs_embeds"]
        else:
            line = self.lines[0]
            out = np.zeros((1, 1, VOCAB), np.float32)
            if isinstance(line[0], set):
                out[0, 0, sorted(line[0])] = 90
            else:
                liked, next_liked = line[0] if isinstance(line[0], tuple) else (line[0], 0)
                out[0, 0, [next_liked, liked]] = 5, 90
            line.pop(0)
            if not line:
                self.lines.pop(0)
        self.resolved[f"{component}.output_0"] = self.tensor(out)

    def say(self, text, condition=None):
        condition = None if condition is None else self.tensor(np.asarray(condition, np.float32))
        self.leg.run({"text": text, "condition": condition, "device": self.device})
        return self

    @property
    def wave(self):
        return cfm._np(self.resolved["global.output_audio"])


@BRANCHES
def test_the_backbone_reads_the_two_rows_added_and_the_vectors_in_their_places(branch, monkeypatch, tmp_path):
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]]).say("one two", np.full((1, 2, WIDTH), 50.0))
    first = leg.read[0]
    # ben's codes, one token each, and his word, then the text, its end and the padding
    sounds = [5, *(OFFSET + c for c in VOICES["ben"][0])]
    words = [103, 103, 103, 9, 10, 10, 10, 10]
    assert first[:, 0].tolist() == [22, 24, 26, 100, 100, 28, 30, -2, 32, *map(sum, zip(sounds, words))]
    assert (first[[0, 1, 2, 5, 6, 8, 9, -1], 1] == 2).all()                         # two rows, added
    assert (first[3:5] == 100).all() and (first[7] == -2).all()                     # a vector replaces them, whole
    # a drawn token is read with the pad of the words beside it
    assert [len(r) for r in leg.read] == [len(first), len(first) + 1, len(first) + 2]
    assert leg.read[-1][-2:].tolist() == [[A + 10, 2, 2, 2], [B + 10, 2, 2, 2]]


@BRANCHES
def test_without_a_condition_the_marks_stand_against_each_other(branch, monkeypatch, tmp_path):
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]]).say("one")
    assert leg.read[0][:7, 0].tolist() == [22, 24, 26, 28, 30, -2, 32]
    assert "from_hidden.input" not in leg.resolved


@BRANCHES
def test_the_sound_engine_hears_a_declared_voice_and_the_container_s_noise(branch, monkeypatch, tmp_path):
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]]).say("one")
    voice, frames = VOICES["ben"][0], 2 * (len(VOICES["ben"][0]) + 4)
    assert leg.calls["enc"][0]["token"].tolist() == [[*voice, 0, 0, 1, 2]]
    assert (leg.calls["enc"][0]["embedding"] == 2).all() and leg.calls["enc"][0]["prompt_feat"].shape == (1, 2 * len(voice), 80)
    start = leg.calls["dec"][0]["x"]
    assert np.array_equal(start[0], noise(80, 400)[:, :frames]) and np.array_equal(start[0], start[1])
    assert leg.wave.shape == (80 * 2 * 4,) and leg.resolved["global.audio_sample_rate"] == 24000


@BRANCHES
def test_the_pieces_of_a_text_are_said_one_after_the_other_in_the_voice_of_its_language(branch, monkeypatch, tmp_path):
    text = "\u4eca\u5929\u5929\u6c14\u5f88\u597d\u6211\u4eec\u53bb\u516c\u56ed\u770b\u82b1\u3002\u597d"
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END], [C, C, END]]).say(text, np.zeros((1, 1, WIDTH)))
    ami = VOICES["ami"][0]
    assert [c["token"].tolist() for c in leg.calls["enc"]] == [[[*ami, 0, 0, 1, 2]], [[*ami, 4, 4]]]
    waves = [c["speech_feat"].reshape(-1) for c in leg.calls["voc"]]
    assert len(waves) == 2 and np.array_equal(leg.wave, np.concatenate(waves))
    assert np.array_equal(leg.read[0][3], leg.read[3][3])                           # the same condition for each


@BRANCHES
def test_a_piece_goes_on_with_the_draws_of_the_piece_before_it(branch, monkeypatch, tmp_path):
    text = "\u4eca\u5929\u5929\u6c14\u5f88\u597d\u6211\u4eec\u53bb\u516c\u56ed\u770b\u82b1\u3002\u597d"
    alike = [{A, B, C}] * 8 + [END]
    leg = Leg(branch, monkeypatch, tmp_path, [alike, alike], talker_sampling={**SPEECH["talker_sampling"], "top_k": 3})
    first, second = (c["token"].tolist() for c in leg.say(text, np.zeros((1, 1, WIDTH))).calls["enc"])
    assert first != second                                                          # the same choices, other draws


@BRANCHES
def test_a_piece_ends_after_the_fewest_tokens_and_no_later_than_the_most(branch, monkeypatch, tmp_path):
    early = Leg(branch, monkeypatch, tmp_path / "a", [[(END, B)] * 3], talker_sampling={**SPEECH["talker_sampling"], "top_k": 2})
    assert early.say("one").calls["enc"][0]["token"].tolist() == [[*VOICES["ben"][0], 2, 2]]
    leg = Leg(branch, monkeypatch, tmp_path / "b", [[A] * 9]).say("one")
    assert leg.calls["enc"][0]["token"].shape == (1, len(VOICES["ben"][0]) + 3 * 9) and len(leg.read) == 9


@BRANCHES
def test_a_talker_that_draws_its_end_first_says_the_creator_s_silence(branch, monkeypatch, tmp_path):
    leg = Leg(branch, monkeypatch, tmp_path, [[END]], min_new_token=0).say("one")
    assert leg.calls["enc"][0]["token"].tolist() == [[*VOICES["ben"][0], 0, 0, 0]]


@BRANCHES
def test_a_copied_voice_gives_the_sound_engine_its_print_alone(branch, monkeypatch, tmp_path):
    from neurobrix.core.flow.speech_ref_dsp import COPIED
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]])
    leg.resolved["global.reference_text"] = "abcde"
    held = leg.tensor if branch == "pytorch" else np.asarray                        # what each branch's voice holds
    copied = (leg.tensor(np.full((1, 192), 9, np.float32)), held(np.array([[4, 4, 4, 1, 2]])), held(np.zeros((0, 80), np.float32)), COPIED)
    leg.leg._voice = lambda *_a: copied
    leg.say("one")
    assert leg.calls["enc"][0]["token"].tolist() == [[0, 0, 1, 2]]
    assert (leg.calls["enc"][0]["embedding"] == 9).all() and leg.calls["enc"][0]["prompt_feat"].shape == (1, 0, 80)
    assert leg.wave.shape == (80 * 2 * 4,)                                          # nothing of the voice to cut off
    assert leg.read[0][7:12, 0].tolist() == [5 + 105, C + 103, C + 9, C + 10, OFFSET + 1 + 10]


@BRANCHES
@pytest.mark.parametrize("copied", [True, False])
def test_the_print_is_rounded_as_the_creator_does_it(branch, copied, monkeypatch, tmp_path):
    """`modeling_bailing_talker.py:860,678,680-684`: every voice's print is rounded to bfloat16 before its projection; the
    sound engine hears a copied voice by the rounded print, a declared one by its own."""
    from neurobrix.core.flow.speech_ref_dsp import COPIED
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]])
    leg.resolved["global.reference_text"] = "abcde"
    held = leg.tensor if branch == "pytorch" else np.asarray
    exact, rounded = np.float32(1.003), np.float32(1.0)
    leg.leg._voice = lambda *_a: (leg.tensor(np.full((1, 192), exact, np.float32)), held(np.array([[4, 4, 4, 1, 2, 3, 0, 1]])),
                                  held(np.zeros((0 if copied else 16, 80), np.float32)), COPIED if copied else "ben")
    leg.say("one")
    assert (leg.printed == rounded).all()
    assert (leg.calls["enc"][0]["embedding"] == (rounded if copied else exact)).all()


@BRANCHES
def test_the_voice_asked_comes_before_the_language_s(branch, monkeypatch, tmp_path):
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]])
    leg.resolved["global.speaker"] = "Ami"
    assert leg.say("one").calls["enc"][0]["token"][0, :8].tolist() == VOICES["ami"][0]


@BRANCHES
@pytest.mark.parametrize("key", ["max_new_token", "speaker_by_language", "start_noise", "codec_eos_token_id", "speaker_print_dtype"])
def test_a_fact_the_leg_needs_is_refused_by_its_name(branch, key, monkeypatch, tmp_path):
    leg = Leg(branch, monkeypatch, tmp_path, [[A, B, END]])
    del leg.engine.ctx.pkg.topology["flow"]["speech"][key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        leg.say("one")


def test_a_print_dtype_no_creator_rounds_to_is_refused():
    from neurobrix.core.flow.spoken_prompt import print_dtype
    with pytest.raises(ContractRefusal, match="outside its closed set"):
        print_dtype({**SPEECH, "speaker_print_dtype": "float32"})


def test_a_constant_is_read_alone_and_refused_when_it_is_not_the_contract_s(tmp_path):
    from neurobrix.core.flow.speech_cfm import speech_constant
    with pytest.raises(ContractRefusal, match="holds no runtime/speech_constants.safetensors"):
        speech_constant(tmp_path, "drawn_once", "F32", 2)
    write_constants(tmp_path)
    assert np.array_equal(speech_constant(tmp_path, "drawn_once", "F32", 2), noise(80, 400))
    assert [np.unique(speech_constant(tmp_path, f"voices.{voice}.xvector", "F32", 2)).tolist() for voice in VOICES] == [
        [i + 1.0] for i in range(len(VOICES))]
    for name, dtype, rank, said in (("other", "F32", 2, "has no 'other'"), ("drawn_once", "I16", 2, "in I16, of rank 2"),
                                    ("drawn_once", "F32", 1, "in F32, of rank 1")):
        with pytest.raises(ContractRefusal, match=said):
            speech_constant(tmp_path, name, dtype, rank)


def test_a_sound_longer_than_the_container_s_noise_is_refused(tmp_path):
    from types import SimpleNamespace
    from neurobrix.core.flow.speech_cfm import start_noise
    write_constants(tmp_path)
    ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=str(tmp_path), topology={"flow": {"speech": SPEECH}}))
    assert start_noise(ctx, 80, 400).shape == (1, 80, 400)
    for bins, frames in ((80, 401), (100, 4)):
        with pytest.raises(RuntimeError, match=f"starts from {bins} x {frames} values.*holds 80 x 400"):
            start_noise(ctx, bins, frames)
    ctx.pkg.topology["flow"]["speech"] = {**SPEECH, "condition_type": "hidden_text_merge"}
    assert start_noise(ctx, 80, 401) is None
