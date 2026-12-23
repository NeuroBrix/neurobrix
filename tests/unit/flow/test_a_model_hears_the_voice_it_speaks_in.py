"""A model that merges its hidden rows into its speech hears the voice it speaks in (core/flow/reference_turn.py,
contract 2.6 `flow.speech.reference_turn`): a request for speech opens with a system turn holding a text, the sound of
the voice, the request's own or the creator's, and a text. On both branches, from the request to the language model."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.base import _vlm_unloaded
from neurobrix.core.flow.reference_turn import CONSTANTS, reference_turn
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import AUDIO, F32, Walk
from tests.unit.vlm_container import front_end

OPENS, CLOSES = 4, 5                                          # the two tokens of a speech contract
TURN = {"before": "Clone it.", "after": "Help."}
SPEECH = {"condition_type": "hidden_text_merge", "tts_bos_token_id": OPENS, "tts_eos_token_id": CLOSES,
          "reference_turn": TURN, "speaker_constants": "voices", "default_speaker": None,
          "speaker_encoder_dsp": {"sample_rate": 16000}}
LONG = 8000                                                   # samples of the voice: 50 frames, 5 vectors
SPEAKS = {"global.mode": "audio"}
OWN = (np.sin(np.arange(LONG) / 5) * 20000).astype(np.int16)


def _voices(root, **tensors):
    """The voices a creator provides: `ana`, with its sound unless `tensors` say otherwise."""
    held = {"voices.ana.xvector": np.zeros((1, 2), F32), "voices.ana.sound": OWN, **tensors}
    path = root / CONSTANTS
    path.parent.mkdir(parents=True, exist_ok=True)
    pytest.importorskip("safetensors.numpy").save_file({k: v for k, v in held.items() if v is not None}, str(path))


def _recording(root, samples=LONG):
    path = root / "voice.wav"
    pytest.importorskip("soundfile").write(path, np.sin(np.arange(samples) / 7).astype(F32), 16000)
    return str(path)


def _walk(side, root, monkeypatch, resolved, visuals=(), sound=False, speech=SPEECH, counts=(5, 2)):
    walk = Walk(Side(side, monkeypatch), root, monkeypatch, "minicpm", visuals, sound, topology={"speech": speech},
                resolved=resolved)
    walk.tokenizer.texts.update({OPENS: "<o>", CLOSES: "<c>"})
    walk.counts[AUDIO] = list(counts)
    return walk.go()


VOICE = "<a>a0a1a2a3a4</a>"


@SIDES
@pytest.mark.parametrize("own", [True, False], ids=["creator", "request"])
def test_a_request_for_speech_opens_with_the_sound_of_the_voice(own, side, tmp_path, monkeypatch):
    _voices(tmp_path)
    given = {"global.speaker": "Ana"} if own else {"global.reference_audio": _recording(tmp_path)}
    walk = _walk(side, tmp_path, monkeypatch, {**SPEAKS, **given})
    assert walk.read() == f"[Clone it.\n{VOICE}\nHelp.]<user>say<bot><o>"
    assert len(walk.fed[AUDIO]) == 1


@SIDES
def test_the_voice_is_heard_before_the_sound_the_request_asks_about(side, tmp_path, monkeypatch):
    given = {**SPEAKS, "global.reference_audio": _recording(tmp_path)}
    walk = _walk(side, tmp_path, monkeypatch, given, sound=True)
    assert walk.read() == f"[Clone it.\n{VOICE}\nHelp.]<user><a>a5a6</a>\nsay<bot><o>"


@SIDES
def test_the_voice_goes_with_an_image(side, tmp_path, monkeypatch):
    given = {**SPEAKS, "global.reference_audio": _recording(tmp_path)}
    walk = _walk(side, tmp_path, monkeypatch, given, visuals=[("image", [4])])
    assert walk.read() == f"[Clone it.\n{VOICE}\nHelp.]<user><n>0</n><i>v0v1v2v3</i>\nsay<bot><o>"


@SIDES
def test_a_system_text_of_the_request_stands_after_the_voice(side, tmp_path, monkeypatch):
    given = {"global.reference_audio": _recording(tmp_path), "global.system": "Be brief."}
    walk = _walk(side, tmp_path / "speech", monkeypatch, {**SPEAKS, **given})
    assert walk.read() == f"[Clone it.\n{VOICE}\nBe brief.]<user>say<bot><o>"
    walk = _walk(side, tmp_path / "text", monkeypatch, given)          # a text answer: no voice to hear
    assert walk.read() == "[Be brief.]<user>say<bot>" and AUDIO not in walk.fed


@SIDES
def test_a_fact_of_the_voice_a_container_lacks_is_refused_by_name_before_anything_runs(side, tmp_path, monkeypatch):
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, "minicpm", [("image", [4])], topology={
        "speech": {k: v for k, v in SPEECH.items() if k != "reference_turn"}}, resolved=SPEAKS)
    with pytest.raises(ContractRefusal, match="reference_turn"):
        walk.flow.execute()
    assert walk.fed == {}


@SIDES
def test_a_prompt_template_of_the_request_leaves_the_voice_no_place(side, tmp_path, monkeypatch):
    given = {**SPEAKS, "global.reference_audio": _recording(tmp_path), "global.prompt_template": "U {text}"}
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, "minicpm", topology={"speech": SPEECH}, resolved=given)
    walk.counts[AUDIO] = [5]
    with pytest.raises(RuntimeError, match="global.prompt_template"):
        walk.flow.execute()


# -- the reader --------------------------------------------------------------------------------------------------------

def _turn(root, resolved, **speech):
    front_end(root, "minicpm")
    held = {k: v for k, v in {**SPEECH, **speech}.items() if v is not ...}
    return reference_turn({"flow": {"speech": held}}, root, resolved)


def test_the_creators_sound_is_its_sixteen_bits_as_a_wave(tmp_path):
    _voices(tmp_path)
    turn = _turn(tmp_path, {**SPEAKS, "global.speaker": "ana"})
    assert (turn.before, turn.after) == ("Clone it.", "Help.")
    assert turn.sound.dtype == F32 and np.array_equal(turn.sound, OWN / np.float32(32768))
    assert _turn(tmp_path, {**SPEAKS, "global.speaker": "ana", "global.reference_audio": "b.wav"}).sound == "b.wav"


def test_only_speech_of_that_class_hears_its_voice(tmp_path):
    assert _turn(tmp_path, {"global.mode": "text"}) is None and _turn(tmp_path, {}) is None
    assert _turn(tmp_path, SPEAKS, condition_type="hidden_tap") is None
    assert reference_turn({"flow": {}}, tmp_path, SPEAKS) is None


@pytest.mark.parametrize("speech,named", [
    ({"reference_turn": {"before": "a"}}, "after"), ({"reference_turn": {"after": "a"}}, "before"),
    ({"speaker_encoder_dsp": ...}, "speaker_encoder_dsp"), ({"speaker_encoder_dsp": {}}, "sample_rate"),
    ({"speaker_encoder_dsp": {"sample_rate": 24000}}, "24000 Hz")])
def test_each_fact_is_refused_by_its_name(speech, named, tmp_path):
    _voices(tmp_path)
    with pytest.raises(ContractRefusal, match=named):
        _turn(tmp_path, {**SPEAKS, "global.speaker": "ana"}, **speech)


@pytest.mark.parametrize("held,named", [
    ({"voices.ana.sound": None}, r"voices\.ana\.sound"), ({"voices.ana.sound": np.zeros(8, F32)}, "F32"),
    ({"voices.ana.sound": np.zeros((1, 8), np.int16)}, r"\[1, 8\]")])
def test_a_voice_without_its_sound_is_refused_by_name(held, named, tmp_path):
    _voices(tmp_path, **held)
    with pytest.raises(ContractRefusal, match=named):
        _turn(tmp_path, {**SPEAKS, "global.speaker": "ana"})


def test_a_request_that_names_no_voice_is_told_how_to(tmp_path):
    _voices(tmp_path)
    with pytest.raises(RuntimeError, match="--reference-audio"):
        _turn(tmp_path, SPEAKS)
    with pytest.raises(ContractRefusal, match="speech_constants"):
        _turn(tmp_path / "bare", {**SPEAKS, "global.speaker": "ana"})


# -- the plan ------------------------------------------------------------------------------------------------------------

def test_the_plan_of_speech_holds_the_tower_that_hears_the_voice():
    flow = {"type": "vlm", "vlm": {"audio_component": "ears", "vision_component": "eyes"}, "speech": SPEECH,
            "generation": {"lm_component": "lm", "head_component": None}}
    assert _vlm_unloaded(flow, "audio", False, frozenset()) == {"eyes"}
    assert _vlm_unloaded(flow, "text", False, frozenset()) == {"eyes", "ears"}


def test_the_cache_of_speech_is_not_bounded_by_the_words_of_the_request():
    from neurobrix.cli.commands.run import request_decode_bound
    args = SimpleNamespace(max_tokens=8, prompt="hi", system=None, input_image=None, input_video=None, audio=None,
                           reference_audio=None)
    flow = SimpleNamespace(flow={"type": "vlm", "generation": {"type": "autoregressive_text"}, "speech": SPEECH}, request_visual=lambda: None)
    assert request_decode_bound(args, {}, flow, "audio") is None
    assert request_decode_bound(args, {}, flow, "text") == 10
