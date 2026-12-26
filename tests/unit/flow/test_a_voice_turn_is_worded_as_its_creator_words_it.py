"""The ways a creator words the turn a request opens with around a voice (core/flow/reference_turn.py, contract 2.7.3
`generation.voice_prompts` and `generation.read_aloud`): one wording a language, one of its own for a request that names no
voice, and the voice of the request's first sound when it names none. On both branches, from the options to the language model."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import reference_turn as R
from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.runtime.request_options import MissingInput, Model, RefusedInput, refuse_a_missing_input, settle
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import APROJ, AUDIO, Walk
from tests.unit.flow.test_a_model_hears_the_voice_it_speaks_in import CLOSES, OPENS, SPEECH, VOICE, _voices

PLAIN = {"before": None, "after": None, "without_sound": ["I help."]}
TASKS = {"default": {"en": PLAIN, "zh": PLAIN},
         "omni": {"en": {"before": "Clone.", "after": "Speak so.", "without_sound": [""]},
                  "zh": {"before": "Ke long.", "after": "Zhe yang.", "without_sound": [""]}},
         "play": {"en": {"before": "Clone.", "after": "Play it.", "without_sound": ["Use <v>.", "Play it."]},
                  "zh": {"before": "Mo fang.", "after": "Ban yan.", "without_sound": ["Use <v>.", "Ban yan."]}},
         "clone": {"en": {"before": "Clone.", "after": None, "without_sound": None},
                   "zh": {"before": "Mo fang.", "after": None, "without_sound": None}}}
ALOUD = {"before": "Imitate.", "after": "No more.", "user": "Read this. {text}"}
WORDS = {"voice_prompts": {"default": "default", "tasks": TASKS}, "read_aloud": ALOUD}
ANA = {"global.speaker": "ana"}


def _walk(side, root, monkeypatch, asked, sound=False, words=WORDS):
    root.mkdir(parents=True, exist_ok=True)
    _voices(root)
    (root / "runtime").mkdir(exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(words))
    walk = Walk(Side(side, monkeypatch), root, monkeypatch, "minicpm", (), sound, topology={"speech": SPEECH}, resolved=asked, **words)
    walk.tokenizer.texts.update({OPENS: "<o>", CLOSES: "<c>"})
    walk.counts[AUDIO] = [2] if sound else [5]
    return walk.go()


@SIDES
@pytest.mark.parametrize("asked,read", [
    ({"task": "omni", "language": "en", "speaker": "ana"}, f"[Clone.\n{VOICE}\nSpeak so.]"),
    ({"task": "omni", "language": "zh", "speaker": "ana"}, f"[Ke long.\n{VOICE}\nZhe yang.]"),
    ({"task": "clone", "language": "en", "speaker": "ana"}, f"[Clone.\n{VOICE}]"),
    ({"task": "play", "language": "zh"}, "[Use <v>.\nBan yan.]"),
    ({"task": "omni", "language": "en"}, "[]"),
    ({"task": "default"}, "[I help.]"),
    ({"task": "default", "speaker": "ana"}, "[I help.]"),
    ({"task": "omni", "language": "en", "speaker": "ana", "system": "Be Ana."}, f"[Clone.\n{VOICE}\nBe Ana.]"),
    ({"task": "clone", "language": "en", "speaker": "ana", "system": "Be Ana."}, f"[Clone.\n{VOICE}\nBe Ana.]"),
    ({"task": "play", "language": "en", "system": "Be Ana."}, "[Use <v>.\nBe Ana.]"),
], ids=lambda v: "-".join(v.values()) if isinstance(v, dict) else "")
@pytest.mark.parametrize("mode", ["text", "audio"])
def test_a_task_is_worded_in_its_language_around_the_voice_or_without_one(mode, asked, read, side, tmp_path, monkeypatch):
    walk = _walk(side, tmp_path, monkeypatch, {"global.mode": mode, **{f"global.{k}": v for k, v in asked.items()}})
    opens = mode == "audio" or VOICE in read              # a request that carries a sound is answered in the speakable span
    assert walk.read() == f"{read}<user>say<bot>" + "<o>" * opens
    assert len(walk.fed.get(AUDIO, ())) == read.count(VOICE)


@SIDES
def test_a_text_read_aloud_is_asked_in_the_words_of_its_creator(side, tmp_path, monkeypatch):
    walk = _walk(side, tmp_path, monkeypatch, {"global.mode": "audio", "global.task": "read_aloud", **ANA})
    assert walk.read() == f"[Imitate.\n{VOICE}\nNo more.]<user>Read this. say<bot><o>"


@SIDES
@pytest.mark.parametrize("task,opens", [({}, ""), ({"global.task": "default"}, "[I help.]")], ids=["no task", "a task"])
def test_a_request_that_names_no_voice_does_not_hear_its_first_sound_twice(task, opens, side, tmp_path, monkeypatch):
    given = {"global.mode": "audio", "global.reference_audio": "its own sound", f"global.{R.OWN_VOICE}": True, **task}
    walk = _walk(side, tmp_path, monkeypatch, given, sound=True)
    assert walk.read().startswith(f"{opens}<user><a>") and len(walk.fed[AUDIO]) == 1


# -- the options -------------------------------------------------------------------------------------------------------

CLONES = {**SPEECH, "components": {"speaker_encoder": "spk", "speech_tokenizer": "tok"}}


def _model(root, words=WORDS, speech=CLONES):
    _voices(root)
    vlm = {"vision_component": "v", "image_variable": "global.image", "prompt_order": ["audio", "text"], "audio_component": AUDIO}
    return Model("m", "multimodal", root, {"flow": {"type": "vlm", "vlm": vlm, "speech": speech}, "components": ["spk", "tok"]}, {**words, "lm_config": {}, "prompt_template": None})


def _said(model, **given):
    settled = settle(model, given)
    runs = {**given, **dict.fromkeys(settled.unread), **settled.runs_as}
    refuse_a_missing_input(model, runs, settled.mode)
    return {k: v for k, v in runs.items() if v is not None}, settled.said


@pytest.mark.parametrize("given", [
    {"audio": "q.wav", "prompt": "say"}, {"audio": ["q.wav", "r.wav"], "prompt": "say"},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "audio", "path": "q.wav"}]}]}],
    ids=["one", "several", "a conversation"])
def test_a_request_for_speech_that_names_no_voice_speaks_in_its_first_sound(given, tmp_path):
    runs, said = _said(_model(tmp_path), mode="audio", **given)
    assert (runs["reference_audio"], runs[R.OWN_VOICE]) == ("q.wav", True) and "first sound" in said


@pytest.mark.parametrize("given", [
    {"mode": "audio", "speaker": "ana"}, {"mode": "audio", "reference_audio": "v.wav"}, {"mode": "text"}])
def test_a_voice_named_or_an_answer_in_words_takes_no_other(given, tmp_path):
    runs, _ = _said(_model(tmp_path), audio="q.wav", prompt="say", **given)
    assert R.OWN_VOICE not in runs and runs.get("reference_audio") == given.get("reference_audio")


@pytest.mark.parametrize("change", [{"condition_type": "hidden_tap"}, {"default_speaker": "ana"}, {"components": {}}])
def test_a_model_of_another_class_with_a_voice_of_its_own_or_that_copies_none_takes_no_sound(change, tmp_path):
    runs, _ = _said(_model(tmp_path, speech={**CLONES, **change}), mode="audio", audio="q.wav", prompt="say")
    assert R.OWN_VOICE not in runs and "reference_audio" not in runs


@pytest.mark.parametrize("mode", ["text", "audio"])
def test_a_task_keeps_its_voice_and_its_language_in_every_mode(mode, tmp_path):
    given = {"mode": mode, "prompt": "say", "task": "omni", "language": "zh", "speaker": "ana"}
    assert _said(_model(tmp_path), **given) == (given, None)


def test_a_language_no_wording_reads_is_ignored_with_a_line(tmp_path):
    for task in ({}, {"task": "default"}):
        runs, said = _said(_model(tmp_path), mode="text", prompt="say", language="zh", **task)
        assert "language" not in runs and "--language" in said


@pytest.mark.parametrize("given,error,named", [
    ({"task": "sing"}, RefusedInput, "default, omni, play, clone, read_aloud"),
    ({"task": "omni"}, MissingInput, "en or zh"), ({"task": "omni", "language": "fr"}, RefusedInput, "en or zh"),
    ({"task": "clone", "language": "en"}, MissingInput, "--reference-audio"),
    ({"task": "clone", "language": "en", "audio": "q.wav", "mode": "audio"}, RefusedInput, "--reference-audio"),
    ({"task": "read_aloud"}, MissingInput, "--reference-audio"),
    ({"task": "read_aloud", "speaker": "ana", "prompt": None, "audio": "q.wav"}, MissingInput, "--prompt"),
    ({"task": "read_aloud", "speaker": "ana", "messages": [{"role": "user", "content": "a"}]}, MissingInput, "--prompt")])
def test_what_a_task_lacks_is_named_with_the_option_that_gives_it(given, error, named, tmp_path):
    with pytest.raises(error, match=named):
        _said(_model(tmp_path), **{"mode": "text", "prompt": "say", **given})


def test_the_turn_of_a_task_its_wordings_cannot_say_is_refused(tmp_path):
    model = _model(tmp_path)
    (tmp_path / "runtime").mkdir(exist_ok=True)
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(model.defaults))
    with pytest.raises(RuntimeError, match="en or zh"):
        R.reference_turn({"flow": {"speech": CLONES}}, tmp_path, {**ANA, "global.task": "omni", "global.language": "fr"})


def test_a_container_without_the_wordings_reads_no_task(tmp_path):
    assert R.voice_tasks({}) == {}
    runs, said = _said(_model(tmp_path, words={}), mode="text", prompt="say", task="omni", language="en")
    assert "task" not in runs and "language" not in runs and "--task" in said and "--language" in said


# -- the wordings and the plan -----------------------------------------------------------------------------------------

def test_a_fact_of_a_wording_a_container_lacks_is_refused_by_name():
    for key in ("before", "after", "without_sound"):
        worded = {k: v for k, v in TASKS["omni"]["en"].items() if k != key}
        with pytest.raises(ContractRefusal, match=key):
            R._wording({"voice_prompts": {"tasks": {"omni": {"en": worded, "zh": TASKS["omni"]["zh"]}}}}, "omni", "en")
    for key in ("before", "after"):
        with pytest.raises(ContractRefusal, match=key):
            R._wording({**WORDS, "read_aloud": {k: v for k, v in ALOUD.items() if k != key}}, "read_aloud", None)
    with pytest.raises(ContractRefusal, match="user"):
        R.text_to_say({**WORDS, "read_aloud": {}}, {"global.task": "read_aloud"}, "say")


def test_a_text_with_braces_is_read_as_it_is():
    assert R.text_to_say(WORDS, {"global.task": "read_aloud"}, "a {text} {b}") == "Read this. a {text} {b}"
    assert R.text_to_say(WORDS, {"global.task": "omni"}, "a") == R.text_to_say({}, {"global.task": "read_aloud"}, "a") == "a"


def test_a_voice_heard_in_a_text_answer_keeps_the_tower_that_hears_it():
    topology = {"flow": {"type": "vlm", "vlm": {"audio_component": AUDIO, "audio_projection_component": APROJ, "language_component": "lm"}, "generation": {"lm_component": "lm", "head_component": None}, "speech": SPEECH}}
    assert {AUDIO, APROJ} <= unloaded_by_request(topology, "text", inputs=frozenset())
    assert not {AUDIO, APROJ} & unloaded_by_request(topology, "text", inputs=frozenset({"voice_heard"}))


@pytest.mark.parametrize("given,heard", [({"task": "omni", "speaker": "ana"}, True), ({"task": "omni", "reference_audio": "v.wav"}, True),
                                         ({"task": "omni"}, False), ({"speaker": "ana"}, False)])
def test_the_command_tells_the_plan_a_voice_is_heard(given, heard):
    from neurobrix.cli.commands.run import _inputs_carried
    assert ("voice_heard" in _inputs_carried(SimpleNamespace(**given))) is heard
