"""A voice whose sound is drawn code by code takes its creator's own options through the command, a daemon and the HTTP
door alike: the language and the speech model, the strength of the voice, the draws, several recordings to copy, a sound
said again, no voice at all. A model that does not read one ignores it and says so; a value none could follow is refused
before a weight loads, naming its option."""
import base64
import json
from pathlib import Path

import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.commands import run
from neurobrix.core.runtime import request_options
from neurobrix.core.runtime.capabilities import _speech_capabilities
from tests.unit.flow.test_the_speech_model_of_a_request_is_the_one_it_asks import MANY, _topology
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import _container
from tests.unit.runtime.test_what_a_request_says_of_its_speech_reaches_every_door import _args, _asked, _speak

DRAWS = {"temperature": 0.8, "top_p": 0.95, "min_p": 0.05, "repetition_penalty": 1.2, "max_tokens": 1000}
RULES = {"steps": {"zh": "cangjie"}, "versions": {"spacy_pkuseg": "1.0.2", "pykakasi": "2.3.0"},
         "alternatives": {"capitals_kept": {"models": ["v3"], "capitalize_first": False, "lowercase": False,
                                            "steps": {}, "before_unicode_form": []}}}


@pytest.fixture
def codes(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_STORE", str(tmp_path / "store"))
    (tmp_path / "store").mkdir()
    folder = tmp_path / "modules" / MANY["tokenizer"]
    folder.mkdir(parents=True)
    (folder / "tokenizer_config.json").write_text(json.dumps({"language_rules": RULES}))
    parts = {"speaker_encoder": "fingerprint", "speech_tokenizer": "codes"}
    flow = _topology(speech={"components": parts, "vocoder": {"n_timesteps": 10}})["flow"]
    return _container(tmp_path, "tts", flow, defaults=DRAWS, components=parts.values())


@pytest.fixture
def turns(tmp_path):
    flow = {"type": "dual_ar", "dual_ar": {"reference": {"component": "encoder"}}}
    return _container(tmp_path / "turns", "tts", flow, defaults=DRAWS, components=("encoder",))


SAID = {"language": "fr", "tts_model": "v3", "text_reading": "capitals_kept", "exaggeration": 0.7, "min_p": 0.1, "top_p": 0.9, "repetition_penalty": 1.5, "temperature": 0.6}


#: the draws go with every family's, not with what a voice is told
TOLD = ("language", "tts_model", "text_reading", "exaggeration")


def _flags(**said):
    return [part for name, value in said.items() for part in ("--" + name.replace("_", "-"), str(value))]


def test_the_command_hands_the_same_request_to_a_run_and_to_a_daemon(codes):
    inputs, warm = _asked(codes, *_flags(**SAID))
    assert inputs == {f"global.{name}": SAID[name] for name in TOLD} and {name: warm[name] for name in TOLD} == {n: SAID[n] for n in TOLD}
    args = _args(*_flags(**SAID))
    settled = request_options.settle(codes, vars(args))
    assert not set(SAID) & set(settled.unread)


def test_a_model_that_does_not_read_them_says_so(turns, tmp_path):
    settled = request_options.settle(turns, {"prompt": "ab", **SAID})
    assert set(settled.unread) == {"language", "tts_model", "text_reading", "exaggeration", "min_p"}
    assert all(flag in settled.said for flag in ("--language", "--tts-model", "--text-reading", "--exaggeration", "--min-p"))
    assert "are not read by some-tts" in settled.said
    one = _container(tmp_path / "one", "tts", {key: value for key, value in _topology()["flow"].items() if key != "multilingual"}, defaults=DRAWS)
    assert request_options.settle(one, {"prompt": "ab", **SAID}).unread == ("language", "tts_model", "text_reading")


@pytest.mark.parametrize("said, flag, why", [
    ({"language": "de"}, "--language", "this model speaks en, fr, zh"), ({"tts_model": "v9"}, "--tts-model", "holds v2, v3"),
    ({"exaggeration": "nan"}, "--exaggeration", "a number is needed"), ({"min_p": 1.5}, "--min-p", "from 0 to 1"),
    ({"language": "zh"}, "--language", "neurobrix setup --dictionary spacy_pkuseg-1.0.2"),
    ({"text_reading": "shouted", "tts_model": "v3"}, "--text-reading", "reads its text as capitals_kept"),
    ({"text_reading": "capitals_kept"}, "--text-reading", "of the speech model v3"),
    ({"text_reading": "capitals_kept", "language": "fr"}, "--text-reading", "of the speech model v3")])
def test_a_value_the_voice_cannot_follow_is_refused_before_a_weight_loads(codes, said, flag, why):
    with pytest.raises(request_options.RefusedInput, match=why) as refused:
        _asked(codes, *_flags(**said))
    assert refused.value.flag == flag


def test_a_language_is_asked_for_what_the_reading_chosen_runs(codes):
    """Chinese goes through no program in the reading of this container: what the other one needs is not asked for."""
    assert _asked(codes, *_flags(language="zh", tts_model="v3", text_reading="capitals_kept"))[0]["global.language"] == "zh"


def test_a_reading_of_the_default_model_is_taken_with_a_language_alone(codes, tmp_path):
    member = tmp_path / "modules" / MANY["tokenizer"] / "tokenizer_config.json"
    others = {"capitals_kept": {**RULES["alternatives"]["capitals_kept"], "models": [MANY["default_model"]]}}
    member.write_text(json.dumps({"language_rules": {**RULES, "alternatives": others}}))
    assert _asked(codes, *_flags(language="fr", text_reading="capitals_kept"))[0]["global.text_reading"] == "capitals_kept"


def test_a_container_whose_creator_wrote_one_program_ignores_the_option(codes, tmp_path):
    member = tmp_path / "modules" / MANY["tokenizer"] / "tokenizer_config.json"
    member.write_text(json.dumps({"language_rules": {**RULES, "alternatives": {}}}))
    settled = request_options.settle(codes, {"prompt": "ab", "text_reading": "capitals_kept"})
    assert settled.unread == ("text_reading",) and "--text-reading" in settled.said
    assert _speech_capabilities(codes.topology, tmp_path, DRAWS)["options"] == ["exaggeration", "tts_model"]


def test_the_recordings_of_a_voice_go_in_pairs_in_the_order_given(turns, codes):
    said = [part for n in "12" for part in ("--reference-audio", f"{n}.wav", "--reference-text", f"words {n}")]
    inputs, warm = _asked(turns, *said)
    assert inputs == {"global.reference_audio": ["1.wav", "2.wav"], "global.reference_text": ["words 1", "words 2"]}
    assert warm["reference_audio"] == [str(Path(name).resolve()) for name in ("1.wav", "2.wav")], "a daemon runs in another folder"
    assert _asked(turns, *said[:4])[0] == {"global.reference_audio": "1.wav", "global.reference_text": "words 1"}
    settled = request_options.settle(codes, {"prompt": "ab", "reference_audio": ["1.wav", "2.wav"]})
    assert settled.runs_as == {"reference_audio": "1.wav"} and "speaks in one voice" in settled.said
    with pytest.raises(request_options.MissingInput, match="2 --reference-audio and 1 --reference-text"):
        _asked(turns, *said[:6])


def test_a_sound_is_said_again_without_a_text(codes, turns):
    settled = request_options.settle(codes, {"audio": "said.wav", "reference_audio": "voice.wav", "steps": 4, **SAID, "prompt": "ab"})
    assert set(settled.unread) == {*SAID, "prompt"} and "says the sound again, as it is said, in the voice given" in settled.said
    request_options.refuse_a_missing_input(codes, {"audio": "said.wav"}, settled.mode)
    assert "audio" in request_options.settle(turns, {"prompt": "ab", "audio": "said.wav"}).unread
    for model, said in ((codes, ()), (turns, ("--audio", "said.wav"))):          # neither a text nor a sound it reads
        with pytest.raises(RuntimeError, match="requires --prompt"):
            run.settle_request(create_parser().parse_args(["run", "--model", "m", *said]), model)


def test_the_capabilities_say_what_the_voice_reads(codes, tmp_path):
    said = _speech_capabilities(codes.topology, tmp_path, DRAWS)
    assert said["options"] == ["exaggeration", "tts_model", "text_reading"] and said["text_readings"] == ["capitals_kept"]
    assert (said["languages"], said["speech_models"]) == (["en", "fr", "zh"], ["v2", "v3"])


WAV = "data:audio/wav;base64," + base64.b64encode(b"wav").decode()


def test_the_http_door_reads_them_too(codes, tmp_path, monkeypatch):
    _, seen = _speak(monkeypatch, tmp_path, codes, top_k=5, **SAID)
    assert {name: seen[0][1][name] for name in ("prompt", *SAID)} == {"prompt": "ab", **SAID}
    _, seen = _speak(monkeypatch, tmp_path, codes, input=None, input_audio=WAV, reference_audio=WAV)
    params = seen[0][1]
    assert "prompt" not in params and open(params["audio_path"], "rb").read() == b"wav" == open(params["reference_audio"], "rb").read()


def test_the_http_door_reads_several_recordings(turns, tmp_path, monkeypatch):
    _, seen = _speak(monkeypatch, tmp_path / "turns", turns, reference_audio=[WAV, WAV], reference_text=["one", "two"])
    assert seen[0][1]["reference_text"] == ["one", "two"] and len(set(seen[0][1]["reference_audio"])) == 2


@pytest.mark.parametrize("body, param", [
    ({"language": "de"}, "language"), ({"tts_model": "v9"}, "tts_model"), ({"text_reading": "shouted"}, "text_reading"), ({"min_p": 2}, "min_p"), ({"exaggeration": "x"}, "exaggeration"),
    ({"max_tokens": 0}, "max_tokens"), ({"input": ""}, "input"), ({"input_audio": "/etc/said.wav"}, "input_audio")])
def test_a_wrong_value_is_a_400_that_names_its_key(codes, tmp_path, monkeypatch, body, param):
    from neurobrix.serving.openai_api import errors
    with pytest.raises(errors.ApiError) as refused:
        _speak(monkeypatch, tmp_path, codes, **body)
    assert (refused.value.status, refused.value.param) == (400, param)
