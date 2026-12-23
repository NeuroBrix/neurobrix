"""Which speech model of a voice that holds several a request runs (container contract `flow.multilingual`, amendment 48):
the stage's own when nothing is said, the default one of many languages for a language, the one named otherwise, and none
at all for a sound said again in another voice. The plan reads the same answer: it loads what runs and nothing else.

What would these do if the code were wrong? A request that says nothing sent to another model, a language read by a model
that does not hold it, a second model priced beside the one that runs, or the sound of the last code kept where its creator
drops it -> each its own case RED."""
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.runtime import speech_model as S
from neurobrix.core.runtime.lm_facts import decode_lm_component

MANY = {"languages": ["en", "fr", "zh"], "default_model": "v2", "tokenizer": "tokenizer_many", "dropped_last_tokens": 1,
        "models": {name: {"speech_lm": f"lm_{name}", "cond_encoder": f"cond_{name}"} for name in ("v2", "v3")}}
VOCODER = {"up_rate": 480, "ref_hop_length": 2}


def _topology(**flow):
    return {"flow": {"type": "tts_llm", "order": ["voice", "lm"], "generation": {"type": "autoregressive_text", "lm_component": "lm", "head_component": None},
                     "stages": [{"component": "voice", "role": "speaker_embedding"}, {"component": "lm", "role": "speech_lm", "decode": 1}],
                     "speech": {"components": {"speech_tokenizer": "codes"}}, "multilingual": MANY, **flow},
            "state": {"lm": {"cache": 1}}, "components": dict.fromkeys(("voice", "lm", "lm_v2", "lm_v3"), {})}


OWN = S.SpeechModel("lm", "cond_enc")


@pytest.mark.parametrize("asked, runs", [
    ({}, OWN), ({"language": "", "tts_model": None}, OWN),
    ({"language": "FR"}, S.SpeechModel("lm_v2", "cond_v2", "tokenizer_many", "v2", "fr", 1)),
    ({"language": "en"}, S.SpeechModel("lm_v2", "cond_v2", "tokenizer_many", "v2", "en", 1)),
    ({"language": "zh", "tts_model": "V3"}, S.SpeechModel("lm_v3", "cond_v3", "tokenizer_many", "v3", "zh", 1)),
    ({"tts_model": "v3", "text_reading": "capitals_kept"}, S.SpeechModel("lm_v3", "cond_v3", "tokenizer_many", "v3", None, 1, "capitals_kept")),
    ({"tts_model": "v3", "text_reading": ""}, S.SpeechModel("lm_v3", "cond_v3", "tokenizer_many", "v3", None, 1)),
    ({"tts_model": "v3"}, S.SpeechModel("lm_v3", "cond_v3", "tokenizer_many", "v3", None, 1))])
def test_the_model_is_the_one_the_language_and_the_name_say(asked, runs):
    assert S.speech_model(_topology(), {f"global.{key}": value for key, value in asked.items()}) == runs


def test_a_voice_of_one_language_has_one_model_whatever_is_said():
    topology = _topology()
    del topology["flow"]["multilingual"]
    assert S.speech_model(topology, {"global.language": "fr", "global.tts_model": "v3"}) == OWN
    assert S.as_asked(topology, {"global.language": "fr"}) is topology and S.speech_models(topology) == {"lm"}


def test_what_no_model_holds_is_refused_by_what_they_hold():
    with pytest.raises(RuntimeError, match="--language de: this model speaks en, fr, zh"):
        S.speech_model(_topology(), {"global.language": "de"})
    with pytest.raises(RuntimeError, match="--tts-model v4: this model holds v2, v3"):
        S.speech_model(_topology(), {"global.tts_model": "v4"})
    with pytest.raises(ContractRefusal, match="default_model"):
        S.speech_model(_topology(multilingual={**MANY, "default_model": "v9"}), {"global.language": "fr"})


def test_the_plan_reads_the_model_that_runs_and_no_other():
    asked = S.as_asked(_topology(), {"global.language": "fr", "global.tts_model": "v3"})
    assert [stage["component"] for stage in asked["flow"]["stages"]] == ["voice", "lm_v3"] == asked["flow"]["order"]
    assert decode_lm_component(asked) == "lm_v3" and asked["state"]["lm_v3"] == {"cache": 1}
    assert unloaded_by_request(asked, None, served=False) == {"lm", "cond_enc", "lm_v2", "cond_v2"}
    assert unloaded_by_request(asked, None, served=True) == set(), "a session keeps every model its next request may ask"
    own = S.as_asked(_topology(), {})
    assert decode_lm_component(own) == "lm" and unloaded_by_request(own, None, served=False) == {"lm_v2", "cond_v2", "lm_v3", "cond_v3"}
    assert S.speech_models(_topology()) == {"lm", "lm_v2", "lm_v3"}


def test_a_sound_said_again_runs_no_speech_model():
    again = S.as_asked(_topology(), {"global.audio_path": "said.wav", "global.language": "fr"})
    assert again["flow"]["type"] == S.VOICE_CONVERSION and decode_lm_component(again) is None
    assert unloaded_by_request(again, None, served=False) == {"voice", "lm", "cond_enc", "lm_v2", "cond_v2", "lm_v3", "cond_v3"}
    assert S.says_a_sound_again(_topology()) and not S.says_a_sound_again(_topology(speech={"components": {}}))
    assert not S.says_a_sound_again({"flow": {"type": "dual_ar", "speech": {"components": {"speech_tokenizer": "codes"}}}})


def test_another_flow_is_given_back_as_it_is():
    other = {"flow": {"type": "dual_ar", "stages": [{"component": "lm"}]}}
    assert S.as_asked(other, {"global.audio_path": "a.wav"}) is other and S.speech_models(other) == frozenset()


@pytest.mark.parametrize("codes, dropped, samples", [(10, 0, None), (10, 1, 9 * 960), (1, 1, 960), (2, 1, 960)])
def test_the_sound_of_the_last_code_is_dropped_where_its_creator_drops_it(codes, dropped, samples):
    """`wav[:, :max(1, n - 1) * 960]`, resemble-ai/chatterbox@ab55923c mtl_tts.py:349-352."""
    assert S.spoken_samples(VOCODER, codes, dropped) == samples


def test_a_strength_is_a_number_and_the_container_s_when_none_is_said():
    assert S.voice_strength(None) is None and S.voice_strength("0.7") == 0.7 and S.voice_strength(0) == 0.0
    for wrong in ("loud", float("nan"), "inf", True):
        with pytest.raises(RuntimeError, match="--exaggeration"):
            S.voice_strength(wrong)
