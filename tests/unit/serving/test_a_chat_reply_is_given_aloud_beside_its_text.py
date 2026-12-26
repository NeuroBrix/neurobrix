"""A conversation answered aloud (`modalities`, `audio`): a real daemon and its real door, the engine's own reading of the
request and its own writing of the file, over a container the test writes. What the model runs is recorded in place of its
weights, and answers words and a sound."""
import base64
import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.cli.commands import run
from neurobrix.serving.engine import InferenceEngine
from tests.unit.cli.test_an_empty_answer_is_a_failed_run import _warm
from tests.unit.flow.test_a_conversation_keeps_each_thing_where_it_was_said import TEMPLATE
from tests.unit.flow.test_a_voice_turn_is_worded_as_its_creator_words_it import CLONES, WORDS
from tests.unit.flow.test_a_model_hears_the_voice_it_speaks_in import _voices
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import _container
from tests.unit.serving.test_a_conversation_over_http_reaches_the_model_whole import Reads, _asked, _on_the_host, _sound, _text  # noqa: F401
from tests.unit.serving.test_the_openai_door_answers_in_openai_shapes import FakeEngine, _sse, make, pytestmark  # noqa: F401

RATE = 8000
WAVE = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
SAMPLES = np.array([0, 16384, -16384, 8192], dtype="<i2")
ALOUD = {"modalities": ["text", "audio"], "audio": {"voice": "ana"}}
ASK = [{"role": "user", "content": "say it"}]


class Speaks(Reads):
    """A model that sees, hears and speaks in a voice it is given, or in the one named `ana`."""

    def __init__(self, root, speech=CLONES):
        _voices(root)
        vlm = {"vision_component": "v", "image_variable": "global.image", "prompt_order": ["audio", "text"], "audio_component": "ear"}
        super().__init__(root, _container(
            root, "multimodal", {"type": "vlm", "vlm": vlm, **({"speech": speech} if speech else {})}, components=("spk", "tok"), template=TEMPLATE,
            defaults={**(WORDS if speech else {}), "prompt_template": None, "sample_rate": RATE, "lm_config": {"max_position_embeddings": 4096}}))
        self.reader._check_generate_context = lambda *a: None                # what counts the prompt is another test's

    def _execute(self, inputs, constraint=None):
        self.runs.append((inputs, [open(inputs[k], "rb").read() for k in ("global.reference_audio",) if k in inputs], constraint))
        self._decode(inputs.get("global.max_tokens"))
        return {"global.transcription": "Hello world.", **({"global.output_audio": WAVE} if inputs["global.mode"] == "audio" else {})}
        yield

    def save_output(self, *given, **kw):
        return InferenceEngine.save_output(self.reader, *given, **kw)


def _heard(data, form):
    raw = base64.b64decode(data)
    if form == "wav":
        with wave.open(io.BytesIO(raw)) as whole:
            assert (whole.getframerate(), whole.getnchannels(), whole.getsampwidth()) == (RATE, 1, 2)
            raw = whole.readframes(whole.getnframes())
    return np.frombuffer(raw, dtype="<i2")


@pytest.mark.parametrize("audio,form", [({}, "wav"), ({"format": "wav"}, "wav"), ({"format": "pcm16"}, "pcm16")], ids=["none", "wav", "pcm16"])
def test_the_text_and_its_sound_come_in_one_answer(make, tmp_path, audio, form):   # noqa: F811
    engine = Speaks(tmp_path)
    srv, url = make(engine)
    status, body, _ = _asked(url, ASK, modalities=["text", "audio"], audio={"voice": "ana", **audio})
    assert status == 200, body
    said = body["choices"][0]["message"]
    assert said["content"] == said["audio"]["transcript"] == "Hello world."
    assert said["audio"]["id"].startswith("audio_") and said["audio"]["expires_at"] == body["created"]
    assert np.abs(_heard(said["audio"]["data"], form).astype(int) - SAMPLES).max() <= 1
    assert engine.runs[0][0]["global.mode"] == "audio" and not list(srv._door.spool_root.iterdir())


@pytest.mark.parametrize("more", [{}, {"modalities": ["text"]}, {"modalities": None, "audio": {"voice": "ana"}}], ids=["none", "text", "a voice"])
def test_a_reply_not_asked_aloud_is_text_alone(make, tmp_path, more):   # noqa: F811
    engine = Speaks(tmp_path)
    _srv, url = make(engine)
    status, body, _ = _asked(url, ASK, **more)
    assert status == 200 and "audio" not in body["choices"][0]["message"] and engine.runs[0][0]["global.mode"] == "text"


def test_what_the_request_says_of_its_voice_reaches_the_model(make, tmp_path):   # noqa: F811
    engine = Speaks(tmp_path)
    srv, url = make(engine)
    assert _asked(url, ASK, **ALOUD, task="omni", language="en")[0] == 200
    voice = "data:audio/wav;base64," + base64.b64encode(b"a voice").decode()
    assert _asked(url, ASK, modalities=["audio"], reference_audio=voice)[0] == 200
    (named, _, _), (copied, heard, _) = engine.runs
    assert [named[f"global.{k}"] for k in ("speaker", "task", "language")] == ["ana", "omni", "en"]
    assert heard == [b"a voice"] and "global.speaker" not in copied and not list(srv._door.spool_root.iterdir())


def test_a_sound_keeps_its_place_beside_the_voice_asked(make, tmp_path):   # noqa: F811
    engine = Speaks(tmp_path)
    _srv, url = make(engine)
    voice = "data:audio/wav;base64," + base64.b64encode(b"a voice").decode()
    assert _asked(url, [{"role": "user", "content": [_sound(b"a question"), _text("answer")]}], modalities=["text", "audio"], reference_audio=voice)[0] == 200
    (inputs, heard, _), = engine.runs
    assert heard == [b"a voice"] and inputs["global.audio_path"] != inputs["global.reference_audio"]


def test_a_stream_gives_the_text_then_the_whole_sound(make, tmp_path):   # noqa: F811
    _srv, url = make(Speaks(tmp_path))
    pieces = _sse(f"{url}/v1/chat/completions", {"model": "fake-model", "messages": ASK, "stream": True, **ALOUD, "audio": {"voice": "ana", "format": "pcm16"}})
    deltas = [piece["choices"][0]["delta"] for piece in pieces]
    aloud = [i for i, delta in enumerate(deltas) if "audio" in delta]
    assert "".join(delta.get("content", "") for delta in deltas) == "Hello world."
    assert aloud == [len(deltas) - 2] and pieces[-1]["choices"][0]["finish_reason"] == "stop"
    assert deltas[aloud[0]]["audio"]["transcript"] == "Hello world."
    assert len(_heard(deltas[aloud[0]]["audio"]["data"], "pcm16")) == len(WAVE)


def test_a_stream_of_text_alone_holds_no_sound(make, tmp_path):   # noqa: F811
    _srv, url = make(Speaks(tmp_path))
    pieces = _sse(f"{url}/v1/chat/completions", {"model": "fake-model", "messages": ASK, "stream": True})
    assert not any("audio" in piece["choices"][0]["delta"] for piece in pieces)


@pytest.mark.parametrize("stream", [False, True])
def test_the_words_of_the_sound_end_where_the_text_does(make, tmp_path, stream):   # noqa: F811
    _srv, url = make(Speaks(tmp_path))
    body = {"model": "fake-model", "messages": ASK, "stream": stream, "stop": [" world"], **ALOUD}
    if stream:
        said = next(p["choices"][0]["delta"]["audio"] for p in _sse(f"{url}/v1/chat/completions", body) if "audio" in p["choices"][0]["delta"])
    else:
        said = _asked(url, ASK, stop=[" world"], **ALOUD)[1]["choices"][0]["message"]["audio"]
    assert said["transcript"] == "Hello"


@pytest.mark.parametrize("more,param", [
    ({"modalities": "audio"}, "modalities"), ({"modalities": []}, "modalities"), ({"modalities": ["image"]}, "modalities"),
    ({**ALOUD, "audio": "ana"}, "audio"), ({**ALOUD, "audio": {"format": "mp3"}}, "audio.format"), ({**ALOUD, "audio": {"rate": 1}}, "audio.rate"),
    ({**ALOUD, "reference_audio": "/etc/passwd"}, "reference_audio"), ({**ALOUD, "audio": {"voice": "/etc/passwd.pt"}}, "voice")])
def test_what_is_badly_asked_is_a_400_by_name(make, tmp_path, more, param):   # noqa: F811
    engine = Speaks(tmp_path)
    srv, url = make(engine)
    status, body, _ = _asked(url, ASK, **more)
    assert (status, body["error"]["param"]) == (400, param) and not engine.runs, body
    assert not srv._door.spool_root.exists() or not list(srv._door.spool_root.iterdir())


@pytest.mark.parametrize("mute", ["no speech", "a language model"])
def test_a_model_that_does_not_speak_says_so(make, tmp_path, mute):   # noqa: F811
    engine = Speaks(tmp_path, speech=None) if mute == "no speech" else FakeEngine()
    _srv, url = make(engine)
    status, body, _ = _asked(url, ASK, **ALOUD)
    assert status == 409 and body["error"]["code"] == "model_does_not_serve_endpoint" and "text alone" in body["error"]["message"]
    assert _asked(url, ASK, audio={"voice": "ana"}, task="omni")[0] == 200, "a voice is of no use to a reply in text"


def test_a_reply_given_aloud_stays_in_the_conversation_by_its_words(make, tmp_path):   # noqa: F811
    engine = Speaks(tmp_path)
    _srv, url = make(engine)
    told = lambda **said: [*ASK, {"role": "assistant", **said}, {"role": "user", "content": "again"}]   # noqa: E731
    for said in ({"content": "Hello."}, {"content": None, "audio": {"id": "audio_1", "transcript": "Hello."}},
                 {"content": "Hello.", "audio": {"id": "audio_1"}}):
        assert _asked(url, told(**said))[0] == 200
        assert [turn["content"] for turn in engine.runs.pop()[0]["global.messages"]] == ["say it", "Hello.", "again"]
    status, body, _ = _asked(url, told(content=None, audio={"id": "audio_1"}))
    assert status == 400 and "messages[1].audio" in body["error"]["message"] and not engine.runs


# -- the command line ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode,words,shown", [("audio", "Hello.", "Hello.\n"), ("audio", None, ""), ("text", "Hello.", "")])
def test_a_cold_run_prints_the_words_after_the_file(tmp_path, capsys, mode, words, shown):
    args = SimpleNamespace(output=str(tmp_path / ("a.wav" if mode == "audio" else "a.txt")), model="m", num_images=None, phonemes_only=None, word_timestamps=None)
    save = lambda outputs, path, *a, **kw: path   # noqa: E731
    assert run._finish_file(args, {"global.transcription": words}, "multimodal", None, None, mode, None, save, {}) == 0
    assert capsys.readouterr().out == f"SAVED: {args.output}\n{shown}"


@pytest.mark.parametrize("mode,shown", [("audio", "Hello.\n"), ("text", "")])
def test_a_warm_run_prints_them_too(monkeypatch, capsys, mode, shown):
    from neurobrix.core.runtime import output_dispatch
    monkeypatch.setattr(output_dispatch, "get_output_format", lambda family: "mode_dependent")
    monkeypatch.setattr(output_dispatch, "resolve_mode", lambda family, args: mode)
    monkeypatch.setattr(output_dispatch, "resolve_output_path", lambda *a: "a.wav")
    assert _warm(monkeypatch, {"text": "Hello.", "output_path": "a.wav"})
    assert capsys.readouterr().out == f"SAVED: a.wav\n{shown}"


def test_the_daemon_writes_the_text_answer_of_a_model_of_several_modes(make, tmp_path):   # noqa: F811
    srv, _url = make(Speaks(tmp_path))
    told = srv._call_engine("generate", {"prompt": "say it", "mode": "text", "output_path": str(tmp_path / "new" / "a.txt")})
    assert told["output_path"] == str(tmp_path / "new" / "a.txt") and (tmp_path / "new" / "a.txt").read_text() == told["text"] == "Hello world."
    assert "output_path" not in srv._call_engine("generate", {"prompt": "say it", "mode": "text"})
