"""The sound of a request that asks for it as it is made: the pieces are the whole sound's own samples, in order, from the
flow that makes them to the file of the command and to the client of the server, in both branches."""
import http.client
import io
import json
import random
import socket
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import decode_progress
from neurobrix.cli import create_parser
from neurobrix.cli.commands import run
from neurobrix.core.flow.spoken_request import makes_its_sound_in_pieces
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio.sound_as_made import SoundAsMade, sound_sample_rate, written_as_made
from tests.unit.flow.test_a_text_is_spoken_segment_by_segment import flow  # noqa: F401 (a fixture)
from tests.unit.flow.test_the_audio_tokens_are_read_as_their_creator_reads_them import (  # noqa: F401 (branch: a fixture)
    branch, creator_windows, handler, speaking_package, stream)
from tests.unit.serving.test_the_openai_door_answers_in_openai_shapes import FakeEngine, make  # noqa: F401 (a fixture)

RATE = 24000


def _sound(n, peak=0.9):
    return (np.random.default_rng(n).uniform(-peak, peak, n)).astype(np.float32)


def _whole(samples):
    import soundfile
    out = io.BytesIO()
    soundfile.write(out, samples, RATE, format="WAV", subtype="PCM_16")
    return out.getvalue()


# ---- the pieces ----

def test_the_pieces_are_the_bytes_of_the_whole_file_under_a_header_that_leaves_its_length_open():
    pieces, sent = [_sound(n) for n in (7, 1, 300)], []
    sound = SoundAsMade(sent.append, RATE)
    for piece in (pieces[0], pieces[1][None], np.zeros(0, np.float32), pieces[2][None, None]):
        sound.hear(piece)
    whole, given = _whole(np.concatenate(pieces)), b"".join(sent)
    assert sound.pieces == len(sent) == 3 and len(given) == len(whole)
    assert given[44:] == whole[44:] and given[8:40] == whole[8:40]
    assert given[4:8] == given[40:44] == b"\xff" * 4
    with wave.open(io.BytesIO(given)) as read:
        assert (read.getframerate(), read.getnchannels(), read.getsampwidth()) == (RATE, 1, 2)


def test_a_piece_past_full_scale_is_cut_there_and_said(caplog):
    caplog.set_level("INFO")
    sent = []
    sound = SoundAsMade(sent.append, RATE)
    sound.hear(np.array([0.5, 1.5, -2.0], np.float32))
    assert np.frombuffer(b"".join(sent)[44:], "<i2").tolist() == [16384, 32767, -32768]
    sound.tell()
    assert "2.00 times full scale" in caplog.text


def test_a_sound_of_two_channels_is_refused():
    with pytest.raises(ValueError, match="one channel"):
        SoundAsMade([].append, RATE).hear(np.zeros((2, 10), np.float32))


def test_a_file_grows_with_its_sound_and_a_listener_hears_inside_its_own_request_alone(tmp_path):
    path, outer = tmp_path / "new" / "a.wav", []
    with decode_progress.hearing(outer.append):
        with written_as_made(path, {}, {"sample_rate": RATE}):
            assert decode_progress.sound_is_heard()
            decode_progress.emit_sound(_sound(5))
            assert path.stat().st_size == 44 + 10
            with decode_progress.withheld(), decode_progress.hearing(None):
                decode_progress.emit_sound(_sound(5))
            decode_progress.emit_sound(_sound(3))
            assert path.stat().st_size == 44 + 16
        decode_progress.emit_sound("after")
    assert outer == ["after"] and not decode_progress.sound_is_heard()
    assert decode_progress.emit_sound("x", lambda _: pytest.fail("read back for nobody")) == "x"
    with decode_progress.hearing(outer.append):
        assert decode_progress.emit_sound("on the card", str.upper) == "on the card", "the flow keeps the sound it made"
    assert outer == ["after", "ON THE CARD"]


# ---- the flows ----

def _drawn(ids):
    """A decode of `ids`: a step yielded after each token but the last, as both branches' loops are."""
    tokens = []

    def steps():
        for n, token in enumerate(ids):
            tokens.append(token)
            if n + 1 < len(ids):
                yield n
    return steps(), SimpleNamespace(generated_since=lambda n: tokens[n:]), tokens


def test_audio_tokens_are_spoken_along_the_draw_in_the_windows_of_the_whole(branch, monkeypatch):  # noqa: F811
    ids = [17, *stream(6, random.Random(4)), 128258]
    h, seen = handler(branch, speaking_package(), monkeypatch)
    h._host_sound = np.asarray
    heard, at = [], []
    steps, generator, tokens = _drawn(ids)
    with decode_progress.hearing(lambda sound: (heard.append(np.array(sound)), at.append(len(tokens)))):
        assert list(h._speaking(steps, generator)) == list(range(len(ids) - 1))
        h._decode_audio_tokens(tokens)
    whole = np.asarray(h.ctx.variable_resolver.resolved["global.output_audio"])
    assert at == [1 + 28, 1 + 35, 1 + 42], "a window is spoken as soon as its last token is drawn"
    assert np.array_equal(np.concatenate(heard, -1), whole)
    assert [{k: v[0].tolist() for k, v in w.items()} for w in seen] == creator_windows(ids), "each window runs once"
    quiet, again = handler(branch, speaking_package(), monkeypatch)
    quiet._decode_audio_tokens(ids)
    assert np.array_equal(np.asarray(quiet.ctx.variable_resolver.resolved["global.output_audio"]), whole)
    assert h._speaker is quiet._speaker is None, "a request's sounds are let go with it"


def test_a_draw_nobody_hears_keeps_its_own_steps(branch, monkeypatch):  # noqa: F811
    h, _ = handler(branch, speaking_package(), monkeypatch)
    steps = iter(())
    assert h._speaking(steps, None) is steps
    text, _ = handler(branch, SimpleNamespace(defaults={}, topology={"flow": {}}, manifest={}), monkeypatch)
    with decode_progress.hearing([].append):
        assert text._speaking(steps, None) is steps


def test_a_draw_that_failed_leaves_nothing_to_the_next(branch, monkeypatch):  # noqa: F811
    h, _ = handler(branch, speaking_package(), monkeypatch)
    h._host_sound = np.asarray
    steps, generator, _ = _drawn(stream(6, random.Random(5)))
    with decode_progress.hearing([].append):
        spoken = h._speaking(steps, generator)
        for _ in range(30):
            next(spoken)
    h._speaking(iter(()), None)
    h.ctx.variable_resolver.resolved.clear()
    ids = stream(4, random.Random(6))
    h._ensure_weights_loaded = lambda name: None
    h._decode_audio_tokens(ids)
    assert np.asarray(h.ctx.variable_resolver.resolved["global.output_audio"]).shape[-1] == 2048


def test_a_text_is_heard_segment_by_segment(flow):  # noqa: F811
    self, heard = flow(prompt="ab ca\nbaz"), []
    with decode_progress.hearing(heard.append):
        whole = self.execute()["global.output_audio"]
    assert [h.tolist() for h in heard] == [[[[7.0, 7.0]]], [[[4.0, 4.0]]]]
    assert np.array_equal(np.concatenate(heard, -1), whole)


# ---- the command ----

def test_the_command_writes_its_file_as_the_sound_is_made(tmp_path):
    args = create_parser(show_dev=True).parse_args(["run", "--model", "m", "--prompt", "a", "--stream", "--output",
                                                    str(tmp_path / "a")])
    sizes = []

    def execute(inputs):
        for n in (4, 6):
            decode_progress.emit_sound(_sound(n))
            sizes.append((tmp_path / "a.wav").stat().st_size)
        return "out"
    pkg = SimpleNamespace(manifest={"family": "tts", "model_name": "m"}, topology={}, defaults={"sample_rate": RATE})
    assert run._execute(SimpleNamespace(execute=execute, pkg=pkg), {}, args) == "out" and sizes == [44 + 8, 44 + 20]
    warm = {}
    run._attach_optional_warm_kwargs(args, warm)
    assert warm["as_made"] is True
    args.as_made = None
    (tmp_path / "a.wav").unlink()
    silent = SimpleNamespace(execute=lambda inputs: decode_progress.sound_is_heard())
    assert run._execute(silent, {}, args) is False and not (tmp_path / "a.wav").exists()


@pytest.mark.parametrize("topology, defaults, pieces", [
    ({"flow": {"type": "next_token_diffusion"}}, {}, True), ({"flow": {"text_front_end": {}}}, {}, True),
    ({"flow": {"type": "autoregressive_generation"}}, {"audio_output_type": "snac_codec"}, True),
    ({"flow": {"type": "tts_llm"}}, {}, False), ({"flow": {"type": "dual_ar"}}, {}, False)])
def test_the_voices_that_are_heard_as_they_are_made(topology, defaults, pieces):
    assert makes_its_sound_in_pieces(topology, defaults) is pieces


# ---- the server ----

class Voice(FakeEngine):
    """A voice whose sound comes in three pieces, the later ones once the client has read the first."""

    def __init__(self, pieces=3, fails_after=None, in_pieces=True):
        super().__init__(family="tts")
        self.package.defaults.update({"sample_rate": RATE, **({"audio_output_type": "snac_codec"} if in_pieces else {})})
        self.sounds, self.fails_after, self.read = [_sound(50 + n) for n in range(pieces)], fails_after, threading.Event()

    def generate(self, prompt="", **kw):
        self.calls.append(("generate", prompt, kw))
        for n, sound in enumerate(self.sounds):
            if n == self.fails_after:
                raise RuntimeError("the card is gone")
            decode_progress.emit_sound(sound)
            assert n or not decode_progress.sound_is_heard() or self.read.wait(20), "the first piece was kept back"
        return {"outputs": {"x": 1}}


def _speak(base, version=11, **said):
    connection = http.client.HTTPConnection(base.removeprefix("http://"), timeout=30)
    connection._http_vsn, connection._http_vsn_str = version, f"HTTP/{version // 10}.{version % 10}"
    connection.request("POST", "/v1/audio/speech", json.dumps({"model": "fake-model", "input": "a", "voice": "af_heart", **said}),
                       {"Content-Type": "application/json"})
    return connection.getresponse()


@pytest.mark.parametrize("version, chunked", [(11, "chunked"), (10, None)])
def test_a_client_reads_the_first_piece_before_the_last_is_made(make, version, chunked):  # noqa: F811
    engine = Voice()
    _, base = make(engine)
    answer = _speak(base, version, stream=True)
    assert (answer.status, answer.headers["Content-Type"], answer.headers["Transfer-Encoding"]) == (200, "audio/wav", chunked)
    first = answer.read(44 + 100)
    engine.read.set()
    given = first + answer.read()
    assert given[44:] == _whole(np.concatenate(engine.sounds))[44:]
    assert "as_made" not in engine.calls[-1][2] and answer.headers["X-NeuroBrix-Op-Id"]


def test_a_request_run_by_steps_is_heard_in_its_own_steps_alone():
    """Two requests whose units a worker takes in turn: each listener has the sounds of its own."""
    from neurobrix.serving.operation_run import OperationRun

    def speaking(name):
        for n in range(3):
            decode_progress.emit_sound(f"{name}{n}")
            yield
    given = {name: [] for name in "abc"}
    ops = SimpleNamespace(start=lambda op: True, step=lambda op, n: None, finish=lambda op, *told: told)
    seams = SimpleNamespace(ops=ops, ensure_loaded=lambda: None, engine=lambda: SimpleNamespace(sync_devices=lambda: None),
                            touch=lambda: None, unload_after_each=False, check_sticky_fault=lambda e: None)
    runs = {name: OperationRun(seams, SimpleNamespace(stop_event=threading.Event(), accept_slow=False),
                               hear=None if name == "c" else given[name].append) for name in given}
    works = {name: run.stepped(lambda name=name: speaking(name)) for name, run in runs.items()}
    units = {name: (work.begin(), work.steps())[1] for name, work in works.items()}
    for _ in range(3):
        for name, work in works.items():
            with work.around():
                next(units[name])
            assert not decode_progress.sound_is_heard()
    for name, work in works.items():
        work.end(None, None)
        runs[name].deliver_until_end(_done())
    assert given == {"a": ["a0", "a1", "a2"], "b": ["b0", "b1", "b2"], "c": []}


def _done():
    job = SimpleNamespace(done=threading.Event(), outcome=lambda: None)
    job.done.set()
    return job


def test_a_voice_that_makes_its_sound_at_once_answers_the_whole_file(make, caplog):  # noqa: F811
    caplog.set_level("INFO")
    _, base = make(Voice(in_pieces=False))
    answer = _speak(base, stream=True)
    assert answer.status == 200 and answer.read() == b"RIFF fake wav" and "--stream is not read" in caplog.text


def test_an_error_before_the_first_piece_is_the_answer_and_one_after_cuts_the_sound_short(make):  # noqa: F811
    _, base = make(Voice(fails_after=0))
    answer = _speak(base, stream=True)
    assert answer.status == 500 and "the card is gone" in json.loads(answer.read())["error"]["message"]
    engine = Voice(fails_after=2)
    engine.read.set()
    _, base = make(engine)
    answer = _speak(base, stream=True)
    assert answer.status == 200
    with pytest.raises(http.client.IncompleteRead):
        answer.read()


def test_a_client_that_leaves_stops_its_request(make):  # noqa: F811
    engine = Voice(pieces=40)
    srv, base = make(engine)
    stopped, ask = [], srv._ops.request_stop
    srv._ops.request_stop = lambda op, why: (stopped.append(why), ask(op, why))[1]
    answer = _speak(base, stream=True)
    answer.read(44)
    answer.fp.raw._sock.shutdown(socket.SHUT_RDWR)
    answer.close()
    engine.read.set()
    for _ in range(100):
        if stopped:
            break
        threading.Event().wait(0.05)
    assert stopped and stopped[0] == "orphan"


@pytest.mark.parametrize("said, param", [({"stream": "yes"}, "stream"), ({"stream": True, "word_timestamps": True}, "stream"),
                                         ({"stream": True, "phonemes_only": True}, "stream")])
def test_a_request_for_two_answers_is_the_client_s_error(make, said, param):  # noqa: F811
    _, base = make(Voice())
    answer = _speak(base, **said)
    assert answer.status == 400 and json.loads(answer.read())["error"]["param"] == param


# ---- one sample rate key per model (contract, Amendment 85) ----

DISPATCH_BRANCHES = [
    "neurobrix.pytorch.core.runtime.output_dispatch",
    "neurobrix.triton.core.runtime.output_dispatch",
]


def test_sound_sample_rate_reads_flow_speech_vocoder_or_defaults_without_fallback():
    vocoder_topo = {"flow": {"speech": {"vocoder": {"sample_rate": 24000}}}}
    assert sound_sample_rate(vocoder_topo, {}) == 24000
    # container carrying both keys (e.g. chatterbox until rebuild): flow.speech.vocoder wins without error
    assert sound_sample_rate(vocoder_topo, {"sample_rate": 24000}) == 24000
    assert sound_sample_rate(vocoder_topo, {"sample_rate": 16000}) == 24000
    # no flow.speech.vocoder: runtime/defaults.json :: sample_rate
    for topo in ({}, {"flow": {"type": "tts_llm"}}, {"flow": {"audio": {"sample_rate": 16000}}},
                 {"flow": {"speech": {}}}, {"flow": {"speech": {"vocoder": None}}}):
        assert sound_sample_rate(topo, {"sample_rate": 22050}) == 22050
    # missing at expected place: refused naming both key and file, never falling back
    with pytest.raises(ContractRefusal, match=r"m topology\.json flow\.speech\.vocoder.*sample_rate"):
        sound_sample_rate({"flow": {"speech": {"vocoder": {}}}}, {"sample_rate": 24000}, model="m")
    with pytest.raises(ContractRefusal, match=r"m runtime/defaults\.json.*sample_rate"):
        sound_sample_rate({"flow": {"type": "tts_llm"}}, {}, model="m")
    # non-positive or wrong type refused by name
    for bad in (0, -24000, "24000", True, None):
        with pytest.raises(ContractRefusal, match=r"topology\.json flow\.speech\.vocoder.*sample_rate"):
            sound_sample_rate({"flow": {"speech": {"vocoder": {"sample_rate": bad}}}}, {"sample_rate": 24000})
        with pytest.raises(ContractRefusal, match=r"runtime/defaults\.json.*sample_rate"):
            sound_sample_rate({}, {"sample_rate": bad})


@pytest.mark.parametrize("branch_mod", DISPATCH_BRANCHES)
def test_save_audio_writes_real_wav_for_flow_speech_and_defaults_on_both_branches(branch_mod, tmp_path):
    import importlib
    if "pytorch" in branch_mod:
        pytest.importorskip("torch")
    dispatch = importlib.import_module(branch_mod)
    samples = _sound(240)
    # 1. model with flow.speech.vocoder and NO sample_rate in defaults (MiniCPM-o, Ming, Qwen3-Omni)
    out_speech = str(tmp_path / "speech.wav")
    pkg_speech = SimpleNamespace(
        topology={"flow": {"speech": {"vocoder": {"sample_rate": 24000}}}},
        defaults={},
        manifest={"model_name": "omni-voice"},
    )
    assert dispatch.save_audio({"global.output_audio": samples}, out_speech, pkg_speech) == out_speech
    with wave.open(out_speech) as r:
        assert r.getframerate() == 24000 and r.getnframes() == 240
    # 2. model with both keys (chatterbox) -> reads flow.speech.vocoder without error
    out_both = str(tmp_path / "both.wav")
    pkg_both = SimpleNamespace(
        topology={"flow": {"speech": {"vocoder": {"sample_rate": 24000}}}},
        defaults={"sample_rate": 24000},
        manifest={"model_name": "chatterbox-like"},
    )
    assert dispatch.save_audio({"global.output_audio": samples}, out_both, pkg_both) == out_both
    with wave.open(out_both) as r:
        assert r.getframerate() == 24000
    # 3. model without flow.speech -> reads runtime/defaults.json
    out_def = str(tmp_path / "defaults.wav")
    pkg_def = SimpleNamespace(
        topology={"flow": {"type": "tts_llm"}},
        defaults={"sample_rate": 22050},
        manifest={"model_name": "plain-tts"},
    )
    assert dispatch.save_audio({"global.output_audio": samples}, out_def, pkg_def) == out_def
    with wave.open(out_def) as r:
        assert r.getframerate() == 22050
    # 4. missing key in each case -> refused naming key and file
    with pytest.raises(ContractRefusal, match=r"omni-voice topology\.json flow\.speech\.vocoder.*sample_rate"):
        dispatch.save_audio({"global.output_audio": samples}, str(tmp_path / "fail1.wav"), SimpleNamespace(
            topology={"flow": {"speech": {"vocoder": {}}}}, defaults={"sample_rate": 24000},
            manifest={"model_name": "omni-voice"},
        ))
    with pytest.raises(ContractRefusal, match=r"plain-tts runtime/defaults\.json.*sample_rate"):
        dispatch.save_audio({"global.output_audio": samples}, str(tmp_path / "fail2.wav"), SimpleNamespace(
            topology={"flow": {"type": "tts_llm"}}, defaults={}, manifest={"model_name": "plain-tts"},
        ))


def test_streamed_sound_reads_flow_speech_vocoder_rate_in_cli_daemon_and_http(make, tmp_path):  # noqa: F811
    from neurobrix.serving.server import ServingDaemon
    vocoder_topo = {"flow": {"speech": {"vocoder": {"sample_rate": 24000}}}}
    # 1. written_as_made directly
    direct = tmp_path / "direct.wav"
    with written_as_made(direct, vocoder_topo, {}):
        decode_progress.emit_sound(_sound(12))
    with wave.open(str(direct)) as r:
        assert r.getframerate() == 24000
    # 2. CLI _execute
    cli_out = tmp_path / "cli.wav"
    args = create_parser(show_dev=True).parse_args(["run", "--model", "m", "--prompt", "a", "--stream", "--output", str(cli_out)])
    pkg = SimpleNamespace(manifest={"family": "tts", "model_name": "omni"}, topology=vocoder_topo, defaults={})
    run._execute(SimpleNamespace(execute=lambda inputs: decode_progress.emit_sound(_sound(10)), pkg=pkg), {}, args)
    with wave.open(str(cli_out)) as r:
        assert r.getframerate() == 24000
    # 3. ServingDaemon._call_engine (warm path with as_made=True)
    daemon_out = tmp_path / "daemon.wav"
    daemon = ServingDaemon.__new__(ServingDaemon)
    daemon._engine = SimpleNamespace(
        family="tts",
        package=pkg,
        generate=lambda **kw: (decode_progress.emit_sound(_sound(8)), {"text": "ok"})[1],
    )
    daemon._call_engine("generate", {"output_path": str(daemon_out), "as_made": True})
    with wave.open(str(daemon_out)) as r:
        assert r.getframerate() == 24000
    # 4. HTTP /v1/audio/speech stream=True
    engine = Voice()
    engine.package.defaults.pop("sample_rate", None)
    engine.package.topology = {**engine.package.topology, "flow": {**engine.package.topology["flow"], "speech": {"vocoder": {"sample_rate": 24000}}}}
    _, base = make(engine)
    answer = _speak(base, stream=True)
    assert answer.status == 200
    first = answer.read(44 + 100)
    engine.read.set()
    given = first + answer.read()
    with wave.open(io.BytesIO(given)) as r:
        assert r.getframerate() == 24000
