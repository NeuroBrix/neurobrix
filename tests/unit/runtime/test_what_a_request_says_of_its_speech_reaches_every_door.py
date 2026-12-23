"""A voice that reads phonemes takes its creator's own options through the command, a daemon and the HTTP door alike: the
speed, where the text is cut, the network that names its words, a text given in phonemes, the phonemes alone, the times of
the words. A value it cannot follow is refused before a weight loads, naming its option; another model ignores them. The
plan holds the frames the slowest speed asks, in both branches."""
import base64
import json
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.cli import create_parser
from neurobrix.cli.commands import run
from neurobrix.core.flow.base import unloaded_by_request
from neurobrix.core.runtime import request_options
from neurobrix.core.runtime.symbols import size_output_symbols, unbounded_lengths
from neurobrix.serving import request_plan
from tests.unit.flow.test_a_text_is_spoken_segment_by_segment import BLOCK, VOCAB, _voices
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import _container, _http

FRONT = {**BLOCK, "transformer_tagger": "whole"}
FLOW = {"type": "audio", "text_front_end": FRONT, "audio": {"direction": "tts", "stages": [
    {"component": "predictor", "execution": "forward"}, {"component": "decoder", "execution": "forward"}]}}
DEFAULTS = {"voice": "af_x", "speed": 1.0, "max_frames_per_token": 50, "phoneme_vocab": VOCAB, "phoneme_pad_id": 9}
STAGES = ("predictor", "decoder", "text_tagger", "whole")


@pytest.fixture
def voice(tmp_path):
    _voices(tmp_path)
    return _container(tmp_path, "tts", FLOW, defaults=DEFAULTS, components=STAGES)


def _args(*said):
    return create_parser(show_dev=True).parse_args(["run", "--model", "m", "--prompt", "ab", *said])


def _asked(model, *said):
    args = _args(*said)
    run.settle_request(args, model)
    inputs, warm = {}, {}
    run._bind_audio_speech_inputs(args, inputs)
    run._attach_optional_warm_kwargs(args, warm)
    return inputs, warm


def test_the_command_hands_the_same_request_to_a_run_and_to_a_daemon(voice):
    inputs, warm = _asked(voice, "--speed", "0:1.0,80:1.2", "--split-pattern", "x+", "--tagger", "transformer",
                          "--word-timestamps", "times.json")
    asked = {"speed": "0:1.0,80:1.2", "split_pattern": "x+", "tagger": "transformer", "word_timestamps": True}
    assert inputs == {f"global.{k}": v for k, v in asked.items()} and {k: warm[k] for k in asked} == asked
    assert _asked(voice, "--split-pattern", "")[0] == {"global.split_pattern": ""}, "an empty one cuts the text nowhere"
    assert _asked(voice, "--phonemes")[0] == {"global.phonemes": True}


def test_a_file_reaches_a_daemon_by_its_whole_path(tmp_path, monkeypatch):
    """A daemon runs in its own folder: every file of the command is named from the command's."""
    monkeypatch.chdir(tmp_path)
    here, warm = str(tmp_path.resolve()), {}
    run._attach_optional_warm_kwargs(_args(
        "--reference-audio", "a.wav", "--reference-audio", "/b.wav", "--speaker", "af_x,v.pt", "--speaker", "af_x",
        "--reference-image", "r.png", "--mask-image", "m.png", "--ngram-lm-model", "lm.bin"), warm)
    assert warm["reference_audio"] == [f"{here}/a.wav", "/b.wav"] and warm["speaker"] == [f"af_x,{here}/v.pt", "af_x"]
    assert [warm[key] for key in ("reference_image", "mask_path", "ngram_lm_model")] == [f"{here}/{n}" for n in ("r.png", "m.png", "lm.bin")]
    run._attach_optional_warm_kwargs(_args("--reference-audio", "a.wav", "--speaker", "v.pt"), warm)
    assert (warm["reference_audio"], warm["speaker"]) == (f"{here}/a.wav", f"{here}/v.pt")


def test_an_option_that_has_nothing_to_act_on_is_ignored(voice, tmp_path, caplog):
    caplog.set_level("INFO")
    inputs, _ = _asked(voice, "--phonemes", "--split-pattern", "x", "--tagger", "transformer")
    assert inputs == {"global.phonemes": True} and "--split-pattern" in caplog.text and "--tagger" in caplog.text
    assert _asked(voice, "--phonemes-only", "--speed", "2", "--word-timestamps")[0] == {"global.phonemes_only": True}
    other = _container(tmp_path / "o", "tts", {"type": "tts_llm"})
    assert _asked(other, "--speed", "nonsense", "--phonemes", "--phonemes-only", "--tagger", "transformer",
                  "--split-pattern", "(", "--word-timestamps")[0] == {}


@pytest.mark.parametrize("said, flag, why", [
    (("--speed", "0"), "--speed", "0"), (("--split-pattern", "("), "--split-pattern", r"\("),
    (("--language", "ja"), "--language", "ja"), (("--speaker", "nobody"), "--speaker", "nobody"),
    (("--speaker", "af_x,nobody"), "--speaker", "nobody"), (("--speaker", "mine.pt"), "--language", "mine.pt"),
    (("--phonemes", "--prompt", "abcabca"), "--phonemes", "7 phonemes")])
def test_a_value_the_voice_cannot_follow_is_refused_before_a_weight_loads(voice, said, flag, why):
    with pytest.raises(request_options.RefusedInput, match=why) as refused:
        _asked(voice, *said)
    assert refused.value.flag == flag


def test_a_model_without_the_second_network_refuses_it(tmp_path):
    _voices(tmp_path)
    alone = _container(tmp_path, "tts", {**FLOW, "text_front_end": BLOCK}, defaults=DEFAULTS, components=STAGES[:3])
    with pytest.raises(request_options.RefusedInput, match="transformer") as refused:
        _asked(alone, "--tagger", "transformer")
    assert refused.value.flag == "--tagger"


def test_what_is_told_goes_beside_the_sound_to_the_file_named_or_to_the_terminal(tmp_path, capsys):
    from neurobrix.core.components import spoken_report
    spoken = {"segments": [{"text": "ab", "phonemes": "xy"}]}
    run._finish_speech(_args("--word-timestamps"), spoken, str(tmp_path / "a.wav"))
    run._finish_speech(_args("--word-timestamps", str(tmp_path / "t.json")), spoken, str(tmp_path / "a.wav"))
    run._finish_speech(_args("--phonemes-only", "--output", str(tmp_path / "p.json")), spoken, None)
    assert [json.loads((tmp_path / name).read_text()) for name in ("a.json", "t.json", "p.json")] == [spoken] * 3
    capsys.readouterr()
    run._finish_speech(_args("--phonemes-only"), spoken, None)
    assert capsys.readouterr().out.strip() == str(spoken_report.phoneme_lines(spoken)).strip()
    run._finish_speech(_args(), None, "a.wav")
    assert capsys.readouterr().out == ""


def _speak(monkeypatch, root, model, **body):
    from neurobrix.serving.openai_api import routes
    door, seen = _http(monkeypatch, root, model)
    told = {"spoken": {"segments": []}}
    monkeypatch.setattr(routes, "_binary_and_told", lambda door, handler, endpoint, params, ext: seen.append(params) or (b"snd", told))
    return routes.audio_speech(door, None, {"model": "m", "input": "ab", **body}), seen


def test_the_http_door_reads_them_too(voice, tmp_path, monkeypatch):
    out, seen = _speak(monkeypatch, tmp_path, voice, speed=1.5, split_pattern="x", tagger="transformer", voice="af_x,ff_y")
    assert out == b"bytes" and seen[0][1] == {"prompt": "ab", "speaker": "af_x,ff_y", "speed": 1.5, "split_pattern": "x",
                                              "tagger": "transformer"}
    out, seen = _speak(monkeypatch, tmp_path, voice, word_timestamps=True)
    assert out == {"audio": base64.b64encode(b"snd").decode(), "format": "wav", "segments": []} and seen[0]["word_timestamps"] is True
    out, seen = _speak(monkeypatch, tmp_path, voice, phonemes_only=True)
    assert out == {"segments": []} and seen == [{"prompt": "ab", "phonemes_only": True}]
    _, seen = _speak(monkeypatch, tmp_path, voice, input_type="phonemes", phonemes_only=False)
    assert seen[0][1] == {"prompt": "ab", "phonemes": True}


@pytest.mark.parametrize("body, param", [
    ({"speed": 0}, "speed"), ({"speed": [1]}, "speed"), ({"split_pattern": "("}, "split_pattern"), ({"tagger": "best"}, "tagger"),
    ({"input_type": "ssml"}, "input_type"), ({"word_timestamps": "yes"}, "word_timestamps"), ({"phonemes_only": 1}, "phonemes_only"),
    ({"voice": "nobody"}, "voice"), ({"voice": "/etc/v.pt"}, "voice"), ({"voice": "af_x,v.safetensors"}, "voice"),
    ({"voice": {"mix": []}}, "voice"), ({"voice": 3}, "voice"), ({"voice": []}, "voice"), ({"reference_text": []}, "reference_text"),
    ({"reference_audio": []}, "reference_audio"), ({"language": "ja"}, "language"),
    ({"input": "abcabca", "input_type": "phonemes"}, "input")])
def test_a_wrong_value_is_a_400_that_names_its_key(voice, tmp_path, monkeypatch, body, param):
    from neurobrix.serving.openai_api import errors
    with pytest.raises(errors.ApiError) as refused:
        _speak(monkeypatch, tmp_path, voice, **body)
    assert (refused.value.status, refused.value.param) == (400, param)


def test_a_voice_file_reaches_the_door_as_data(voice, tmp_path, monkeypatch):
    def url(raw):
        return "data:application/octet-stream;base64," + base64.b64encode(raw).decode()
    _, seen = _speak(monkeypatch, tmp_path, voice, language="a", voice={"mix": ["af_x", url(b"PK\x03\x04"), url(b"\x08{}")]})
    name, pickled, plain = seen[0][1]["speaker"].split(",")
    assert (name, pickled[-3:], plain[-12:]) == ("af_x", ".pt", ".safetensors") and open(pickled, "rb").read() == b"PK\x03\x04"


GRAPH = {"component_name": "predictor", "ops": {}, "output_tensor_ids": [], "input_tensor_ids": ["input::ids"],
         "tensors": {"input::ids": {"input_name": "ids", "is_input": True, "shape": [1, 4]}},
         "symbolic_context": {"symbols": {
             "s0": {"name": "seq", "source": "input::ids::dim_1", "trace_value": 4, "constraints": {"min": 1, "max": None}},
             "s1": {"name": "frames", "source": "repeat::out_0::dim_0", "trace_value": 70, "constraints": {"min": 1, "max": None}}}}}


@pytest.fixture(params=["compiled", "triton"])
def bindings(request, voice, tmp_path):
    if request.param == "compiled":
        pytest.importorskip("torch")
    branch_door.choose(request.param)
    for comp in STAGES:
        (tmp_path / "components" / comp).mkdir(parents=True)
        graph = {**GRAPH, "component_name": comp}
        (tmp_path / "components" / comp / "graph.json").write_text(json.dumps(graph))
    made = branch_door.names("prism", "flow_bindings", "FlowBindings")[0]
    return lambda **said: made({**voice.topology, "connections": []}, tmp_path, "org/m", voice={f"global.{k}": v for k, v in said.items()})


def test_the_plan_holds_the_frames_of_the_slowest_speed_asked(bindings):
    longest = BLOCK["max_phonemes"] + 2
    for speed, frames in ((None, 50), (1.0, 50), (2.0, 25), ("0:0.5,3:1", 50 + 0)):
        born = bindings(**({} if speed is None else {"speed": speed})).born_lengths(GRAPH)
        assert born == {"s1": longest * frames}
    symbols = {"s0": 8, "s1": 70}
    size_output_symbols(GRAPH, symbols, bindings(speed=0.5).born_lengths(GRAPH))
    assert symbols == {"s0": 8, "s1": longest * 100}
    assert "frames" in unbounded_lengths({"predictor": GRAPH})
    assert unbounded_lengths({"predictor": GRAPH}, bindings().born_lengths) == ""
    assert bindings().born_lengths({**GRAPH, "component_name": "text_tagger"}) == {}


def test_a_container_that_bounds_no_token_is_refused(bindings, tmp_path):
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({**DEFAULTS, "max_frames_per_token": None}))
    with pytest.raises(RuntimeError, match="max_frames_per_token"):
        bindings().born_lengths(GRAPH)


def test_a_daemon_plans_again_for_a_slower_voice_alone(bindings, voice, tmp_path):
    planned = branch_door.names("prism", "", "InputConfig")[0](batch_size=1, seq_len=8, flow=bindings())

    def asked(**params):
        return request_plan.input_config_of({"prompt": "ab", **params}, planned, DEFAULTS, {**voice.topology, "connections": []}, tmp_path, False)
    assert asked() is None and asked(speed=1.0) is None and asked(speed=2) is None
    slower = asked(speed=0.5)
    assert slower.flow.born_lengths(GRAPH) == {"s1": (BLOCK["max_phonemes"] + 2) * 100} and slower.seq_len == 8


@pytest.mark.parametrize("asked, unused", [
    ((), {"whole"}), (("transformer_tagger",), {"text_tagger"}), (("phonemes",), {"whole", "text_tagger"}),
    (("phonemes_only",), {"whole", "predictor", "decoder"})])
def test_a_request_loads_the_parts_it_runs(voice, asked, unused):
    assert unloaded_by_request(voice.topology, None, served=False, inputs=frozenset(asked)) == unused
    assert unloaded_by_request(voice.topology, None, served=True, inputs=frozenset(asked)) == set()


def test_the_capabilities_say_what_the_voice_reads(voice, tmp_path):
    from neurobrix.core.runtime.capabilities import _speech_capabilities
    clock = {"method": "predicted_durations", "samples_per_frame": 600, "lead_frames": 3, "languages": ["a"]}
    assert _speech_capabilities(voice.topology, tmp_path, {**DEFAULTS, "word_timestamps": clock}) == {
        "options": ["speed", "split_pattern", "tagger", "phonemes", "phonemes_only"], "languages": ["a", "f"],
        "speech_models": [], "text_readings": [], "taggers": ["default", "transformer"], "word_timestamps": ["a"], "max_phonemes": BLOCK["max_phonemes"], "stream": True}
    assert _speech_capabilities({"flow": {"type": "dual_ar"}}, tmp_path, {})["options"] == []
    assert _speech_capabilities({"flow": {"type": "tts_llm"}}, tmp_path, {})["options"] == ["exaggeration"]


@pytest.mark.parametrize("asked, answer, given", [
    ({"phonemes_only": True}, {"spoken": {"segments": [1]}}, b""), ({}, {"output_path": "out.wav", "spoken": {}}, b"snd")])
def test_the_file_of_an_answer_is_read_where_there_is_one(tmp_path, monkeypatch, asked, answer, given):
    from neurobrix.serving.openai_api import errors, routes
    monkeypatch.setattr(routes, "_run", lambda door, handler, method, call, hear=None: (None, call()))

    def engine(method, params):
        if "output_path" in answer:
            open(params["output_path"], "wb").write(b"snd")
            return {**answer, "output_path": params["output_path"]}
        return answer
    door = SimpleNamespace(spool_root=tmp_path, daemon=SimpleNamespace(_call_engine=engine))
    data, told = routes._binary_and_told(door, None, "/v1/audio/speech", asked, ".wav")
    assert data == given and told["spoken"] == answer["spoken"] and not list(tmp_path.iterdir())
    door.daemon._call_engine = lambda method, params: {}
    with pytest.raises(errors.ApiError, match="wrote no .wav file"):
        routes._binary_and_told(door, None, "/v1/audio/speech", {}, ".wav")
