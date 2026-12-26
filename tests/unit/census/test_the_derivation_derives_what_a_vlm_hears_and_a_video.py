"""The derivation derives the sound and the video of a vlm request as the flow runs them: the passes the sound's reader
makes, through the tower and its projection, in the vectors the prompt gives a place to; every frame's pass of a video, its
tower's levels joined end to end.

Before, `extent_sites` derived a picture only: a request with `--audio` asked the certified directory for the audio
tower's launches (a layernorm of 1 099 frames by 128) and met "no certified setting", and no key of a long clip was in the
census. No card, no model: the towers' outputs are written here."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import derived_census as D  # noqa: E402
from neurobrix.core.flow import placed_prompt, sound_passes, spoken_prompt  # noqa: E402
from tests.unit.decoder_facts import decoding  # noqa: E402

TOWER, PROJ, H = "ear", "ear_proj", 32
CTX = N(pkg=N(cache_path=Path("/nowhere")))


def _heard(monkeypatch, form, gives, projection=PROJ, made=6, native=True):
    """`_sound_steps` for two sounds; `gives` is what the tower and its projection put out, the runs it saw returned."""
    ran = []

    def run_at_inputs(_model, comp, dtype, mode, inputs, has_native_bf16, sdpa, _unhandled):
        ran.append((comp, dtype, inputs, has_native_bf16, sdpa))
        return [], {"output_0": gives[comp]}
    inputs = {"mel": np.zeros((1, 11, 8), np.float32), "mask": np.ones((1, 11), bool)}
    passes = [sound_passes.SoundPass(inputs, made, 5)] * 2
    monkeypatch.setattr(sound_passes, "form_of", lambda *_a: form)
    monkeypatch.setattr(sound_passes, "READERS", {sound_passes.WHOLE: lambda _ctx, sounds: sound_passes.HeardSounds(
        passes, [5 for _ in sounds])})
    monkeypatch.setattr(placed_prompt, "sound_inputs", lambda _ctx, _v, _one: inputs)
    monkeypatch.setattr(placed_prompt, "sole_input", lambda _path, comp: f"{comp}_in")
    monkeypatch.setattr(D, "run_at_inputs", run_at_inputs)
    monkeypatch.setattr(D, "raw_graph", lambda _model, _comp: {"tensors": {}})
    topo = {"flow": {"vlm": {"audio_component": TOWER, "audio_projection_component": projection}}}
    plan = {"components": [{"name": TOWER, "dtype": "float32"}, {"name": PROJ, "dtype": "float16"}]}
    return D._sound_steps("M", topo, plan, CTX, "lm", ["a.wav", "b.wav"], native, (7, 1, 1)), ran


def test_a_sound_runs_its_tower_and_its_projection_as_its_reader_feeds_them(monkeypatch):
    (steps, counts, vectors), ran = _heard(monkeypatch, sound_passes.WHOLE, {TOWER: [1, 6, 16], PROJ: [1, 6, H]})
    assert [comp for comp, _ in steps] == [TOWER, PROJ] * 2 == [one[0] for one in ran]
    assert steps[0][1]["mel"] == [1, 11, 8] and steps[0][1]["mask"].dtype == bool      # a mask keeps its values
    assert steps[1][1] == {"ear_proj_in": [1, 6, 16]}
    assert [one[1] for one in ran] == ["float32", "float16"] * 2
    assert {one[3:] for one in ran} == {(True, (7, 1, 1))}
    assert counts == [5, 5] and vectors == (10, H)           # the reader's own count, not the padded vectors


def test_a_sound_without_a_projection_is_read_off_its_tower(monkeypatch):
    (steps, counts, vectors), _ = _heard(monkeypatch, sound_passes.WHOLE, {TOWER: [6, H]}, projection=None)
    assert [comp for comp, _ in steps] == [TOWER] * 2 and counts == [5, 5] and vectors == (10, H)


def test_a_front_end_that_marks_its_real_frames_counts_the_most_it_makes(monkeypatch):
    (_, counts, vectors), _ = _heard(monkeypatch, sound_passes.POSED, {TOWER: [1, 6, 16], PROJ: [1, 6, H]})
    assert counts == [6, 6] and vectors == (12, H)


def test_a_chain_that_makes_another_number_than_its_reader_counts_is_refused(monkeypatch):
    with pytest.raises(SystemExit, match="ear_proj makes 7 vectors of a sound"):
        _heard(monkeypatch, sound_passes.WHOLE, {TOWER: [1, 6, 16], PROJ: [1, 7, H]})


def test_a_sound_for_a_model_that_names_no_component_that_hears_is_refused():
    topo = {"flow": {"vlm": {"audio_component": None}}}
    with pytest.raises(SystemExit, match="names no audio_component"):
        D._sound_steps("M", topo, {"components": []}, CTX, "lm", ["a.wav"])


def test_a_request_runs_the_components_of_what_it_gives():
    topo = decoding("vlm", "lm", head="head", components=["eye", TOWER, PROJ], vlm={
        "vision_component": "eye", "vision_projection_component": None, "audio_component": TOWER,
        "audio_projection_component": PROJ})
    assert D.vlm_runs(topo) == {"eye", "lm", "head"}
    assert D.vlm_runs(topo, seen=False, heard=True) == {TOWER, PROJ, "lm", "head"}
    assert D.vlm_runs(topo, heard=True) == {"eye", TOWER, PROJ, "lm", "head"}


def test_the_levels_of_several_passes_are_joined_end_to_end():
    assert D._end_to_end([{"output_0": [4, 8], "output_1": [1, 8]}, {"output_0": [6, 8], "output_1": [2, 8]}]) == {
        "output_0": [10, 8], "output_1": [3, 8]}


def test_the_clip_a_request_names_has_its_size_its_frames_and_its_rate(tmp_path):
    cv2 = pytest.importorskip("cv2")
    out = D._stand_in("video:64x48x40@29.97", tmp_path)
    clip = cv2.VideoCapture(out)
    assert [int(clip.get(one)) for one in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)] == [64, 48, 40]
    assert clip.get(cv2.CAP_PROP_FPS) == pytest.approx(29.97, abs=0.01)
    assert D._stand_in("video:64x48x40@29.97", tmp_path) == out and D._stand_in("video.mp4", tmp_path) == "video.mp4"


def test_every_model_that_hears_or_reads_a_video_asks_for_it():
    """A sound and a clip of more frames than any preparation keeps are requests of the census like a picture."""
    asked = json.loads((REPO / "tools" / "census_requests.json").read_text())
    hears = {m for m, all_ in asked.items() if any("--input-image" in r for r in all_) and any("--audio" in r for r in all_)}
    sees = {m for m, all_ in asked.items() if any("--input-video" in r for r in all_)}
    assert {"gemma-4-E4B-it", "Qwen3-Omni-30B-A3B-Instruct", "MiniCPM-o-4_5", "Ming-Lite-Omni-1.5"} <= hears <= sees
    assert {"Qwen3-VL-30B-A3B-Thinking", "GLM-4.1V-9B-Thinking", "gemma-4-31B-it"} <= sees - hears


def _decoder_feed(monkeypatch, contract, tensors, seen=(), heard=()):
    """What the decoder is fed over a prompt of 9 for `seen` pictures of 4 vectors each and the sounds `heard`, and the
    sites' names; the context the prompt is written from is kept in `_decoder_feed.ctx`."""
    fed = {}

    def sounds(_model, _topo, _plan, ctx, _lm, given, *_a):
        _decoder_feed.ctx = ctx
        return [(TOWER, {})], [5] * len(given), (5 * len(given), H)
    monkeypatch.setattr(D, "vlm_contract", lambda *_a: contract)
    monkeypatch.setattr(D, "container_tokenizer", lambda _model: None)
    monkeypatch.setattr(D, "raw_graph", lambda _model, _comp: {"tensors": tensors})
    monkeypatch.setattr("neurobrix.core.module.vision.visual.read_visuals", lambda _path, asked: list(asked))
    monkeypatch.setattr(D, "_visual_steps", lambda *_a: ([("eye", {})], (4, H), {"output_0": [4, H], "output_1": [4, H]}))
    monkeypatch.setattr(D, "_sound_steps", sounds)
    monkeypatch.setattr(placed_prompt, "conversation_of", lambda *_a: None)
    monkeypatch.setattr(placed_prompt, "placed_prompt", lambda _ctx, _v, _said, _visuals, counts, _voice: N(ids=[0] * (9 + sum(counts))))
    monkeypatch.setattr(D, "_decoder_sites", lambda _m, _lm, _plan, first, feed: fed.update(first=first, feed=feed(9)) or [])
    topo = decoding("vlm", "lm", components=["eye", TOWER], vlm={"vision_component": "eye", "audio_component": TOWER})
    sites = D._vlm_sites("M", topo, {}, {}, list(seen), list(heard), "say")
    return [one[0] for one in sites], fed["first"], fed["feed"]


@pytest.mark.parametrize("contract,image,sound", [("masked", "image_embeds", "audio_embeds"),
                                                  ("staged", "vision_hidden_states", "audio_hidden_states")])
def test_a_splicing_decoder_takes_the_vectors_of_each_sense_and_one_row_for_the_other(contract, image, sound, monkeypatch):
    lm = {"input::inputs_embeds": {"shape": [1, 7, H]}, "input::position_ids": {"shape": [1, 7]}}
    names, first, feed = _decoder_feed(monkeypatch, contract, lm, heard=["a.wav", "b.wav"])
    assert (names, first, feed[image], feed[sound]) == (["audio tower"], 19, [1, H], [10, H])
    assert list(_decoder_feed.ctx.variable_resolver.resolved) == ["global.audio_path"]
    names, first, feed = _decoder_feed(monkeypatch, contract, lm, seen=["x", "y"])
    assert (names, first, feed[image], feed[sound]) == (["vision tower"], 9, [8, H], [1, H])


def test_the_voice_a_request_speaks_in_is_the_first_sound_heard(monkeypatch):
    from neurobrix.core.flow import reference_turn
    lm = {"input::inputs_embeds": {"shape": [1, 7, H]}, "input::position_ids": {"shape": [1, 7]}}
    monkeypatch.setattr(reference_turn, "reference_turn", lambda *_a: N(sound="voice.wav"))
    names, first, feed = _decoder_feed(monkeypatch, "masked", lm, heard=["a.wav"])
    assert (names, first, feed["audio_embeds"]) == (["audio tower"], 19, [10, H])


def test_a_decoder_that_reads_levels_has_none_of_a_sound_and_all_of_the_pictures(monkeypatch):
    lm = {"input::inputs_embeds": {"shape": [1, 7, H]}, "input::position_ids": {"shape": [3, 1, 7]},
          "input::deepstack_visual_embeds.0": {"shape": [4, H]}}
    assert _decoder_feed(monkeypatch, "splice", lm, heard=["a.wav"])[2]["deepstack_visual_embeds.0"] == [0, H]
    assert _decoder_feed(monkeypatch, "splice", lm, seen=["x", "y"])[2]["deepstack_visual_embeds.0"] == [8, H]


SAID = decoding("vlm", "lm", components=["eye", TOWER], vlm={"vision_component": "eye", "audio_component": TOWER},
                speech={"condition_type": spoken_prompt.CONDITION})


def _asked(**given):
    return N(**{**dict.fromkeys(("input_image", "input_video", "audio", "reference_audio", "reference_text", "speaker", "no_voice")),
                "mode": "audio", **given})


def test_a_text_said_in_a_given_voice_runs_the_voice_alone(monkeypatch):
    """The language model and the towers do not run (`shared_steps._says_the_prompt`): the request was counted as one with
    nothing to see or hear, and refused the whole model's keys.
    Injection: `vlm_request` or `extent_sites` without its question to `says_a_given_text` -> RED."""
    monkeypatch.setattr(D, "vlm_runs", lambda _topo, seen, heard: ("lm", seen, heard))
    monkeypatch.setattr(D, "_spoken_answer_sites", lambda *_a: [("the voice", 1, 9, None)])
    monkeypatch.setattr(D, "_vlm_sites", lambda *_a: [("the towers", 1, 9, None)])
    said, answered = _asked(reference_audio="voice.wav"), _asked(audio="a.wav")
    assert D.vlm_request(SAID, said) == (set(), [])
    assert D.vlm_request(SAID, answered) == (("lm", False, True), [])
    assert D.vlm_request(SAID, _asked(input_video="x.mp4")) == (("lm", True, False), [])
    assert D.vlm_request(SAID, _asked())[1] == ["a request with no image, video or sound"]

    def sites(args):
        return [one[0] for one in D.extent_sites("M", SAID, {}, {"components": []}, "say", audio_path=args.audio, voice=D.voice_asked(args))]
    assert sites(said) == ["the voice"]
    assert sites(answered)[0] == "the towers"


def test_a_model_that_says_a_given_text_asks_for_both_uses_of_its_voice():
    ming = [r for r in json.loads((REPO / "tools" / "census_requests.json").read_text())["Ming-Lite-Omni-1.5"] if "audio" in r]
    assert [("--audio" in r, "--reference-audio" in r) for r in ming] == [(True, False), (False, True)]
