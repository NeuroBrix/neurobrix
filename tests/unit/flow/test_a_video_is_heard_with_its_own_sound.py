"""A video heard with its own sound (contract 2.6 `flow.vlm.video_with_sound`), both branches' one brick each time: the
stretch of the sound each frame goes with, the sheet of the frames in between, the prompt that holds them, the positions
it is read at, and which model takes the option. The prompts and the positions expected are written out from the creators'
code (transformers `processing_qwen3_omni_moe` and its `get_rope_index`; `minicpmo-utils` 1.0.6 and MiniCPM-o 4.5)."""
import json
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from neurobrix.core.components.ffmpeg import ffmpeg_library
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import placed_prompt as brick
from neurobrix.core.flow.conversation import MESSAGES, SaidIn, checked, sounds_of
from neurobrix.core.flow.three_planes import of_a_talker, on_three_planes
from neurobrix.core.module.audio import vlm_sound
from neurobrix.core.module.audio.sound_loading import has_a_sound, read_sound, sound_loading
from neurobrix.core.module.vision import heard_video as heard
from neurobrix.core.module.vision.video_frames import VideoFacts
from neurobrix.core.module.vision.visual import VisualGroup, read_visual
from neurobrix.core.runtime.request_options import RefusedInput, installed_model, settle
from tests.unit.flow.test_a_conversation_keeps_each_thing_where_it_was_said import _sees
from tests.unit.flow.test_a_sense_is_read_at_places_of_the_prompt import Container
from tests.unit.sound_facts import SOXR, loading
from tests.unit.vlm_container import front_end

BY_TIME = {"method": "by_time", "position_id_per_seconds": 13}
SHEET = {"line_width": 6, "line_color": [0, 0, 0], "background": [255, 255, 255], "resample": "bicubic"}
BY_SECOND = {"method": "by_second", "seconds": 1, "max_frames": 64, "stack_frames": 1, "separator": "", "max_slice_nums": 1,
             "use_image_id": False, "mosaic": SHEET}
SAY = {"type": "text", "text": "say"}


# -- what the container states ------------------------------------------------------------------------------------------

def test_a_container_that_states_nothing_hears_no_video_and_one_that_does_states_it_whole():
    assert heard.heard_video_facts({}) is None
    assert heard.heard_video_facts({"video_with_sound": BY_TIME}) == BY_TIME
    facts = heard.heard_video_facts({"video_with_sound": BY_SECOND})
    assert facts == {**{k: v for k, v in BY_SECOND.items() if k != "seconds"},
                     "mosaic": {"line_width": 6, "line_color": (0, 0, 0), "background": (255, 255, 255)}}


@pytest.mark.parametrize("block,key", [(b, k) for b in (BY_TIME, BY_SECOND) for k in b])
def test_each_fact_is_refused_by_its_name_when_absent(block, key):
    with pytest.raises(ContractRefusal, match=key):
        heard.heard_video_facts({"video_with_sound": {k: v for k, v in block.items() if k != key}})


@pytest.mark.parametrize("key,value", [
    *((k, None) for k in SHEET), ("line_color", [0, 0]), ("background", [0, 0, 256]), ("background", [0, -1, 0]),
    ("line_color", ["0", 0, 0]), ("resample", "nearest")])
def test_a_sheet_that_is_not_stated_whole_is_refused(key, value):
    block = deepcopy(BY_SECOND)
    block["mosaic"][key] = value
    with pytest.raises(ContractRefusal, match=key):
        heard.heard_video_facts({"video_with_sound": block})


# -- the stretches of the sound, the frames in between --------------------------------------------------------------------

def test_each_frame_goes_with_the_sound_up_to_the_next_and_the_last_to_the_end():
    assert heard.spans_by_second(VideoFacts(75, 30.0, None), 64) == [(0.0, 1.0), (1.0, 2.0), (2.0, 2.5)]
    long = heard.spans_by_second(VideoFacts(100, 10.0, None), 4)                         # its tenths of a second, thinned
    assert long == [(0.0, 3.3), (3.3, 6.6), (6.6, 9.9), (9.9, 10.0)]


@pytest.mark.parametrize("count,rate,stack,most,frames", [
    (25, 10.0, 2, 64, [[5], [15], []]),
    (25, 10.0, 5, 64, [[2, 4, 6, 8], [12, 14, 16, 18], [22, 24]]),
    (40, 10.0, 3, 2, [[3], [13], [23], [36]]),                                            # eight, thinned to four
    (10, 10.0, 1, 64, [[]]),
])
def test_the_frames_in_between_are_those_of_their_second(count, rate, stack, most, frames):
    assert heard.frames_between(VideoFacts(count, rate, None), stack, most) == frames


def test_the_sound_of_a_video_is_read_once_and_its_last_stretch_is_completed(monkeypatch):
    reads = []

    def read(path, how, rate, **said):
        reads.append((path, said))
        return np.arange(1, 1 + 2 * rate + 5, dtype=np.float32)
    monkeypatch.setattr(vlm_sound, "sound_file", read)
    facts, videos = {"sound_loading": None, "sample_rate": 16000}, {}
    stretch = lambda span, last=False: vlm_sound._samples(SaidIn("a.mp4", 0, True, span, last), facts, videos)   # noqa: E731
    np.testing.assert_array_equal(stretch((0.0, 1.0)), np.arange(1, 16001))
    np.testing.assert_array_equal(stretch((1.0, 2.0)), np.arange(16001, 32001))
    end = stretch((2.0, 2.5), last=True)
    assert end.shape == (1600,) and end[4] == 32005 and not end[5:].any()
    assert stretch((2.0, 2.5)).shape == (5,) and stretch((3.0, 4.0)).shape == (0,)
    assert stretch(None).shape == (32005,) and reads == [("a.mp4", {"of_a_video": True})]
    vlm_sound._samples(SaidIn("a.wav", 0, False, None, False), facts, videos)
    assert reads[-1] == ("a.wav", {})


# -- the sheet ----------------------------------------------------------------------------------------------------------

FACTS = {"line_width": 6, "line_color": (0, 0, 0), "background": (255, 255, 255)}


@pytest.mark.parametrize("n,size,sheet", [
    (1, (40, 20), (40, 20)), (2, (40, 20), (40, 46)), (2, (20, 40), (46, 40)), (3, (40, 20), (40, 72)),
    (3, (20, 40), (72, 40)), (4, (40, 20), (86, 46)), (5, (40, 20), (224, 20))])
def test_the_cells_of_a_sheet_are_laid_so_that_it_is_nearest_a_square(n, size, sheet):
    assert heard.on_one_sheet([Image.new("RGB", size, (9, 9, 9))] * n, FACTS).size == sheet


def test_two_square_pictures_stand_one_above_the_other():
    assert heard.on_one_sheet([Image.new("RGB", (40, 40))] * 2, {**FACTS, "line_width": 0}).size == (40, 80)


@pytest.mark.parametrize("sizes,sheet", [(((5, 8), (5, 8)), (5, 20)), (((5, 1), (3, 8)), (14, 8)), (((4, 1), (4, 4)), (4, 12))])
def test_two_pictures_as_near_a_square_either_way_stand_as_their_shapes_say(sizes, sheet):
    """In a cell of 5 by 8 the two ways are at the same distance from a square: beside each other when they are wide."""
    assert heard.on_one_sheet([Image.new("RGB", size) for size in sizes], {**FACTS, "line_width": 4}).size == sheet


def test_each_picture_keeps_its_shape_in_the_middle_of_its_cell_and_a_line_parts_two_cells():
    red, blue = Image.new("RGB", (20, 40), (200, 0, 0)), Image.new("RGB", (20, 20), (0, 0, 200))
    sheet = np.asarray(heard.on_one_sheet([red, blue], {**FACTS, "line_color": (1, 2, 3), "background": (250, 251, 252)}))
    assert sheet.shape == (40, 46, 3)
    assert (sheet[:, :20] == (200, 0, 0)).all() and (sheet[:, 20:26] == (1, 2, 3)).all()
    assert (sheet[10:30, 26:] == (0, 0, 200)).all()
    assert (sheet[:10, 26:] == (250, 251, 252)).all() and (sheet[30:, 26:] == (250, 251, 252)).all()


# -- the prompt and its positions ---------------------------------------------------------------------------------------

def _turn(root, creator, block, visuals, sounds, content):
    held = Container(root, creator)
    held.vlm["video_with_sound"] = block
    if block is BY_TIME:
        held.ctx.pkg.defaults["lm_config"]["position_id_per_seconds"] = 13
    seen = [held.seen(sense, *groups) for sense, groups in visuals]
    turn = brick.placed_prompt(held.ctx, held.vlm, [{"role": "user", "content": content}], seen, sounds)
    return held, turn


def _film(*spans):
    return {"type": "video", "path": "a.mp4", "heard": list(spans)}


FILM = ("video", [VisualGroup((4,), (2, 1, 2))])


@pytest.mark.parametrize("sound,text,time,following", [
    (3, "[V][V][A][A][A][V][V]", [0, 0, 0, 1, 2, 26, 26], 27),                    # the sound ends before the second group
    (28, "[V][V]" + "[A]" * 26 + "[V][V][A][A]", [0, 0, *range(26), 26, 26, 26, 27], 28),
])
def test_a_video_and_its_sound_are_written_in_the_order_of_their_instants(sound, text, time, following, tmp_path):
    held, turn = _turn(tmp_path, "qwen3_omni", BY_TIME, [FILM], [sound], [_film(None), SAY])
    assert held.text(turn) == f"<user><i><a>{text}</a></i>say<bot>"
    at = on_three_planes(turn.segments())
    n = len(time)
    assert at.held.shape == (3, 1, len(turn.ids))
    np.testing.assert_array_equal(at.held[0, 0], [0, 1, 2, *(3 + t for t in time), *range(3 + following, 3 + following + 6)])
    seen = [i for i in range(3, 3 + n) if turn.ids[i] == 10]
    assert at.held[1, 0, seen].tolist() == [3] * 4 and at.held[2, 0, seen].tolist() == [3, 4, 3, 4]
    assert at.following == 3 + following + 6
    assert [(run.sense, run.at, run.end - run.start) for run in turn.runs if run.sense == "video"] == [("video", 0, 2), ("video", 2, 2)]


def test_two_groups_of_a_video_stand_their_seconds_apart():
    at = on_three_planes([("text", 1, None), ("visual", 4, (2, 1, 2, 26.0)), ("text", 1, None)])
    assert at.held[:, 0].tolist() == [[0, 1, 1, 27, 27, 28], [0, 1, 1, 1, 1, 28], [0, 1, 2, 1, 2, 28]]


def test_a_sound_that_goes_on_after_its_video_leaves_the_text_after_its_own_end(tmp_path):
    """The creator starts what follows one past the last run of the set, and what is generated one past the largest of all."""
    tall = ("video", [VisualGroup((60,), (1, 60, 1))])
    held, turn = _turn(tmp_path, "qwen3_omni", BY_TIME, [tall], [2], [_film(None), SAY])
    at = on_three_planes(turn.segments())
    assert at.held[1, 0, 3:63].tolist() == list(range(3, 63)) and at.held[:, 0, 63:65].tolist() == [[3, 4]] * 3
    assert at.held[0, 0, 65:].tolist() == list(range(5, 11)) and at.following == 63
    np.testing.assert_array_equal(at.over(len(turn.ids) + 2)[:, 0, -2:], [[63, 64]] * 3)


def test_a_talker_lays_a_heard_video_only_while_an_image_is_still_to_come(tmp_path):
    picture = ("image", [VisualGroup((4,), (1, 2, 2))])
    shown = {"type": "image", "path": "a.png"}
    _, after = _turn(tmp_path / "a", "qwen3_omni", BY_TIME, [FILM, picture], [3], [_film(None), shown, SAY])
    whole = [(0, len(after.ids))]
    np.testing.assert_array_equal(of_a_talker(after, whole, len(after.ids) + 1).held[:, :, :-1], on_three_planes(after.segments()).held)
    _, before = _turn(tmp_path / "b", "qwen3_omni", BY_TIME, [picture, FILM], [3], [shown, _film(None), SAY])
    _, between = _turn(tmp_path / "c", "qwen3_omni", BY_TIME, [picture, FILM, picture], [3], [shown, _film(None), shown, SAY])
    np.testing.assert_array_equal(of_a_talker(between, [(0, len(between.ids))], len(between.ids) + 1).held[:, :, :-1],
                                  on_three_planes(between.segments()).held)
    told, read = of_a_talker(before, [(0, len(before.ids))], len(before.ids) + 1).held, on_three_planes(before.segments()).held
    start = before.runs[1].start
    np.testing.assert_array_equal(told[:, :, :start], read[:, :, :start])
    first = int(told[0, 0, start])
    assert told[:, 0, start:].tolist() == [list(range(first, first + told.shape[2] - start))] * 3


def test_a_talker_counts_the_parts_kept_and_what_is_said_after(tmp_path):
    held, turn = _turn(tmp_path, "qwen3_omni", BY_TIME, [("image", [VisualGroup((4,), (1, 2, 2))])], [],
                       [{"type": "image", "path": "a.png"}, SAY])
    said = of_a_talker(turn, [(1, len(turn.ids))], len(turn.ids) + 1)          # its first token is left out
    assert said.held[0, 0].tolist() == [0, 1, 1, 1, 1, *range(3, 10)] and said.following == 10


FRAME, BETWEEN = VisualGroup((2,)), VisualGroup((1,), between=True)
PICTURE, SMALL = "<i>[I][I]</i>", "<i>[I]</i>"


@pytest.mark.parametrize("groups,sounds,text", [
    ([FRAME, FRAME], [2, 1], f"{PICTURE}<a>[A][A]</a>{PICTURE}<a>[A]</a>"),
    ([FRAME, BETWEEN, FRAME], [2, 1], f"{PICTURE}<a>[A][A]</a>{SMALL}{PICTURE}<a>[A]</a>"),
    ([FRAME, BETWEEN, FRAME, BETWEEN], [2, 0], f"{PICTURE}<a>[A][A]</a>{SMALL}{PICTURE}<a></a>{SMALL}"),
    ([FRAME, FRAME], [], f"{PICTURE}{PICTURE}"),
])
def test_a_frame_is_followed_by_its_sound_then_by_the_frames_in_between(groups, sounds, text, tmp_path):
    held, turn = _turn(tmp_path, "minicpm", BY_SECOND, [("video", groups)], sounds, [_film(*[(0, 1)] * len(sounds)), SAY])
    assert held.text(turn) == f"<user>{text}say<bot>"
    assert sum(run.end - run.start for run in turn.runs if run.sense == "audio") == sum(sounds)
    at = [run.at for run in turn.runs if run.sense == "video"]
    assert at == list(np.cumsum([0, *(g.runs[0] for g in groups)])[:-1])


# -- the request --------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def films(tmp_path_factory):
    """A film of 2.5 s at 10 frames a second whose sound lasts 1.5 s, and the same without a sound."""
    root = tmp_path_factory.mktemp("films")
    picture = ["-f", "lavfi", "-i", "testsrc=s=64x32:r=10:d=2.5"]
    sound = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1.5"]
    for name, inputs, coded in (("heard", [*picture, *sound], ["-c:a", "pcm_s16le"]), ("mute", picture, [])):
        subprocess.run([ffmpeg_library().get_ffmpeg_exe(), "-v", "error", *inputs, "-c:v", "ffv1", "-pix_fmt", "bgr0", *coded,
                        str(root / f"{name}.mkv")], check=True, stdin=subprocess.DEVNULL)
    return SimpleNamespace(heard=str(root / "heard.mkv"), mute=str(root / "mute.mkv"))


def _model(root, creator, block):
    """The model of `creator` hearing its videos as `block` says, over a container written on disk."""
    _sees(root, creator, ears="ear")
    topology = json.loads((root / "topology.json").read_text())
    topology["flow"]["vlm"].update({} if block is None else {"video_with_sound": block})
    (root / "topology.json").write_text(json.dumps(topology))
    return installed_model(root, json.loads((root / "manifest.json").read_text()))


def test_a_sound_is_found_in_a_video_that_has_one(films):
    assert has_a_sound(films.heard) and not has_a_sound(films.mute)


@pytest.mark.parametrize("creator,block,spans", [
    ("qwen3_omni", BY_TIME, [None]), ("minicpm", BY_SECOND, [(0.0, 1.0), (1.0, 2.0), (2.0, 2.5)])])
def test_a_video_asked_to_be_heard_carries_its_stretches_however_often_it_is_settled(creator, block, spans, films, tmp_path):
    model = _model(tmp_path, creator, block)
    asked = {"prompt": "say", "input_video": films.heard, "video_sound": True}
    settled = settle(model, asked)
    turns = settled.runs_as["messages"]
    assert settled.unread == () and turns == [{"role": "user", "content": [_film(*spans) | {"path": films.heard}, SAY]}]
    again = settle(model, {**asked, **settled.runs_as})
    assert again.runs_as.get("messages", turns) == turns
    said = settle(model, {"messages": turns, "video_sound": True}).runs_as.get("messages", turns)
    assert said == turns
    alone = settle(model, {"messages": turns}).runs_as["messages"]                     # what is not asked is not heard
    assert "heard" not in alone[0]["content"][0]
    sounds = sounds_of({MESSAGES: checked(turns)})
    assert [(s.turn, s.of_a_video, s.span, s.last) for s in sounds] == [(0, True, span, span is spans[-1]) for span in spans]


def test_the_most_frames_asked_are_those_that_are_heard(films, tmp_path):
    model = _model(tmp_path, "minicpm", BY_SECOND)
    turns = settle(model, {"prompt": "say", "input_video": films.heard, "video_sound": True, "max_sampled_frames": 2}).runs_as["messages"]
    assert turns[0]["content"][0]["heard"] == [(0.0, 2.4), (2.4, 2.5)]


def test_a_video_without_a_sound_is_refused_or_shown_alone_as_its_creator_does(films, tmp_path):
    asked = {"prompt": "say", "input_video": films.mute, "video_sound": True}
    with pytest.raises(RefusedInput, match="holds no sound") as refused:
        settle(_model(tmp_path / "a", "qwen3_omni", BY_TIME), asked)
    assert refused.value.flag == "--video-sound"
    turns = settle(_model(tmp_path / "b", "minicpm", BY_SECOND), asked).runs_as["messages"]
    assert turns[0]["content"][0]["heard"] == [] and sounds_of({MESSAGES: checked(turns)}) == []


@pytest.mark.parametrize("creator,block,option,taken", [
    ("qwen3_omni", BY_TIME, "video_sound", True), ("qwen3_omni", BY_TIME, "stack_frames", False),
    ("minicpm", BY_SECOND, "video_sound", True), ("minicpm", BY_SECOND, "stack_frames", True),
    ("qwen3_vl", None, "video_sound", False), ("qwen3_vl", None, "stack_frames", False)])
def test_a_model_that_does_not_hear_its_videos_ignores_the_option_by_its_name(creator, block, option, taken, films, tmp_path):
    model = _model(tmp_path, creator, block)
    settled = settle(model, {"prompt": "say", "input_video": films.heard, option: 3 if option == "stack_frames" else True})
    assert (option not in settled.unread) is taken
    assert taken or f"--{option.replace('_', '-')}" in settled.said
    assert option in settle(model, {"prompt": "say", "input_image": "a.png", option: 3 if option == "stack_frames" else True}).unread


def test_a_video_read_a_second_at_a_time_shows_its_sheets(films, tmp_path):
    _model(tmp_path, "minicpm", {**BY_SECOND, "max_slice_nums": 1})
    front_end(tmp_path, "minicpm")
    plain = read_visual(tmp_path, "video", films.heard, {})
    assert [g.between for g in plain.groups] == [False] * 3
    stacked = read_visual(tmp_path, "video", films.heard, {"stack_frames": 3})
    assert [g.between for g in stacked.groups] == [False, True, False, True, False, True]
    told = read_visual(tmp_path, "video", films.heard, {"video_sound": True, "max_sampled_frames": 2})
    assert len(told.groups) == 2 and told.facts["max_slice_nums"] == 1 and told.facts["use_image_id"] is False
    with pytest.raises(RefusedInput, match="--stack-frames"):
        _model(tmp_path / "vl", "qwen3_vl", None)
        front_end(tmp_path / "vl", "qwen3_vl")
        read_visual(tmp_path / "vl", "video", films.heard, {"stack_frames": 3})


def test_the_sound_of_a_video_is_refused_when_the_video_is_given_as_a_sound(films):
    how = sound_loading({"sound_loading": loading(SOXR, other_formats="ffmpeg")}, "here")
    assert read_sound(films.heard, how, 16000, of_a_video=True).shape == (24000,)
    with pytest.raises(RuntimeError, match="is a video, given as a sound.*--video-sound"):
        read_sound(films.heard, how, 16000)


def test_the_command_line_has_the_videos_heard(films, tmp_path):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import settle_request
    asked = ["run", "--model", "m", "--hardware", "h", "--prompt", "say", "--input-video", films.heard]
    model = _model(tmp_path, "minicpm", BY_SECOND)
    args = create_parser().parse_args([*asked, "--video-sound", "--stack-frames", "3"])
    assert [settle_request(args, model) for _ in range(2)] == ["text"] * 2
    assert len(args.messages[0]["content"][0]["heard"]) == 3 and args.stack_frames == 3
    plain = create_parser().parse_args(asked)
    assert plain.video_sound is None and settle_request(plain, model) == "text" and not plain.messages
