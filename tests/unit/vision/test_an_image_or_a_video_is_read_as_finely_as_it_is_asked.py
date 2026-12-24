"""How finely a request asks its images and videos to be read (`visual_detail`): each option takes the place of the
setting its creator lets a caller choose, a creator who takes none ignores it by name, and the plan counts what is asked."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import video_frames, visual
from neurobrix.core.module.vision.visual_detail import DETAIL, asked_detail, flag_of, takes, with_detail
from neurobrix.core.module.vision.visual_facts import visual_facts
from neurobrix.core.runtime.request_options import FLAGS, MODE_OPTIONS, RefusedInput, settle
from tests.unit.flow.test_a_conversation_keeps_each_thing_where_it_was_said import _sees
from tests.unit.vlm_container import block_of, front_end

WAYS = {"uniform": "fps_interval_middle", "sequence": "fps_interval_edges", "random": "fps_interval_random"}


def _facts(root, creator, sense, asked, **settings):
    front_end(root, creator, **settings)
    return with_detail(visual_facts(root, sense), sense, asked)


def _picture(root, height, width):
    from PIL import Image
    Image.new("RGB", (width, height), (200, 30, 60)).save(path := root / "picture.png")
    return str(path)


def _read(root, creator, height, width, asked, **settings):
    front_end(root, creator, **settings)
    return visual.read_visual(root, "image", _picture(root, height, width), asked)


# -- which options a creator takes ---------------------------------------------------------------------------------

IMAGE_BUDGET, VIDEO_BUDGET = {"image_min_pixels", "image_max_pixels"}, {"video_min_pixels", "video_max_pixels"}
BOUNDS = {"min_sampled_frames", "max_sampled_frames"}
TAKEN = {
    "glm": IMAGE_BUDGET | VIDEO_BUDGET | {"fps"},
    "qwen3_vl": IMAGE_BUDGET | VIDEO_BUDGET | BOUNDS | {"fps", "sampled_frames"},
    "qwen3_omni": IMAGE_BUDGET | VIDEO_BUDGET | BOUNDS | {"fps", "sampled_frames"},
    "ming": IMAGE_BUDGET | VIDEO_BUDGET | BOUNDS | {"fps", "sampled_frames", "frame_sampling"},
    "gemma": {"image_tokens", "video_tokens", "sampled_frames"},
    "minicpm": {"max_slices", "max_sampled_frames"},
    "devstral": set(), "janus": set(),
}
#: the two about a video heard with its own sound: `test_a_video_is_heard_with_its_own_sound.py`
HEARD = {"video_sound", "stack_frames"}
SOME = {"fps": 1.0, "image_tokens": 560, "video_tokens": 140, "max_slices": 4, "sampled_frames": 6, "min_sampled_frames": 6,
        "max_sampled_frames": 8, "frame_sampling": "sequence", **{name: 90000 for name in IMAGE_BUDGET | VIDEO_BUDGET}}


@pytest.mark.parametrize("creator", TAKEN)
def test_a_request_keeps_the_options_its_model_s_creator_takes_and_names_the_others(creator, tmp_path):
    model = _sees(tmp_path, creator)
    front_end(tmp_path, creator)
    assert set(SOME) == set(DETAIL) - HEARD
    for media, senses in (({"input_image": "a.png"}, {"image"}), ({"input_video": "a.mp4"}, {"video"}),
                          ({"messages": [{"role": "user", "content": "x"}]}, {"image", "video"}), ({}, set())):
        for option, value in SOME.items():
            settled = settle(model, {"prompt": "say", option: value, **media}, mode_required=False)
            read = option in TAKEN[creator] and bool(senses & set(DETAIL[option].senses))
            assert (option not in settled.unread) is read, (creator, media, option)
            assert read or flag_of(option) in settled.said


@pytest.mark.parametrize("creator", TAKEN)
def test_the_facts_refuse_by_name_what_the_creator_does_not_take(creator, tmp_path):
    front_end(tmp_path, creator)
    block = block_of(creator)
    for sense in ("image", *(["video"] if block["video"] else [])):
        facts = visual_facts(tmp_path, sense)
        for option in (name for name in SOME if sense in DETAIL[name].senses):
            assert takes(facts, option) is takes(block if sense == "image" else block["video"], option) is (option in TAKEN[creator])
            if option not in TAKEN[creator]:
                with pytest.raises(RefusedInput, match="has no use") as refused:
                    with_detail(facts, sense, {option: SOME[option]})
                assert refused.value.flag == flag_of(option)
            else:
                assert with_detail(facts, sense, {option: SOME[option]}) != facts


def test_every_option_is_one_of_the_command_line_and_of_a_question_s_modes():
    assert all(FLAGS[name] == flag_of(name) for name in DETAIL)
    assert all(MODE_OPTIONS[name] == ("text", "audio") for name in DETAIL if name != "fps")


# -- what each one changes -----------------------------------------------------------------------------------------

def test_nothing_asked_changes_nothing_and_a_sense_reads_its_own(tmp_path):
    front_end(tmp_path, "qwen3_vl")
    facts = visual_facts(tmp_path, "image")
    assert with_detail(facts, "image", None) is facts and with_detail(facts, "image", {}) is facts
    assert with_detail(facts, "image", {"fps": 3.0, "video_max_pixels": 5000}) == facts
    assert with_detail(facts, "image", {"image_max_pixels": 5000}) == {**facts, "max_pixels": 5000}
    assert facts["max_pixels"] == 16777216


@pytest.mark.parametrize("budget,places", [(None, 266), (70, 63), (1120, 1064)])
def test_an_image_is_read_in_the_budget_of_tokens_asked(budget, places, tmp_path):
    seen = _read(tmp_path, "gemma", 480, 640, budget and {"image_tokens": budget})
    assert seen.count == places <= (budget or 280)


def test_a_budget_the_creator_does_not_state_is_refused_with_its_list(tmp_path):
    with pytest.raises(RefusedInput, match="--image-tokens 100 is no budget.*70, 140, 280, 560, 1120"):
        _facts(tmp_path, "gemma", "image", {"image_tokens": 100})
    with pytest.raises(RefusedInput, match="--video-tokens 100"):
        _facts(tmp_path, "gemma", "video", {"video_tokens": 100})


@pytest.mark.parametrize("choices", [..., [], [70, 0], [70, True], "70"])
def test_a_container_that_does_not_state_its_budgets_is_refused(choices, tmp_path):
    with pytest.raises(ContractRefusal, match="max_soft_tokens_choices"):
        _facts(tmp_path, "gemma", "image", None, max_soft_tokens_choices=choices)


@pytest.mark.parametrize("creator,asked,grid", [
    ("qwen3_vl", {}, [1, 30, 40]), ("qwen3_vl", {"image_max_pixels": 102400}, [1, 16, 22]), ("qwen3_vl", {"image_min_pixels": 1228800}, [1, 60, 80]),
    # the first of two resizes takes the bounds, the second keeps the creator's own
    ("ming", {}, [1, 34, 46]), ("ming", {"image_max_pixels": 100352}, [1, 18, 26]), ("ming", {"image_max_pixels": 40000}, [1, 18, 24])])
def test_the_pixels_of_an_image_stay_within_the_bounds_asked(creator, asked, grid, tmp_path):
    assert _read(tmp_path, creator, 480, 640, asked).passes[0].places.tolist() == [grid]


def test_a_most_under_the_least_is_refused_by_the_creators_of_two_resizes_alone(tmp_path):
    with pytest.raises(RefusedInput, match="--image-max-pixels 500 is under the 3136 pixels"):
        _facts(tmp_path, "qwen3_omni", "image", {"image_max_pixels": 500})
    assert _facts(tmp_path, "qwen3_omni", "image", {"image_max_pixels": 500, "image_min_pixels": 400})["pre_resize"]["max_pixels"] == 500
    assert _facts(tmp_path, "qwen3_vl", "image", {"image_max_pixels": 500})["max_pixels"] == 500


@pytest.mark.parametrize("asked,size", [
    ({}, (560, 1008)), ({"video_max_pixels": 200704}, (336, 588)), ({"video_max_pixels": 9000000}, (560, 1008)),
    ({"video_min_pixels": 700000}, (616, 1120))])
def test_the_bounds_of_a_video_stay_under_the_budget_its_frames_share(asked, size, tmp_path):
    """qwen_omni_utils `fetch_video`: the least it is given moves the most to 1.05 times it; a most over the budget is the budget."""
    facts = _facts(tmp_path, "qwen3_omni", "video", asked)
    assert visual._pre_resized_size(720, 1280, facts["pre_resize"], "video", 20) == size


@pytest.mark.parametrize("asked,slices", [(None, 2), ({"max_slices": 1}, 0), ({"max_slices": 20}, 2)])
def test_an_image_is_cut_in_the_slices_asked_at_most(asked, slices, tmp_path):
    assert len(_read(tmp_path, "minicpm", 480, 640, asked).passes) == 1 + slices


def test_the_slices_asked_are_those_of_an_image_beside_a_video_too(tmp_path):
    front_end(tmp_path, "minicpm")
    assert visual_facts(tmp_path, "image", True)["max_slice_nums"] == 1
    path = _picture(tmp_path, 480, 640)
    assert len(visual.read_visual(tmp_path, "image", path, None, True).passes) == 1
    assert len(visual.read_visual(tmp_path, "image", path, {"max_slices": 9}, True).passes) == 3


# -- which frames ----------------------------------------------------------------------------------------------------

def _taken(root, creator, count, rate, asked, **settings):
    return video_frames.sampled_frames(video_frames.VideoFacts(count, rate, None), _facts(root, creator, "video", asked, **settings))


@pytest.mark.parametrize("creator,asked,count", [
    ("qwen3_vl", {"sampled_frames": 7}, 7), ("qwen3_vl", {"max_sampled_frames": 5}, 5), ("qwen3_vl", {"min_sampled_frames": 31}, 31),
    ("qwen3_vl", {"sampled_frames": 1000}, 1000),                        # its creator repeats frames
    ("qwen3_omni", {"sampled_frames": 7}, 8), ("qwen3_omni", {"max_sampled_frames": 7}, 6), ("qwen3_omni", {"min_sampled_frames": 31}, 32),
    ("ming", {"sampled_frames": 6}, 6), ("ming", {"max_sampled_frames": 7}, 6), ("ming", {"min_sampled_frames": 11, "max_sampled_frames": 12}, 12),
    ("gemma", {"sampled_frames": 5}, 5), ("minicpm", {"max_sampled_frames": 3}, 3)])
def test_the_number_of_frames_is_the_one_asked_in_the_creator_s_steps(creator, asked, count, tmp_path):
    assert len(_taken(tmp_path, creator, 300, 30.0, asked)) == count


@pytest.mark.parametrize("creator,asked", [("qwen3_omni", 1), ("qwen3_omni", 302), ("ming", 22), ("gemma", 301)])
def test_more_frames_than_the_creator_takes_of_the_video_is_refused_by_the_option(creator, asked, tmp_path):
    with pytest.raises(RefusedInput, match="--sampled-frames asks another number") as refused:
        _taken(tmp_path, creator, 300, 30.0, {"sampled_frames": asked})
    assert refused.value.flag == "--sampled-frames"


def test_a_creator_without_steps_keeps_the_fewest_frames_as_written(tmp_path):
    """Qwen2-VL's own sampler floors the fewest frames where qwen_omni_utils rounds them up."""
    facts = dict(_facts(tmp_path, "qwen3_omni", "video", {"min_sampled_frames": 31}), frame_sampling="fps_arange")
    assert len(video_frames.sampled_frames(video_frames.VideoFacts(300, 30.0, None), facts)) == 30


def test_the_frames_are_taken_the_way_asked(tmp_path):
    taken = lambda way, **more: _taken(tmp_path, "ming", 100, 10.0, {"sampled_frames": 4, "frame_sampling": way, **more})   # noqa: E731
    assert taken("uniform") == [12, 37, 62, 87] and taken("sequence") == [0, 33, 66, 99]
    drawn = taken("random", seed=3)
    assert drawn == taken("random", seed=3) and len({tuple(taken("random", seed=n)) for n in range(5)}) > 1
    assert all(25 * i <= at < 25 * i + 24 for i, at in enumerate(drawn))
    assert _taken(tmp_path, "ming", 100, 10.0, {"sampled_frames": 4}) == taken("uniform")


def test_parts_of_one_frame_leave_as_many_drawn_of_the_whole_video(tmp_path):
    held = _taken(tmp_path, "ming", 6, 2.0, {"sampled_frames": 6, "frame_sampling": "random", "seed": 1})
    assert held == [0, 1, 2, 3, 4, 5]
    held = _taken(tmp_path, "ming", 6, 2.0, {"sampled_frames": 4, "frame_sampling": "random", "seed": 1})
    assert len(set(held)) == 4 and held == sorted(held)


def test_a_way_the_creator_does_not_state_is_refused_with_its_list(tmp_path):
    with pytest.raises(RefusedInput, match="--frame-sampling adaptive .* uniform, sequence, random"):
        _taken(tmp_path, "ming", 100, 10.0, {"frame_sampling": "adaptive"})


@pytest.mark.parametrize("ways", [{}, {"sequence": "fps_interval_edges"}, {**WAYS, "x": "per_second"}, {**WAYS, "x": "nothing"}, {"uniform": "fps_interval_middle", "x": "fps_interval_middle"}, [], ...])
def test_the_ways_a_container_states_hold_its_own_and_read_the_same_counts(ways, tmp_path):
    with pytest.raises(ContractRefusal, match="frame_sampling_choices"):
        _facts(tmp_path, "ming", "video", None, video={"frame_sampling_choices": ways})


# -- values nothing can follow -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("asked,flag", [
    ({"fps": 0}, "--fps"), ({"sampled_frames": -2}, "--sampled-frames"), ({"fps": 1.0, "sampled_frames": 4}, "--sampled-frames"),
    ({"image_min_pixels": 5000, "image_max_pixels": 4999}, "--image-min-pixels"), ({"video_min_pixels": 5000, "video_max_pixels": 4999}, "--video-min-pixels"),
    ({"min_sampled_frames": 9, "max_sampled_frames": 8}, "--min-sampled-frames")])
def test_values_that_say_nothing_or_contradict_each_other_are_refused(asked, flag, tmp_path):
    with pytest.raises(RefusedInput) as refused:
        _facts(tmp_path, "qwen3_vl", "video", asked)
    assert refused.value.flag == flag
    assert _facts(tmp_path, "qwen3_vl", "video", {"min_sampled_frames": 8, "max_sampled_frames": 8})["max_frames"] == 8


# -- what a request says, at every door --------------------------------------------------------------------------------

def test_the_detail_of_a_request_is_read_off_either_door_with_the_seed_of_its_draw():
    held = {"fps": None, "image_tokens": 70, "prompt": "say", "seed": 5}
    assert asked_detail(held) == asked_detail(SimpleNamespace(**held)) == {"image_tokens": 70}
    assert asked_detail({**held, "frame_sampling": "random"}) == {"image_tokens": 70, "frame_sampling": "random", "seed": 5}
    assert asked_detail({"frame_sampling": "random"}) == {"frame_sampling": "random"}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_counts_the_image_at_the_detail_asked(branch, tmp_path):
    front_end(tmp_path, "gemma")
    topology = {"components": {}, "flow": {"type": "vlm", "vlm": {"vision_component": "eyes", "image_variable": "global.image"}}}
    bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings
    path = _picture(tmp_path, 480, 640)
    counts = [bindings(topology, tmp_path, "m", image_path=path, detail=detail).request_visuals()[0].count
              for detail in (None, {"image_tokens": 1120})]
    assert counts == [266, 1064]


def test_the_plan_of_a_served_request_reads_what_it_asks(tmp_path):
    from neurobrix.serving.request_plan import flow_of
    front_end(tmp_path, "gemma")
    topology = {"components": {}, "flow": {"type": "vlm", "vlm": {"vision_component": "eyes", "image_variable": "global.image"}}}
    asked = {"image_path": _picture(tmp_path, 480, 640), "image_tokens": 70, "prompt": "say"}
    assert flow_of(asked, topology, tmp_path, "m").request_visuals()[0].count == 63


def test_an_image_given_alone_reaches_the_tower_at_the_detail_asked(tmp_path):
    from neurobrix.core.module.vision.input_processor import prepare_image_inputs, prepare_video_inputs
    front_end(tmp_path, "gemma")
    (tmp_path / "manifest.json").write_text(json.dumps({"family": "vlm", "model_name": "m"}))
    topology = {"flow": {"type": "vlm", "vlm": {"image_variable": "global.seen"}}}
    inputs = prepare_image_inputs(topology, "m", _picture(tmp_path, 480, 640), tmp_path, detail={"image_tokens": 70})
    assert inputs["global.seen"].count == 63
    assert prepare_video_inputs.__defaults__ == (None,)


@pytest.mark.parametrize("command", ["run", "plan"])
def test_the_command_line_takes_each_option(command):
    from neurobrix.cli import create_parser
    words = [word for name, value in SOME.items() for word in (flag_of(name), str(value))]
    args = create_parser().parse_args([command, *(["--model"] if command == "run" else []), "m", *words])
    assert asked_detail(args) == SOME and isinstance(args.sampled_frames, int)
    whole = create_parser().parse_args([command, *(["--model"] if command == "run" else []), "m", "--fps", "24"])
    assert whole.fps == 24 and isinstance(whole.fps, int)


def test_the_dry_plan_carries_each_option():
    from neurobrix.cli.commands import plan
    overrides = plan._overrides_from_args(SimpleNamespace(**SOME))
    assert asked_detail(plan._build_plan_args(overrides)) == SOME


def test_the_pixels_are_those_of_the_size_asked(tmp_path):
    seen = _read(tmp_path, "qwen3_vl", 480, 640, {"image_max_pixels": 102400})
    rows = seen.passes[0].pixels
    assert rows.shape == (16 * 22, 3 * 2 * 16 * 16) and np.allclose(rows[0, :512], 200 / 127.5 - 1, atol=1e-5)
