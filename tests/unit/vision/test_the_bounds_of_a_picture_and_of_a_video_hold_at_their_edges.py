"""The edges of the preparation (core/module/vision/visual.py, video_frames.py): a side shorter than a patch, a picture
taller than wide and one wider than tall, a pair budget at its floor, a video with fewer frames than its creator reads."""
import math

import pytest

from neurobrix.core.module.vision import video_frames, visual
from neurobrix.core.module.vision.visual import Visual, VisualGroup


@pytest.mark.parametrize("height, width", [(10, 2010), (2010, 10)])
def test_a_picture_over_200_times_longer_than_wide_is_refused_whichever_side_is_long(height, width):
    with pytest.raises(RuntimeError, match="over 200 times longer than wide"):
        visual.fitted_size(height, width, 2, 0, 1e9)


@pytest.mark.parametrize("height, width", [(27, 280), (280, 27)])
def test_a_side_under_a_square_is_refused_whichever_it_is_where_frames_are_counted(height, width):
    with pytest.raises(RuntimeError, match="a side under 28"):
        visual.fitted_size(height, width, 28, 0, 1e9, 2, 2)


def test_the_first_size_of_a_long_video_keeps_a_margin_over_its_floor():
    """The shared budget (1000 x 2 / 100) is under the floor: the most is 1.05 times the floor, not the floor."""
    first = {"min_pixels": 10000, "max_pixels": 90000, "total_pixels": 1000, "factor": 2}
    assert visual._pre_resized_size(102, 102, first, "video", 100) == (102, 102)        # 10404: between 10000 and 10500
    assert visual._pre_resized_size(104, 104, first, "video", 100) == (102, 102)        # 10816: over 10500, brought under


@pytest.mark.parametrize("length, whole", [(3, 14), (30, 28), (36, 42)])
def test_a_length_is_brought_to_whole_patches_one_at_least(length, whole):
    assert visual._divided(length, 14) == whole


def test_a_picture_over_the_area_of_a_slice_is_brought_to_it():
    facts = {"scale_resolution": 40, "patch_size": 4}
    assert visual._slice_size(30, 30, facts, enlarge=False) == (32, 32)                 # 900 is under 40 x 40: kept
    assert visual._slice_size(80, 80, facts, enlarge=False) == (40, 40)


def test_a_grid_of_slices_holds_whole_columns_and_rows():
    """Four slices asked for a picture 2.6 times wider than tall: 5 has no grid of 2 or 3 columns, 4 and 3 have theirs."""
    facts = {"max_slice_nums": 9, "scale_resolution": 100}
    width, height = 320, 123
    asked = math.ceil(width * height / 100 ** 2)
    columns, rows = visual.slice_grid(width, height, facts)
    assert asked == 4 and (columns, rows) == (3, 1)
    for wide in range(100, 1000, 37):
        grid = visual.slice_grid(wide, 200, facts)
        if grid is not None:
            many = min(math.ceil(wide * 200 / 100 ** 2), 9)
            assert grid[0] * grid[1] in (many - 1, many, many + 1)


def test_what_is_written_around_a_group_is_counted_for_every_group():
    groups = tuple(VisualGroup((4,), (1, 2, 2), at) for at in (0.0, 1.0, 2.0))
    film = Visual("video", (), groups, {"type": "native_patch_grid_video", "frame_layout": "12345"})
    assert film.count == 12 and film.positions == 12 + 2 * 3 + 5 * 3


def test_a_weight_of_a_graph_is_no_input_of_it():
    held = {"input::x": {"input_name": "x", "is_input": True}, "param::w": {"input_name": "w", "is_input": False}}
    assert visual.graph_inputs({"tensors": held}) == {"x": held["input::x"]}


def test_a_short_video_is_read_at_the_least_frames_and_one_with_too_few_is_refused():
    facts = {"frame_sampling": "fps_arange", "fps": 1.0, "min_frames": 4, "max_frames": 64, "temporal_patch_size": 2}
    assert video_frames.sampled_frames(video_frames.VideoFacts(40, 20.0, 2.0), facts) == [0, 10, 20, 30]
    with pytest.raises(RuntimeError, match="takes 0 frames of this video, which gives 1 to 1"):
        video_frames.sampled_frames(video_frames.VideoFacts(1, 20.0, 0.05), facts)
