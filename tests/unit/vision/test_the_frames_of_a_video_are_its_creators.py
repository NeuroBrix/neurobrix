"""The frames a model reads of a video, their instants and their pixels are its creator's (core/module/vision/
video_frames.py, visual.py).

The indices are those of the creators' own code for the same files: transformers' `Glm4vVideoProcessor.sample_frames`,
`Qwen3VLVideoProcessor.sample_frames` and `Gemma4VideoProcessor`, Ming-Lite-Omni 1.5's `get_frames` and
`sample_frames`; those of qwen-omni-utils and MiniCPM-o 4.5 are written out from their formulas. No card, no model."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import video_frames as brick
from neurobrix.core.module.vision import visual
from neurobrix.core.module.vision.visual_facts import visual_facts
from tests.unit.vlm_container import front_end

FILES = [(300, 30.0), (45, 29.97), (33, 1.0), (20000, 30.0)]


#: (frames of the file, frames asked, a place where float32 and float64 steps are cut apart, the frame torch gives:
#: float64 alone gives the one before)
STEPPED = [(60, 22, 11, 30), (60, 44, 11, 15), (240, 22, 11, 120), (75, 6, 3, 37)]


def _facts(root, creator, **video):
    front_end(root, creator, video=video)
    return visual_facts(root, "video")


def _told(taken):
    return taken if len(taken) < 9 else (len(taken), taken[:5], taken[-3:], sum(taken))


TAKEN = {
    "glm": [(20, [0, 15, 30, 45, 60], [255, 270, 285], 2850), [0, 15, 30, 30], (34, [0, 1, 2, 3, 4], [31, 32, 32], 560),
            (600, [0, 34, 67, 101, 134], [19934, 19967, 19999], 6000298)],
    "qwen3_vl": [(20, [0, 16, 31, 47, 63], [268, 283, 299], 2990), [0, 15, 29, 44], (33, [0, 1, 2, 3, 4], [30, 31, 32], 528),
                 (768, [0, 26, 52, 78, 104], [19947, 19973, 19999], 7679616)],
    "gemma": [(32, [0, 9, 18, 28, 37], [271, 281, 290], 4636), (32, [0, 1, 2, 4, 5], [40, 42, 43], 682),
              (32, [0, 1, 2, 3, 4], [29, 30, 31], 496), (32, [0, 625, 1250, 1875, 2500], [18125, 18750, 19375], 310000)],
    "ming": [(20, [7, 22, 37, 52, 67], [262, 277, 292], 2990), (44, [0, 1, 2, 3, 4], [41, 42, 43], 946),
             (32, [0, 1, 2, 3, 4], [29, 30, 31], 496), (128, [77, 233, 389, 546, 702], [19608, 19764, 19921], 1279840)],
}


@pytest.mark.parametrize("creator,file,taken", [(c, f, t) for c, held in TAKEN.items() for f, t in zip(FILES, held)])
def test_the_frames_taken_are_the_creators(creator, file, taken, tmp_path):
    count, rate = file
    assert _told(brick.sampled_frames(brick.VideoFacts(count, rate, count / rate), _facts(tmp_path, creator))) == taken


def test_a_long_video_of_few_frames_is_read_whole(tmp_path):
    """Over the longest duration, a file with fewer frames than would be taken gives them all, an odd last one twice."""
    taken = brick.sampled_frames(brick.VideoFacts(301, 0.5, 602.0), _facts(tmp_path, "glm"))
    assert taken == [*range(301), 300]


def test_a_long_video_with_exactly_the_frames_it_gives_loses_none(tmp_path):
    """600 instants spread over 600 frames would step over one."""
    assert brick.sampled_frames(brick.VideoFacts(600, 1.0, 600.0), _facts(tmp_path, "glm")) == list(range(600))


def test_a_video_too_short_for_one_frame_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="takes no frame of this video"):
        brick.sampled_frames(brick.VideoFacts(9, 30.0, 0.3), _facts(tmp_path, "glm"))


def test_a_file_that_states_no_length_is_counted_in_frames(tmp_path):
    facts = _facts(tmp_path, "glm")
    assert _told(brick.sampled_frames(brick.VideoFacts(301, 30.0, None), facts))[0] == 22       # round(300 / 30) + 1 s
    assert len(brick.sampled_frames(brick.VideoFacts(301, 30.0, 10.0), facts)) == 20


@pytest.mark.parametrize("count,rate,want", [(300, 30.0, (20, 0, 299)), (45, 29.97, (4, 0, 44)), (20000, 30.0, (768, 0, 19999))])
def test_a_floor_of_whole_groups_spread_to_both_ends(count, rate, want, tmp_path):
    taken = brick.sampled_frames(brick.VideoFacts(count, rate, None), _facts(tmp_path, "qwen3_omni"))
    assert (len(taken), taken[0], taken[-1]) == want
    assert taken == np.linspace(0, count - 1, len(taken), dtype=np.float32).round().astype(int).tolist()


@pytest.mark.parametrize("count,rate,want", [(100, 25.0, [0, 25, 50, 75]), (110, 25.0, [0, 25, 50, 75, 100])])
def test_one_frame_a_second(count, rate, want, tmp_path):
    assert brick.sampled_frames(brick.VideoFacts(count, rate, None), _facts(tmp_path, "minicpm")) == want


def test_one_frame_a_second_is_thinned_evenly_over_its_bound(tmp_path):
    taken = brick.sampled_frames(brick.VideoFacts(3000, 30.0, None), _facts(tmp_path, "minicpm"))
    tenths = [min(int(round(0.1 * i, 1) * 30.0), 2999) for i in range(1000)]
    assert len(taken) == 64 and taken == [tenths[int(i)] for i in np.linspace(0, 999, 64)]


def test_frames_a_step_apart_are_counted_as_the_creator_counts_them(tmp_path):
    facts = _facts(tmp_path, "qwen3_vl", frame_sampling="fps_arange")
    assert brick.sampled_frames(brick.VideoFacts(75, 25.0, None), facts) == [0, 12, 25, 37, 50, 62]


@pytest.mark.parametrize("count,taken,at,frame", STEPPED)
def test_a_step_is_counted_in_float64_and_cut_in_float32(count, taken, at, frame):
    """`torch.arange(0, count, count / taken).int()`, as both creators write it."""
    held = brick.SAMPLINGS["uniform_count"](brick.VideoFacts(count, 1.0, None), {"num_frames": taken}, 1)
    assert len(held) == taken and held[at] == frame


@pytest.mark.parametrize("creator,file", [("gemma", (31, 30.0)), ("ming", (3, 30.0)), ("qwen3_omni", (1, 30.0))])
def test_a_video_too_short_for_its_creator_is_refused(creator, file, tmp_path):
    with pytest.raises(RuntimeError, match="its creator refuses it too"):
        brick.sampled_frames(brick.VideoFacts(*file, None), _facts(tmp_path, creator))


@pytest.mark.parametrize("creator,taken,want", [
    ("glm", [0, 15, 30, 45], [0.0, 1.0]), ("qwen3_vl", [0, 15, 30, 45], [0.25, 1.25]), ("qwen3_vl", [0, 15, 30], [0.25, 1.0]),
    ("gemma", [0, 45], [0.0, 1.5]), ("minicpm", [0, 30], [None, None]), ("qwen3_omni", [0, 15, 30, 45], [None, None])])
def test_the_instant_of_a_group_is_its_first_frames_or_its_middle(creator, taken, want, tmp_path):
    assert brick.group_seconds(taken, brick.VideoFacts(60, 30.0, None), _facts(tmp_path, creator)) == want


# -- a file --------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """Ten seconds at 8 frames a second, 96 x 64; frame i is one grey, 3 * i."""
    writer = pytest.importorskip("imageio_ffmpeg").write_frames(
        str(path := tmp_path_factory.mktemp("film") / "film.mkv"), (96, 64), fps=8, codec="ffv1", pix_fmt_out="bgr0", macro_block_size=1)
    writer.send(None)
    for i in range(80):
        writer.send(np.full((64, 96, 3), 3 * i, np.uint8))
    writer.close()
    return str(path)


def test_a_file_says_its_frames_its_rate_and_its_length(film):
    count, rate, duration = brick.video_facts_of(film)
    assert (count, rate) == (80, 8.0) and duration == pytest.approx(10.0, abs=0.2)


def test_the_frames_asked_for_are_given_in_order_with_their_repeats(film):
    assert [int(frame[0, 0, 0]) for frame in brick.read_frames(film, [0, 7, 7, 40])] == [0, 21, 21, 120]


def test_a_frame_the_file_does_not_hold_is_refused(film):
    with pytest.raises(RuntimeError, match=r"ends before its frames \[80\]"):
        brick.read_frames(film, [2, 80])


def test_a_file_that_is_no_video_is_refused(tmp_path):
    (tmp_path / "film.mkv").write_text("text")
    with pytest.raises(RuntimeError, match="could not decode video"):
        brick.video_facts_of(str(tmp_path / "film.mkv"))


@pytest.mark.parametrize("count,fps", [(0, 8.0), (9, 0.0), (9, None)])
def test_a_file_with_no_frame_or_no_rate_is_refused(count, fps, monkeypatch):
    def frames(_path, output_params=None):
        yield {"size": (4, 4), "fps": fps, "duration": 1.0}
    monkeypatch.setattr(brick, "ffmpeg_library", lambda: SimpleNamespace(
        count_frames_and_secs=lambda _path: (count, 1.0), read_frames=frames))
    with pytest.raises(RuntimeError, match=f"holds {count} frames at {fps or 0.0} per second"):
        brick.video_facts_of("film.mkv")


@pytest.fixture(scope="module")
def shown(tmp_path_factory):
    """(the four colours in the corners of a 128 x 64 frame, four of them; {what a file asks: the file}), the pictures stored
    alike in each: turned by its display matrix, by a mirror beside it, by a `rotate` label."""
    import subprocess
    tool, root = [brick.ffmpeg_library().get_ffmpeg_exe(), "-y", "-v", "error"], tmp_path_factory.mktemp("shown")
    frame = np.zeros((64, 128, 3), np.uint8)
    frame[:32, :64], frame[:32, 64:], frame[32:, :64] = (250, 0, 0), (0, 240, 0), (0, 0, 230)
    subprocess.run([*tool, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "128x64", "-r", "2", "-i", "-", "-c:v", "libx264rgb", "-qp", "0",
                    str(root / "0.mp4")], input=frame.tobytes() * 4, check=True)
    files = {"0": str(root / "0.mp4")}
    for name, asks, says, kind in [*((str(a), ["-display_rotation", str(a)], [], "mp4") for a in (90, 180, 270)),
                                   ("mirror 90", ["-display_rotation", "90", "-display_hflip"], [], "mp4"),
                                   ("label 90", [], ["-metadata:s:v", "rotate=90"], "mkv")]:
        files[name] = str(root / f"{name}.{kind}")
        subprocess.run([*tool, *asks, "-i", files["0"], "-c", "copy", *says, files[name]], check=True)
    return frame, files


#: what a file asks -> the quarter turns, counter-clockwise, decord 0.6.0 gives its frames
TURNS = [("0", 0), ("90", 1), ("180", 2), ("270", 3), ("mirror 90", 1), ("label 90", 3)]


@pytest.mark.parametrize("asks,turns", TURNS)
@pytest.mark.parametrize("turned", [True, False])
def test_a_film_is_turned_where_its_creator_s_reader_turns_it(asks, turns, turned, shown, tmp_path, monkeypatch):
    """Turned as the file asks, the mirror left out, before any size is computed; else its frames are taken as stored."""
    frame, files = shown
    read, own = [], visual._PREPARED["native_patch_grid_video"]
    monkeypatch.setitem(visual._PREPARED, "native_patch_grid_video", lambda sense, frames, *a: read.extend(frames) or own(sense, frames, *a))
    front_end(tmp_path, "qwen3_vl", video={"exif_transpose": turned})
    seen = visual.read_visual(tmp_path, "video", files[asks])
    want = np.rot90(frame, turns if turned else 0)
    assert len(read) == 4 and all(np.array_equal(np.asarray(one), want) for one in read)
    _t, high, wide = seen.passes[0].places[0].tolist()
    assert (high > wide) == (want.shape[0] > want.shape[1])


def test_the_stream_that_is_a_video_says_its_angle(monkeypatch):
    """The words of ffmpeg 7 and of ffmpeg 9; an angle written for another stream is not the video's."""
    told = []
    monkeypatch.setattr(brick, "ffmpeg_library", lambda: SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg"))
    monkeypatch.setattr(brick.subprocess, "run", lambda *a, **k: SimpleNamespace(stderr=told[0].encode()))
    film, sound = "  Stream #0:0: Video: h264\n    Side data:\n      displaymatrix: rotation of -90.00 degrees\n", "  Stream #0:1: Audio: aac\n    Metadata:\n      rotate          : 180\n"
    for told[:], turns in (([film + sound], 3), ([film.replace("displaymatrix", "Display Matrix")], 3), ([sound + film], 3), (["  Stream #0:0: Video: h264\n" + sound], 0)):
        assert brick.quarter_turns("film.mp4") == turns
    told[:] = [sound]
    with pytest.raises(RuntimeError, match="holds no video"):
        brick.quarter_turns("film.mp4")


def _level(value, creator):
    mean, std = {"glm": (0.48145466, 0.26862954), "ming": (0.48145466, 0.26862954), "gemma": (0.0, 1.0)}.get(creator, (0.5, 0.5))
    return pytest.approx((3 * value / 255 - mean) / std, abs=1e-5)


@pytest.mark.parametrize("creator,frames,grid,runs,cells", [
    ("glm", 20, (10, 4, 6), (6,), (1, 2, 3)), ("qwen3_vl", 20, (10, 4, 6), (6,), (1, 2, 3)),
    ("qwen3_omni", 20, (10, 20, 28), (1400,), (10, 10, 14)), ("ming", 20, (10, 20, 28), (1400,), (10, 10, 14))])
def test_the_frames_of_a_grid_go_in_groups(creator, frames, grid, runs, cells, film, tmp_path):
    """One pass over the whole film; a run of places a group, or one for the film; the second frame of a group stands in
    the second half of each plane of a patch."""
    front_end(tmp_path, creator)
    seen = visual.read_visual(tmp_path, "video", film)
    (one,), t = seen.passes, grid[0]
    assert one.places.tolist() == [list(grid)] and len(seen.groups) == (1 if cells[0] == t else t)
    assert all(group.runs == runs and group.cells == cells for group in seen.groups)
    file = brick.video_facts_of(film)
    taken = brick.sampled_frames(file, seen.facts)
    assert len(taken) == frames
    assert [group.seconds for group in seen.groups] == (brick.group_seconds(taken, file, seen.facts) if t > cells[0] else [None])
    per = grid[1] * grid[2]
    for g in (0, t - 1):
        planes = one.pixels[g * per].reshape(3, 2, -1)
        assert planes[0, 0, 0] == _level(taken[2 * g], creator) and planes[0, 1, 0] == _level(taken[2 * g + 1], creator)


@pytest.mark.parametrize("creator,count,places", [("gemma", 32, 60), ("minicpm", 10, 64)])
def test_the_frames_of_a_film_read_one_by_one_are_a_pass_each(creator, count, places, film, tmp_path):
    front_end(tmp_path, creator)
    seen = visual.read_visual(tmp_path, "video", film)
    assert len(seen.passes) == len(seen.groups) == count and {group.runs for group in seen.groups} == {(places,)}
    taken = brick.sampled_frames(brick.video_facts_of(film), seen.facts)
    assert [one.pixels[0, 0, 0] for one in seen.passes] == [_level(i, creator) for i in taken]


@pytest.mark.parametrize("creator,frames", [("glm", 10), ("qwen3_vl", 10), ("qwen3_omni", 10), ("ming", 10)])
def test_the_rate_a_request_names_replaces_the_creators(creator, frames, film, tmp_path):
    front_end(tmp_path, creator)
    seen = visual.read_visual(tmp_path, "video", film, {"fps": 1.0})
    assert int(seen.passes[0].places[0, 0]) * 2 == frames


@pytest.mark.parametrize("creator", ["gemma", "minicpm"])
def test_a_rate_no_creator_reads_is_refused(creator, film, tmp_path):
    front_end(tmp_path, creator)
    with pytest.raises(RuntimeError, match="--fps 1.0 has no use"):
        visual.read_visual(tmp_path, "video", film, {"fps": 1.0})


@pytest.mark.parametrize("fps", [0, -1.0])
def test_a_rate_that_is_none_is_refused(fps, film, tmp_path):
    front_end(tmp_path, "glm")
    with pytest.raises(RuntimeError, match="--fps .* reads nothing"):
        visual.read_visual(tmp_path, "video", film, {"fps": fps})


def test_the_budget_of_a_film_is_shared_between_its_frames():
    """The first of two resizes: the total over the frames, twice, kept within the most and 1.05 times the least."""
    first = {"factor": 28, "min_pixels": 100352, "max_pixels": 602112, "total_pixels": 7225344}
    assert visual._pre_resized_size(720, 1280, first, "video", 20) == (560, 1008)              # the most
    assert visual._pre_resized_size(720, 1280, first, "video", 32) == (504, 896)              # 7225344 / 32 * 2 = 451584
    assert visual._pre_resized_size(720, 1280, first, "video", 1000) == (224, 420)            # 1.05 * 100352


# -- the facts -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("creator,key", [
    *(("glm", k) for k in ("frame_sampling", "fps", "max_duration", "frame_layout", "frame_separator", "frame_time",
                           "placeholder", "min_pixels", "pre_resize", "exif_transpose")),
    *(("qwen3_vl", k) for k in ("min_frames", "max_frames")), ("gemma", "num_frames"), ("minicpm", "max_frames")])
def test_a_setting_of_a_video_is_never_the_images(creator, key, tmp_path):
    with pytest.raises(ContractRefusal, match=f"video has no '{key}'"):
        _facts(tmp_path, creator, **{key: ...})


@pytest.mark.parametrize("creator,video,named", [
    ("glm", {"frame_sampling": "all"}, "frame_sampling"), ("glm", {"fps": 0}, "fps"), ("glm", {"placeholder": "frame"}, "placeholder"),
    ("glm", {"frame_layout": "{whole_seconds}"}, "frame_layout"), ("glm", {"frame_layout": "{frame}{frame}"}, "frame_layout"),
    ("glm", {"frame_time": "last"}, "frame_time"), ("glm", {"type": "native_patch_grid"}, "type"),
    ("ming", {"pre_resize": {"factor": 28, "min_pixels": 1, "max_pixels": 9, "resample": 3}}, "total_pixels")])
def test_a_setting_of_a_video_this_engine_does_not_do_is_refused(creator, video, named, tmp_path):
    with pytest.raises(ContractRefusal, match=f"'{named}'"):
        _facts(tmp_path, creator, **video)


@pytest.mark.parametrize("creator", ["devstral", "janus"])
def test_a_creator_who_takes_no_video_says_so(creator, tmp_path):
    front_end(tmp_path, creator)
    with pytest.raises(ContractRefusal, match="takes no video"):
        visual_facts(tmp_path, "video")
