"""A video model told a part of a video given with the request (contract 2.2 `config.clip_latent_conditioning`,
amendment 51): its first frames or its last ones, a length its creator offers, fitted as its creator fits a video, and
an image given by a video (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/inference.py:233-277`,
`opensora/datasets/video_transforms.py:107-124,181-194`). A model told two images in one clip has each at its frame.

What would turn a cell red: a frame taken from the other end, a place or a length the creator has not, a video asked for
too short to hold the part, the fit of a picture used for a video, an option read by a model told no video."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import image_dsp, video_frames
from neurobrix.core.module.vision.input_processor import conditioning_image_size, prepare_image_inputs
from neurobrix.core.runtime import capabilities
from neurobrix.core.runtime.request_options import installed_model, settle
from neurobrix.core.runtime.resolution import i2v_spec

SPEC = {"style": "opensora_mask_video", "condition_component": "vae_encoder", "channel_dim": 1, "cond_frame_indices": [0, -1],
        "mask_channels": 1, "image_required": False, "restore_latents": True}
FIT = {"exif_transpose": False, "crop": "fill_center", "crop_start": "floor", "resample": "linear", "antialias": False,
       "align_corners": False}
CLIP = {"places": [0, -1], "frames": [5, 9], "latent_frames": [2, 3], "restore_latents": False,
        "image_guidance_schedule": "opensora_oscillation_10", "fit": FIT}
PICTURE = {"exif_transpose": False, "crop": "fill_center", "resample": "bicubic"}
FIXED = {"size_policy": "fixed", "height": 16, "width": 24, "num_frames": 17}


def _container(root, *, clip=CLIP, spec=SPEC, defaults=FIXED, fit=PICTURE, pad=False):
    config = {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff", "i2v_latent_conditioning": spec, "image_guidance_schedule": "opensora_oscillation_10_ramp",
              **({} if clip is None else {"clip_latent_conditioning": clip})}
    topology = {"flow": {"type": "iterative_process", "pad_image_to_num_frames": pad, "loop": {"components": ["transformer"]}},
                "components": {"vae_encoder": {"condition_image_fit": fit}, "vae": {}, "transformer": {}}}
    vae = {"temporal_compression_ratio": 4}
    for name, member in (("manifest.json", {"family": "video", "model_name": "some-video"}), ("topology.json", topology),
                         ("runtime/defaults.json", defaults), ("components/transformer/profile.json", {"config": config}),
                         ("components/vae/profile.json", {"config": vae}), ("components/vae_encoder/profile.json", {"config": vae})):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(member), encoding="utf-8")
    return root, topology


def _told(root, topology, at=None, frames=None, num_frames=None):
    return i2v_spec.told_clip(root, topology, "some-video", at, frames, num_frames)


@pytest.fixture
def video(tmp_path, monkeypatch):
    """A file no picture reader opens, and the 12 frames of 20 x 30 it decodes to."""
    frames = np.random.default_rng(3).integers(0, 256, (12, 20, 30, 3), dtype=np.uint8)

    def read(path, input_params=None, output_params=None):
        yield {"size": (30, 20), "fps": 8.0}
        yield from (frame.tobytes() for frame in frames)
    monkeypatch.setattr(video_frames, "ffmpeg_library", lambda: SimpleNamespace(
        count_frames_and_secs=lambda path: (len(frames), 1.5), read_frames=read))
    path = tmp_path / "given.mp4"
    path.write_bytes(b"\0\0\0 ftypisom, a video")
    return str(path), frames


def _creators(frames, h, w):
    """The creator's own steps on `frames` [T, H, W, 3] uint8, in torch: [1, 3, T, h, w]."""
    torch = pytest.importorskip("torch")
    clip = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float() / 255.0
    rh, rw = h / clip.shape[-2], w / clip.shape[-1]
    if rh > rw:
        sh, sw = h, round(clip.shape[-1] * rh)
        i, j = 0, int(round(sw - w) / 2.0)
    else:
        sh, sw = round(clip.shape[-2] * rw), w
        i, j = int(round(sh - h) / 2.0), 0
    clip = torch.nn.functional.interpolate(clip, size=(sh, sw), mode="bilinear", align_corners=False)
    return ((clip[..., i:i + h, j:j + w] - 0.5) / 0.5).permute(1, 0, 2, 3)[None].numpy()


@pytest.mark.parametrize("h,w", [(16, 24), (16, 16), (8, 25), (33, 24), (20, 30), (41, 90), (20, 27), (17, 30)])
@pytest.mark.parametrize("place", [0, -1])
def test_the_frames_are_the_creator_s(video, place, h, w):
    path, frames = video
    taken = frames[:5] if place == 0 else frames[-5:]
    clip = image_dsp.told_frames_np(path, place, 5, h, w, FIT)
    assert clip.dtype == np.float32 and clip.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(clip, _creators(taken, h, w), rtol=0, atol=4e-6)


def test_a_video_too_short_and_another_fit_are_refused(video):
    path, _ = video
    assert image_dsp.told_frames_np(path, -1, 12, 16, 24, FIT).shape == (1, 3, 12, 16, 24)
    with pytest.raises(RuntimeError, match="has 12 frames and 13 are read of it"):
        image_dsp.told_frames_np(path, 0, 13, 16, 24, FIT)
    with pytest.raises(RuntimeError, match="clip_latent_conditioning.fit"):
        image_dsp.told_frames_np(path, 0, 5, 16, 24, {**FIT, "antialias": True})


def test_the_part_told_is_the_request_s_choice_among_the_creator_s(tmp_path):
    held = _container(tmp_path)
    assert _told(*held) == ("global.image", 0, 5, 2, FIT)
    assert _told(*held, "end") == ("global.last_image", -1, 5, 2, FIT)
    assert _told(*held, "start", 9) == ("global.image", 0, 9, 3, FIT)
    assert _told(*_container(tmp_path / "tail", clip={**CLIP, "places": [-1]})) [:2] == ("global.last_image", -1)
    with pytest.raises(RuntimeError, match="--video-at start: some-video is told a video at its end"):
        _told(*_container(tmp_path / "tail", clip={**CLIP, "places": [-1]}), "start")
    with pytest.raises(RuntimeError, match="--video-frames 7: some-video is told 5 or 9 frames"):
        _told(*held, None, 7)
    assert _told(*_container(tmp_path / "none", clip=None), "end", 7, 1) is None


def test_a_video_asked_for_holds_the_part_it_is_told(tmp_path):
    held = _container(tmp_path)
    for frames, least in ((5, 5), (9, 9)):
        assert _told(*held, None, frames, least).frames == frames
        with pytest.raises(RuntimeError, match=rf"{frames} frames of the given video fill .* at least --num-frames {least}\."):
            _told(*held, None, frames, least - 1)
    with pytest.raises(RuntimeError, match="fill 3 latent frames and a video of 5 frames has 2: ask for"):
        _told(*held, None, 9, 5)
    with pytest.raises(RuntimeError, match="and a video of 8 frames has 2: ask for"):
        _told(*held, None, 9, 8)
    root, topology = held
    (root / "components/vae/profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    (root / "components/vae_encoder/profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert _told(root, topology, None, 9, 1).frames == 9                           # no ratio of times: nothing to count by


def test_the_part_is_told_by_the_denoiser_of_the_loop_that_declares_it(tmp_path):
    root, topology = _container(tmp_path)
    (root / "components/first").mkdir()
    (root / "components/first/profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    topology["flow"]["loop"]["components"] = ["first", "transformer"]
    assert _told(root, topology).frames == 5


@pytest.mark.parametrize("key", list(i2v_spec.CLIP_KINDS))
def test_each_fact_of_the_clip_is_the_container_s(tmp_path, key):
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        _told(*_container(tmp_path, clip={k: v for k, v in CLIP.items() if k != key}))


@pytest.mark.parametrize("changed,said", [({"latent_frames": [2]}, "each length fills its own count"),
                                          ({"frames": [], "latent_frames": []}, "each length fills its own count"),
                                          ({"places": []}, "each length fills its own count"),
                                          ({"image_guidance_schedule": "opensora_oscillation_10_ramp"}, "image_guidance_schedule")])
def test_facts_that_do_not_hold_together_are_refused(tmp_path, changed, said):
    with pytest.raises(ContractRefusal, match=said):
        _told(*_container(tmp_path, clip={**CLIP, **changed}))


@pytest.mark.parametrize("asked,variable,count", [({}, "global.image", 5), ({"video_at": "end", "video_frames": 9}, "global.last_image", 9)])
def test_the_part_enters_by_the_variable_of_its_place(tmp_path, video, asked, variable, count):
    (root, topology), (path, frames) = _container(tmp_path / "c"), video
    inputs = prepare_image_inputs(topology, "some-video", None, root, num_frames=17, video_path=path, **asked)
    assert set(inputs) == {variable, "global.height", "global.width"}
    assert (inputs["global.height"], inputs["global.width"]) == (16, 24)
    taken = frames[:count] if variable == "global.image" else frames[-count:]
    np.testing.assert_allclose(inputs[variable], _creators(taken, 16, 24), rtol=0, atol=4e-6)


def test_the_preparation_refuses_a_part_the_video_asked_for_cannot_hold(tmp_path, video):
    root, topology = _container(tmp_path / "c")
    with pytest.raises(RuntimeError, match="at least --num-frames 5"):
        prepare_image_inputs(topology, "some-video", None, root, num_frames=4, video_path=video[0])


@pytest.mark.parametrize("other", [{"image_path": "a.png"}, {"image_path": None, "last_image_path": "b.png"}])
def test_a_video_and_an_image_are_not_given_together(tmp_path, video, other):
    root, topology = _container(tmp_path / "c")
    with pytest.raises(RuntimeError, match="--video and --input-image or --last-image"):
        prepare_image_inputs(topology, "some-video", cache_path=root, num_frames=17, video_path=video[0], **other)


def test_an_image_given_by_a_video_is_its_first_or_its_last_frame(tmp_path, video):
    (root, topology), (path, frames) = _container(tmp_path / "c"), video
    inputs = prepare_image_inputs(topology, "some-video", path, root, num_frames=17, last_image_path=path)
    np.testing.assert_allclose(inputs["global.image"], _creators(frames[:1], 16, 24), rtol=0, atol=4e-6)
    np.testing.assert_allclose(inputs["global.last_image"], _creators(frames[-1:], 16, 24), rtol=0, atol=4e-6)
    from PIL import UnidentifiedImageError
    root, topology = _container(tmp_path / "untold", clip=None)
    with pytest.raises(UnidentifiedImageError):                                    # its creator opens a picture
        prepare_image_inputs(topology, "some-video", path, root, num_frames=17)


def test_a_model_told_a_video_is_given_a_picture_too(tmp_path):
    root, topology = _container(tmp_path / "c")
    inputs = prepare_image_inputs(topology, "some-video", _picture(tmp_path / "a.png", 255), root, num_frames=17)
    np.testing.assert_array_equal(inputs["global.image"], np.ones((1, 3, 1, 16, 24), np.float32))


def test_the_size_of_a_video_answers_for_a_size_taken_from_the_image(tmp_path, video):
    root, _ = _container(tmp_path / "c", defaults={"size_policy": "from_image", "max_area": 600, "size_multiple": 2})
    assert conditioning_image_size(root, video[0], None, None) == (20, 30)


def test_a_video_stored_on_its_side_is_read_as_it_is_stored(tmp_path):
    """The creator's reader gives the frames as decoded; a file may ask to be shown turned (its pixels: a red left half)."""
    import subprocess

    import imageio_ffmpeg
    plain, turned = tmp_path / "plain.mp4", tmp_path / "turned.mp4"
    tool = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    subprocess.run([*tool, "-f", "lavfi", "-i", "color=black:s=64x32:r=8:d=1,drawbox=0:0:32:32:red:fill", str(plain)], check=True)
    subprocess.run([*tool, "-display_rotation", "90", "-i", str(plain), "-c", "copy", str(turned)], check=True)
    assert video_frames.video_size(str(turned), turned=True) == (64, 32)
    assert video_frames.video_size(str(turned), turned=False) == (32, 64)
    assert video_frames.read_frames(str(turned), [0])[0].shape[:2] == (64, 32)
    clip = image_dsp.told_frames_np(str(turned), 0, 2, 32, 64, FIT)
    assert clip[0, 0, :, :, :24].min() > 0.8 and clip[0, 0, :, :, 40:].max() < -0.8
    size = {"size_policy": "from_image", "max_area": 2048, "size_multiple": 2}
    assert conditioning_image_size(_container(tmp_path / "told", defaults=size)[0], str(turned), None, None) == (32, 64)
    assert conditioning_image_size(_container(tmp_path / "whole", defaults=size, clip=None)[0], str(turned), None, None) == (64, 32)
    upright = {**CLIP, "fit": {**FIT, "exif_transpose": True}}
    assert conditioning_image_size(_container(tmp_path / "up", defaults=size, clip=upright)[0], str(turned), None, None) == (64, 32)


def test_a_file_that_is_no_video_is_refused_and_the_reader_is_closed(tmp_path, monkeypatch):
    closed = []

    def reader(first):
        def read(path, wanted=None, turned=True):
            try:
                yield first()
                yield 0, None
            finally:
                closed.append(path)
        return read

    def broken():
        raise ValueError("no stream")
    monkeypatch.setattr(video_frames, "decode_frames", reader(broken))
    with pytest.raises(RuntimeError, match="could not decode video 'a.mp4' \\(no stream\\)"):
        video_frames.video_size("a.mp4", turned=True)
    kept = reader(lambda: {"size": (30, 20)})("b.mp4")
    monkeypatch.setattr(video_frames, "decode_frames", lambda path, turned: kept)
    assert video_frames.video_size("b.mp4", turned=True) == (20, 30) and closed == ["a.mp4", "b.mp4"]
    assert video_frames.is_a_video(_picture(tmp_path / "a.png", 0)) is False


def test_a_model_told_no_part_starts_from_the_whole_video(tmp_path, video):
    root, topology = _container(tmp_path / "c", clip=None, fit={**PICTURE, "crop": "none"})
    inputs = prepare_image_inputs(topology, "some-video", None, root, num_frames=4, video_path=video[0])
    assert set(inputs) == {"global.image", "global.height", "global.width"} and inputs["global.image"].shape == (1, 3, 4, 16, 24)


def _picture(path, value):
    from PIL import Image
    Image.new("RGB", (24, 16), (value,) * 3).save(path)
    return str(path)


def test_a_padded_clip_of_two_frames_is_one_clip_and_of_one_a_picture(tmp_path):
    root, topology = _container(tmp_path / "c", clip=None, pad=True, fit={**PICTURE, "crop": "none"})
    first, end = _picture(tmp_path / "a.png", 255), _picture(tmp_path / "b.png", 0)
    two = prepare_image_inputs(topology, "some-video", first, root, num_frames=2, last_image_path=end)
    assert two["global.image"][0, 0, :, 0, 0].tolist() == [1, -1] and two[i2v_spec.GIVEN_PLACES] == (0, -1)
    one = prepare_image_inputs(topology, "some-video", first, root, num_frames=1)
    assert one["global.image"].shape == (1, 3, 1, 16, 24) and i2v_spec.GIVEN_PLACES not in one


@pytest.mark.parametrize("last", [False, True])
def test_the_images_of_a_padded_clip_stand_each_at_its_frame(tmp_path, last):
    """rhymes-ai/Allegro@f395a54b `pipeline_allegro_ti2v.py:894-916`: one clip of the video's frames, encoded once."""
    root, topology = _container(tmp_path / "c", clip=None, pad=True, fit={**PICTURE, "crop": "none"})
    first, end = _picture(tmp_path / "a.png", 255), _picture(tmp_path / "b.png", 0)
    inputs = prepare_image_inputs(topology, "some-video", first, root, num_frames=6, last_image_path=end if last else None)
    expected = np.zeros((1, 3, 6, 16, 24), np.float32)
    expected[:, :, 0] = 1
    if last:
        expected[:, :, -1] = -1
    np.testing.assert_array_equal(inputs["global.image"], expected)
    assert inputs[i2v_spec.GIVEN_PLACES] == ((0, -1) if last else (0,)) and "global.last_image" not in inputs


def test_the_options_of_a_video_are_read_by_a_model_told_one(tmp_path):
    asked = {"prompt": "waves", "video": "a.mp4", "video_at": "end", "video_frames": 9, "image_cfg": 2.0}

    def unread(name, request, **container):
        root, _ = _container(tmp_path / name, **container)
        return settle(installed_model(root, {"model_name": "some-video", "family": "video"}), request)
    told = unread("told", asked)
    assert told.mode == "v2v" and told.unread == ()
    assert unread("told", {**asked, "strength": 0.5}).unread == ("strength",)
    assert unread("told", {"prompt": "waves", "video_at": "end", "video_frames": 9}).unread == ("video_at", "video_frames")
    assert unread("told", {"prompt": "waves", "image_cfg": 2.0}).unread == ("image_cfg",)
    assert unread("apart", asked, clip=None).unread == ("video", "video_at", "video_frames", "image_cfg")
    assert unread("noised", asked, clip=None, spec={**SPEC, "style": "wan"}).unread == ("video_at", "video_frames", "image_cfg")


@pytest.mark.parametrize("clip,supported", [(CLIP, True), (None, False)])
def test_a_model_told_a_video_says_so(tmp_path, clip, supported):
    root, topology = _container(tmp_path, clip=clip)
    assert capabilities._supports_v2v("video", topology, True, root) is supported


def test_a_request_is_planned_with_the_frames_it_tells(tmp_path):
    root, topology = _container(tmp_path)

    def told(**asked):
        return i2v_spec.frames_told_of(SimpleNamespace(**asked), root, topology, "some-video", 17)
    assert told(video="a.mp4") == 5 and told(video="a.mp4", video_at="end", video_frames=9) == 9
    assert told() is None and told(video=None, video_frames=9) is None
    root, topology = _container(tmp_path / "none", clip=None)
    assert told(video="a.mp4") is None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_every_door_plans_the_part_told(tmp_path, monkeypatch, branch):
    """The command line's plan, `neurobrix plan` and a served request size the encoder at the frames told."""
    if branch == "pytorch":
        pytest.importorskip("torch")
    import importlib
    from neurobrix import branch_door
    from neurobrix.cli.commands import plan, run
    from neurobrix.serving import request_plan
    root, topology = _container(tmp_path, defaults={**FIXED, "guidance_scale": 7.5, "num_inference_steps": 4, "fps": 8})
    monkeypatch.setattr(branch_door, "names", lambda name, sub, *names, **kw: tuple(
        getattr(importlib.import_module(f"neurobrix.{branch}.{name}" + (f".{sub}" if sub else "")), one) for one in names))
    planned = importlib.import_module(f"neurobrix.{branch}.prism").InputConfig(height=16, width=24, num_frames=17, batch_size=2,
                                                                              guidance_passes=2)
    monkeypatch.setattr(run, "_request_image_hw", lambda args, cache_path: (16, 24))

    def served(**params):
        return request_plan.input_config_of(params, planned, json.loads((root / "runtime/defaults.json").read_text()), topology,
                                            root, False)
    assert served() is None
    asked = served(video_path="a.mp4", video_at="end", video_frames=9)
    assert (asked.told_frames, asked.batch_size, asked.guidance_passes) == (9, 3, 3)
    given = SimpleNamespace(video="a.mp4", video_at="end", video_frames=9)
    request = plan._build_plan_args(plan._overrides_from_args(given))
    assert (request.video, request.video_at, request.video_frames) == ("a.mp4", "end", 9)
    loop_state = importlib.import_module(f"neurobrix.{branch}.prism.loop_state")
    monkeypatch.setattr(loop_state, "refuse_a_state_the_loop_cannot_keep", lambda *a: None)
    config = run.request_input_config(request, {"family": "video", "model_name": "some-video"}, "video", root)
    assert (config.told_frames, config.batch_size) == (9, 3)


def test_a_served_request_is_sized_with_every_scale_and_with_its_mask():
    from neurobrix.serving import request_plan
    asked = request_plan.request_of({"cfg": 5.0, "cfg_2": 1.0, "video_path": "a.mp4", "mask_path": "m.png"})
    assert (asked.guidance_scale, asked.cfg_2, asked.video, asked.mask_image) == (5.0, 1.0, "a.mp4", "m.png")


@pytest.mark.parametrize("fit", [{"exif_transpose": up, "crop": "none", "resample": "linear", "antialias": True, "align_corners": corners}
                                 for up in (True, False) for corners in (True, False)]
                         + [{"exif_transpose": True, "crop": crop, "resample": pil} for crop in ("none", "center", "fill_center")
                            for pil in ("lanczos", "bicubic")] + [{"exif_transpose": False, "crop": "none", "resample": "nearest"}])
def test_each_fit_a_creator_makes_is_accepted_and_another_is_refused(tmp_path, fit):
    path = _picture(tmp_path / "a.png", 255)
    for keep in (True, False):
        np.testing.assert_allclose(image_dsp.picture_np(path, 8, 8, fit, keep_size=keep), 1.0, atol=1e-6)
        with pytest.raises(RuntimeError, match="declares no .'crop'"):
            image_dsp.picture_np(path, 8, 8, {k: v for k, v in fit.items() if k != "crop"}, keep_size=keep)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_model_told_a_part_of_a_video_starts_from_the_noise_alone(tmp_path, branch):
    """The part is told beside the noise: no strength is asked for, and one said is not read."""
    pytest.importorskip("torch")                 # the host tensors of `denoising_loop` are made with it on both branches
    if branch == "pytorch":
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    else:
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler
    from tests.unit.flow.denoising_loop import FLOW, numbers, stepper, tensor
    for clip, noise_alone in ((CLIP, True), (None, False)):
        root, topology = _container(tmp_path / str(noise_alone), clip=clip, defaults={**FIXED, "strength": 0.5})
        held = {"global.mode": "v2v", "global.strength": 0.5, "vae_encoder.output_0": tensor(branch, np.full((1, 2, 2, 2, 2), 2., np.float32))}
        handler = object.__new__(Handler)
        handler.ctx = SimpleNamespace(
            modules={},
            variable_resolver=SimpleNamespace(resolved=held, set=held.__setitem__, get=lambda k, default=None: held.get(k, default)),
            pkg=SimpleNamespace(topology=topology, manifest={"model_name": "some-video"}, cache_path=root, defaults={**FIXED, "strength": 0.5}))
        driver = stepper(branch, {**FLOW, "shift": 1.0})
        driver.set_timesteps(8)
        if not noise_alone:         # this file's encoder states no scale of its latents: the noised start asks for it
            with pytest.raises(ContractRefusal):
                handler._maybe_condition_vae_latents(tensor(branch, np.full((1, 2, 2, 2, 2), -1., np.float32)), "global.img", driver, 8)
            continue
        state, steps = handler._maybe_condition_vae_latents(tensor(branch, np.full((1, 2, 5, 2, 2), -1., np.float32)), "global.img", driver, 8)
        assert (numbers(state) == -1).all() and steps == 8 and held["global.img"] is state


def test_a_video_of_variable_rate_gives_each_of_its_frames_once(tmp_path):
    """A phone's video: its last frames stay longer. Its creator reads the frames of the file; none is repeated to keep a rate."""
    import subprocess
    try:
        ffmpeg = video_frames.ffmpeg_library().get_ffmpeg_exe()
    except (ImportError, RuntimeError) as absent:
        pytest.skip(str(absent))
    raw = b"".join(np.full((32, 48, 3), 6 * n, np.uint8).tobytes() for n in range(40))
    path = str(tmp_path / "phone.mp4")
    subprocess.run([ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "48x32", "-r", "30", "-i", "-", "-vf",
                    "setpts='if(lt(N,20),N,20+(N-20)*3)/30/TB'", "-fps_mode", "vfr", "-c:v", "libx264", "-qp", "0", "-pix_fmt",
                    "yuv444p", path], input=raw, capture_output=True, check=True)
    assert video_frames.frame_count(path) == 40
    stream = video_frames.decode_frames(path)
    next(stream)
    assert [round(float(frame.mean()) / 6) for _, frame in stream] == list(range(40))
    last = image_dsp.told_frames_np(path, -1, 9, 32, 48, FIT)
    assert [round(float(last[0, :, n].mean() + 1) * 127.5 / 6) for n in range(9)] == list(range(31, 40))


def test_a_video_of_one_latent_frame_is_told_no_image(tmp_path):
    """Four frames or fewer are one latent frame, a picture: its creator tells it none, and the request says what is ignored."""
    root, _topology = _container(tmp_path)
    model = installed_model(root, {"family": "video", "model_name": "some-video"})
    given = {"prompt": "a wave", "input_image": "a.png", "last_image": "b.png", "image_cfg": 2.0}
    told = {"prompt": "a wave", "video": "a.mp4", "video_at": "end", "video_frames": 9}
    for asked in (given, told):
        for frames in (1, 4):
            assert set(settle(model, {**asked, "num_frames": frames}).unread) == set(asked) - {"prompt"}, (asked, frames)
        for frames in ({}, {"num_frames": 5}):
            assert settle(model, {**asked, **frames}).unread == (), (asked, frames)
    unlike = _container(tmp_path / "unlike", clip=None)[0]          # a creator with no such rule: its image is read
    model = installed_model(unlike, {"family": "video", "model_name": "some-video"})
    assert settle(model, {"prompt": "a wave", "input_image": "a.png", "num_frames": 1}).unread == ()


@pytest.mark.parametrize("mode, control, clip, noised", [
    ("img2img", False, None, True), ("v2v", False, None, True), ("v2v", True, None, False), ("v2v", False, CLIP, False),
    ("t2v", False, None, False), ("i2v", False, None, False)])
def test_a_control_and_a_part_told_start_from_the_noise_alone(tmp_path, mode, control, clip, noised):
    from neurobrix.core.flow.latent_conditioning import starts_from_noised_latents
    root, topology = _container(tmp_path, clip=clip)
    if control:
        path = root / "components/transformer/profile.json"
        config = json.loads(path.read_text(encoding="utf-8"))["config"]
        path.write_text(json.dumps({"config": {**config, "vace_layers": [0], "vace_control_conditioning": {
            "condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1}}}), encoding="utf-8")
    assert starts_from_noised_latents(root, topology, "some-video", mode) is noised


@pytest.mark.parametrize("asked, param", [
    ({"video_at": "middle"}, "input_video_at"), ({"video_at": ["end"]}, "input_video_at"), ({"video_at": 7}, "input_video_at"),
    ({"video_frames": 40}, "input_video_frames"), ({"video_at": "end", "video_frames": 9, "num_frames": 5}, "input_video_frames"),
    ({"num_frames": 4}, "num_frames"), ({"num_frames": 4, "video_path": None}, None),
    ({}, None), ({"video_at": "end"}, None), ({"video_frames": 9, "num_frames": 9}, None)])
def test_a_part_the_model_is_not_told_is_the_client_s_error(tmp_path, monkeypatch, asked, param):
    from neurobrix.serving.openai_api import errors, media_params, routes
    root, topology = _container(tmp_path)
    monkeypatch.setattr(media_params, "served_package", lambda door: SimpleNamespace(cache_path=root, topology=topology))
    door = SimpleNamespace(daemon=SimpleNamespace(served_name=lambda: "some-video"))
    given = {name: said for name, said in {"video_path": True, **asked}.items() if said is not None}
    if param is None:
        return routes._check_the_part_of_the_video(door, given)
    with pytest.raises(errors.ApiError) as refused:
        routes._check_the_part_of_the_video(door, given)
    assert (refused.value.status, refused.value.param) == (400, param)


def test_a_container_that_does_not_say_how_a_part_is_told_is_no_error_of_the_client(tmp_path, monkeypatch):
    from neurobrix.serving.openai_api import media_params, routes
    root, topology = _container(tmp_path)
    monkeypatch.setattr(media_params, "served_package", lambda door: SimpleNamespace(cache_path=root, topology=topology))
    door = SimpleNamespace(daemon=SimpleNamespace(served_name=lambda: "some-video"))
    path = root / "components/transformer/profile.json"
    config = json.loads(path.read_text(encoding="utf-8"))["config"]
    for key in CLIP:
        stated = {**config, "clip_latent_conditioning": {name: said for name, said in CLIP.items() if name != key}}
        path.write_text(json.dumps({"config": stated}), encoding="utf-8")
        with pytest.raises(ContractRefusal, match=key):
            routes._check_the_part_of_the_video(door, {"video_path": True, "video_at": "end", "video_frames": 9, "num_frames": 9})


def _vace_container(root, *, pad=True, height=16, width=32, num_frames=5):
    fit = {"exif_transpose": False, "crop": "none", "resample": "bicubic"}
    topology = {
        "flow": {"type": "iterative_process", "pad_image_to_num_frames": pad, "loop": {"components": ["transformer"]}},
        "components": {"vae_encoder": {"condition_image_fit": fit}, "vae": {}, "transformer": {}},
        "connections": [],
    }
    t_cfg = {
        "guidance_mode": "cfg",
        "cfg_formula": "uncond_plus_scale_diff",
        "patch_size": [1, 2, 2],
        "vace_layers": [0],
        "vace_control_conditioning": {
            "condition_component": "vae_encoder",
            "z_dim": 16,
            "mask_channels": 64,
            "items_per_pass": 1,
        },
    }
    vae = {"temporal_compression_ratio": 4, "vae_scale_factor": 8}
    defaults = {"size_policy": "fixed", "height": height, "width": width, "num_frames": num_frames}
    manifest = {"family": "video", "model_name": "some-vace"}
    for name, member in (
        ("manifest.json", manifest),
        ("topology.json", topology),
        ("runtime/defaults.json", defaults),
        ("components/transformer/profile.json", {"config": t_cfg}),
        ("components/vae/profile.json", {"config": vae}),
        ("components/vae_encoder/profile.json", {"config": vae}),
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(member), encoding="utf-8")
    return root, topology, defaults, manifest


def _rgb_picture(path, rgb, size=(32, 16)):
    from PIL import Image
    Image.new("RGB", size, rgb).save(path)
    return str(path)


def _vace_run_door(root, topology, defaults, *, image_path=None, last_image_path=None, num_frames=5):
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs
    inputs = {"global.num_frames": int(num_frames)}
    if image_path or last_image_path:
        inputs.update(prepare_image_inputs(
            topology, "some-vace", image_path, root,
            height=defaults["height"], width=defaults["width"],
            size_asked=False, num_frames=int(num_frames), last_image_path=last_image_path,
        ))
    desc = prepare_vace_inputs(
        root, topology, defaults, "some-vace", inputs,
        height=defaults["height"], width=defaults["width"], num_frames=int(num_frames),
    )
    return inputs, desc


def _vace_served_door(root, topology, defaults, manifest, *, image_path=None, last_image_path=None, num_frames=5):
    from neurobrix.serving.engine import InferenceEngine
    eng = object.__new__(InferenceEngine)
    eng._container = SimpleNamespace(_cache_path=root, cache_path=root)
    eng._pkg = SimpleNamespace(manifest=manifest, topology=topology, defaults=defaults, cache_path=root)
    class _KW(dict):
        def refuse_unread(self, *, also_read=()):
            pass
    kw = {"num_frames": int(num_frames)}
    if image_path is not None:
        kw["image_path"] = image_path
    if last_image_path is not None:
        kw["last_image_path"] = last_image_path
    inputs, _ = eng._request_inputs("a wave", _KW(kw))
    return inputs


def test_padded_common_clip_with_last_image_alone_keeps_frame_0_zero(tmp_path):
    root, topology = _container(tmp_path / "c", clip=None, pad=True, fit={**PICTURE, "crop": "none"})
    last = _picture(tmp_path / "last.png", 255)
    got = prepare_image_inputs(topology, "some-video", None, root, num_frames=5, last_image_path=last)
    assert got[i2v_spec.GIVEN_PLACES] == (-1,)
    clip = got["global.image"]
    assert clip.shape == (1, 3, 5, 16, 24)
    np.testing.assert_array_equal(clip[:, :, :-1], 0.0)
    np.testing.assert_allclose(clip[:, :, -1], 1.0)


@pytest.mark.parametrize("case, kept", [
    ("first", [0]),
    ("first_last", [0, -1]),
    ("last", [-1]),
    ("none", []),
])
def test_vace_keeps_requested_still_images_on_run_and_served_doors(tmp_path, case, kept):
    root, topology, defaults, manifest = _vace_container(tmp_path / "vace", pad=True, height=16, width=32, num_frames=5)
    first_rgb, last_rgb = (255, 0, 51), (0, 204, 255)
    first_p = _rgb_picture(tmp_path / "first.png", first_rgb) if "first" in case else None
    last_p = _rgb_picture(tmp_path / "last.png", last_rgb) if "last" in case else None

    # CLI option settlement accepts every combination for VACE
    model = installed_model(root, manifest)
    asked = {"prompt": "a wave", "num_frames": 5}
    if first_p:
        asked["input_image"] = first_p
    if last_p:
        asked["last_image"] = last_p
    assert settle(model, asked).unread == ()

    run_inputs, desc = _vace_run_door(root, topology, defaults, image_path=first_p, last_image_path=last_p, num_frames=5)
    srv_inputs = _vace_served_door(root, topology, defaults, manifest, image_path=first_p, last_image_path=last_p, num_frames=5)

    assert desc == ("all-generate" if not kept else f"image frames kept {kept}")
    for door_name, inp in (("run", run_inputs), ("served", srv_inputs)):
        assert i2v_spec.GIVEN_PLACES not in inp, f"{door_name} leaked {i2v_spec.GIVEN_PLACES}"
        assert "global.last_image" not in inp, f"{door_name} leaked global.last_image"
        pair = inp["global.image"]
        mask = inp["global.vace_pixel_mask"]
        assert pair.shape == (2, 3, 5, 16, 32)
        assert mask.shape == (1, 1, 5, 16, 32)
        # Reactive half is always zero for still/text conditioning
        np.testing.assert_array_equal(pair[1], 0.0)
        kept_pos = {idx % 5 for idx in kept}
        for frame_i in range(5):
            if frame_i in kept_pos:
                np.testing.assert_array_equal(mask[:, :, frame_i], 0.0)
                rgb = first_rgb if frame_i == 0 else last_rgb
                expected = np.array([c / 127.5 - 1.0 for c in rgb], dtype=np.float32)[:, None, None]
                np.testing.assert_allclose(pair[0, :, frame_i], np.broadcast_to(expected, (3, 16, 32)), atol=1e-5)
            else:
                np.testing.assert_array_equal(mask[:, :, frame_i], 1.0)
                np.testing.assert_array_equal(pair[0, :, frame_i], 0.0)

    # Parity between run door and served door
    np.testing.assert_array_equal(run_inputs["global.image"], srv_inputs["global.image"])
    np.testing.assert_array_equal(run_inputs["global.vace_pixel_mask"], srv_inputs["global.vace_pixel_mask"])


@pytest.mark.parametrize("case", ["first", "first_last", "last", "none"])
def test_vace_matches_diffusers_preprocess_conditions(tmp_path, case):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    from PIL import Image
    from diffusers.video_processor import VideoProcessor

    root, topology, defaults, manifest = _vace_container(tmp_path / "vace", pad=True, height=16, width=32, num_frames=5)
    first_rgb, last_rgb = (255, 0, 51), (0, 204, 255)
    first_p = _rgb_picture(tmp_path / "first.png", first_rgb) if "first" in case else None
    last_p = _rgb_picture(tmp_path / "last.png", last_rgb) if "last" in case else None

    run_inputs, _ = _vace_run_door(root, topology, defaults, image_path=first_p, last_image_path=last_p, num_frames=5)
    srv_inputs = _vace_served_door(root, topology, defaults, manifest, image_path=first_p, last_image_path=last_p, num_frames=5)

    # Creator reference: WanVACEPipeline.preprocess_conditions + inactive/reactive split
    pipe = SimpleNamespace(
        vae_scale_factor_spatial=8,
        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=[1, 2, 2])),
        transformer_2=None,
        video_processor=VideoProcessor(vae_scale_factor=8),
    )
    if case == "none":
        ref_vid, ref_mask, _ = diffusers.WanVACEPipeline.preprocess_conditions(
            pipe, video=None, mask=None, height=16, width=32, num_frames=5, dtype=torch.float32, device=torch.device("cpu")
        )
    else:
        # Float [0, 1] frames: 0.5 maps to 0.0 in [-1, 1] (neutral grey)
        neutral = np.full((16, 32, 3), 0.5, dtype=np.float32)
        frames = [neutral.copy() for _ in range(5)]
        masks = [Image.new("RGB", (32, 16), (255, 255, 255)) for _ in range(5)]
        if first_p:
            frames[0] = np.asarray(Image.open(first_p), dtype=np.float32) / 255.0
            masks[0] = Image.new("RGB", (32, 16), (0, 0, 0))
        if last_p:
            frames[-1] = np.asarray(Image.open(last_p), dtype=np.float32) / 255.0
            masks[-1] = Image.new("RGB", (32, 16), (0, 0, 0))
        vid_np = np.stack(frames, axis=0)[None]  # [1, T, H, W, 3] in [0, 1]
        ref_vid, ref_mask, _ = diffusers.WanVACEPipeline.preprocess_conditions(
            pipe, video=vid_np, mask=masks, height=16, width=32, num_frames=5, dtype=torch.float32, device=torch.device("cpu")
        )
    ref_binary = torch.where(ref_mask > 0.5, 1.0, 0.0)
    ref_pair = torch.cat([ref_vid * (1.0 - ref_binary), ref_vid * ref_binary], dim=0).numpy()
    ref_mask_1ch = ref_mask[:, :1].numpy()

    for inp in (run_inputs, srv_inputs):
        np.testing.assert_allclose(inp["global.image"], ref_pair, atol=1e-5)
        np.testing.assert_allclose(inp["global.vace_pixel_mask"], ref_mask_1ch, atol=1e-5)


def test_vace_non_padded_last_image_and_refuses_uncopied_places(tmp_path):
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs

    # Non-padded VACE: last_image alone works via global.last_image
    root, topology, defaults, _ = _vace_container(tmp_path / "npad", pad=False, height=16, width=32, num_frames=5)
    last_p = _rgb_picture(tmp_path / "last.png", (0, 204, 255))
    inp, desc = _vace_run_door(root, topology, defaults, image_path=None, last_image_path=last_p, num_frames=5)
    assert desc == "image frames kept [-1]"
    assert "global.last_image" not in inp and i2v_spec.GIVEN_PLACES not in inp
    np.testing.assert_array_equal(inp["global.vace_pixel_mask"][:, :, :-1], 1.0)
    np.testing.assert_array_equal(inp["global.vace_pixel_mask"][:, :, -1], 0.0)

    # Refusals: every declared place must be copied, never silently lost
    clip5 = np.zeros((1, 3, 5, 16, 32), dtype=np.float32)
    with pytest.raises(RuntimeError, match="99"):
        prepare_vace_inputs(root, topology, defaults, "some-vace",
                            {"global.image": clip5, i2v_spec.GIVEN_PLACES: (0, 99)},
                            height=16, width=32, num_frames=5)
    with pytest.raises(RuntimeError, match="global.image_places"):
        prepare_vace_inputs(root, topology, defaults, "some-vace",
                            {i2v_spec.GIVEN_PLACES: (-1,)},
                            height=16, width=32, num_frames=5)
    with pytest.raises(RuntimeError, match="empty"):
        prepare_vace_inputs(root, topology, defaults, "some-vace",
                            {"global.image": clip5, i2v_spec.GIVEN_PLACES: ()},
                            height=16, width=32, num_frames=5)
    with pytest.raises(RuntimeError, match="collides"):
        prepare_vace_inputs(root, topology, defaults, "some-vace",
                            {"global.image": np.zeros((1, 3, 1, 16, 32), dtype=np.float32),
                             i2v_spec.GIVEN_PLACES: (0, -1)},
                            height=16, width=32, num_frames=5)
    with pytest.raises(RuntimeError, match="integer"):
        prepare_vace_inputs(root, topology, defaults, "some-vace",
                            {"global.image": clip5, i2v_spec.GIVEN_PLACES: ("last",)},
                            height=16, width=32, num_frames=5)
    with pytest.raises(RuntimeError, match="global.last_image"):
        prepare_vace_inputs(root, topology, defaults, "some-vace",
                            {"global.image": clip5, "global.last_image": clip5[:, :, :1],
                             i2v_spec.GIVEN_PLACES: (0, -1)},
                            height=16, width=32, num_frames=5)
