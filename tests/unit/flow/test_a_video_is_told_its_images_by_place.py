"""A video denoiser told its images apart from the noise (contract 2.2 `i2v_latent_conditioning`, style
`opensora_mask_video`): each image is encoded once, its latents stand at its place in the condition behind a mask, and
they come back at their places before the decoder (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/sampling.py:187-189`,
`opensora/utils/inference.py:288-340`).

What each test would do if the code were wrong: an encoder run without an image or over its own output, an image told
for another frame, a mask on the wrong channel, a picture told an image, an omitted [B, F, C, H, W] -> [B, C, F, H, W]
permutation (including n == C), all fail here."""
from __future__ import annotations

import importlib
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution import i2v_spec
from neurobrix.core.runtime.resolution.packed_latent_spec import image_places

HAS_CARD = pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")
HAS_TORCH = pytest.mark.skipif(torch is None, reason="needs torch")
FLOWS = {"pytorch": "neurobrix.pytorch.core.flow.iterative_process:IterativeProcessHandler",
         "triton": "neurobrix.triton.flow.iterative_process:TritonIterativeProcessHandler"}
STEPS = {"pytorch": "neurobrix.pytorch.core.runtime.resolution.packed_video_conditioning",
         "triton": "neurobrix.triton.packed_video_conditioning"}
BRANCHES = (pytest.param("pytorch", marks=HAS_TORCH), pytest.param("triton", marks=HAS_CARD))
ALL_BRANCHES = (pytest.param("pytorch", marks=HAS_TORCH), "triton")
C, T, H, W = 2, 3, 4, 6
FIRST, LAST = "global.image", "global.last_image"
ONE, TWO = (np.full((1, 3, 1, 4, 4), value, np.float32) for value in (1.0, 2.0))
CLIP = {"places": [0, -1], "frames": [5, 9], "latent_frames": [2, 3], "restore_latents": False,
        "image_guidance_schedule": "opensora_oscillation_10", "fit": {}}


def _flow(branch, root, values, *, schedule="opensora_oscillation_10_ramp", defaults=None, clip=None, **changed):
    spec = {"style": "opensora_mask_video", "condition_component": "vae_encoder", "channel_dim": 1,
            "cond_frame_indices": [0, -1], "mask_channels": 1, "image_required": False, "restore_latents": True, **changed}
    config = {"latent_packing": {"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}, "i2v_latent_conditioning": spec, **({"image_guidance_schedule": schedule} if schedule else {}),
              **({"clip_latent_conditioning": clip} if clip else {})}
    folder = root / "components" / "transformer"
    folder.mkdir(parents=True)
    (folder / "profile.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    module, name = FLOWS[branch].split(":")
    flow = object.__new__(getattr(importlib.import_module(module), name))
    resolved = dict(values)
    flow.ctx = SimpleNamespace(
        persistent_mode=True,
        pkg=SimpleNamespace(cache_path=str(root), manifest={"model_name": "some-video"}, defaults=defaults or {}, topology={
            "flow": {"loop": {"components": ["transformer"]}}, "components": {"transformer": {}, "vae_encoder": {}}}),
        variable_resolver=SimpleNamespace(resolved=resolved, set=resolved.__setitem__,
                                          get=lambda key, default=None: resolved.get(key, default)))
    return flow


def _place(branch, array, *, on_card=True):
    if branch == "pytorch":
        return torch.from_numpy(array.copy())
    from nbxtensor import Tensor
    return Tensor.from_numpy(array.copy(), device=0 if on_card else "cpu")


def _host(t):
    if torch is not None and isinstance(t, torch.Tensor):
        return t.numpy()
    return np.asarray(t.numpy())


def _bfchw_values(base: float, frames: int, channels: int, height: int, width: int) -> np.ndarray:
    """Distinct float32 values per (frame, channel, y, x) in video-encoder layout [1, F, C, H, W].

    Asymmetric in (f, c) so an omitted permute(0, 2, 1, 3, 4) fails even when F == C."""
    f = np.arange(frames, dtype=np.float32)[None, :, None, None, None]
    c = np.arange(channels, dtype=np.float32)[None, None, :, None, None]
    y = np.arange(height, dtype=np.float32)[None, None, None, :, None]
    x = np.arange(width, dtype=np.float32)[None, None, None, None, :]
    return np.ascontiguousarray(base * 1000.0 + f * 100.0 + c * 10.0 + y + x * 0.1, dtype=np.float32)


class _Encoder:
    """A video encoder returning real [1, n, C, H, W] (frames first) over a reused output buffer."""

    def __init__(self, flow, *, branch="pytorch", channels=C, height=H, width=W, on_card=False):
        self.flow, self.branch = flow, branch
        self.channels, self.height, self.width, self.on_card = channels, height, width, on_card
        self.ran, self.out, self.expected = [], None, {}

    def __call__(self, name, *_):
        image = self.flow.ctx.variable_resolver.get(FIRST)
        self.ran.append((name, image))
        px_frames = int(image.shape[2])
        lat_frames = 1 if px_frames == 1 else (px_frames - 1) // 4 + 1
        arr = _bfchw_values(float(image.max()), lat_frames, self.channels, self.height, self.width)
        self.expected[id(image)] = arr.transpose(0, 2, 1, 3, 4).copy()
        if self.branch == "pytorch":
            if self.out is None or tuple(self.out.shape) != arr.shape:
                self.out = torch.empty(arr.shape, dtype=torch.float32)
            self.out.copy_(torch.from_numpy(arr))
        else:
            from nbxtensor import Tensor
            if not self.on_card and self.out is not None and tuple(self.out.shape) == arr.shape:
                self.out.copy_(Tensor.from_numpy(arr.copy(), device="cpu"))
            else:
                self.out = Tensor.from_numpy(arr.copy(), device=0 if self.on_card else "cpu")
        self.flow.ctx.variable_resolver.set("vae_encoder.output_0", self.out)


@pytest.mark.parametrize("given,kept", [({}, {}), ({FIRST: ONE}, {0: ONE}), ({LAST: TWO}, {-1: TWO}),
                                        ({FIRST: ONE, LAST: TWO}, {0: ONE, -1: TWO})])
@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_the_encoder_runs_once_per_image(tmp_path, branch, given, kept):
    flow = _flow(branch, tmp_path, given)
    encoder = flow._execute_component = _Encoder(flow, branch=branch)
    assert flow._encode_told_images("text_encoder") is False
    assert flow._encode_told_images("vae_encoder") is True
    assert [(name, id(image)) for name, image in encoder.ran] == [("vae_encoder", id(image)) for image in kept.values()]
    assert set(flow._image_latents) == set(kept)
    for place, image in kept.items():
        latents = flow._image_latents[place]
        assert tuple(latents.shape) == (1, C, 1, H, W)
        np.testing.assert_array_equal(_host(latents), encoder.expected[id(image)])
    after = flow.ctx.variable_resolver.resolved
    assert {name: id(after[name]) for name in (FIRST, LAST) if name in after} == {name: id(image) for name, image in given.items()}


@pytest.mark.parametrize("bad_shape", [(1,), (1, C, H, W), (1, 1, 1, C, H, W)])
@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_non_5d_encoder_output_is_refused_with_its_shape(tmp_path, branch, bad_shape):
    flow = _flow(branch, tmp_path, {FIRST: ONE})
    bad = _place(branch, np.zeros(bad_shape, np.float32), on_card=False)
    flow._execute_component = lambda name, *_: flow.ctx.variable_resolver.set(f"{name}.output_0", bad)
    with pytest.raises(RuntimeError, match=rf"5D.*{re.escape(str(bad_shape))}"):
        flow._encode_told_images("vae_encoder")


@pytest.mark.parametrize("given,channels,lat_frames", [
    ({FIRST: ONE}, 2, 1),
    ({LAST: TWO}, 2, 1),
    ({FIRST: ONE, LAST: TWO}, 2, 1),
    ({FIRST: np.full((1, 3, 5, 4, 4), 3.0, np.float32)}, 3, 2),
    ({LAST: np.full((1, 3, 5, 4, 4), 4.0, np.float32)}, 3, 2),
    # Square n == C == 2: omitting permute(0, 2, 1, 3, 4) keeps the same shape (1, 2, 2, H, W) but swaps axes 1 and 2.
    ({FIRST: np.full((1, 3, 5, 4, 4), 5.0, np.float32)}, 2, 2),
    ({LAST: np.full((1, 3, 5, 4, 4), 6.0, np.float32)}, 2, 2),
])
@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_encode_told_images_permutes_bfchw_to_bcfhw_without_guessing(tmp_path, branch, given, channels, lat_frames):
    flow = _flow(branch, tmp_path, given, clip=CLIP)
    encoder = flow._execute_component = _Encoder(flow, branch=branch, channels=channels)
    assert flow._encode_told_images("vae_encoder") is True
    for place, var in ((0, FIRST), (-1, LAST)):
        if var not in given:
            continue
        got = _host(flow._image_latents[place])
        assert got.shape == (1, channels, lat_frames, H, W)
        np.testing.assert_array_equal(got, encoder.expected[id(given[var])])


@pytest.mark.parametrize("given,run_c,run_t,expected_places,is_clip", [
    ({FIRST: ONE}, 2, 3, {0: 1}, False),
    ({LAST: TWO}, 2, 3, {-1: 1}, False),
    ({FIRST: ONE, LAST: TWO}, 2, 3, {0: 1, -1: 1}, False),
    ({FIRST: np.full((1, 3, 5, 4, 4), 3.0, np.float32)}, 3, 4, {0: 2}, True),
    ({LAST: np.full((1, 3, 5, 4, 4), 4.0, np.float32)}, 3, 4, {-1: 2}, True),
    # Square n == C == 2 end-to-end from _encode_told_images -> global.cond -> restored.
    ({FIRST: np.full((1, 3, 5, 4, 4), 5.0, np.float32)}, 2, 3, {0: 2}, True),
    ({LAST: np.full((1, 3, 5, 4, 4), 6.0, np.float32)}, 2, 3, {-1: 2}, True),
])
@pytest.mark.parametrize("branch", BRANCHES)
def test_encoded_images_and_clips_reach_cond_and_restored(tmp_path, branch, given, run_c, run_t, expected_places, is_clip):
    """End-to-end from _encode_told_images (encoder outputs [1, n, C, H, W]) through _pack_loop_state/prepare
    (global.cond) and _restored_images/restored, with distinct values per channel and frame."""
    flow = _flow(branch, tmp_path, given, clip=CLIP)
    module = importlib.import_module(STEPS[branch])
    encoder = flow._execute_component = _Encoder(flow, branch=branch, channels=run_c, on_card=(branch == "triton"))
    flow._latent_packing = {"packed": True, "patch_size": 2}
    assert flow._encode_told_images("vae_encoder") is True

    noise = _place(branch, np.zeros((1, run_c, run_t, H, W), np.float32))
    flow._pack_loop_state(noise, "global.img", ["transformer"], module.prepare)

    whole = np.zeros((1, run_c + 1, run_t, H, W), np.float32)
    for place, count in expected_places.items():
        src = encoder.expected[id(given[FIRST if place == 0 else LAST])]
        filled = slice(None, count) if place == 0 else slice(-count, None)
        whole[:, 0, filled] = 1.0
        whole[:, 1:, filled] = src
    np.testing.assert_array_equal(_host(flow.ctx.variable_resolver.get("global.cond")), _packed(whole))

    denoised_np = np.full((1, run_c, run_t, H, W), -7.0, np.float32)
    denoised = _place(branch, denoised_np)
    # _restored_images respects clip restore_latents=False vs image restore_latents=True
    got_flow = _host(flow._restored_images(denoised, module.restored))
    expected_restored = denoised_np.copy()
    for place, count in expected_places.items():
        src = encoder.expected[id(given[FIRST if place == 0 else LAST])]
        filled = slice(None, count) if place == 0 else slice(-count, None)
        expected_restored[:, :, filled] = src
    if is_clip:
        np.testing.assert_array_equal(got_flow, denoised_np)
        np.testing.assert_array_equal(_host(module.restored(denoised, flow._image_latents)), expected_restored)
    else:
        np.testing.assert_array_equal(got_flow, expected_restored)


@pytest.mark.parametrize("given,ran", [({}, ["image_encoder"]), ({LAST: TWO}, ["image_encoder", "vae_encoder"])])
@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_the_pre_loop_runs_the_encoder_for_an_image_alone(tmp_path, branch, given, ran):
    flow = _flow(branch, tmp_path, given)
    encoder = _Encoder(flow, branch=branch)
    flow._execute_component = lambda name, *_: encoder(name) if name == "vae_encoder" else encoder.ran.append((name, None))
    flow._execute_pre_loop(["image_encoder", "vae_encoder"], False)
    assert [name for name, _ in encoder.ran] == ran


@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_another_style_runs_its_encoder_as_any_component(tmp_path, branch):
    flow = _flow(branch, tmp_path, {FIRST: 1.0}, style="wan")
    assert flow._told_by_images() is None
    assert flow._encode_told_images("vae_encoder") is False


@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_an_image_is_joined_onto_the_noise_of_a_denoiser_that_reads_it_there_alone(tmp_path, branch):
    def joined(root, loop=("transformer",), gives="the condition", **changed):
        flow, built = _flow(branch, root, {"global.num_frames": 9}, **changed), []
        flow._join_image_condition(list(loop), lambda ctx, spec, frames: built.append((ctx, spec["style"], frames)) or gives)
        held = flow.ctx.variable_resolver.resolved.get("global.i2v_condition")
        return flow, built, (flow._i2v_condition, flow._i2v_channel_dim, held)
    flow, built, kept = joined(tmp_path / "a", style="cogvideox", channel_dim=2)
    assert built == [(flow.ctx, "cogvideox", 9)] and kept == ("the condition", 2, "the condition")
    assert joined(tmp_path / "b")[1:] == ([], (None, 1, None))                          # told apart from the noise
    assert joined(tmp_path / "c", loop=(), style="wan")[1:] == ([], (None, 1, None))
    flow, _, kept = joined(tmp_path / "d", gives=None, style="wan")
    assert kept == (None, 1, None) and "global.i2v_condition" not in flow.ctx.variable_resolver.resolved


@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_a_denoiser_that_declares_no_image_conditioning_is_told_none(tmp_path, branch):
    flow = _flow(branch, tmp_path, {FIRST: 1.0})
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert flow._told_by_images() is None
    flow._join_image_condition(["transformer"], None)
    assert flow._i2v_condition is None


@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_the_pull_covers_each_position_of_the_packed_latents(tmp_path, branch):
    flow = _flow(branch, tmp_path / "a", {}, defaults={"image_guidance_scale": 3.0})
    flow._packing_info = {"frames": 3, "height": H, "width": W, "channels": C, "patch_size": 2}
    assert flow._image_pull("transformer", 0, 50) is None                    # no image
    flow._image_latents = {0: object()}
    assert flow._image_pull("transformer", 0, 50).tolist() == [1.0] * 6 + [2.0] * 6 + [3.0] * 6
    # patch_size comes from packing_info, not a hardcoded 2 (LR 7/23)
    flow._packing_info = {"frames": 3, "height": H, "width": W, "channels": C, "patch_size": 1}
    assert flow._image_pull("transformer", 0, 50).tolist() == [1.0] * 24 + [2.0] * 24 + [3.0] * 24
    flow._packing_info = {"frames": 3, "height": H, "width": W, "channels": C, "patch_size": 2}
    asked = _flow(branch, tmp_path / "b", {"global.image_guidance_scale": 5.0}, defaults={"image_guidance_scale": 3.0})
    asked._packing_info, asked._image_latents = flow._packing_info, {0: object()}
    assert asked._image_pull("transformer", 0, 50).tolist() == [1.0] * 6 + [3.0] * 6 + [5.0] * 6
    alone = _flow(branch, tmp_path / "c", {}, schedule=None)
    alone._packing_info, alone._image_latents = flow._packing_info, {0: object()}
    assert alone._image_pull("transformer", 0, 50) is None
    undeclared = _flow(branch, tmp_path / "d", {})
    undeclared._packing_info, undeclared._image_latents = flow._packing_info, {0: object()}
    with pytest.raises(ContractRefusal, match="image_guidance_scale"):
        undeclared._image_pull("transformer", 0, 50)


@pytest.mark.parametrize("packed,shape,info,prepared", [
    ({"packed": True, "patch_size": 2}, (1, C, T, H, W), {"channels": C, "frames": T, "height": H, "width": W, "ndim": 5, "patch_size": 2}, True),
    ({"packed": True, "patch_size": 2}, (1, C, H, W), {"channels": C, "height": H, "width": W, "patch_size": 2}, False),
    (None, (1, C, H, W), None, False),
    (None, (1, C, T, H, W), None, False)])
@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_the_latents_are_folded_as_their_denoiser_reads_them(tmp_path, monkeypatch, branch, packed, shape, info, prepared):
    """A folded video is given its positions and its condition once folded; a picture is not; latents no denoiser reads
    as tokens stay whole."""
    flow, calls, images = _flow(branch, tmp_path, {}), [], {0: object()}
    flow._latent_packing, flow._image_latents = packed, images
    monkeypatch.setattr(flow, "_pack_latents", lambda state, p=2: ("picture", state), raising=False)
    monkeypatch.setattr(flow, "_pack_latents_5d", lambda state, p=2: ("video", state), raising=False)
    state = _place(branch, np.zeros(shape, np.float32), on_card=False)
    out = flow._pack_loop_state(state, "global.img", ["transformer"], lambda *given: calls.append(given))
    assert flow._packing_info == info
    if info is None:
        assert out is state and "global.img" not in flow.ctx.variable_resolver.resolved and not calls
        return
    assert out == ("video" if "ndim" in info else "picture", state) == flow.ctx.variable_resolver.get("global.img")
    if prepared:
        assert len(calls) == 1 and calls[0][:4] == (flow.ctx, out, info, images)
        assert calls[0][4](state) == ("video", state)
    else:
        assert calls == []
    flow._latent_packing = None
    whole = _place(branch, np.zeros((1, C, H, W), np.float32), on_card=False)
    assert flow._pack_loop_state(whole, "global.img", ["transformer"], None) is whole and flow._packing_info is None


def _latents(seed, frames=1, batch=1):
    return np.random.default_rng(seed).standard_normal((batch, C, frames, H, W), dtype=np.float32)


def _packed(video):
    """The creator's `pack`: `b c t (h ph) (w pw) -> b (t h w) (c ph pw)`."""
    b, c, t, h, w = video.shape
    x = video.reshape(b, c, t, h // 2, 2, w // 2, 2).transpose(0, 2, 3, 5, 1, 4, 6)
    return x.reshape(b, t * (h // 2) * (w // 2), c * 4)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("places", [(), (0,), (-1,), (0, -1)])
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_condition_is_the_mask_then_the_latents_at_their_places(tmp_path, branch, places, batch):
    flow, module = _flow(branch, tmp_path, {}), importlib.import_module(STEPS[branch])
    images = {place: _latents(7 + place) for place in places}
    whole = np.zeros((batch, C + 1, T, H, W), np.float32)
    for place, latents in images.items():
        whole[:, 0, place], whole[:, 1:, place] = 1, latents[:, :, 0]
    state = _place(branch, _packed(_latents(3, T, batch)))
    info = {"channels": C, "frames": T, "height": H, "width": W, "ndim": 5, "patch_size": 2}
    module.prepare(flow.ctx, state, info, {k: _place(branch, v) for k, v in images.items()}, lambda x: flow._pack_latents_5d(x, 2))
    cond = flow.ctx.variable_resolver.get("global.cond")
    np.testing.assert_array_equal(_host(cond), _packed(whole))


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("place,count", [(0, 2), (-1, 2), (0, T), (-1, T)])
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_latents_of_a_clip_fill_the_first_or_the_last_ones(tmp_path, branch, place, count, batch):
    """hpcaitech/Open-Sora@7ad6a96a `opensora/utils/inference.py:318-337`: `[:, :, :k]` at the head, `[:, :, -k:]` at the
    tail, of the mask and of the masked latents."""
    flow, module = _flow(branch, tmp_path, {}), importlib.import_module(STEPS[branch])
    clip, whole = _latents(9, count), np.zeros((batch, C + 1, T, H, W), np.float32)
    filled = slice(None, count) if place == 0 else slice(-count, None)
    whole[:, 0, filled], whole[:, 1:, filled] = 1, clip
    info = {"channels": C, "frames": T, "height": H, "width": W, "ndim": 5, "patch_size": 2}
    module.prepare(flow.ctx, _place(branch, _packed(_latents(3, T, batch))), info, {place: _place(branch, clip)}, lambda x: flow._pack_latents_5d(x, 2))
    np.testing.assert_array_equal(_host(flow.ctx.variable_resolver.get("global.cond")), _packed(whole))


@pytest.mark.parametrize("place", [0, -1])
@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_a_clip_is_pulled_alike_on_every_frame_and_is_not_put_back(tmp_path, branch, place):
    """A video given: one pull for all the frames, and the latents reach the decoder as they were denoised; the next
    request, with an image, has the image's own two facts again."""
    clip = np.zeros((1, 3, 5, 4, 4), np.float32)
    flow = _flow(branch, tmp_path, {i2v_spec.PLACES[place]: clip}, defaults={"image_guidance_scale": 3.0}, clip=CLIP)
    encoder = flow._execute_component = _Encoder(flow, branch=branch)
    flow._packing_info = {"frames": 3, "height": H, "width": W, "channels": C, "patch_size": 2}
    flow._encode_told_images("vae_encoder")
    assert len(encoder.ran) == 1 and encoder.ran[0][1] is clip and list(flow._image_latents) == [place]
    assert flow._image_pull("transformer", 0, 50).tolist() == [3.0] * 18
    assert flow._image_pull("transformer", 11, 50).tolist() == [1.0] * 18
    video = object()
    assert flow._restored_images(video, None) is video
    flow.ctx.variable_resolver.resolved.clear()
    flow.ctx.variable_resolver.resolved[FIRST] = ONE
    flow._encode_told_images("vae_encoder")
    assert flow._image_pull("transformer", 0, 50).tolist() == [1.0] * 6 + [2.0] * 6 + [3.0] * 6
    assert flow._restored_images(video, lambda latents, given: ("restored", latents, list(given))) == ("restored", video, [0])


@pytest.mark.parametrize("restore", [True, False])
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_images_come_back_at_their_places_before_the_decoder(tmp_path, branch, restore):
    flow, module = _flow(branch, tmp_path, {}, restore_latents=restore), importlib.import_module(STEPS[branch])
    video, first, last = _latents(1, T, 2), _latents(2), _latents(3)
    given = _place(branch, video)
    assert flow._restored_images(given, module.restored) is given            # no image
    flow._image_latents = {0: _place(branch, first), -1: _place(branch, last)}
    out = _host(flow._restored_images(given, module.restored))
    expected = video.copy()
    if restore:
        expected[:, :, 0], expected[:, :, -1] = first[:, :, 0], last[:, :, 0]
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(_host(given), video)


@HAS_TORCH
def test_a_picture_and_latents_of_another_shape_are_refused():
    assert image_places({}, C, 1, H, W) == {}
    latents = torch.zeros(1, C, 1, H, W)
    assert list(image_places({0: latents, -1: latents}, C, T, H, W)) == [0, T - 1]
    with pytest.raises(RuntimeError, match=r"one latent frame.*--num-frames"):
        image_places({0: latents}, C, 1, H, W)
    for wrong in ((1, C, 1, H, W + 2), (1, C, T + 1, H, W), (2, C, 1, H, W), (1, C, H, W), (C,)):
        with pytest.raises(RuntimeError, match=rf"at place -1 and this video is \(1, {C}, {T}, {H}, {W}\)"):
            image_places({-1: torch.zeros(wrong)}, C, T, H, W)


@HAS_TORCH
def test_the_places_an_image_takes_are_the_containers(tmp_path):
    def asks(root, **changed):
        flow = _flow("pytorch", root, {}, **changed)
        return [ask(flow.ctx.pkg.cache_path, flow.ctx.pkg.topology, "some-video")
                for ask in (i2v_spec.takes_a_last_image, i2v_spec.told_apart_from_the_noise)]
    assert asks(tmp_path / "a") == [True, True]
    assert asks(tmp_path / "b", cond_frame_indices=[0]) == [False, True]
    assert asks(tmp_path / "c", cond_frame_indices=[0], style="wan") == [False, False]
    with pytest.raises(ContractRefusal, match="'style'.*unheard"):
        asks(tmp_path / "d", style="unheard")


@pytest.mark.parametrize("branch", ALL_BRANCHES)
def test_reload_component_contract_uses_component_family_on_real_runtime_executor(branch):
    """Real RuntimeExecutor (no `_family` attribute added) feeds `executor.family` into `replan.reload_component_contract`
    in both branches; an equal fingerprint reloads in place and never re-runs Prism."""
    from neurobrix.core.runtime.replan import reload_component_contract
    mod_name = ("neurobrix.pytorch.core.runtime.executor" if branch == "pytorch"
                else "neurobrix.triton.core.runtime.executor")
    cls = importlib.import_module(mod_name).RuntimeExecutor

    rt = object.__new__(cls)
    rt.pkg = SimpleNamespace(manifest={"family": "video", "model_name": "some-video"})

    seen = []
    fake_exec = SimpleNamespace(
        family="video",
        source_graph=lambda: {"ops": {}, "tensors": {}, "execution_order": []},
        compute_dtype_name=lambda: "bfloat16",
        reload_from_source_graph=lambda: seen.append("reloaded"),
    )
    rt.executors = {"transformer": fake_exec}
    rt.mode = "compiled" if branch == "pytorch" else "triton"
    rt.plan = SimpleNamespace(layer_stream_graph={"transformer": "fp-same"}, runtime_op_tiling={})
    rt.replan = SimpleNamespace(solve=lambda: (_ for _ in ()).throw(AssertionError("Prism must not re-run")))
    rt.refresh_component_tiling = lambda comp: seen.append(("tiling", comp))

    def _norm(graph, mode, family, pkg, comp_name, dtype):
        seen.append(("norm", mode, family, comp_name, dtype))
        return graph

    from neurobrix.core.optim.passes import normalize as _norm_mod
    orig_fp = _norm_mod.graph_fingerprint
    _norm_mod.graph_fingerprint = lambda _g: "fp-same"
    try:
        reload_component_contract(rt, "transformer", _norm)
    finally:
        _norm_mod.graph_fingerprint = orig_fp

    assert ("norm", rt.mode, "video", "transformer", "bfloat16") in seen
    assert "reloaded" in seen and ("tiling", "transformer") in seen
    assert not hasattr(cls, "family")
