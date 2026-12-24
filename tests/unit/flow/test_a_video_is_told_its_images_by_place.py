"""A video denoiser told its images apart from the noise (contract 2.2 `i2v_latent_conditioning`, style
`opensora_mask_video`): each image is encoded once, its latents stand at its place in the condition behind a mask, and
they come back at their places before the decoder (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/sampling.py:187-189`,
`opensora/utils/inference.py:288-340`).

What each test would do if the code were wrong: an encoder run without an image or over its own output, an image told
for another frame, a mask on the wrong channel, a picture told an image, all fail here."""
from __future__ import annotations

import importlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution import i2v_spec
from neurobrix.core.runtime.resolution.packed_latent_spec import image_places

HAS_CARD = pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")
FLOWS = {"pytorch": "neurobrix.pytorch.core.flow.iterative_process:IterativeProcessHandler",
         "triton": "neurobrix.triton.flow.iterative_process:TritonIterativeProcessHandler"}
STEPS = {"pytorch": "neurobrix.pytorch.core.runtime.resolution.packed_video_conditioning",
         "triton": "neurobrix.triton.packed_video_conditioning"}
BRANCHES = ("pytorch", pytest.param("triton", marks=HAS_CARD))
C, T, H, W = 2, 3, 4, 6
FIRST, LAST = "global.image", "global.last_image"
ONE, TWO = (np.full((1, 3, 1, 4, 4), value, np.float32) for value in (1.0, 2.0))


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


def _place(branch, array):
    if branch == "pytorch":
        return torch.from_numpy(array.copy())
    from nbxtensor import Tensor
    return Tensor.from_numpy(array.copy(), device=0)


def _host(t):
    return t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t.numpy())


class _Encoder:
    """An encoder that writes every image over the same output, as a planned buffer does."""

    def __init__(self, flow):
        self.flow, self.ran, self.out = flow, [], torch.zeros(1)

    def __call__(self, name, *_):
        image = self.flow.ctx.variable_resolver.get(FIRST)
        self.ran.append((name, image))
        self.out.fill_(float(image.max()))
        self.flow.ctx.variable_resolver.set("vae_encoder.output_0", self.out)


@pytest.mark.parametrize("given,kept", [({}, {}), ({FIRST: ONE}, {0: ONE}), ({LAST: TWO}, {-1: TWO}),
                                        ({FIRST: ONE, LAST: TWO}, {0: ONE, -1: TWO})])
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_encoder_runs_once_per_image(tmp_path, branch, given, kept):
    flow = _flow(branch, tmp_path, given)
    encoder = flow._execute_component = _Encoder(flow)
    assert flow._encode_told_images("text_encoder") is False
    assert flow._encode_told_images("vae_encoder") is True
    assert [(name, id(image)) for name, image in encoder.ran] == [("vae_encoder", id(image)) for image in kept.values()]
    assert {place: float(latents) for place, latents in flow._image_latents.items()} == {k: float(v.max()) for k, v in kept.items()}
    after = flow.ctx.variable_resolver.resolved
    assert {name: id(after[name]) for name in (FIRST, LAST) if name in after} == {name: id(image) for name, image in given.items()}


@pytest.mark.parametrize("given,ran", [({}, ["image_encoder"]), ({LAST: TWO}, ["image_encoder", "vae_encoder"])])
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_pre_loop_runs_the_encoder_for_an_image_alone(tmp_path, branch, given, ran):
    flow = _flow(branch, tmp_path, given)
    encoder = _Encoder(flow)
    flow._execute_component = lambda name, *_: encoder(name) if name == "vae_encoder" else encoder.ran.append((name, None))
    flow._execute_pre_loop(["image_encoder", "vae_encoder"], False)
    assert [name for name, _ in encoder.ran] == ran


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_another_style_runs_its_encoder_as_any_component(tmp_path, branch):
    flow = _flow(branch, tmp_path, {FIRST: 1.0}, style="wan")
    assert flow._told_by_images() is None
    assert flow._encode_told_images("vae_encoder") is False


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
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


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_denoiser_that_declares_no_image_conditioning_is_told_none(tmp_path, branch):
    flow = _flow(branch, tmp_path, {FIRST: 1.0})
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert flow._told_by_images() is None
    flow._join_image_condition(["transformer"], None)
    assert flow._i2v_condition is None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_pull_covers_each_position_of_the_packed_latents(tmp_path, branch):
    flow = _flow(branch, tmp_path / "a", {}, defaults={"image_guidance_scale": 3.0})
    flow._packing_info = {"frames": 3, "height": H, "width": W, "channels": C}
    assert flow._image_pull("transformer", 0, 50) is None                    # no image
    flow._image_latents = {0: object()}
    assert flow._image_pull("transformer", 0, 50).tolist() == [1.0] * 6 + [2.0] * 6 + [3.0] * 6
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
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_latents_are_folded_as_their_denoiser_reads_them(tmp_path, monkeypatch, branch, packed, shape, info, prepared):
    """A folded video is given its positions and its condition once folded; a picture is not; latents no denoiser reads
    as tokens stay whole."""
    flow, calls, images = _flow(branch, tmp_path, {}), [], {0: object()}
    flow._latent_packing, flow._image_latents = packed, images
    monkeypatch.setattr(flow, "_pack_latents", lambda state, p=2: ("picture", state), raising=False)
    monkeypatch.setattr(flow, "_pack_latents_5d", lambda state, p=2: ("video", state), raising=False)
    state = torch.zeros(shape)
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
    whole = torch.zeros(1, C, H, W)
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


CLIP = {"places": [0, -1], "frames": [5, 9], "latent_frames": [2, 3], "restore_latents": False,
        "image_guidance_schedule": "opensora_oscillation_10", "fit": {}}


@pytest.mark.parametrize("place", [0, -1])
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_clip_is_pulled_alike_on_every_frame_and_is_not_put_back(tmp_path, branch, place):
    """A video given: one pull for all the frames, and the latents reach the decoder as they were denoised; the next
    request, with an image, has the image's own two facts again."""
    clip = np.zeros((1, 3, 5, 4, 4), np.float32)
    flow = _flow(branch, tmp_path, {i2v_spec.PLACES[place]: clip}, defaults={"image_guidance_scale": 3.0}, clip=CLIP)
    encoder = flow._execute_component = _Encoder(flow)
    flow._packing_info = {"frames": 3, "height": H, "width": W, "channels": C}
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


def test_a_picture_and_latents_of_another_shape_are_refused():
    assert image_places({}, C, 1, H, W) == {}
    latents = torch.zeros(1, C, 1, H, W)
    assert list(image_places({0: latents, -1: latents}, C, T, H, W)) == [0, T - 1]
    with pytest.raises(RuntimeError, match=r"one latent frame.*--num-frames"):
        image_places({0: latents}, C, 1, H, W)
    for wrong in ((1, C, 1, H, W + 2), (1, C, T + 1, H, W), (2, C, 1, H, W), (1, C, H, W), (C,)):
        with pytest.raises(RuntimeError, match=rf"at place -1 and this video is \(1, {C}, {T}, {H}, {W}\)"):
            image_places({-1: torch.zeros(wrong)}, C, T, H, W)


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
