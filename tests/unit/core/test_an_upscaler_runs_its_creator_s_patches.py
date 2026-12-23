"""An upscaler whose creator runs its network over patches (contract 2.5 `patches`, amendment 11) is run over the
same patches by both engines, never whole.

ai-forever's Real-ESRGAN completes the image to a multiple of `size` and surrounds it with `padding` pixels, both by
repeating the last pixel, runs each tile of `size + 2 * padding`, strips each output of its scaled margin and puts
the tiles back side by side. The oracles below are the creator's own lines (ai-forever/Real-ESRGAN@362a0316
RealESRGAN/utils.py L41-133), copied as written. Mutations (each seen red): the completion by reflect, the margin
not stripped, the tiles put back column by column, the input not restored, a second output tensor accepted.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.module.vision import input_processor as IP
from neurobrix.core.module.vision import upscale_patches as UP


# ai-forever/Real-ESRGAN@362a0316 RealESRGAN/utils.py L41-55, L58-59, L62-103, L106-133, as written.
def _pad_patch(image_patch, padding_size, channel_last=True):
    if channel_last:
        return np.pad(image_patch, ((padding_size, padding_size), (padding_size, padding_size), (0, 0)), 'edge')
    return np.pad(image_patch, ((0, 0), (padding_size, padding_size), (padding_size, padding_size)), 'edge')


def _unpad_patches(image_patches, padding_size):
    return image_patches[:, padding_size:-padding_size, padding_size:-padding_size, :]


def _split_image_into_overlapping_patches(image_array, patch_size, padding_size=2):
    xmax, ymax, _ = image_array.shape
    x_remainder = xmax % patch_size
    y_remainder = ymax % patch_size
    x_extend = (patch_size - x_remainder) % patch_size
    y_extend = (patch_size - y_remainder) % patch_size
    extended_image = np.pad(image_array, ((0, x_extend), (0, y_extend), (0, 0)), 'edge')
    padded_image = _pad_patch(extended_image, padding_size, channel_last=True)
    xmax, ymax, _ = padded_image.shape
    patches = []
    x_lefts = range(padding_size, xmax - padding_size, patch_size)
    y_tops = range(padding_size, ymax - padding_size, patch_size)
    for x in x_lefts:
        for y in y_tops:
            x_left = x - padding_size
            y_top = y - padding_size
            x_right = x + patch_size + padding_size
            y_bottom = y + patch_size + padding_size
            patch = padded_image[x_left:x_right, y_top:y_bottom, :]
            patches.append(patch)
    return np.array(patches), padded_image.shape


def _stich_together(patches, padded_image_shape, target_shape, padding_size=4):
    xmax, ymax, _ = padded_image_shape
    patches = _unpad_patches(patches, padding_size)
    patch_size = patches.shape[1]
    n_patches_per_row = ymax // patch_size
    complete_image = np.zeros((xmax, ymax, 3))
    row = -1
    col = 0
    for i in range(len(patches)):
        if i % n_patches_per_row == 0:
            row += 1
            col = 0
        complete_image[row * patch_size: (row + 1) * patch_size, col * patch_size: (col + 1) * patch_size, :] = \
            patches[i]
        col += 1
    return complete_image[0: target_shape[0], 0: target_shape[1], :]


def _creator_run(hwc, size, padding, scale, net):
    """ai-forever model.py L60-87 without the border (the input processor adds it) and with float input."""
    patches, p_shape = _split_image_into_overlapping_patches(hwc, patch_size=size, padding_size=padding)
    outs = np.stack([net(p.transpose(2, 0, 1)[None])[0].transpose(1, 2, 0) for p in patches])
    padded_size_scaled = tuple(np.multiply(p_shape[0:2], scale)) + (3,)
    scaled_image_shape = tuple(np.multiply(hwc.shape[0:2], scale)) + (3,)
    return _stich_together(outs, padded_image_shape=padded_size_scaled, target_shape=scaled_image_shape,
                           padding_size=padding * scale)


def _net(scale):
    """A network whose output depends on where each pixel sits in its patch, so a wrong margin or order shows."""
    def run(x):
        p = x.shape[-1]
        ramp = np.arange(p, dtype=np.float32)[None, None, :, None] * 0.01 + np.arange(p, dtype=np.float32) * 0.001
        return np.repeat(np.repeat(np.sin(x * 7.0) + ramp, scale, axis=-2), scale, axis=-1).astype(np.float32)
    return run


def _img(h, w, seed=0):
    return np.random.default_rng(seed).random((h, w, 3)).astype(np.float32)


@pytest.mark.parametrize("h,w,size,padding,scale", [
    (37, 53, 16, 3, 2), (32, 48, 16, 4, 4), (19, 70, 12, 5, 8), (8, 8, 16, 2, 2), (50, 23, 7, 1, 4)])
def test_the_patched_run_is_the_creator_s(h, w, size, padding, scale):
    hwc = _img(h, w)
    want = _creator_run(hwc, size, padding, scale, _net(scale))
    got = UP.run_over_patches(hwc.transpose(2, 0, 1)[None], {"size": size, "padding": padding, "pad_mode": "edge"},
                              scale, _net(scale))
    assert got.shape == (1, 3, h * scale, w * scale)
    np.testing.assert_allclose(got[0].transpose(1, 2, 0), want, rtol=0, atol=1e-6)


@pytest.mark.parametrize("h,w,size,padding", [(37, 53, 16, 3), (32, 48, 16, 4), (5, 9, 4, 2)])
def test_the_patches_are_the_creator_s_tiles(h, w, size, padding):
    hwc = _img(h, w, seed=1)
    want, _ = _split_image_into_overlapping_patches(hwc, patch_size=size, padding_size=padding)
    got, layout = UP.split(hwc.transpose(2, 0, 1)[None], size, padding)
    np.testing.assert_array_equal(got.transpose(0, 2, 3, 1), want)
    assert layout[2:] == (h, w)


def test_outputs_of_the_wrong_count_or_size_are_refused():
    tiles, layout = UP.split(_img(20, 20).transpose(2, 0, 1)[None], 8, 2)
    outs = np.zeros((tiles.shape[0], 3, 24, 24), dtype=np.float32)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        UP.stitch(outs[:-1], layout, 8, 2, 2)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        UP.stitch(outs, layout, 8, 2, 4)


def _processor(tmp_path, cfg):
    d = tmp_path / "modules" / "processor"
    d.mkdir(parents=True, exist_ok=True)
    (d / "preprocessor_config.json").write_text(json.dumps(cfg), encoding="utf-8")


_AIF = {"type": "upscaler_image", "exif_transpose": True, "do_rescale": True, "rescale_factor": 1 / 255, "do_pad": False, "border_pad": 15,
        "patches": {"size": 192, "padding": 24, "pad_mode": "edge"}}


def test_an_upscaler_s_patches_are_read_and_others_run_whole(tmp_path):
    _processor(tmp_path, _AIF)
    assert UP.patches_of(tmp_path) == {"size": 192, "padding": 24, "pad_mode": "edge"}
    _processor(tmp_path, {**_AIF, "patches": None})
    assert UP.patches_of(tmp_path) is None
    other = tmp_path / "other"
    other.mkdir()
    assert UP.patches_of(other) is None


def test_the_input_of_a_patched_creator_is_loaded_whole_for_the_flow(tmp_path):
    from PIL import Image
    _processor(tmp_path, _AIF)
    Image.fromarray((_img(8, 8) * 255).astype(np.uint8)).save(tmp_path / "in.png")
    arr, origin = IP.load_upscale_image(str(tmp_path / "in.png"), tmp_path)
    assert arr.shape == (1, 3, 8 + 30, 8 + 30) and tuple(origin) == (8, 8, 15)


def _flow_ctx(tmp_path, x, scale):
    (tmp_path / "components" / "net").mkdir(parents=True)
    (tmp_path / "components" / "net" / "profile.json").write_text(json.dumps({"config": {"upscale": scale}}))
    topology = {"components": {"net": {}}, "connections": [{"from": "global.pixel_values", "to": "net.x"}]}
    res = {"global.pixel_values": x, "net.weight_marker": np.ones(1, dtype=np.float32)}
    pkg = SimpleNamespace(cache_path=tmp_path, topology=topology)
    return SimpleNamespace(pkg=pkg, variable_resolver=SimpleNamespace(resolved=res)), res


def _handlers():
    import importlib.util
    out = []
    if importlib.util.find_spec("torch") is not None:          # the PyTorch branch's helpers import torch
        from neurobrix.pytorch.core.flow.forward_pass import ForwardPassHandler as P
        out.append(pytest.param(P, id="pytorch"))
    from neurobrix.triton.flow.forward_pass import TritonForwardPassHandler as T
    out.append(pytest.param(T, id="triton"))
    return out


def _flow(handler, ctx, execute):
    """A flow of `handler`'s branch: the run context, the component call and the branch's tensor conversions."""
    return SimpleNamespace(ctx=ctx, _execute_component=execute, _is_tensor=handler._is_tensor, _host=handler._host,
                           _like=handler._like)


@pytest.mark.parametrize("handler", _handlers())
def test_each_flow_runs_the_component_over_the_patches_and_restores_its_input(tmp_path, handler):
    scale, net = 2, _net(2)
    x = _img(37, 53).transpose(2, 0, 1)[None].copy()
    ctx, res = _flow_ctx(tmp_path, x, scale)
    seen = []

    def execute(comp, phase, _):
        seen.append(res["global.pixel_values"].shape)
        res["net.out"] = net(res["global.pixel_values"])

    handler._run_over_patches(_flow(handler, ctx, execute), "net",
                              {"size": 16, "padding": 3, "pad_mode": "edge"})
    assert seen == [(1, 3, 22, 22)] * (3 * 4)
    assert res["global.pixel_values"] is x
    np.testing.assert_allclose(res["net.out"][0].transpose(1, 2, 0),
                               _creator_run(x[0].transpose(1, 2, 0), 16, 3, scale, net), rtol=0, atol=1e-6)


@pytest.mark.parametrize("handler", _handlers())
def test_a_patch_run_that_makes_two_outputs_is_refused(tmp_path, handler):
    ctx, res = _flow_ctx(tmp_path, _img(16, 16).transpose(2, 0, 1)[None].copy(), 2)

    def execute(comp, phase, _):
        res["net.out"] = _net(2)(res["global.pixel_values"])
        res["net.aux"] = res["net.out"] * 2

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        handler._run_over_patches(_flow(handler, ctx, execute), "net",
                                  {"size": 8, "padding": 2, "pad_mode": "edge"})
