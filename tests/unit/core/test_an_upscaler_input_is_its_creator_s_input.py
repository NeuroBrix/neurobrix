"""An upscaler's input is built by its creator's steps, read from the container (contract 2.5, amendment 11), and its
output is cut back by the same facts.

The engine reflect-padded every upscaler to a multiple of a window it read from `topology.extracted_values`, else 8,
rescaled by 1/255 when the container said nothing, and never added ai-forever's 15-pixel border. The creators differ:
SwinIR and Swin2SR repeat the edge (`symmetric`) and add a whole window even to an aligned image, HAT and DRCT
reflect and add nothing then, ai-forever mirrors a border on the four sides first. Each oracle below is the
creator's own line. Mutations (each seen red): reflect for symmetric, the aligned window dropped, the border not
added, the border not cut from the output, a missing fact given a value.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import input_processor as IP
from neurobrix.core.runtime.output_dispatch import container_upscale_factor, upscale_crop

torch = pytest.importorskip("torch")

_SWINIR = {"type": "upscaler_image", "do_rescale": True, "rescale_factor": 1 / 255, "do_pad": True, "pad_size": 8,
           "pad_mode": "symmetric", "pad_when_aligned": True, "border_pad": 0, "patches": None}
_HAT = {**_SWINIR, "pad_size": 16, "pad_mode": "reflect", "pad_when_aligned": False}
_AIF = {"type": "upscaler_image", "do_rescale": True, "rescale_factor": 1 / 255, "do_pad": False, "border_pad": 15,
        "patches": None}


def _rgb(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _facts(tmp_path, cfg):
    d = tmp_path / "modules" / "processor"
    d.mkdir(parents=True, exist_ok=True)
    (d / "preprocessor_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return IP.upscale_facts(tmp_path)


@pytest.mark.parametrize("h,w", [(16, 24), (13, 21)])
def test_swinir_repeats_the_edge_and_adds_a_window_even_when_aligned(tmp_path, h, w):
    rgb = _rgb(h, w)
    arr, origin = IP.upscale_array(rgb, _facts(tmp_path, _SWINIR))
    # SwinIR main_test_swinir.py L68-73
    img_lq = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    h_pad, w_pad = (h // 8 + 1) * 8 - h, (w // 8 + 1) * 8 - w
    img_lq = torch.cat([img_lq, torch.flip(img_lq, [2])], 2)[:, :, :h + h_pad, :]
    img_lq = torch.cat([img_lq, torch.flip(img_lq, [3])], 3)[:, :, :, :w + w_pad]
    assert origin == (h, w, 0)
    np.testing.assert_allclose(arr, img_lq.numpy(), rtol=0, atol=1e-7)


@pytest.mark.parametrize("h,w", [(32, 48), (29, 37)])
def test_hat_reflects_and_adds_nothing_when_aligned(tmp_path, h, w):
    rgb = _rgb(h, w)
    arr, _ = IP.upscale_array(rgb, _facts(tmp_path, _HAT))
    lq = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    mh = 16 - h % 16 if h % 16 else 0                                    # HAT hat_model.py L22-26
    mw = 16 - w % 16 if w % 16 else 0
    ref = torch.nn.functional.pad(lq, (0, mw, 0, mh), "reflect")
    np.testing.assert_allclose(arr, ref.numpy(), rtol=0, atol=1e-7)


def test_ai_forever_mirrors_a_border_on_the_four_sides(tmp_path):
    rgb = _rgb(40, 33)
    arr, origin = IP.upscale_array(rgb, _facts(tmp_path, _AIF))
    p = 15                                                               # ai-forever utils.py L7-18 (pad_reflect)
    ref = np.zeros([40 + 2 * p, 33 + 2 * p, 3]).astype(np.uint8)
    ref[p:-p, p:-p, :] = rgb
    ref[0:p, p:-p, :] = np.flip(rgb[0:p, :, :], axis=0)
    ref[-p:, p:-p, :] = np.flip(rgb[-p:, :, :], axis=0)
    ref[:, 0:p, :] = np.flip(ref[:, p:p * 2, :], axis=1)
    ref[:, -p:, :] = np.flip(ref[:, -p * 2:-p, :], axis=1)
    assert origin == (40, 33, 15)
    np.testing.assert_allclose(arr, (ref.astype(np.float32) / np.float32(255)).transpose(2, 0, 1)[None], atol=1e-7)


def test_the_output_is_cut_to_the_image_inside_its_border_and_pad():
    scale, origin = 2, IP.UpscaleOrigin(5, 7, 3)
    out = np.arange(1 * 3 * 40 * 40, dtype=np.float32).reshape(1, 3, 40, 40)
    cut = upscale_crop(out, origin, scale)
    assert cut.shape == (1, 3, 10, 14)
    assert np.array_equal(cut, out[..., 6:16, 6:20])
    with pytest.raises(RuntimeError, match="smaller than"):
        upscale_crop(out[..., :15, :], origin, scale)


def test_the_scale_is_the_component_s_profile_fact(tmp_path):
    comp = tmp_path / "components" / "model"
    comp.mkdir(parents=True)
    pkg = SimpleNamespace(topology={"components": {"model": {}}}, cache_path=tmp_path)
    (comp / "profile.json").write_text(json.dumps({"config": {"upscale": 4}}), encoding="utf-8")
    assert container_upscale_factor(pkg) == 4
    (comp / "profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="has no 'upscale'"):
        container_upscale_factor(pkg)
    (comp / "profile.json").write_text(json.dumps({"config": {"upscale": 3}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="closed"):
        container_upscale_factor(pkg)


def test_the_processor_file_absent_is_refused(tmp_path):
    with pytest.raises(ContractRefusal, match="is absent"):
        IP.upscale_facts(tmp_path)


@pytest.mark.parametrize("key", ["type", "do_rescale", "do_pad", "border_pad", "patches", "rescale_factor",
                                 "pad_size", "pad_mode", "pad_when_aligned"])
def test_every_fact_absent_is_refused_by_name(tmp_path, key):
    cfg = dict(_SWINIR)
    del cfg[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        _facts(tmp_path, cfg)


def test_a_fact_only_its_condition_needs_is_not_asked_for(tmp_path):
    f = _facts(tmp_path, _AIF)                       # no pad keys, do_pad false
    assert f["do_pad"] is False and "pad_size" not in f


@pytest.mark.parametrize("over", [{"pad_mode": "edge"}, {"pad_mode": "constant"}, {"border_pad": -1},
                                  {"pad_size": 0}, {"type": "clip_centercrop"},
                                  {"patches": {"size": 192, "padding": 24, "pad_mode": "reflect"}}])
def test_a_fact_outside_its_contract_is_refused(tmp_path, over):
    with pytest.raises(ContractRefusal):
        _facts(tmp_path, {**_SWINIR, **over})


def test_a_creator_that_runs_patches_is_never_run_whole(tmp_path):
    from PIL import Image
    _facts(tmp_path, {**_AIF, "patches": {"size": 192, "padding": 24, "pad_mode": "edge"}})
    Image.fromarray(_rgb(8, 8)).save(tmp_path / "in.png")
    with pytest.raises(RuntimeError, match="patches"):
        IP.load_upscale_image(str(tmp_path / "in.png"), tmp_path)
