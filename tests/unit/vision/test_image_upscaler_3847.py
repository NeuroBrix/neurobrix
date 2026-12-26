"""Unit & real CPU execution tests for Lot C (#3847): images & upscalers (C9-C30).

Runs on CPU in BOTH `nbx_t214` (PyTorch) and `nbx_notorch` (Triton, zero Torch).
"""
from __future__ import annotations

import os
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_HAS_TORCH = "torch" in sys.modules
if not _HAS_TORCH:
    try:
        import torch as _t  # noqa: F401
        _HAS_TORCH = True
    except ImportError:
        _HAS_TORCH = False

_HAS_NBXTENSOR = False
try:
    import nbxtensor as _nbx  # noqa: F401
    _HAS_NBXTENSOR = True
except ImportError:
    _HAS_NBXTENSOR = False


_TOPOLOGY = {"flow": {"type": "iterative_process", "loop": {"components": ["denoiser"]}},
             "components": {"denoiser": {"interface": {"inputs": ["guidance"]}}}}


def _denoiser(root, guidance_mode):
    (root / "components" / "denoiser").mkdir(parents=True, exist_ok=True)
    (root / "components" / "denoiser" / "profile.json").write_text(json.dumps({"config": {
        "guidance_mode": guidance_mode, "cfg_formula": "uncond_plus_scale_diff"}}))


def _the_plan_counts_every_pass(request_batch, root):
    """Three images of one request, planned at the passes their guidance makes (contract 2.2, `guidances`)."""
    def planned(defaults, **asked):
        return request_batch(types.SimpleNamespace(num_images=3, **asked), defaults, 1, _TOPOLOGY, root)
    _denoiser(root, "cfg")
    sana = {"guidance_scale": 4.5, "guidances": {"default": "classifier_free", "classifier_free": {"guidance_scale": 4.5},
            "skipped_attention": {"scale": 2.0, "off_at_most": 0.0, "layers": [8], "schedulers": ["flow_euler"]}}}
    assert planned(sana) == (6, 2)
    assert planned(sana, pag_scale=2.0) == (9, 3)
    assert planned(sana, pag_scale=0.0) == (6, 2)
    assert planned(sana, pag_scale=2.0, cfg=1.0) == (9, 3)          # it guides at the text's neutral scale too (NVlabs/Sana)
    assert planned(sana, pag_scale=0.0, cfg=1.0) == (3, None)
    assert planned({**sana, "guidances": {**sana["guidances"], "default": "skipped_attention"}}) == (9, 3)
    _denoiser(root, "embedded")
    flex = {"guidance_scale": 3.5, "guidances": {"default": "embedded", "embedded": {}, "classifier_free": {
            "guidance_scale": 4.0, "num_inference_steps": 25, "off_at_most": 1.0}}}
    assert planned(flex) == (3, None)
    assert planned(flex, guidance_mode="classifier_free") == (6, 2)
    assert planned(flex, negative_prompt="blurry") == (6, 2)
    assert planned(flex, guidance_mode="classifier_free", cfg=1.0) == (3, None)


def test_every_single_flag_in_request_options_is_declared_by_a_family(tmp_path):
    """General ORCH guard (28155): every single-flag entry in request_options.FLAGS is in a family YAML,
    and real request_options.settle() honors container-declared image & upscaler options."""
    import yaml
    from neurobrix.core.runtime import request_options as ro

    declared = set()
    fam_dir = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config" / "families"
    for yf in fam_dir.glob("*.yml"):
        data = yaml.safe_load(yf.read_text(encoding="utf-8")) or {}
        inp = data.get("inputs") or {}
        if isinstance(inp, dict):
            for sec in ("required", "optional"):
                for f in inp.get(sec) or []:
                    if isinstance(f, str):
                        declared.add(f)
                    elif isinstance(f, dict) and "flag" in f:
                        declared.add(f["flag"])
                    elif isinstance(f, list):
                        declared.update(x for x in f if isinstance(x, str))

    missing = {k: v for k, v in ro.FLAGS.items() if "/" not in v and v not in declared}
    assert missing == {}, f"FLAGS entries missing from family YAMLs: {missing}"

    # Real settle() on a container declaring all image options (at root of defaults!)
    _denoiser(tmp_path, "cfg")
    img_defaults = {
        "guidance_scale": 4.5,
        "guidances": {"default": "classifier_free", "skipped_attention": {"scale": 2.0}, "classifier_free": {"guidance_scale": 7.0}},
        "decoders": {"default": "vae", "choices": ["vae", "consistency_decoder"]},
        "schedulers": {"default": "dpm_solver", "sa_solver": {"module": "scheduler_sa_solver", "num_inference_steps": 25, "guidance_scale": 3.0}},
        "styles": [{"name": "anime", "prompt": "{prompt}, anime", "negative_prompt": "blurry"}],
        "cfg_normalization": 0.0,
        "cfg_truncation": 1.0,
        "guidance_interval": {"schedulers": ["flow_dpm_solver"], "bounds": [0.0, 1.0]},
    }
    img_model = ro.model_of(tmp_path, {"model_name": "img-test", "family": "image"}, _TOPOLOGY, img_defaults)
    img_given = {
        "prompt": "a cat", "num_images": 2, "pag_scale": 2.0, "guidance_mode": "classifier_free",
        "decoder": "consistency_decoder", "scheduler": "sa_solver", "flow_shift": 3.0,
        "style": "anime", "cfg_normalization": 1.0, "cfg_truncation": 0.8, "guidance_interval": "0.1,0.9",
        "negative_prompt": "bad",
    }
    assert ro.settle(img_model, img_given).unread == ()

    # Container that declares NONE of them marks them unread with info line (no silent accept)
    plain_model = ro.model_of(tmp_path, {"model_name": "plain-img", "family": "image"}, {"flow": {"type": "iterative_process", "loop": {"components": []}}, "components": {}}, {})
    res_plain = ro.settle(plain_model, {"prompt": "a cat", "pag_scale": 2.0, "decoder": "consistency_decoder"})
    assert "pag_scale" in res_plain.unread and "decoder" in res_plain.unread

    # Real settle() on upscaler with video/tiling options
    up_topo = {"flow": {"type": "forward_pass"}, "components": {"upscaler": {}}}
    up_model = ro.model_of(tmp_path, {"model_name": "up-test", "family": "upscaler"}, up_topo, {})
    up_given = {
        "input_image": "a.png", "outscale": 3.5, "alpha_upsampler": "bicubic", "ext": "png",
        "tile": 256, "tile_pad": 16, "tile_overlap": 32, "pre_pad": 10,
        "patches_size": 192, "padding": 24, "pad_size": 15,
    }
    assert ro.settle(up_model, up_given).unread == ()


def test_c9_c10_c27_c28_c30_image_guidance_helpers():
    from neurobrix.core.module.vision.image_guidance import (
        apply_prompt_style, apply_truncated_norm_cfg,
        build_skip_self_attention_mask, combine_pag_guidance,
        guidance_interval_active, parse_guidance_interval,
        resolve_embedded_or_cfg_guidance, resolve_pag_config,
    )

    # C9: Sana PAG (at root of defaults)
    defaults = {
        "guidances": {
            "skipped_attention": {
                "schedulers": ["flow_dpm_solver"], "scale": 2.0, "layers": [8],
                "off_at_most": 1.0, "from_time": {"default": 0.0, "sequential": 0.5},
            }
        }
    }
    pag = resolve_pag_config(defaults, {"global.pag_scale": 2.5}, scheduler_name="flow_dpm_solver")
    assert pag == {"scale": 2.5, "layers": [8], "from_time": 0.0}
    assert resolve_pag_config(defaults, {"global.pag_scale": 1.0}, scheduler_name="flow_dpm_solver") is None
    assert resolve_pag_config(defaults, {"global.pag_scale": 2.0}, scheduler_name="flow_euler") is None

    mask = build_skip_self_attention_mask(3, 20, [2], [8])
    assert mask.shape == (3, 20) and mask.dtype == np.int64
    assert mask[0].sum() == 0 and mask[1].sum() == 0 and mask[2, 8] == 1 and mask[2].sum() == 1

    vu = np.ones((1, 4), dtype=np.float32)
    vc = np.full((1, 4), 3.0, dtype=np.float32)
    vp = np.full((1, 4), 2.0, dtype=np.float32)
    np.testing.assert_allclose(combine_pag_guidance(vu, vc, vp, guidance_scale=4.5, pag_scale=2.0), 12.0)

    # C10: Flex.1-alpha guidance_embedding_switch (root of defaults)
    flex_defaults = {
        "guidances": {
            "default": "embedded",
            "classifier_free": {"guidance_scale": 7.0, "num_inference_steps": 28, "off_at_most": 1.00001, "formula": "uncond_plus_scale_diff"},
        }
    }
    emb = resolve_embedded_or_cfg_guidance(flex_defaults, {})
    assert emb["mode"] == "embedded" and emb["use_guidance_embedding"] == 1 and emb["do_cfg"] is False
    cf = resolve_embedded_or_cfg_guidance(flex_defaults, {"global.guidance_mode": "classifier_free"})
    assert cf["mode"] == "classifier_free" and cf["use_guidance_embedding"] == 0 and cf["do_cfg"] is True and cf["guidance_scale"] == 7.0

    # C28: Z-Image-Turbo CFG norm & truncation (t_norm = (1000 - t)/1000 increasing 0 -> 1)
    pos = np.array([[3.0, 4.0]], dtype=np.float32)
    neg = np.array([[0.0, 0.0]], dtype=np.float32)
    guided = apply_truncated_norm_cfg(pos, neg, guidance_scale=4.0, cfg_normalization=1.0, cfg_truncation=0.8, t_norm=0.5)
    np.testing.assert_allclose(np.linalg.norm(guided), 5.0, rtol=1e-5)
    trunc = apply_truncated_norm_cfg(pos, neg, guidance_scale=4.0, cfg_normalization=1.0, cfg_truncation=0.8, t_norm=0.9)
    np.testing.assert_allclose(trunc, pos)

    # C30: Sana guidance_interval (strict lo < sigma < hi)
    lo, hi = parse_guidance_interval("0.2,0.8")
    assert (lo, hi) == (0.2, 0.8)
    assert guidance_interval_active(0.5, (lo, hi), scheduler_name="flow_dpm_solver", supported_schedulers=["flow_dpm_solver"]) is True
    assert guidance_interval_active(0.2, (lo, hi), scheduler_name="flow_dpm_solver", supported_schedulers=["flow_dpm_solver"]) is False
    assert guidance_interval_active(0.8, (lo, hi), scheduler_name="flow_dpm_solver", supported_schedulers=["flow_dpm_solver"]) is False


    styles = [{"name": "anime", "prompt": "{prompt}, anime style", "negative_prompt": "blurry, "}]
    p_out, n_out = apply_prompt_style("a cat", "ugly", "anime", styles)
    assert p_out == "a cat, anime style" and n_out == "blurry, ugly"


def test_c11_c12_masked_start_modes_and_consistency_decoder():
    from neurobrix.core.module.vision.masked_start_modes import (
        blend_masked_latents, consistency_decode_loop, crop_reference_right_half,
        prepare_inpaint_mask, prepare_reference_canvas, resolve_decoder_choice,
        resolve_masked_start_mode, squared_cosine_alphas_cumprod,
    )

    assert resolve_masked_start_mode(has_input_image=True, has_mask_image=True, has_reference_image=False) == "inpaint"
    assert resolve_masked_start_mode(has_input_image=False, has_mask_image=False, has_reference_image=True) == "reference"
    with pytest.raises(ValueError):
        resolve_masked_start_mode(has_input_image=True, has_mask_image=False, has_reference_image=False)

    raw_mask = np.zeros((32, 32), dtype=np.uint8)
    raw_mask[:, 16:] = 255
    lat_mask = prepare_inpaint_mask(raw_mask, bucket_hw=(32, 32), latent_hw=(4, 4), threshold=0.5)
    assert lat_mask.shape == (1, 1, 4, 4) and lat_mask[0, 0, 0, 0] == 0.0 and lat_mask[0, 0, 0, 3] == 1.0

    ref_img = np.full((16, 16, 3), 120, dtype=np.uint8)
    canvas_pil, ref_mask_pil, bhw = prepare_reference_canvas(ref_img, requested_hw=(16, 16), bucket_fn=lambda h, w: (h, w), canvas_color=255)
    canvas, ref_mask = np.asarray(canvas_pil), np.asarray(ref_mask_pil)
    assert bhw == (16, 32) and int(canvas[0, 0, 0]) == 120 and int(canvas[0, 20, 0]) == 255
    assert int(ref_mask[0, 0]) == 0 and int(ref_mask[0, 20]) == 255

    blended = blend_masked_latents(np.ones((1, 4, 4, 4), dtype=np.float32), np.zeros((1, 4, 4, 4), dtype=np.float32), lat_mask)
    assert float(blended[0, 0, 0, 0]) == 0.0 and float(blended[0, 0, 0, 3]) == 1.0

    wide = np.zeros((16, 32, 3), dtype=np.uint8)
    wide[:, 16:, :] = 200
    right = np.asarray(crop_reference_right_half(wide, requested_hw=(16, 16)))
    assert right.shape == (16, 16, 3) and int(right.min()) == 200

    # C12: consistency decoder at root of defaults
    defaults = {"decoders": {"default": "vae", "choices": ["vae", "consistency_decoder"]}}
    assert resolve_decoder_choice(defaults, {"global.decoder": "consistency_decoder"}) == "consistency_decoder"
    ac = squared_cosine_alphas_cumprod(1024, 0.008, 0.999)
    assert ac.shape == (1024,) and 0.0 < float(ac[-1]) < float(ac[0]) < 1.0

    seen_t = []
    def fake_unet(sample, t_val):
        seen_t.append(int(t_val))
        return np.zeros((sample.shape[0], 6, sample.shape[2], sample.shape[3]), dtype=np.float32)

    cd_cfg = {
        "latents_mean": [0.0, 0.0, 0.0, 0.0], "latents_std": [1.0, 1.0, 1.0, 1.0], "upsample": 2,
        "timesteps": [1008, 512], "num_train_timesteps": 1024,
        "betas": {"family": "squared_cosine", "offset": 0.008, "max": 0.999}, "sigma_data": 0.5, "sample_channels": 3,
    }
    out = consistency_decode_loop(np.ones((1, 4, 4, 4), dtype=np.float32), cd_cfg, run_unet=fake_unet, draw_noise_f16=lambda sh: np.zeros(sh, dtype=np.float16))
    assert seen_t == [1008, 512] and out.shape == (1, 3, 8, 8)


def test_c13_c21_c22_c23_c24_upscale_tiling_io_and_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from neurobrix.core.module.vision.upscale_io import (
        apply_outscale_lanczos4, finalize_upscale_image, read_upscale_source,
        save_upscale_image, upscale_alpha_channel, upscale_video_file,
    )
    from neurobrix.core.module.vision.upscale_patches import (
        resolve_tile_spec, run_average_overlap_tiles, run_crop_margin_tiles, run_over_patches,
    )
    from neurobrix.core.module.vision.upscale_pipeline import compute_upscale_plan_hw, container_upscale_scale, run_upscale_path

    img_f = np.linspace(0, 1, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    np.testing.assert_array_equal(apply_outscale_lanczos4(img_f, target_w=24, target_h=24), cv2.resize(img_f, (24, 24), interpolation=cv2.INTER_LANCZOS4))

    rgba16 = np.zeros((8, 8, 4), dtype=np.uint16)
    rgba16[..., 0], rgba16[..., 3] = 40000, 65535
    p_in = tmp_path / "in16.png"
    cv2.imwrite(str(p_in), rgba16[:, :, [2, 1, 0, 3]])
    rgb01, alpha01, meta = read_upscale_source(p_in)
    assert meta.bit_depth == 16 and meta.has_alpha and alpha01 is not None
    up_a = upscale_alpha_channel(alpha01, run_rgb_01=lambda x: np.repeat(np.repeat(x, 2, axis=0), 2, axis=1), net_scale=2, alpha_upsampler="bicubic")
    up_rgb = np.repeat(np.repeat(rgb01, 2, axis=0), 2, axis=1)
    arr_out, ext_out = finalize_upscale_image(up_rgb, up_a, meta, net_scale=2, outscale=None, ext="jpg")
    assert ext_out == "png" and arr_out.dtype == np.uint16 and save_upscale_image(arr_out, tmp_path / "out16.png").is_file()

    # C24: HAT/Real-ESRGAN crop_margin vs SwinIR/DRCT average_overlap vs ai-forever patches + Prism planned_tile_hw
    inp = np.random.default_rng(7).random((1, 3, 32, 32), dtype=np.float32)
    up2 = lambda x: np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
    ref = up2(inp)
    np.testing.assert_allclose(run_crop_margin_tiles(inp, scale=2, tile=16, tile_pad=4, run=up2), ref, atol=1e-5)
    np.testing.assert_allclose(run_average_overlap_tiles(inp, scale=2, tile=16, tile_overlap=4, run=up2), ref, atol=1e-5)
    np.testing.assert_allclose(run_over_patches(inp, {"mode": "patches", "size": 16, "padding": 4, "pad_size": 4}, 2, up2), ref, atol=1e-5)
    bad_cache = tmp_path / "bad_tile_cache"
    (bad_cache / "modules" / "processor").mkdir(parents=True)
    (bad_cache / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"type": "upscaler_image", "exif_transpose": False, "do_rescale": True, "rescale_factor": 1.0 / 255.0, "do_pad": False, "border_pad": 0, "patches": None, "tiling": {"join": "crop", "multiple_of": 8, "margin": 8, "pre_pad": None}}))
    with pytest.raises(Exception):
        resolve_tile_spec(bad_cache, {"global.tile": 18})
    # Prism planned_tile_hw matches tile size
    assert compute_upscale_plan_hw(512, 512, bad_cache, {"tile": 64}) == (80, 80)

    # C23: folder batch + video with audio
    in_dir, out_dir = tmp_path / "folder_in", tmp_path / "folder_out"
    in_dir.mkdir()
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(in_dir / name), np.full((8, 8, 3), 128, dtype=np.uint8))
    cache = tmp_path / "cache"
    (cache / "modules" / "processor").mkdir(parents=True)
    (cache / "modules" / "processor" / "preprocessor_config.json").write_text(
        json.dumps({"type": "upscaler_image", "exif_transpose": False, "do_rescale": True, "rescale_factor": 1.0 / 255.0, "do_pad": False, "border_pad": 0, "patches": None})
    )
    (cache / "runtime").mkdir(parents=True, exist_ok=True)
    (cache / "runtime" / "defaults.json").write_text(json.dumps({"output_range": [0.0, 1.0], "output_processing": {"clamp_before_normalize": True, "clamp_range": [0.0, 1.0], "normalize": True, "gamma_correction": 1.0, "rounding": "nearest_even"}}))
    saved_files = run_upscale_path(in_dir, out_dir, cache, net_scale=2, run_fn=lambda arr, ov: up2(arr), options={"ext": "png"})
    assert [p.name for p in saved_files] == ["a.png", "b.png"]

    vid_in, vid_out = tmp_path / "clip.mp4", tmp_path / "clip_up.mp4"
    rc = subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=16x16:d=0.2:r=10",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2", "-shortest",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(vid_in)],
        capture_output=True,
    )
    if rc.returncode == 0:
        res_v = upscale_video_file(vid_in, vid_out, upscale_frame_rgb=lambda fr: cv2.resize(fr, (32, 32), interpolation=cv2.INTER_NEAREST))
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(res_v)], capture_output=True, text=True)
        assert "audio" in probe.stdout


def test_c17_c18_iddpm_respace_and_amendment54_scheduler_choice(tmp_path):
    from neurobrix.core.module.scheduler.sasolver_iddpm import iddpm_respaced_timesteps, resolve_scheduler_choice
    from neurobrix.core.module.scheduler.solver import solver_of

    # Exact respace.py cumulative float64 stride rounding
    assert iddpm_respaced_timesteps(1000, 1) == [0]
    assert iddpm_respaced_timesteps(1000, 5) == [0, 250, 500, 749, 999]

    iddpm_cfg = {
        "_class_name": "IDDPMScheduler",
        "num_train_timesteps": 1000, "scheduler_state_dtype": "float32", "noise_dtype": "float32",
        "latents_dtype": "float32", "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
        "trained_betas": None, "timestep_spacing": "linspace", "steps_offset": 0,
        "rescale_betas_zero_snr": False, "prediction_type": "epsilon",
        "clip_sample": True, "variance_type": "learned_range",
        "guided_channels": 3, "noise_batch": "pair", "text_mask": False,
    }
    sol = solver_of(iddpm_cfg, "test")
    assert sol.keeps_variance is True and sol.guided_channels == 3
    sol.set_timesteps(5)
    assert list(sol.timesteps) == [999, 749, 500, 250, 0]
    plan = sol.plan()
    assert plan.learned_var is not None and plan.draws == 1

    # Amendment 54 §3 schedulers schema at root of pkg.defaults
    (tmp_path / "modules" / "scheduler_sa_solver").mkdir(parents=True)
    sa_cfg = {**iddpm_cfg, "use_flow_sigmas": True, "flow_shift": 1.0}
    (tmp_path / "modules" / "scheduler_sa_solver" / "scheduler_config.json").write_text(json.dumps(sa_cfg))
    pkg = types.SimpleNamespace(
        cache_path=tmp_path,
        defaults={"schedulers": {"default": "dpm_solver", "sa_solver": {"module": "scheduler_sa_solver", "num_inference_steps": 25, "guidance_scale": 3.0}}},
    )
    cfg_ov, _, d_steps, d_cfg, info = resolve_scheduler_choice(pkg, "sa_solver", 3.0, explicit_steps=False, explicit_cfg=False)
    assert d_steps == 25 and d_cfg == 3.0 and cfg_ov["flow_shift"] == 3.0 and info == []
    with pytest.raises(Exception):
        resolve_scheduler_choice(pkg, "unknown_sched", None, explicit_steps=False)


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch branch test")
def test_pytorch_branch_iddpm_3ch_cfg_pag_and_prism_cpu(tmp_path):
    import torch
    from neurobrix.core.module.scheduler.solver import solver_of
    from neurobrix.pytorch import run_stream
    from neurobrix.pytorch.core.cfg.engine import CFGEngine
    from neurobrix.pytorch.core.module.scheduler.stepper import SchedulerStepper
    from neurobrix.pytorch.prism.request_config import request_batch

    cfg = {
        "_class_name": "IDDPMScheduler",
        "num_train_timesteps": 1000, "scheduler_state_dtype": "float32", "noise_dtype": "float32",
        "latents_dtype": "float32", "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
        "trained_betas": None, "timestep_spacing": "linspace", "steps_offset": 0,
        "rescale_betas_zero_snr": False, "prediction_type": "epsilon",
        "clip_sample": False, "variance_type": "learned_range",
        "guided_channels": 3, "noise_batch": "pair", "text_mask": False,
    }
    stepper = SchedulerStepper(solver_of(cfg, "test"))
    stepper.set_timesteps(4)
    run_stream.set_run_seed(7)
    nxt = stepper.step(torch.randn(1, 8, 4, 4), torch.randn(1, 4, 4, 4))
    assert nxt.shape == (1, 4, 4, 4) and torch.isfinite(nxt).all()

    # IDDPM guided_channels=3: only first 3 channels are guided, channels 3..7 come from cond
    (tmp_path / "components" / "denoiser").mkdir(parents=True, exist_ok=True)
    (tmp_path / "components" / "denoiser" / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "embedded", "cfg_formula": "uncond_plus_scale_diff"}}))
    vr = types.SimpleNamespace(resolved={})
    ctx = types.SimpleNamespace(variable_resolver=vr, pkg=types.SimpleNamespace(cache_path=tmp_path, defaults={}), modules={"scheduler": stepper})
    eng = CFGEngine(ctx, lambda *a: None, lambda *a: None)
    uncond = torch.zeros(1, 8, 2, 2)
    cond = torch.ones(1, 8, 2, 2)
    _, _, pred3 = eng.combined_passes("denoiser", (uncond, cond), 4.5, None)
    assert torch.allclose(pred3[:, :3], torch.full((1, 3, 2, 2), 4.5))
    assert torch.allclose(pred3[:, 3:], torch.ones(1, 5, 2, 2))

    # PAG 3 passes
    vu, vc, vp = torch.ones(1, 4), torch.full((1, 4), 3.0), torch.full((1, 4), 2.0)
    _, _, pred_pag = eng.combined_passes("denoiser", (vu, vc, vp), 4.5, None, pag_scale=2.0)
    assert torch.allclose(pred_pag, torch.full((1, 4), 12.0))

    _the_plan_counts_every_pass(request_batch, tmp_path)


@pytest.mark.skipif(not _HAS_NBXTENSOR, reason="Triton/nbxtensor branch test")
def test_triton_branch_iddpm_pag_and_prism_cpu(tmp_path):
    from neurobrix.triton.cfg.engine import TritonCFGEngine
    from neurobrix.triton.prism.request_config import request_batch

    class _CpuNbxTensor:
        def __init__(self, arr):
            self._a = np.asarray(arr, dtype=np.float32)
            self.shape = self._a.shape
        def float(self):
            return self
        def numpy(self):
            return self._a
        def __add__(self, o):
            return _CpuNbxTensor(self._a + (o._a if isinstance(o, _CpuNbxTensor) else o))
        def __sub__(self, o):
            return _CpuNbxTensor(self._a - (o._a if isinstance(o, _CpuNbxTensor) else o))
        def __mul__(self, o):
            return _CpuNbxTensor(self._a * (o._a if isinstance(o, _CpuNbxTensor) else o))
        __rmul__ = __mul__

    vr = types.SimpleNamespace(resolved={"global.cfg_normalization": 1.0})
    eng = TritonCFGEngine(types.SimpleNamespace(variable_resolver=vr, pkg=types.SimpleNamespace(cache_path=".", defaults={}), modules={}), lambda *a: None, lambda *a: None)
    vu = _CpuNbxTensor(np.ones((1, 4), dtype=np.float32))
    vc = _CpuNbxTensor(np.full((1, 4), 3.0, dtype=np.float32))
    vp = _CpuNbxTensor(np.full((1, 4), 2.0, dtype=np.float32))
    _, _, pred = eng.combined_passes("denoiser", (vu, vc, vp), 4.5, None, pag_scale=2.0)
    np.testing.assert_allclose(pred.numpy(), np.full((1, 4), 12.0, dtype=np.float32))

    _the_plan_counts_every_pass(request_batch, tmp_path)


def test_real_doors_cold_warm_c11_c27_and_http_upscaler(tmp_path):
    from PIL import Image
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs, _attach_vision_cold_inputs, _numbered_output_paths
    from neurobrix.core.runtime.resolution.latent_statistics import LatentScale
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    from neurobrix.serving.engine import InferenceEngine

    # 1. CLI run.py cold + warm door wiring
    args = types.SimpleNamespace(
        mask_image="m.png", reference_image="r.png", num_images=2, pag_scale=2.5,
        guidance_mode="classifier_free", decoder="consistency_decoder", scheduler="sa_solver",
        flow_shift=3.0, style="anime", cfg_normalization=1.0, cfg_truncation=0.8,
        guidance_interval="0.1,0.9",
    )
    cold, warm = {}, {}
    _attach_vision_cold_inputs(args, cold)
    _attach_optional_warm_kwargs(args, warm)
    assert cold["global.pag_scale"] == 2.5 and cold["global.guidance_interval"] == "0.1,0.9"
    assert warm["mask_path"] == os.path.abspath("m.png") and warm["reference_image"] == os.path.abspath("r.png") and warm["num_images"] == 2

    # 2. C27 real _resolve_loop_state with 16-channel state, num_images=2, seed=42, batch_image_index=0 vs 1
    class _FakeHandler(IterativeSteps):
        def __init__(self, vr, pkg):
            self.ctx = types.SimpleNamespace(variable_resolver=vr, pkg=pkg, modules={}, binned_request=None)
        @staticmethod
        def _draw_run_stream_like(shape, like):
            return np.random.default_rng(99).standard_normal(tuple(shape)).astype(np.float32)
        @staticmethod
        def _numpy_to_branch_tensor(arr):
            return np.asarray(arr, dtype=np.float32)
        @staticmethod
        def _from_numpy_on_device(arr, like):
            return np.asarray(arr, dtype=np.float32)
        @staticmethod
        def _to_numpy_f32(t):
            return np.asarray(t, dtype=np.float32)
        @staticmethod
        def _restore_frame_start(state):
            return state

    base_16ch = np.zeros((1, 16, 8, 8), dtype=np.float32)
    def _mk_vr(idx):
        res = {"global.latents": base_16ch, "global.num_images": 2, "global.seed": 42, "global.batch_image_index": idx}
        return types.SimpleNamespace(resolved=res, get=lambda k, default=None: res.get(k, default), set=lambda k, v: res.__setitem__(k, v))
    pkg_empty = types.SimpleNamespace(defaults={}, topology={"flow": {"loop": {"components": []}}}, cache_path=tmp_path)
    s0 = _FakeHandler(_mk_vr(0), pkg_empty)._resolve_loop_state("global.latents")
    s1 = _FakeHandler(_mk_vr(1), pkg_empty)._resolve_loop_state("global.latents")
    np.testing.assert_array_equal(s0, base_16ch)
    assert s1.shape == base_16ch.shape and not np.array_equal(s0, s1)
    assert not np.allclose(s0, s1)

    # 3. C11 real path: _init_masked_start -> _condition_masked_start_latents -> _step_with_masked_keep -> _crop_reference_if_needed
    ref_path = tmp_path / "ref.png"
    Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(ref_path)
    (tmp_path / "components" / "dit").mkdir(parents=True)
    (tmp_path / "components" / "dit" / "profile.json").write_text(
        json.dumps({"config": {"masked_start": {"mask": {"threshold": 0.5}, "reference": {"canvas_color": 255}}}})
    )
    pix_res = {"global.reference_image": str(ref_path), "global.height": 64, "global.width": 64}
    pix_vr = types.SimpleNamespace(resolved=pix_res, get=lambda k, default=None: pix_res.get(k, default), set=lambda k, v: pix_res.__setitem__(k, v))
    pix_pkg = types.SimpleNamespace(defaults={"strength": 1.0}, topology={"flow": {"loop": {"components": ["dit"]}}}, cache_path=tmp_path)
    ph = _FakeHandler(pix_vr, pix_pkg)
    ph._init_masked_start()
    assert ph._masked_start_mode == "reference" and pix_res["global.height"] == 64 and pix_res["global.width"] == 128
    assert pix_res["global.image"].shape == (1, 3, 64, 128)
    fake_drv = types.SimpleNamespace(
        timesteps=[100, 50], init_noise_sigma=1.0,
        set_begin_index=lambda idx: None,
        add_noise=lambda z, n: z,
        step=lambda mo, x: np.full((1, 4, 8, 16), 5.0, dtype=np.float32),
    )
    assert _numbered_output_paths("out.png", 1) == ["out.png"]
    assert _numbered_output_paths("/tmp/out.png", 3) == ["/tmp/out_0.png", "/tmp/out_1.png", "/tmp/out_2.png"]
    vae_lat = np.zeros((1, 8, 8, 16), dtype=np.float32)
    noise = np.ones((1, 4, 8, 16), dtype=np.float32)
    ls = LatentScale(channels=4, scale=0.18215, shift=None, mean=None, std=None)
    ph._condition_masked_start_latents(vae_lat, noise, fake_drv, strength=1.0, scale=ls, state_key="global.latents")
    assert ph._masked_start_init_latents.shape == (1, 4, 8, 16)
    stepped = ph._step_with_masked_keep(fake_drv, None, noise, step_idx=0, num_steps=2)
    assert float(ph._masked_start_unguided_state[0, 0, 0, 0]) == 5.0
    assert float(stepped[0, 0, 0, 0]) == 0.0 and float(stepped[0, 0, 0, 15]) == 5.0
    pix_res["vae.output_0"] = np.full((1, 3, 64, 128), 0.5, dtype=np.float32)
    ph._crop_reference_if_needed(["vae"])
    assert pix_res["vae.output_0"].shape == (1, 3, 64, 64)

    # 4. Real HTTP upscaler advanced path -> InferenceEngine.save_output writes 3x PNG on disk
    try:
        import cv2
    except ImportError:
        return
    up_in = tmp_path / "in8.png"
    cv2.imwrite(str(up_in), np.full((8, 8, 3), 180, dtype=np.uint8))
    up_cache = tmp_path / "up_cache"
    (up_cache / "modules" / "processor").mkdir(parents=True)
    (up_cache / "modules" / "processor" / "preprocessor_config.json").write_text(
        json.dumps({"type": "upscaler_image", "exif_transpose": False, "do_rescale": True, "rescale_factor": 1.0 / 255.0, "do_pad": False, "border_pad": 0, "patches": None})
    )
    (up_cache / "runtime").mkdir(parents=True, exist_ok=True)
    (up_cache / "runtime" / "defaults.json").write_text(json.dumps({"output_range": [0.0, 1.0], "output_processing": {"clamp_before_normalize": True, "clamp_range": [0.0, 1.0], "normalize": True, "gamma_correction": 1.0, "rounding": "nearest_even"}}))
    (up_cache / "components" / "sr").mkdir(parents=True)
    (up_cache / "components" / "sr" / "profile.json").write_text(json.dumps({"config": {"upscale": 2}}))
    eng = object.__new__(InferenceEngine)
    eng._family = "upscaler"
    eng._pkg = types.SimpleNamespace(cache_path=up_cache, topology={"components": {"sr": {}}, "flow": {}, "connections": [{"from": "global.pixel_values", "to": "sr.input"}]})
    class _FakeExec:
        def execute(self, inp):
            arr = next(iter(inp.values()))
            return {"out": types.SimpleNamespace(numpy=lambda: np.repeat(np.repeat(arr, 2, axis=2), 2, axis=3))}
    eng._executor = _FakeExec()
    prebuilt = eng._maybe_run_http_upscaler_advanced({"global.pixel_values": None}, {"image_path": str(up_in), "outscale": 3.0})
    assert "_prebuilt_bytes" in prebuilt
    out_png = tmp_path / "out_3x.png"
    saved = eng.save_output(prebuilt, str(out_png))
    written = cv2.imread(saved)
    assert written is not None and written.shape[:2] == (24, 24)


def test_request_inputs_preserves_mask_path_for_non_vace_and_routes_vace(tmp_path, monkeypatch):
    from neurobrix.serving.engine import InferenceEngine, _ReadKeys

    eng = object.__new__(InferenceEngine)
    eng._settle = lambda prompt, kwargs, asked=None: "inpaint"
    eng._container = types.SimpleNamespace(_cache_path=tmp_path)
    eng._pkg = types.SimpleNamespace(
        topology={"flow": {"type": "iterative_process"}, "components": {}},
        manifest={"model_name": "pixart-test"},
        defaults={"height": 512, "width": 512},
    )

    # Non-VACE: prepare_vace_inputs returns None -> global.mask_path is preserved for PixArt inpaint
    mask_file = str(tmp_path / "mask.png")
    inputs_non_vace, _ = eng._request_inputs("a cat", _ReadKeys({"mask_path": mask_file}))
    assert inputs_non_vace["global.mask_path"] == mask_file

    # VACE: prepare_vace_inputs consumes mask_path and returns a non-None result -> not duplicated into global.mask_path
    import neurobrix.core.module.vision.vace_inputs as vace_mod
    seen = {}
    def _fake_vace(cache_path, topo, defaults, name, inp, **kw):
        seen["mask_path"] = kw.get("mask_path")
        inp["global.vace_context"] = "built"
        return {"vace": True}
    monkeypatch.setattr(vace_mod, "prepare_vace_inputs", _fake_vace)
    inputs_vace, _ = eng._request_inputs("a cat", _ReadKeys({"mask_path": mask_file}))
    assert seen["mask_path"] == mask_file
    assert inputs_vace.get("global.vace_context") == "built"
    assert "global.mask_path" not in inputs_vace


def test_http_route_forwards_mask_path_and_window_model_ignores_pre_pad(tmp_path, caplog, monkeypatch):
    import base64, io, logging
    from PIL import Image
    from neurobrix.serving.engine import InferenceEngine, _ReadKeys
    from neurobrix.serving.openai_api import routes as RT
    from neurobrix.core.module.vision.upscale_pipeline import upscale_rgb_array

    # Real HTTP /v1/images/generations route with mask_image -> mask_path -> InferenceEngine._request_inputs
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (128, 128, 128)).save(buf, format="PNG")
    b64_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    out_png = tmp_path / "out.png"
    out_png.write_bytes(buf.getvalue())
    eng = object.__new__(InferenceEngine)
    eng._family = "image"
    eng._settle = lambda prompt, kwargs, asked=None: "img2img"
    eng._container = types.SimpleNamespace(_cache_path=tmp_path)
    (tmp_path / "components" / "dit").mkdir(parents=True, exist_ok=True)
    (tmp_path / "components" / "dit" / "profile.json").write_text(json.dumps({"config": {"masked_start": {"method": "keep"}}}))
    eng._pkg = types.SimpleNamespace(
        cache_path=tmp_path,
        topology={"flow": {"type": "iterative_process", "loop": {"components": ["dit"]}}, "components": {"dit": {}}},
        manifest={"model_name": "pixart-test", "family": "image"},
        defaults={"height": 512, "width": 512, "strength": 0.8},
    )
    captured = {}
    class _Served:
        family = "image"
        def mode_with(self, ext, prompt_only=False): return "img2img"
        def mode_arg(self, m): return {"mode": m}
        def refusal(self, m): return None
    def _call_engine(method, params):
        kw = dict(params)
        kw.pop("image_path", None)
        dest = kw.pop("output_path", None) or kw.pop("output", None) or str(out_png)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(buf.getvalue())
        inp, _ = eng._request_inputs(kw.pop("prompt", ""), _ReadKeys(kw))
        captured["inputs"] = inp
        return {"output_path": str(dest)}
    dm = types.SimpleNamespace(_engine=eng, served_name=lambda: "pixart-test", _call_engine=_call_engine)
    monkeypatch.setattr(RT, "Served", lambda e: _Served())
    monkeypatch.setattr(RT, "_run", lambda door, h, method, work, **k: (types.SimpleNamespace(op_id="x"), work()))
    door = types.SimpleNamespace(daemon=dm, spool_root=tmp_path, settings={})
    resp = RT.images_generations(door, types.SimpleNamespace(), {"model": "pixart-test", "prompt": "a cat", "input_image": b64_png, "mask_image": b64_png, "response_format": "b64_json"})
    assert "data" in resp and "global.mask_path" in captured["inputs"]

    # Window-aligned model (SwinIR: do_pad=True, tiling.pre_pad=None) ignores --pre-pad with an info log
    swin_cache = tmp_path / "swin_cache"
    (swin_cache / "modules" / "processor").mkdir(parents=True)
    (swin_cache / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({
        "type": "upscaler_image", "exif_transpose": False, "do_rescale": True, "rescale_factor": 1.0 / 255.0,
        "do_pad": True, "pad_size": 8, "pad_when_aligned": False, "pad_mode": "reflect", "border_pad": 0, "patches": None,
        "tiling": {"join": "average", "margin": 8, "multiple_of": 8, "pre_pad": None},
    }))
    (swin_cache / "runtime").mkdir(parents=True, exist_ok=True)
    (swin_cache / "runtime" / "defaults.json").write_text(json.dumps({
        "output_range": [0.0, 1.0],
        "output_processing": {"clamp_before_normalize": True, "clamp_range": [0.0, 1.0], "normalize": True, "gamma_correction": 1.0, "rounding": "nearest_even"},
    }))
    seen = []
    def _run(arr, ov):
        seen.append(tuple(arr.shape))
        return np.repeat(np.repeat(arr, 2, axis=2), 2, axis=3)
    with caplog.at_level(logging.INFO):
        upscale_rgb_array(np.zeros((42, 54, 3), dtype=np.float32), swin_cache, 2, _run, {"pre_pad": 10})
    assert seen == [(1, 3, 48, 56)]
    assert any("--pre-pad=10 ignored" in r.message for r in caplog.records)
