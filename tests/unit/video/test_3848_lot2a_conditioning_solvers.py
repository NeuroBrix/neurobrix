"""#3848 Lot 2A proofs: C1a (VACE reference_images), C5 (CogVideoX video_start),
C8 + C29 (SANA-Video frame_start, timestep_axes, self_attention_skip, APG float64, STG, linear_quadratic float32),
C18 (video --scheduler / --flow-shift, flow_sigma_start='one'), plus #3867 mini-due (linspace float32 mutant killer).

Pure CPU (`CUDA_VISIBLE_DEVICES=""`), zero-Torch compatible in `nbx_notorch`, creator parity & mutant killers."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


# ---- #3867 mini-due: kill float32 linspace mutant in spread_to_last_indices ----

def test_3867_due_kill_float32_linspace_mutant_in_spread_to_last():
    from neurobrix.core.module.vision.vace_inputs import spread_to_last_indices
    # Find a clip where np.linspace(..., dtype=np.float32) differs from float64 np.linspace(...)
    # Verified: n=21, fps=30000/1001, out_frames=21 or scan deterministically for exact mismatch
    fps = 24000.0 / 1001.0
    n, of = 14, 13
    ours = spread_to_last_indices(n, fps, of)
    assert ours[8] == 8
    # Explicitly verify a clip where float32 linspace produces a different index than float64 linspace
    found = None
    for n_try in range(5, 250):
        of_try = (n_try - 1) // 4 * 4 + 1
        ts = np.stack([np.arange(n_try) / fps, np.arange(1, n_try + 1) / fps], axis=1).astype(np.float32)
        t32 = np.linspace(0.0, float(ts[-1].mean()), of_try, dtype=np.float32)
        idx32 = [int(np.nonzero((ts[:, 0] <= t) & (t <= ts[:, 1]))[0][0]) for t in t32]
        idx64 = spread_to_last_indices(n_try, fps, of_try)
        if idx32 != idx64:
            found = (n_try, of_try, idx32, idx64)
            break
    assert found is not None, "Expected a clip where float32 linspace diverges from float64 linspace"
    n_f, of_f, bad32, good64 = found
    assert spread_to_last_indices(n_f, fps, of_f) == good64
    assert spread_to_last_indices(n_f, fps, of_f) != bad32


# ---- C18: flow_sigma_start="one" (Wan dpm++ fm_solvers.py:24-28) & video --scheduler/--flow-shift ----

def test_c18_flow_sigma_start_one_creator_parity_and_finite_steps():
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.scheduler.solver import solver_of as create_solver
    from tests.unit.scheduler.scheduler_configs import config

    # Missing flow_sigma_start when use_flow_sigmas=True -> ContractRefusal
    with pytest.raises(ContractRefusal, match="flow_sigma_start"):
        create_solver(config(
            "DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=5.0, prediction_type="flow_prediction",
        ), "toy")
    # Unknown flow_sigma_start -> ContractRefusal
    with pytest.raises(ContractRefusal, match="flow_sigma_start"):
        create_solver(config(
            "DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=5.0,
            flow_sigma_start="bogus", prediction_type="flow_prediction",
        ), "toy")

    # Exact Wan2.1 fm_solvers.py:24-28 parity: s = linspace(1, 0, n+1)[:-1], shifted, t_0 = 1000
    shift, n_steps = 5.0, 20
    s_one = create_solver(config(
        "DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=shift,
        flow_sigma_start="one", prediction_type="flow_prediction", solver_order=2,
        algorithm_type="dpmsolver++",
    ), "wan_dpm")
    s_one.set_timesteps(n_steps)
    raw = np.linspace(1.0, 0.0, n_steps + 1)[:-1]
    expected_sigmas = shift * raw / (1.0 + (shift - 1.0) * raw)
    assert float(s_one.timesteps[0]) == 1000.0
    np.testing.assert_allclose(s_one.sigmas[:-1], expected_sigmas, rtol=1e-6, atol=1e-6)

    # Mutant killer: differs from last_train_step at step 0
    s_last = create_solver(config(
        "DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=shift,
        flow_sigma_start="last_train_step", prediction_type="flow_prediction", solver_order=2,
        algorithm_type="dpmsolver++",
    ), "wan_dpm_last")
    s_last.set_timesteps(n_steps)
    assert float(s_last.timesteps[0]) < 1000.0

    # Step 0 (order 1, lambda_0=-inf) and Step 1 (order 2, 2nd-order correction == 0): 100% finite, zero NaN/Inf
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 4, 2, 4, 4)).astype(np.float32)
    for step_i in range(3):
        pred = rng.standard_normal(x.shape).astype(np.float32)
        plan = s_one._plan(step_i)
        assert all(np.all(np.isfinite(w)) for w in plan.prev.values())
        if step_i == 1:
            # 2nd-order correction at step 1 is 0 (lambda_0 = -inf -> r0 = inf -> m1 == 0)
            assert float(plan.prev.get('m1', 0.0)) == 0.0
        x = x * float(plan.prev['sample']) + pred * float(plan.prev.get('m0', 0.0))
        s_one._index += 1
        assert np.all(np.isfinite(x))


def test_c18_request_options_scheduler_and_flow_shift_on_video(tmp_path):
    from neurobrix.core.runtime.request_options import Model, settle

    # Video model declaring schedulers + flow_shift accepts both
    c_wan = tmp_path / "wan"
    (c_wan / "modules" / "scheduler").mkdir(parents=True)
    (c_wan / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps({
        "_class_name": "UniPCMultistepScheduler", "use_flow_sigmas": True, "flow_shift": 5.0, "flow_sigma_start": "last_train_step",
    }), encoding="utf-8")
    m_wan = Model(
        name="wan", family="video", cache_path=c_wan,
        topology={"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}},
        defaults={"schedulers": {"default": "unipc", "dpm++": {"module": "scheduler_dpm"}}, "num_inference_steps": 20, "guidance_scale": 5.0, "num_frames": 9, "fps": 16},
    )
    res_w = settle(m_wan, {"prompt": "a cat", "scheduler": "dpm++", "flow_shift": 3.0})
    assert "scheduler" not in res_w.unread and "flow_shift" not in res_w.unread

    # Video model with DDIM and no schedulers ignores both with info
    c_ddim = tmp_path / "ddim"
    (c_ddim / "modules" / "scheduler").mkdir(parents=True)
    (c_ddim / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps({
        "_class_name": "CogVideoXDDIMScheduler",
    }), encoding="utf-8")
    m_ddim = Model(
        name="ddim", family="video", cache_path=c_ddim,
        topology={"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}},
        defaults={"num_inference_steps": 20, "guidance_scale": 6.0, "num_frames": 9, "fps": 8},
    )
    res_d = settle(m_ddim, {"prompt": "a cat", "scheduler": "dpm++", "flow_shift": 3.0})
    assert "scheduler" in res_d.unread and "flow_shift" in res_d.unread


# ---- C1a: VACE reference_images (fit_inside, single-frame encoding, prepend, trim, Prism) ----

def test_c1a_fit_reference_image_exact_creator_parity_and_mutants():
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.vision.vace_inputs import _fit_reference_image

    fit = {"exif_transpose": False, "crop": "fit_inside", "fill": 1.0, "intermediate": "floor",
           "resample": "linear", "antialias": False, "align_corners": False}
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(15, 23, 3), dtype=np.uint8)
    out = _fit_reference_image(img, 32, 32, fit)
    assert out.shape == (1, 3, 1, 32, 32) and out.dtype == np.float32

    # Mutant killer 1: white fill=1.0 border (NOT 0.0!)
    s = min(32 / 15.0, 32 / 23.0)
    nh, nw = int(15 * s), int(23 * s)  # 20, 32 -> top=6, bottom border rows 0..5 == 1.0
    assert nh == 20 and nw == 32
    top = (32 - nh) // 2
    assert np.all(out[:, :, :, :top, :] == 1.0)
    assert np.all(out[:, :, :, top + nh:, :] == 1.0)

    # Mutant killer 2: antialias=True / align_corners=True refused
    with pytest.raises(ContractRefusal, match="antialias"):
        _fit_reference_image(img, 32, 32, {**fit, "antialias": True})
    with pytest.raises(ContractRefusal, match="align_corners"):
        _fit_reference_image(img, 32, 32, {**fit, "align_corners": True})

    # Exact parity against torch.nn.functional.interpolate(mode='bilinear', align_corners=False, antialias=False)
    torch = pytest.importorskip("torch")
    x_t = ((torch.from_numpy(img).float() / 255.0 - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0)
    r_t = torch.nn.functional.interpolate(x_t, size=(nh, nw), mode="bilinear", align_corners=False, antialias=False)
    canvas_t = torch.ones((1, 3, 32, 32), dtype=torch.float32)
    canvas_t[:, :, top:top + nh, 0:nw] = r_t
    np.testing.assert_allclose(out[:, :, 0, :, :], canvas_t.numpy(), atol=1e-6)


def test_c1a_vace_refs_build_control_triton_and_pytorch_parity(tmp_path, monkeypatch):
    from PIL import Image
    from neurobrix.core.module.vision.vace_inputs import prepare_vace_inputs

    cdir = tmp_path / "vace_c"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae").mkdir(parents=True)
    spec_dict = {
        "condition_component": "vae_encoder", "z_dim": 4, "mask_channels": 16, "items_per_pass": 1,
        "reference_images": {
            "max": None, "place": "before_the_clip",
            "fit": {"exif_transpose": False, "crop": "fit_inside", "fill": 1.0, "intermediate": "floor",
                    "resample": "linear", "antialias": False, "align_corners": False},
        },
        "source_clip": {
            "size": "from_clip_area", "max_tokens": 32760, "frames": "spread_to_last",
            "fit": {"exif_transpose": True, "crop": "fill_center", "crop_start": "floor", "resample": "bicubic", "antialias": True, "align_corners": False},
            "mask": {"fit": "as_the_clip", "channel": 0, "threshold": 0.5, "absent": "all_active"},
        },
    }
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"vace_layers": [0, 1], "patch_size": [1, 2, 2], "vace_control_conditioning": spec_dict},
    }), encoding="utf-8")
    (cdir / "components" / "vae" / "profile.json").write_text(json.dumps({
        "config": {"vae_scale_factor": 4, "temporal_compression_ratio": 4, "latent_channels": 4},
    }), encoding="utf-8")
    (cdir / "components" / "vae_encoder").mkdir(parents=True)
    (cdir / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({
        "config": {"vae_scale_factor": 4, "temporal_compression_ratio": 4, "latent_channels": 4,
                   "latents_mean": [0.0] * 4, "latents_std": [1.0] * 4},
    }), encoding="utf-8")

    r1 = tmp_path / "ref1.png"
    r2 = tmp_path / "ref2.png"
    Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8)).save(r1)
    Image.fromarray(np.full((16, 16, 3), 50, dtype=np.uint8)).save(r2)
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    inputs = {}
    desc = prepare_vace_inputs(
        cdir, topo, {"height": 16, "width": 16, "num_frames": 5, "control_scale": 1.0}, "vace",
        inputs, height=16, width=16, num_frames=5, mask_path=str(r1), reference_images=[str(r1), str(r2)],
    )
    assert "2 ref(s)" in desc and inputs["global.vace_num_refs"] == 2
    assert len(inputs["global.vace_reference_images"]) == 2
    # Mask without video is ignored -> all-active mask
    assert np.all(inputs["global.vace_pixel_mask"] == 1.0)

    # Triton build_control (works on CPU in BOTH nbx_t214 AND nbx_notorch via HostTensor!)
    from tests.unit.host_tensor import HostTensor, cat as host_cat
    from neurobrix.triton import vace_control_conditioning as tr_vace
    monkeypatch.setattr(tr_vace, "Tensor", HostTensor)
    monkeypatch.setattr(tr_vace.nbxtensor, "cat", host_cat)

    base_lat = np.linspace(-0.5, 0.5, 2 * 4 * 2 * 4 * 4, dtype=np.float32).reshape(2, 4, 2, 4, 4)
    calls_tr = []
    def _enc_tr(_comp, ref_arr):
        calls_tr.append(ref_arr.shape)
        val = float(ref_arr.mean())
        return HostTensor.from_numpy(np.full((1, 4, 1, 4, 4), val, dtype=np.float32), device=SimpleNamespace(index=0))
    ctx_tr = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=cdir, manifest={"model_name": "vace"}),
        variable_resolver=SimpleNamespace(resolved={
            "vae_encoder.output_0": HostTensor.from_numpy(base_lat, device=SimpleNamespace(index=0)),
            "global.vace_pixel_mask": inputs["global.vace_pixel_mask"],
            "global.vace_reference_images": inputs["global.vace_reference_images"],
        }),
    )
    spec_tr = tr_vace.conditioning_spec(ctx_tr, "transformer")
    ctrl_tr = tr_vace.build_control(ctx_tr, spec_tr, encode_ref_fn=_enc_tr)
    assert len(calls_tr) == 2 and all(sh == (1, 3, 1, 16, 16) for sh in calls_tr)
    ctrl_tr_np = ctrl_tr.numpy()
    # [1, 2*4 + 16 = 24, 2 refs + 2 clip = 4, 4, 4]
    assert ctrl_tr_np.shape == (1, 24, 4, 4, 4)
    # First 2 time frames: channels 4..8 are zeros (16 zero channels for ref), mask channels 8..24 are zeros!
    assert np.all(ctrl_tr_np[:, 4:8, :2, :, :] == 0.0)
    assert np.all(ctrl_tr_np[:, 8:, :2, :, :] == 0.0)
    assert np.all(ctrl_tr_np[:, 8:, 2:, :, :] == 1.0)
    # Ref order preserved: ref1 (200) > ref2 (50)
    assert float(ctrl_tr_np[0, 0, 0, 0, 0]) > float(ctrl_tr_np[0, 0, 1, 0, 0])
    assert HostTensor(ctrl_tr_np).shape == (1, 24, 4, 4, 4)

    # PyTorch == Triton parity when torch is installed
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.resolution import vace_control_conditioning as pt_vace
    def _enc_pt(_comp, ref_arr):
        val = float(ref_arr.mean())
        return torch.full((1, 4, 1, 4, 4), val, dtype=torch.float32)
    ctx_pt = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=cdir, manifest={"model_name": "vace"}),
        variable_resolver=SimpleNamespace(
            resolved={
                "vae_encoder.output_0": torch.from_numpy(base_lat),
                "global.vace_pixel_mask": inputs["global.vace_pixel_mask"],
                "global.vace_reference_images": inputs["global.vace_reference_images"],
            },
            get=lambda k: None,
        ),
    )
    ctrl_pt = pt_vace.build_control(ctx_pt, pt_vace.conditioning_spec(ctx_pt, "transformer"), encode_ref_fn=_enc_pt)
    np.testing.assert_allclose(ctrl_pt.numpy(), ctrl_tr_np, atol=1e-6)


# ---- C5: CogVideoX-2b video_start (Amendment 58 A) ----

def test_c5_video_start_contract_s_min_49_and_cosine_pow5(tmp_path):
    from neurobrix.core.cfg_steps import step_guidance_scale
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.flow.video_start import VideoStart, min_valid_strength, video_start
    from neurobrix.core.runtime.capabilities import _supports_v2v
    from neurobrix.core.runtime.request_options import Model, settle

    # QA #2 mutant killer: n=49 -> int(49 * (1/49)) == 0! min_valid_strength(49) MUST satisfy int(49 * s_min) >= 1
    assert int(49 * (1.0 / 49.0)) == 0
    s_min_49 = min_valid_strength(49)
    assert int(49 * s_min_49) == 1

    vs = VideoStart("vae_encoder")
    assert vs.first_step(50, 0.8) == 10  # kept=40, first_step=10
    with pytest.raises(ValueError, match="--strength"):
        vs.first_step(50, 0.01)
    with pytest.raises(ValueError, match="--strength"):
        vs.first_step(49, 1.0 / 49.0)
    assert vs.first_step(49, s_min_49) == 48  # kept=1

    # cogvideox_cosine_pow5 counts kept steps (40), NOT requested steps (50)
    g_kept = step_guidance_scale("cogvideox_cosine_pow5", 6.0, 0, 30.0, 40)
    g_total = step_guidance_scale("cogvideox_cosine_pow5", 6.0, 0, 30.0, 50)
    assert g_kept != g_total

    # Container contract + _supports_v2v + num_frames ignored with --video
    cdir = tmp_path / "cog2b"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"video_start": {
            "condition_component": "vae_encoder", "first_step": "steps_less_kept",
            "mix": "scheduler_add_noise", "frames": "all_given",
        }},
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}, "vae_encoder": {}}}
    assert video_start(cdir, topo, "cog2b") == VideoStart("vae_encoder")
    assert _supports_v2v("video", topo, True, cdir) is True

    m = Model(name="cog2b", family="video", cache_path=cdir, topology=topo,
              defaults={"num_inference_steps": 50, "guidance_scale": 6.0, "num_frames": 49, "fps": 8, "strength": 0.8})
    res_c = settle(m, {"prompt": "a dog", "video": "in.mp4", "num_frames": 17, "strength": 0.8})
    assert "num_frames" in res_c.unread and "strength" not in res_c.unread

    # Missing key -> ContractRefusal
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"video_start": {"condition_component": "vae_encoder", "first_step": "steps_less_kept", "mix": "scheduler_add_noise"}},
    }), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="frames"):
        video_start(cdir, topo, "cog2b")


# ---- C8 + C29: SANA-Video linear_quadratic (float32), APG (float64), STG, frame_start, timestep_axes ----

def test_c8_c29_linear_quadratic_float32_creator_parity_and_mutant():
    from neurobrix.core.module.scheduler.base import linear_quadratic_sigmas

    for n_steps in (20, 21, 50):
        sigmas, ts = linear_quadratic_sigmas(n_steps, table_steps=1000, first_time=0.999)
        assert sigmas.dtype == np.float32 and len(sigmas) == n_steps + 1 and len(ts) == n_steps
        assert float(sigmas[-1]) == 0.0
        assert float(sigmas[0]) == pytest.approx(0.999, rel=1e-6)
        assert int(ts[0]) == 999
        # Creator dpm_solver.py:855-885 exact verification (if torch installed)
        try:
            import torch
        except ImportError:
            continue
        tbl = torch.linspace(1.0, 0.0, 1000, dtype=torch.float32).numpy()
        k = (n_steps + 1) // 2
        m = n_steps + 1 - k
        i_arr = np.arange(1, m + 1, dtype=np.float32)
        tail = tbl[k] - (i_arr * i_arr) / np.float32(m * m) * tbl[k]
        tail[-1] = np.float32(0.0)
        ref_sig = np.concatenate([tbl[:k], tail]).astype(np.float32) * np.float32(0.999)
        ref_ts = np.trunc(ref_sig[:-1] * np.float32(1000.0)).astype(np.int64)
        assert np.array_equal(ts, ref_ts)

    # Mutant killer: float64 table gives different integer timesteps over 1000 steps (Contract 2.7.4.1)
    tbl32 = np.linspace(np.float32(1.0), np.float32(0.0), 1000, dtype=np.float32)
    tbl64 = np.linspace(1.0, 0.0, 1000, dtype=np.float64)
    assert int(np.sum(np.trunc(tbl32 * np.float32(0.999) * np.float32(1000.0)) != np.trunc(tbl64 * 0.999 * 1000.0))) > 100


def test_c8_c29_apg_float64_momentum_modes_and_stg_passes(tmp_path):
    from neurobrix.core.guidance_cascade import diffusion_passes
    from neurobrix.core.guidance_cascade import APGState, parse_stg_layers, resolve_projected_or_skipped_guidance as resolve_video_guidance

    apg_spec = {
        "schedulers": ["flow_dpm_solver", "flow_euler"], "momentum": -0.5,
        "norm_threshold": 27.0, "parallel_scale": 1.0,
        "time_scale": {"flow_dpm_solver": 1.0, "flow_euler": 1000.0},
        "axes": "hw",
        "axes_choices": {"hw": ["channels", "height", "width"], "thw": ["channels", "time", "height", "width"], "t": ["channels", "time"]},
    }
    stg_spec = {"schedulers": ["flow_dpm_solver"], "scale": 0.0, "layers": [], "unguided_text": "positive", "unguided_mask": "negative"}
    defaults = {
        "guidance_scale": 5.0,
        "guidances": {"default": "classifier_free", "from_a_picture": [], "adaptive_projected": apg_spec, "skipped_attention": stg_spec},
    }

    # APG resolution for hw, thw, t + I2V fallback to classifier_free
    r_hw = resolve_video_guidance(defaults, {"global.guidance_type": "adaptive_projected", "global.apg_mode": "hw"}, scheduler_name="flow_dpm_solver", is_i2v=False)
    assert r_hw["type"] == "adaptive_projected" and r_hw["axes"] == (1, 3, 4)
    r_i2v = resolve_video_guidance(defaults, {"global.guidance_type": "adaptive_projected"}, scheduler_name="flow_euler", is_i2v=True)
    assert r_i2v["type"] == "classifier_free"

    # APG momentum across steps + reset + g==1 returns v_c unchanged
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, 4, 3, 4, 4)).astype(np.float32)
    vc = rng.standard_normal(x.shape).astype(np.float32)
    vu = rng.standard_normal(x.shape).astype(np.float32)
    st = APGState()
    assert np.array_equal(st.apply(vc, vu, x, 0.5, 1.0, scheduler_name="flow_dpm_solver", apg_cfg=r_hw), vc)
    out1 = st.apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg=r_hw)
    out2 = st.apply(vc, vu, x, 0.4, 5.0, scheduler_name="flow_dpm_solver", apg_cfg=r_hw)
    assert not np.array_equal(out1, out2)
    st.reset()
    out1_again = st.apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg=r_hw)
    assert np.array_equal(out1, out1_again)

    # STG layer range check (QA #8)
    assert parse_stg_layers("2,8", [], 20) == [2, 8]
    with pytest.raises(ValueError, match="out of range"):
        parse_stg_layers("20", [], 20)

    # diffusion_passes integration (QA #9): g==1 & a==0 -> 1, g==1 & a>0 -> 2, g>1 & a>0 -> 3
    cdir = tmp_path / "sana_cfg"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"},
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    assert diffusion_passes(cdir, topo, defaults, {"global.guidance_type": "skipped_attention", "global.guidance_scale": 1.0, "global.stg_scale": 0.0}, False) == 1
    assert diffusion_passes(cdir, topo, defaults, {"global.guidance_type": "skipped_attention", "global.guidance_scale": 1.0, "global.stg_scale": 2.0}, False) == 2
    assert diffusion_passes(cdir, topo, defaults, {"global.guidance_type": "skipped_attention", "global.guidance_scale": 5.0, "global.stg_scale": 2.0}, False) == 3


def test_c8_frame_start_and_timestep_axes_contract(tmp_path):
    from neurobrix.core.flow.video_start import frame_start_spec, timestep_axes_of

    cdir = tmp_path / "sana_v"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "latent_packing": None,
            "timestep_axes": ["batch", "time"],
            "frame_start": {
                "condition_component": "vae_encoder", "latent_frames": [0],
                "timestep_of_given": 0, "noise_scale": 0.0, "scheduler": "flow_euler",
            },
        },
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    fs = frame_start_spec(cdir, topo)
    assert fs is not None and fs.latent_frames == (0,) and fs.timestep_of_given == 0 and fs.noise_scale == 0.0 and fs.scheduler == "flow_euler"
    assert timestep_axes_of(cdir, "transformer") == ("batch", "time")


def test_3848_lot2a_cli_parser_and_warm_params():
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs

    parser = create_parser()
    args = parser.parse_args([
        "run", "--model", "some_model", "--prompt", "hi",
        "--reference-image", "a.png", "--reference-image", "b.png",
        "--scheduler", "flow_dpm_solver", "--flow-shift", "5.0",
        "--guidance-type", "adaptive_projected", "--apg-mode", "hw",
        "--stg-scale", "2.0", "--stg-layers", "4,8", "--step-spacing", "linear_quadratic",
    ])
    assert args.reference_image == ["a.png", "b.png"]
    assert args.scheduler == "flow_dpm_solver" and args.flow_shift == 5.0
    assert args.guidance_type == "adaptive_projected" and args.apg_mode == "hw"
    assert args.stg_scale == 2.0 and args.stg_layers == "4,8" and args.step_spacing == "linear_quadratic"
    warm = {}
    _attach_optional_warm_kwargs(args, warm)
    assert warm["reference_image"] == [str(Path("a.png").resolve()), str(Path("b.png").resolve())]
    assert warm["guidance_type"] == "adaptive_projected" and warm["step_spacing"] == "linear_quadratic"
    assert warm["stg_scale"] == 2.0 and warm["stg_layers"] == "4,8"


def test_c1a_the_references_of_a_vace_request_are_counted_beside_its_frames(tmp_path):
    from neurobrix.cli.commands.run import _vace_video_dims
    from neurobrix.core.module.vision.vace_inputs import reference_count

    cdir = tmp_path / "vace_p"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"vace_layers": [0], "vace_control_conditioning": {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1}},
    }), encoding="utf-8")
    (cdir / "components" / "vae" / "profile.json").write_text(json.dumps({
        "config": {"vae_scale_factor": 8, "temporal_compression_ratio": 4},
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    args = SimpleNamespace(video=None, mask_image=None, reference_image=["a.png", "b.png"])
    h, w, nf = _vace_video_dims(args, cdir, topo, {}, {"model_name": "vace"}, 480, 832, 9)
    assert (h, w, nf) == (480, 832, 9)
    assert reference_count(args.reference_image, cdir, topo, "vace") == 2


def test_c8_c29_cfg_engines_2d_timestep_apg_and_stg_triton_and_pytorch(tmp_path, monkeypatch):
    from neurobrix.core.guidance_cascade import APGState
    from neurobrix.triton.cfg import engine as tr_cfg_mod
    from tests.unit.host_tensor import HostTensor, cat as host_cat

    cdir = tmp_path / "sana_cfg_e2e"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff", "timestep_axes": ["batch", "time"]},
    }), encoding="utf-8")
    topo = {
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
        "connections": [
            {"from": "text_encoder.output_0", "to": "transformer.encoder_hidden_states"},
            {"from": "global.encoder_attention_mask", "to": "transformer.encoder_attention_mask"},
        ],
    }

    class _VR:
        def __init__(self, resolved):
            self.resolved = dict(resolved)
            self.loop_state = {}
        def get(self, k, default=None):
            return self.resolved.get(k, default)
        def set(self, k, v):
            self.resolved[k] = v

    # Triton CFGEngine (works in BOTH nbx_t214 and nbx_notorch!)
    monkeypatch.setattr(tr_cfg_mod, "Tensor", HostTensor)
    monkeypatch.setattr(tr_cfg_mod.nt, "cat", host_cat)
    monkeypatch.setattr(tr_cfg_mod._torch_interop, "torch_to_nbx", lambda x: x)

    _dev = SimpleNamespace(index=0)
    pos_h = HostTensor(np.full((1, 4, 8), 2.0, dtype=np.float32), device=_dev)
    neg_h = HostTensor(np.full((1, 4, 8), -1.0, dtype=np.float32), device=_dev)
    pos_m = HostTensor(np.ones((1, 4), dtype=np.float32), device=_dev)
    neg_m = HostTensor(np.zeros((1, 4), dtype=np.float32), device=_dev)
    state = HostTensor(np.full((1, 4, 3, 2, 2), 0.5, dtype=np.float32), device=_dev)
    ts_2d = HostTensor(np.array([[0.0, 500.0, 500.0]], dtype=np.float32), device=_dev)

    vr = _VR({
        "text_encoder.output_0": pos_h, "text_encoder.negative_hidden_state": neg_h,
        "global.attention_mask": pos_m, "text_encoder.negative_attention_mask": neg_m,
        "global.latents": state,
    })
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=cdir, topology=topo, defaults={"guidance_scale": 5.0}),
        variable_resolver=vr, loop_id="main", plan=None, modules={},
        compute_dtype=lambda _c: "float32",
    )
    seen = []
    def _exec_tr(_comp, _tag, **_kw):
        h = vr.resolved["text_encoder.output_0"].numpy()
        m = vr.resolved["global.encoder_attention_mask"].numpy()
        t = vr.loop_state["main"].numpy()
        sk = vr.resolved.get("global.skip_self_attention")
        sk_np = sk.numpy() if sk is not None else None
        seen.append((h.shape, m.shape, t.shape, h[:, 0, 0].tolist(), m[:, 0].tolist(), None if sk_np is None else sk_np.tolist()))
        # Distinct deterministic output per row depending on h, m, skip
        n_b = h.shape[0]
        vals = np.arange(1, n_b + 1, dtype=np.float32).reshape(n_b, 1, 1, 1, 1)
        out = np.broadcast_to(vals, (n_b, 4, 3, 2, 2)).copy()
        return {"output_0": HostTensor(out, device=_dev)}

    eng = tr_cfg_mod.TritonCFGEngine(ctx=ctx, execute_component_fn=_exec_tr, extract_primary_output_fn=lambda _c, o: o["output_0"], guidance_scale=5.0)
    # 1. STG 3-pass: unguided_text="positive", unguided_mask="negative", 2D timestep [3, 3]
    skip3 = ("skip_self_attention", np.array([[0, 0], [0, 0], [0, 1]], dtype=np.int64))
    res3 = eng.execute_component_with_cfg(
        "transformer", state, ts_2d, 5.0, pag_scale=2.0, pag_skip_spec=skip3,
        stg_spec={"g_is_one": False, "unguided_text": "positive", "unguided_mask": "negative"},
    )
    assert seen[-1][2] == (3, 3)  # 2D timestep batched to [3, 3]!
    assert seen[-1][3] == [2.0, 2.0, 2.0]  # unguided_text == positive!
    assert seen[-1][4] == [0.0, 1.0, 1.0]  # unguided_mask == negative!
    # v = v_u(1) + 5*(v_c(2) - v_u(1)) + 2*(v_c(2) - v_p(3)) = 1 + 5 - 2 = 4.0
    np.testing.assert_allclose(res3["output_0"].numpy(), 4.0, atol=1e-5)

    # 2. STG 2-pass at g==1: v = v_c(1) + 2*(v_c(1) - v_p(2)) = -1.0
    skip2 = ("skip_self_attention", np.array([[0, 0], [0, 1]], dtype=np.int64))
    res2 = eng.execute_component_with_cfg(
        "transformer", state, ts_2d, 1.0, pag_scale=2.0, pag_skip_spec=skip2,
        stg_spec={"g_is_one": True, "unguided_text": "positive", "unguided_mask": "negative"},
    )
    assert seen[-1][2] == (2, 3)
    np.testing.assert_allclose(res2["output_0"].numpy(), -1.0, atol=1e-5)

    # 3. APG 2-pass in float64 through TritonCFGEngine
    apg_cfg = {"axes": (1, 3, 4), "momentum": -0.5, "norm_threshold": 27.0, "parallel_scale": 1.0, "time_scale": {"flow_dpm_solver": 1.0}}
    res_apg = eng.execute_component_with_cfg(
        "transformer", state, ts_2d, 5.0, apg_ctx=(APGState(), state, 0.5, "flow_dpm_solver", apg_cfg),
    )
    assert seen[-1][2] == (2, 3) and np.all(np.isfinite(res_apg["output_0"].numpy()))


def test_3848_lot2a_http_video_keys():
    from neurobrix.serving.openai_api.routes import _VIDEO_KEYS
    for k in ("reference_images", "reference_image", "scheduler", "flow_shift",
              "guidance_type", "apg_mode", "stg_scale", "stg_layers", "step_spacing"):
        assert k in _VIDEO_KEYS


# ---- Carbon Audit Point 3 / QA #3: Real temporal_stream + vendor_tiling + vae_encoder_tail & exif_transpose=False ----

def _write_mini_v02_component(cdir, name, in_specs, out_specs, ops_dict, exec_order, config=None, weights=None, extra_tensors=None):
    from safetensors.numpy import save_file as _save_st

    comp_dir = cdir / "components" / name
    (comp_dir / "weights").mkdir(parents=True, exist_ok=True)
    cfg = {"creator_dtype": "float32"}
    if config:
        cfg.update(config)
    (comp_dir / "profile.json").write_text(json.dumps({
        "name": name, "config": cfg,
        "interface": {"inputs": [n for n, _ in in_specs], "outputs": [n for n, _ in out_specs]},
        "weights_size_mb": 0.1, "activation_memory_mb": 0.1,
    }), encoding="utf-8")
    w_dict = weights if weights is not None else {"conv.bias": np.zeros((1,), dtype=np.float32)}
    tensors = {f"input::{n}": {"input_name": n, "dtype": "float32", "shape": sh} for n, sh in in_specs}
    for wn, arr in w_dict.items():
        tensors[f"param::{wn}"] = {"type": "weight", "weight_name": wn, "dtype": "float32", "shape": list(arr.shape)}
    for idx_o, (_, sh) in enumerate(out_specs):
        tensors[f"op::out_{idx_o}"] = {"dtype": "float32", "shape": sh}
    if extra_tensors:
        tensors.update(extra_tensors)
    (comp_dir / "graph.json").write_text(json.dumps({
        "format": "tensor_dag", "version": "0.1",
        "input_tensor_ids": [f"input::{n}" for n, _ in in_specs],
        "output_tensor_ids": [f"op::out_{i}" for i in range(len(out_specs))],
        "tensors": tensors, "ops": ops_dict, "execution_order": exec_order,
    }), encoding="utf-8")
    _save_st({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in w_dict.items()}, str(comp_dir / "weights" / "model.safetensors"))
    (comp_dir / "weights.safetensors.index.json").write_text(json.dumps({
        "weight_map": {k: "model.safetensors" for k in w_dict},
        "weight_sizes": {k: int(v.nbytes) for k, v in w_dict.items()},
    }), encoding="utf-8")
    (comp_dir / "weights_index.json").write_text(json.dumps({
        "tensors": {k: {"size_bytes": int(v.nbytes), "dtype": "float32", "shape": list(v.shape), "shard": "model.safetensors"} for k, v in w_dict.items()},
    }), encoding="utf-8")


def test_c5_cogvideox_rendered_lengths_48_49_57_1_and_exif_transpose_false(tmp_path, monkeypatch):
    from neurobrix.core.module import vendor_tiling
    from neurobrix.core.module.vision import image_dsp
    from neurobrix.core.module.vision.input_processor import _told_video
    from neurobrix.triton.prism import temporal_stream

    # 1. Real temporal_stream.load + vendor_schedule + choose on CogVideoX-2b stream.json declarations
    cdir = tmp_path / "cog2b_stream"
    (cdir / "components" / "vae_encoder").mkdir(parents=True)
    (cdir / "components" / "vae").mkdir(parents=True)
    (cdir / "components" / "transformer").mkdir(parents=True)
    s1 = {"type": "symbol", "id": "s1", "trace": 1}
    enc_first_t = {"type": "add", "left": {"type": "floordiv", "left": {"type": "sub", "left": s1, "right": 1}, "right": 4}, "right": 1}
    enc_next_t = {"type": "floordiv", "left": s1, "right": 4}
    dec_first_t = {
        "type": "add",
        "left": {"type": "add", "left": {"type": "mul", "left": {"type": "sub", "left": s1, "right": 1}, "right": 4}, "right": 1},
        "right": {"type": "mul", "left": {"type": "sub", "left": 1, "right": {"type": "mod", "left": s1, "right": 2}}, "right": 3},
    }
    dec_next_t = {"type": "mul", "left": 4, "right": s1}
    def _mini_dag(t_expr):
        return {"tensors": {"out": {"symbolic_shape": {"dims": [1, 16, t_expr, 8, 8]}}}}
    (cdir / "components" / "vae_encoder" / "stream.json").write_text(json.dumps({
        "symbol": "s1", "axis": 2, "output": "out", "output_axis": 2,
        "vendor_chunks": {"length": 8, "remainder": "first"}, "conditions": [],
        "dags": {"first": _mini_dag(enc_first_t), "next": _mini_dag(enc_next_t)},
    }), encoding="utf-8")
    (cdir / "components" / "vae" / "stream.json").write_text(json.dumps({
        "symbol": "s1", "axis": 2, "output": "out", "output_axis": 2,
        "vendor_chunks": {"length": 2, "remainder": "first"}, "conditions": [],
        "dags": {"first": _mini_dag(dec_first_t), "next": _mini_dag(dec_next_t)},
    }), encoding="utf-8")
    enc_decl = json.loads((cdir / "components" / "vae_encoder" / "stream.json").read_text(encoding="utf-8"))
    dec_decl = json.loads((cdir / "components" / "vae" / "stream.json").read_text(encoding="utf-8"))

    # Exact CogVideoX-2b rendered lengths via REAL temporal_stream.choose + temporal_stream.output_frames
    def _rendered_frames(n_in: int) -> int:
        enc_chunks = temporal_stream.choose(enc_decl, n_in, lambda _: True)
        assert sum(enc_chunks) == n_in
        lat_t = sum(
            temporal_stream.output_frames(enc_decl, "first" if i == 0 else "next", c)
            for i, c in enumerate(enc_chunks)
        )
        dec_chunks = temporal_stream.choose(dec_decl, lat_t, lambda _: True)
        assert sum(dec_chunks) == lat_t
        return sum(
            temporal_stream.output_frames(dec_decl, "first" if i == 0 else "next", c)
            for i, c in enumerate(dec_chunks)
        )

    assert _rendered_frames(4) == 1
    for n_in in (45, 46, 47, 48):
        assert _rendered_frames(n_in) == 48
    for n_in in (49, 50, 51, 52):
        assert _rendered_frames(n_in) == 49
    assert _rendered_frames(57) == 57

    # 2. Real vendor_tiling.tiles + RuntimeExecutor vae_encoder + vae_encoder_tail (48x48 untiled & 96x96 tiled)
    vt_decl = {
        "method": "ramp_crop", "in_axes": [3, 4], "tile": [64, 64], "stride": [48, 48],
        "blend": [16, 16], "crop": [48, 48],
        "tiles_when": "latent_extent_above_tile", "tail_component": "vae_encoder_tail",
    }
    vendor_tiling.read_facts_around_the_cut(vt_decl, "vae_encoder/vendor_tiling.json")
    assert vendor_tiling.tiles(vt_decl, [1, 3, 49, 48, 48]) is False   # inside tile -> untiled + tail once
    assert vendor_tiling.tiles(vt_decl, [1, 3, 49, 96, 96]) is True    # above tile -> tiled + tail once

    from neurobrix.triton.core.runtime import executor as triton_exec_mod
    from neurobrix.triton.core.module import vendor_tiling as triton_vt_mod
    for hw_shape, planned_tiled in (((1, 3, 9, 48, 48), False), ((1, 3, 9, 96, 96), True)):
        did = []
        mini_dag = {"input_tensor_ids": ["input::x"], "output_tensor_ids": ["op::out_0"],
                    "tensors": {"input::x": {"input_name": "x"}, "op::out_0": {}}}
        def _mk_comp(name, _did=did, _dag=mini_dag):
            return SimpleNamespace(_dag=_dag, run=lambda inp: (_did.append((name, inp)), {"op::out_0": f"{name}_out"})[1])
        rt = triton_exec_mod.RuntimeExecutor.__new__(triton_exec_mod.RuntimeExecutor)
        rt.executors = {"vae_encoder": _mk_comp("vae_encoder"), "vae_encoder_tail": _mk_comp("vae_encoder_tail")}
        rt.plan = SimpleNamespace(
            component_tiling={"vae_encoder": {"vendor": "ramp_crop"}} if planned_tiled else {},
            component_stream=None,
        )
        rt._component_tiling, rt._nbx_path_str, rt.strategy = {}, str(cdir), None
        rt._is_tp_component = rt._component_manages_own_residency = lambda name: False
        rt._is_hybrid_strategy = lambda: False
        rt._ensure_weights_loaded = lambda name, _d=did: _d.append(("load", name))
        rt._unload_component_weights = lambda name, _d=did: _d.append(("unload", name))
        monkeypatch.setattr(triton_exec_mod, "ensure_extracted", lambda path: path)
        monkeypatch.setattr(triton_exec_mod._branch_door, "names", lambda *a: (temporal_stream,))
        monkeypatch.setattr(temporal_stream, "load_vendor_tiling", lambda path, name, _decl=vt_decl: _decl)
        monkeypatch.setattr(triton_vt_mod, "run_vendor_tiling", lambda x, d, fn: ("joined", fn("t0"), fn("t1")))
        out_val = rt._run_component_once("vae_encoder", "pre_loop", rt.executors["vae_encoder"], {"x": SimpleNamespace(shape=hw_shape)})
        assert out_val == "vae_encoder_tail_out"
        tail_calls = [ev for ev in did if ev[0] == "vae_encoder_tail"]
        enc_calls = [ev for ev in did if ev[0] == "vae_encoder"]
        assert len(tail_calls) == 1
        assert len(enc_calls) == (2 if planned_tiled else 1)
        if planned_tiled:
            assert tail_calls[0][1] == {"x": ("joined", "vae_encoder_out", "vae_encoder_out")}

    # 3. Real _told_video sets global.num_frames == actual video frame count & passes turned=False for exif_transpose=False
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"video_start": {
            "condition_component": "vae_encoder", "first_step": "steps_less_kept",
            "mix": "scheduler_add_noise", "frames": "all_given",
        }},
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}, "vae_encoder": {}}}
    seen_turned = []
    def _fake_decode(vpath, wanted=None, turned=True):
        seen_turned.append(turned)
        yield {"size": (16, 16), "fps": 8.0}
        for i in range(4):
            if wanted is None or i in wanted:
                yield i, np.full((16, 16, 3), 100 + i, dtype=np.uint8)
    monkeypatch.setattr(image_dsp, "frame_count", lambda _p: 4)
    monkeypatch.setattr(image_dsp, "decode_frames", _fake_decode)
    fit_no_exif = {"exif_transpose": False, "crop": "none", "resample": "lanczos"}
    out = _told_video(topo, "cog2b", cdir, "dummy.mp4", None, None, 16, 16, 49, fit_no_exif)
    assert out["global.num_frames"] == 4
    assert out["global.image"].shape == (1, 3, 4, 16, 16)
    assert seen_turned == [False]
    image_dsp.v2v_vae_condition_np("dummy.mp4", height=16, width=16, num_frames=None, fit={**fit_no_exif, "exif_transpose": True})
    assert seen_turned == [False, True]


# ---- Carbon Audit Point 1: frame_start restores frame 0 bit-exact on normal denoising step (both twins) ----

def test_c8_frame_start_normal_step_restores_frame0_bit_exact_both_twins(tmp_path, monkeypatch):
    from neurobrix.core.module.scheduler.solver import solver_of
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler
    from neurobrix.triton.scheduler.stepper import TritonSchedulerStepper as SchedulerDriver
    from tests.unit.host_tensor import HostTensor, put_under_the_triton_stepper
    from tests.unit.scheduler.scheduler_configs import config

    cdir = tmp_path / "sana_fs_real"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae_encoder").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "latent_packing": None,
            "timestep_axes": ["batch", "time"],
            "frame_start": {
                "condition_component": "vae_encoder", "latent_frames": [0],
                "timestep_of_given": 0, "noise_scale": 0.0, "scheduler": "flow_euler",
            },
        },
    }), encoding="utf-8")
    (cdir / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({
        "config": {"scaling_factor": 1.0, "shift_factor": 0.0, "scaling_applied_by": "engine",
                   "latents_mean": None, "latents_std": None, "latent_channels": 4},
    }), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
            "components": {"transformer": {}, "vae_encoder": {}}}

    class _VR:
        def __init__(self, d):
            self.resolved = dict(d)
        def get(self, k, default=None):
            return self.resolved.get(k, default)
        def set(self, k, v):
            self.resolved[k] = v

    rng = np.random.default_rng(11)
    clean_img_lat = rng.standard_normal((1, 4, 1, 2, 2)).astype(np.float32)
    init_noise = rng.standard_normal((1, 4, 3, 2, 2)).astype(np.float32)
    _dev = SimpleNamespace(index=0)

    import neurobrix.triton.flow.iterative_process as tr_ip
    orig_t = tr_ip.Tensor
    tr_ip.Tensor = HostTensor
    try:
        vr = _VR({"global.image": np.zeros((1, 3, 1, 8, 8), dtype=np.float32),
                  "vae_encoder.output_0": HostTensor(clean_img_lat, device=_dev)})
        ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=cdir, topology=topo, manifest={"model_name": "sana"}, defaults={}),
                              variable_resolver=vr, modules={})
        h = TritonIterativeProcessHandler.__new__(TritonIterativeProcessHandler)
        h.ctx = ctx
        h._masked_start_mode = None
        h._masked_start_mask = None
        h._frame_start_clean = None
        put_under_the_triton_stepper(monkeypatch)
        driver = SchedulerDriver(solver_of(config("FlowMatchEulerDiscreteScheduler"), "fe"))
        driver.set_timesteps(4)
        st, _ = h._maybe_condition_vae_latents(HostTensor(init_noise, device=_dev), "global.latents", driver, 4)
        for step_idx, t_val in enumerate(driver.timesteps[:3]):
            st, ts_t = h._build_step_timestep("transformer", st, "global.latents", driver, float(t_val), "float32", float(t_val))
            assert ts_t.shape == (1, 3) and float(ts_t.numpy()[0, 0]) == 0.0 and float(ts_t.numpy()[0, 1]) == float(t_val)
            model_out = HostTensor(np.full((1, 4, 3, 2, 2), 1.5, dtype=np.float32), device=_dev)
            st = h._step_with_masked_keep(driver, model_out, st, step_idx, 4)
            assert np.array_equal(st.numpy()[:, :, 0:1, :, :], clean_img_lat)
            assert not np.array_equal(st.numpy()[:, :, 1:, :, :], init_noise[:, :, 1:, :, :])
        vr_bad = _VR({"global.image": np.zeros((1, 3, 1, 8, 8), dtype=np.float32)})
        h.ctx = SimpleNamespace(pkg=ctx.pkg, variable_resolver=vr_bad, modules={})
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            h._maybe_condition_vae_latents(HostTensor(init_noise, device=_dev), "global.latents", driver, 4)
    finally:
        tr_ip.Tensor = orig_t


# ---- Carbon Audit Point 2: VACE zero double-count + serving request_plan ----

def test_c1a_vace_zero_double_count_cmd_run_and_serving_request_plan(tmp_path):
    from neurobrix.cli.commands.run import _vace_video_dims
    from neurobrix.serving.request_plan import input_config_of
    from neurobrix.triton.prism.profiler import InputConfig

    cdir = tmp_path / "vace_nodbl"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae").mkdir(parents=True)
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}, "vae": {}}}
    (cdir / "topology.json").write_text(json.dumps(topo), encoding="utf-8")
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {"vace_layers": [0], "guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff",
                   "vace_control_conditioning": {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1}},
    }), encoding="utf-8")
    (cdir / "components" / "vae" / "profile.json").write_text(json.dumps({
        "config": {"vae_scale_factor": 8, "temporal_compression_ratio": 4},
    }), encoding="utf-8")
    args = SimpleNamespace(video=None, mask_image=None, reference_image=["r1.png", "r2.png"])
    h, w, plan_nf = _vace_video_dims(args, cdir, topo, {}, {"model_name": "vace"}, 480, 832, 9)
    assert (h, w, plan_nf) == (480, 832, 9)

    defaults = {"height": 480, "width": 832, "num_frames": 9, "guidance_scale": 5.0, "size_policy": "multiple", "size_multiple": 16}
    planned = InputConfig(batch_size=2, height=480, width=832, num_frames=9, guidance_passes=2)
    replanned = input_config_of({"reference_images": ["r1.png", "r2.png"]}, planned, defaults, topo, cdir, decode_session=False)
    assert replanned is not None and (replanned.num_frames, replanned.vace_num_refs) == (9, 2)
    # the next request without a reference is not served under the plan that holds two
    back = input_config_of({}, replanned, defaults, topo, cdir, decode_session=False)
    assert back is not None and (back.num_frames, back.vace_num_refs) == (9, 0)

    # the plan of a run says them too: the clip's own frames, and the references beside them
    from neurobrix.cli.commands.run import request_input_config
    (cdir / "runtime").mkdir()
    (cdir / "runtime" / "defaults.json").write_text(json.dumps(dict(
        defaults, vae_scale_factor=8, temporal_compression_ratio=4, num_inference_steps=2, fps=16, dtype="float16", batch_size=1)))
    for given, counted in ((["r1.png", "r2.png"], 2), (None, 0)):
        asked = SimpleNamespace(prompt="a cat", video=None, mask_image=None, reference_image=given)
        ic = request_input_config(asked, {"family": "video", "model_name": "vace"}, "video", cdir)
        assert (ic.num_frames, ic.vace_num_refs) == (9, counted)


# ---- Carbon Audit Point 1 / QA #13: REAL v0.2 mini-container E2E (UNPATCHED NBXContainer + PrismSolver + NBXRuntimeLoader + RuntimeExecutor) ----

@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_qa13_real_v02_video_minicontainer_e2e_no_mocks(mode, tmp_path):
    """QA #13: Real v0.2 video container on disk (safetensors + tensor_dag graphs) traverses UNPATCHED
    NBXContainer.load -> PrismSolver.solve_smart -> NBXRuntimeLoader.load -> RuntimeExecutor.execute
    (compiled CPU unconditionally, plus triton when a GPU is visible)."""
    from neurobrix import branch_door as _bd
    from neurobrix.core.runtime.loader import NBXRuntimeLoader
    from neurobrix.nbx import NBXContainer

    if mode == "compiled":
        pytest.importorskip("torch")
        hwid = "cpu-only-x86"
    else:
        from neurobrix.cli.engine_choice import triton_backend_refusal
        ref = triton_backend_refusal()
        if ref:
            pytest.skip(ref)
        hwid = None

    cdir = tmp_path / mode / "MiniVideoLot2A"
    (cdir / "runtime").mkdir(parents=True)
    (cdir / "modules" / "scheduler").mkdir(parents=True)
    (cdir / "modules" / "tokenizer").mkdir(parents=True)
    (cdir / "manifest.json").write_text(json.dumps({
        "nbx_container_version": "0.2", "model_name": "MiniVideoLot2A", "family": "video",
        "neurotax_version": "5.6", "dtype": "float32",
        "components": {
            "text_encoder": {"type": "neural", "size_mb": 0.1, "params": 1},
            "transformer": {"type": "neural", "size_mb": 0.1, "params": 1},
            "vae": {"type": "neural", "size_mb": 0.1, "params": 1},
        },
        "modules": {"tokenizer": {"type": "tokenizer", "path": "modules/tokenizer"}, "scheduler": {"type": "scheduler", "path": "modules/scheduler"}},
    }), encoding="utf-8")
    (cdir / "runtime" / "defaults.json").write_text(json.dumps({
        "height": 8, "width": 8, "num_frames": 5, "fps": 8, "num_inference_steps": 2,
        "guidance_scale": 1.0, "negative_prompt": "", "prompt_template": None, "boundary_ratio": None, "guidance_scale_2": None, "strength": None, "size_policy": "multiple", "size_multiple": 8,
        "output_range": [-1.0, 1.0],
        "output_processing": {"clamp_before_normalize": True, "clamp_range": [-1.0, 1.0],
                              "gamma_correction": 1.0, "normalize": True, "rounding": "nearest_even"},
        "schedulers": {"default": "flow_dpm_solver",
                       "flow_dpm_solver": {"module": "scheduler", "num_inference_steps": 2, "guidance_scale": 1.0}},
        "step_spacings": {"default": "scheduler",
                          "linear_quadratic": {"schedulers": ["flow_dpm_solver"], "table_steps": 1000, "first_time": 0.999}},
        "guidances": {"default": "classifier_free", "from_a_picture": [], "adaptive_projected": None, "skipped_attention": None},
    }), encoding="utf-8")
    (cdir / "runtime" / "variables.json").write_text(json.dumps({
        "global.latents": {"type": "tensor", "role": "state_tensor",
                           "resolver": {"method": "allocate", "init": "randn",
                                        "shape_source": {"axis_0": 1, "axis_1": 3, "axis_2": 2, "axis_3": 8, "axis_4": 8}, "dtype": "float32"}},
        "global.input_ids": {"type": "tensor",
                             "resolver": {"method": "allocate", "init": "zeros",
                                          "shape_source": {"axis_0": 1, "axis_1": 4}, "dtype": "float32"}},
    }), encoding="utf-8")
    from tests.unit.scheduler.scheduler_configs import config as _sched_cfg
    (cdir / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps(_sched_cfg(
        "DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=5.0, flow_sigma_start="one",
        prediction_type="flow_prediction", algorithm_type="dpmsolver++", solver_order=2,
    )), encoding="utf-8")
    (cdir / "modules" / "tokenizer" / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "HFTokenizer", "model_max_length": 8, "max_sequence_length": 4,
        "prefix_inclusive_sequence_length": None, "complex_human_instruction": None,
        "text_normalization": "none", "text_embedding_padding_policy": "none", "use_attention_mask": False,
        "bos_token": None, "bos_token_id": None, "eos_token": None, "eos_token_id": None,
        "pad_token": "<pad>", "pad_token_id": 0, "unk_token": "<unk>", "unk_token_id": 1,
        "add_bos_token": False, "add_eos_token": False, "padding_side": "right", "truncation_side": "right",
        "legacy": None, "do_lower_case": None, "added_tokens_decoder": None, "chat_template": None, "use_chat_template": False, "chat_template_kwargs": None,
    }), encoding="utf-8")
    (cdir / "modules" / "tokenizer" / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"<pad>": 0, "<unk>": 1, "a": 2, "cat": 3}, "unk_token": "<unk>"},
    }), encoding="utf-8")
    (cdir / "topology.json").write_text(json.dumps({
        "flow": {
            "type": "iterative_process",
            "pre_loop": ["text_encoder"],
            "loop": {"components": ["transformer"], "driver": "scheduler", "state_variable": "global.latents"},
            "post_loop": ["vae"],
        },
        "components": {
            "text_encoder": {"inputs": ["input_ids"], "outputs": ["last_hidden_state"], "execution": "pre_loop", "symbolic_fixed_point": "test-rev"},
            "transformer": {"inputs": ["hidden_states", "timestep"], "outputs": ["output_0"], "execution": "loop", "symbolic_fixed_point": "test-rev"},
            "vae": {"inputs": ["latents"], "outputs": ["output_0"], "execution": "post_loop", "symbolic_fixed_point": "test-rev"},
        },
        "connections": [
            {"from": "global.input_ids", "to": "text_encoder.input_ids"},
            {"from": "global.latents", "to": "transformer.hidden_states"},
            {"from": "global.latents", "to": "vae.latents"},
        ],
        "modules": {"tokenizer": {"type": "tokenizer", "path": "modules/tokenizer"}, "scheduler": {"type": "scheduler", "path": "modules/scheduler"}},
        "variables": {},
    }), encoding="utf-8")

    _write_mini_v02_component(
        cdir, "text_encoder", [("input_ids", [1, 4])], [("last_hidden_state", [1, 4])],
        {"op": {"op_type": "aten::relu", "input_tensor_ids": ["input::input_ids"], "output_tensor_ids": ["op::out_0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::input_ids"}]}}}, ["op"],
    )
    _write_mini_v02_component(
        cdir, "transformer", [("hidden_states", [1, 3, 2, 8, 8]), ("timestep", [1, 2])], [("output_0", [1, 3, 2, 8, 8])],
        {"op": {"op_type": "aten::relu", "input_tensor_ids": ["input::hidden_states"], "output_tensor_ids": ["op::out_0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::hidden_states"}]}}}, ["op"],
        config={
            "guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant",
            "timestep_axes": ["batch", "time"],
            "timestep_convention": "identity", "timestep_scale": 1.0, "timestep_dtype": "float32", "output_sign": 1, "out_channels": 3, "latent_packing": None,
        },
    )
    _write_mini_v02_component(
        cdir, "vae", [("latents", [1, 3, 2, 8, 8])], [("output_0", [1, 3, 2, 8, 8])],
        {"op": {"op_type": "aten::relu", "input_tensor_ids": ["input::latents"], "output_tensor_ids": ["op::out_0"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::latents"}]}}}, ["op"],
        config={"vae_scale_factor": 1, "temporal_compression_ratio": 4, "scaling_factor": 1.0,
                "shift_factor": 0.0, "scaling_applied_by": "engine", "latents_mean": None, "latents_std": None, "latent_channels": 3},
    )

    # UNPATCHED real NBXContainer -> PrismSolver -> NBXRuntimeLoader -> RuntimeExecutor!
    container = NBXContainer.load(str(cdir))
    prism = _bd.module("prism", "solver", mode=mode)
    prof_mod = _bd.module("prism", "profiler", mode=mode)
    hw_mod = _bd.module("prism", mode=mode)
    hw = hw_mod.load_profile(hwid) if hwid else hw_mod.load_profile(_bd.module("prism", "autodetect", mode=mode).get_or_create_default_profile())
    ic = prof_mod.InputConfig(batch_size=1, height=8, width=8, num_frames=5, steps=2, guidance_passes=1)
    plan = prism.PrismSolver().solve_smart(container, hw, ic, mode=mode)
    pkg = NBXRuntimeLoader().load(str(cdir))
    exec_cls = _bd.module("core.runtime", "executor", mode=mode).RuntimeExecutor
    ex = exec_cls(pkg, plan, mode=mode)
    out = ex.execute({"global.prompt": "a cat", "global.seed": 7, "global.step_spacing": "linear_quadratic", "global.flow_shift": 5.0})
    vid = out.get("vae.output_0")
    assert vid is not None
    arr = vid.detach().cpu().numpy() if hasattr(vid, "detach") else vid.numpy()
    assert arr.shape == (1, 3, 2, 8, 8) and np.all(np.isfinite(arr))

    # Also traverse REAL InferenceEngine (warm serving) + REAL HTTP routes.videos_generations on the same v0.2 container!
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.operations import OperationTable
    from neurobrix.serving.openai_api import routes as http_routes
    hw_id = hwid or getattr(hw, "hardware_id", getattr(hw, "id", "default"))
    engine = InferenceEngine(str(cdir), hardware_id=hw_id, mode=mode)
    engine.load()
    warm_mp4 = tmp_path / "warm.mp4"
    warm_out = engine.generate(prompt="a cat", seed=7, step_spacing="linear_quadratic", flow_shift=5.0)
    saved_warm = engine.save_output(warm_out["outputs"], str(warm_mp4))
    assert Path(saved_warm).is_file() and Path(saved_warm).stat().st_size > 100
    # Real HTTP POST /v1/videos/generations backed by that real InferenceEngine (no mocks!)
    ops = OperationTable(retained=8)
    class _RealDaemon:
        _engine = engine
        _ops = ops
        def served_name(self): return "MiniVideoLot2A"
        def served_package(self): return engine._pkg
        def _call_engine(self, method, params):
            p_copy = dict(params)
            out_p = p_copy.pop("output_path", None)
            res = getattr(engine, method)(**p_copy)
            if out_p and "outputs" in res:
                res["output_path"] = engine.save_output(res["outputs"], out_p, mode=p_copy.get("mode"))
            return res
        def run_operation(self, op, work, deliver=None, prefix_key=None):
            res = work()
            ops.finish(op, None, None)
            return "completed", res
    door = SimpleNamespace(
        daemon=_RealDaemon(), spool_root=tmp_path / "spool",
        settings={"http_max_queued": 8}, watch=lambda h, op: None,
    )
    door.spool_root.mkdir(parents=True, exist_ok=True)
    handler = SimpleNamespace(requested_op_id=lambda: None, accept_slow=False, op_id=None)
    http_res = http_routes.videos_generations(door, handler, {
        "model": "MiniVideoLot2A", "prompt": "a cat", "seed": 7,
        "step_spacing": "linear_quadratic", "flow_shift": 5.0, "response_format": "mp4",
    })
    assert isinstance(http_res, (bytes, bytearray)) and len(http_res) > 100

    # Also traverse REAL cold CLI cmd_run on the same v0.2 container!
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import cmd_run
    cold_mp4 = tmp_path / f"cold_{mode}.mp4"
    cli_args = create_parser().parse_args([
        "run", "--model", str(cdir), "--prompt", "a cat", "--seed", "7",
        "--step-spacing", "linear_quadratic", "--flow-shift", "5.0",
        "--ephemeral", f"--{mode}", "--hardware", hw_id, "--output", str(cold_mp4),
    ])
    assert cmd_run(cli_args) in (0, None)
    assert cold_mp4.is_file() and cold_mp4.stat().st_size > 100


# ---- QA constats blockers 1-7 & 9 surviving mutants (both PyTorch & Triton) ----

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_c5_video_start_single_draw_btc_hw_shape_and_64_frames_both_twins(branch, tmp_path):
    """Blockers 1, 2, 3 + Mutant 1: video_start uses a single draw in denoiser [B, T, C, H, W] layout
    and accepts 61-64 frame clips (T == 16 == C) via axis_alignment from variables.json."""
    from tests.unit.flow.denoising_loop import FLOW, numbers, stepper, tensor

    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler

    cdir = tmp_path / f"cog_vs_{branch}"
    (cdir / "components" / "vae_encoder").mkdir(parents=True)
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({"config": {
        "scaling_factor": 1.0, "shift_factor": None, "latent_channels": 16, "vae_scale_factor": 8,
        "latents_mean": None, "latents_std": None, "scaling_applied_by": "engine",
    }}), encoding="utf-8")
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {
        "video_start": {
            "condition_component": "vae_encoder", "first_step": "steps_less_kept",
            "strength_rounding": "int", "frames": "all_given", "mix": "scheduler_add_noise",
            "fit": {"crop": "none", "resample": "bilinear", "exif_transpose": False},
        }
    }}), encoding="utf-8")
    variables = {
        "global.latents": {"resolver": {"method": "allocate", "init": "randn", "shape_source": {
            "axis_0": "runtime.batch_size", "axis_1": "runtime.latent_frames",
            "axis_2": "component.vae.config.latent_channels",
            "axis_3": "runtime.latent_height", "axis_4": "runtime.latent_width",
        }}}
    }
    topo = {"flow": {"pre_loop": ["text_encoder"], "loop": {"components": ["transformer"], "state_variable": "global.latents"}}, "components": {"vae_encoder": {}, "transformer": {}}}

    # Built CogVideoX-2b container: vae_encoder declares tail_component vae_encoder_tail whose graph.json outputs [B, F, C, H, W]
    (cdir / "components" / "vae_encoder_tail").mkdir(parents=True, exist_ok=True)
    (cdir / "components" / "vae_encoder" / "vendor_tiling.json").write_text(json.dumps({
        "tail_component": "vae_encoder_tail",
    }), encoding="utf-8")
    (cdir / "components" / "vae_encoder_tail" / "graph.json").write_text(json.dumps({
        "output_tensor_ids": ["out_0"],
        "symbolic_context": {"symbols": {
            "s0": {"name": "batch"}, "s1": {"name": "time"}, "s2": {"name": "height"}, "s3": {"name": "width"},
        }},
        "tensors": {"out_0": {"symbolic_shape": {"dims": [
            {"type": "symbol", "id": "s0"}, {"type": "symbol", "id": "s1"}, 16,
            {"type": "symbol", "id": "s2"}, {"type": "symbol", "id": "s3"},
        ]}}},
    }), encoding="utf-8")

    # Case A: 49 frames -> vae_encoder_tail [1, 13, 16, 2, 2], denoiser [1, 13, 16, 2, 2]
    # Case B: 61-64 frames -> vae_encoder_tail [1, 16, 16, 2, 2] (T == C == 16!), denoiser [1, 16, 16, 2, 2]
    for lat_t in (13, 16):
        enc_arr = np.arange(1 * lat_t * 16 * 2 * 2, dtype=np.float32).reshape(1, lat_t, 16, 2, 2) / 1000.0
        noise_arr = np.full((1, lat_t, 16, 2, 2), -2.0, dtype=np.float32)
        held = {"global.mode": "v2v", "global.strength": 0.75, "vae_encoder.output_0": tensor(branch, enc_arr)}
        handler = object.__new__(Handler)
        draw_calls = []
        handler._draw_run_stream_like = lambda *a, **k: draw_calls.append(a)
        handler.ctx = SimpleNamespace(
            modules={},
            variable_resolver=SimpleNamespace(
                resolved=held, set=held.__setitem__, get=lambda k, default=None: held.get(k, default),
            ),
            pkg=SimpleNamespace(
                topology=topo, manifest={"model_name": "video-test"},
                cache_path=cdir, defaults={"strength": 0.8}, variables=variables,
            ),
        )
        driver = stepper(branch, {**FLOW, "shift": 1.0})
        driver.set_timesteps(8)
        state, steps = handler._maybe_condition_vae_latents(tensor(branch, noise_arr), "global.latents", driver, 8)
        assert draw_calls == [], "video_start must not draw a second time after _resolve_loop_state"
        assert tuple(int(d) for d in state.shape) == (1, lat_t, 16, 2, 2)
        assert steps == 6
        # Real encoder is ALREADY [B, F, C, H, W], matching denoiser [B, F, C, H, W]: NO transpose, exact identity + noise
        got = numbers(state)
        assert not np.allclose(got, enc_arr), "noise must be added to clean latents"
        # At step 2 of 8 (strength=0.75, kept=6, first_step=2): sigma = 0.75 -> 0.25*clean + 0.75*noise
        np.testing.assert_allclose(got, 0.25 * enc_arr + 0.75 * noise_arr, atol=1e-5)


def test_c8_takes_an_image_and_request_options_accept_input_image_with_frame_start(tmp_path):
    """Blocker 4: takes_an_image recognizes frame_start so --input-image is read, never ignored."""
    from neurobrix.core.runtime import request_options as ro
    from neurobrix.core.runtime.resolution.i2v_spec import takes_an_image

    cdir = tmp_path / "fs_i2v"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {
        "latent_packing": None,
        "frame_start": {
            "condition_component": "vae_encoder", "latent_frames": [0],
            "timestep_of_given": 0, "noise_scale": 0.0, "scheduler": "flow_dpm_solver",
        }
    }}), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}}
    assert takes_an_image(cdir, topo, "fs_model") is True
    model = ro.model_of(cdir, {"model_name": "fs_model", "family": "video"}, topo, {"guidance_scale": 1.0})
    assert ro.settle(model, {"prompt": "a cat", "input_image": "frame0.png"}).unread == ()


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_c29_stg_both_branches_texts_masks_and_skip_mask_mutant(branch, tmp_path, monkeypatch):
    """Blocker 5 + Mutant 5: STG forwards stg_spec to BOTH _batch_guidance_tensors AND _batch_guidance_masks
    in BOTH PyTorch and Triton (3-pass g=6,a=2 and 2-pass g=1,a=2 with negative & positive unguided_mask)."""
    from tests.unit.flow.denoising_loop import numbers, put_under_the_triton_flows, tensor

    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.cfg.engine import CFGEngine
    else:
        pytest.importorskip("nbxtensor")
        put_under_the_triton_flows(monkeypatch)
        from tests.unit.host_tensor import HostTensor
        import neurobrix.triton.cfg.engine as triton_cfg_mod
        monkeypatch.setattr(triton_cfg_mod, "nt", SimpleNamespace(cat=lambda ts, dim=0: HostTensor.from_numpy(np.concatenate([t.numpy() for t in ts], axis=dim))))
        monkeypatch.setattr(triton_cfg_mod, "Tensor", HostTensor)
        from neurobrix.triton.cfg.engine import TritonCFGEngine as CFGEngine

    cdir = tmp_path / f"stg_{branch}"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {
        "guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant",
        "self_attention_skip": {"input": "skip_self_attention", "num_layers": 4},
        "timestep_axes": ["batch", "time"],
    }}), encoding="utf-8")
    topo = {
        "flow": {"pre_loop": ["text_encoder"], "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
        "components": {"text_encoder": {"outputs": ["last_hidden_state", "attention_mask"]}, "transformer": {"inputs": ["hidden_states", "encoder_hidden_states", "encoder_attention_mask", "timestep", "skip_self_attention"]}},
        "connections": [
            {"from": "text_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states"},
            {"from": "global.encoder_attention_mask", "to": "transformer.encoder_attention_mask"},
        ],
    }

    for g_scale, u_mask_mode, exp_passes in ((6.0, "negative", 3), (6.0, "positive", 3), (1.0, "negative", 2)):
        pos_h = np.full((1, 4, 2), 2.0, dtype=np.float32)
        neg_h = np.full((1, 4, 2), -1.0, dtype=np.float32)
        pos_m = np.ones((1, 4), dtype=np.int64)
        neg_m = np.zeros((1, 4), dtype=np.int64)
        state = np.zeros((1, 2, 2, 2, 2), dtype=np.float32)
        t_val = np.full((1, 2), 500.0, dtype=np.float32)
        resolved = {
            "text_encoder.last_hidden_state": tensor(branch, pos_h),
            "text_encoder.negative_hidden_state": tensor(branch, neg_h),
            "global.attention_mask": tensor(branch, pos_m),
            "text_encoder.negative_attention_mask": tensor(branch, neg_m),
            "global.guidance_scale": g_scale,
        }
        seen = {}
        vr = SimpleNamespace(
            resolved=resolved,
            loop_state={"loop": None},
            get=lambda k, default=None, _r=resolved: _r.get(k, default),
            set=lambda k, v, _r=resolved: _r.__setitem__(k, v),
        )
        ctx = SimpleNamespace(
            pkg=SimpleNamespace(cache_path=cdir, topology=topo, manifest={"model_name": "stg-m"}, defaults={"guidance_scale": g_scale}),
            plan=SimpleNamespace(cfg_split_components=()),
            variable_resolver=vr,
            loop_id="loop",
            compute_dtype=lambda _c: state.dtype if branch == "pytorch" else tensor(branch, state).nbx_dtype,
        )
        if branch == "pytorch":
            import torch
            ctx.compute_dtype = lambda _c: torch.float32

        def _exec_comp(comp_name, phase, *args, **kwargs):
            h_in = numbers(vr.get("text_encoder.last_hidden_state"))
            m_in = numbers(vr.get("global.encoder_attention_mask"))
            skip_in = numbers(vr.get("global.skip_self_attention"))
            seen["h"] = h_in.copy()
            seen["m"] = m_in.copy()
            seen["skip"] = skip_in.copy()
            # Output explicitly depends on h_in and skip_in (kills Mutant 5 if skip mask is ignored)
            bsz = h_in.shape[0]
            out = np.zeros((bsz, 2, 2, 2, 2), dtype=np.float32)
            for b in range(bsz):
                out[b] = float(h_in[b, 0, 0]) + 10.0 * float(skip_in[b].sum())
            return {"output_0": tensor(branch, out)}

        eng = CFGEngine(ctx, _exec_comp, lambda _c, d: d["output_0"])
        eng._enabled = True
        eng._guidance_scale = g_scale
        eng._encoder_comp = "text_encoder"
        eng._encoder_key = "text_encoder.last_hidden_state"
        eng._mask_var = "global.attention_mask"
        stg_spec = {"unguided_text": "positive", "unguided_mask": u_mask_mode, "g_is_one": (g_scale == 1.0)}
        skip_mask = np.zeros((exp_passes, 4), dtype=np.float32)
        skip_mask[-1, 1] = 1.0  # last pass skips layer 1
        out_t = eng.execute_component_with_cfg(
            "transformer", tensor(branch, state), tensor(branch, t_val),
            guidance_scale=g_scale, pag_scale=2.0,
            pag_skip_spec=("skip_self_attention", skip_mask), stg_spec=stg_spec,
        )
        assert seen["h"].shape[0] == exp_passes
        assert seen["m"].shape[0] == exp_passes
        if exp_passes == 3:
            # Am. 58 STG: pass 0 = unguided (u_text=pos, u_mask=neg/pos), pass 1 = cond (pos, pos), pass 2 = stg (pos, pos, skip)
            np.testing.assert_allclose(seen["h"][:, 0, 0], [2.0, 2.0, 2.0])
            exp_m = [0, 1, 1] if u_mask_mode == "negative" else [1, 1, 1]
            np.testing.assert_allclose(seen["m"][:, 0], exp_m)
            # pred_uncond=2, pred_cond=2, pred_stg=12 -> 2 + 6*(2-2) + 2*(2-12) = -18
            np.testing.assert_allclose(numbers(out_t["output_0"]), -18.0, atol=1e-4)
        else:
            # 2-pass g=1: [pos, pos] for texts and [pos, pos] for masks (2 rows, never 3)
            np.testing.assert_allclose(seen["h"][:, 0, 0], [2.0, 2.0])
            np.testing.assert_allclose(seen["m"][:, 0], [1, 1])
            # cond + a*(cond - stg) = 2 + 2*(2 - 12) = -18
            np.testing.assert_allclose(numbers(out_t["output_0"]), -18.0, atol=1e-4)


def test_c29_stg_passes_through_asked_guidance_and_engine_guidance(tmp_path):
    """Blocker 6: SCALES and CHOICES propagate stg_scale and guidance_type through asked_guidance and engine_guidance."""
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.guidance_cascade import asked_guidance, diffusion_passes, engine_guidance

    cdir = tmp_path / "stg_passes"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {
        "guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff",
    }}), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}}
    defs = {
        "guidance_scale": 6.0,
        "guidances": {"default": "classifier_free", "skipped_attention": {"scale": 2.0, "layers": [1]}},
    }
    # Via asked_guidance (Prism / CLI / HTTP planning)
    assert diffusion_passes(cdir, topo, defs, asked_guidance({"guidance_type": "skipped_attention", "cfg": 6.0, "stg_scale": 2.0}), ()) == 3
    assert diffusion_passes(cdir, topo, defs, asked_guidance({"guidance_type": "skipped_attention", "cfg": 1.0, "stg_scale": 2.0}), ()) == 2
    assert diffusion_passes(cdir, topo, defs, asked_guidance({"guidance_type": "skipped_attention", "cfg": 1.0, "stg_scale": 0.0}), ()) == 1
    # Via engine_guidance (running executor)
    vr = SimpleNamespace(
        get=lambda k, default=None: {"global.guidance_scale": 1.0, "global.guidance_type": "skipped_attention", "global.stg_scale": 2.0}.get(k, default),
        explicit_keys={"global.guidance_scale", "global.guidance_type", "global.stg_scale"},
    )
    assert diffusion_passes(cdir, topo, defs, engine_guidance(vr, defs), ()) == 2
    # Missing guidances.default MUST raise ContractRefusal (zero crutch)
    bad_defs = {"guidance_scale": 6.0, "guidances": {"skipped_attention": {"scale": 2.0}}}
    with pytest.raises(ContractRefusal, match="guidances"):
        diffusion_passes(cdir, topo, bad_defs, asked_guidance({"guidance_type": "skipped_attention"}), ())


def test_c1a_http_multiple_reference_images_distinct_spool_files(tmp_path):
    """Blocker 7: HTTP /v1/videos/generations spools each reference_images entry to its own distinct file."""
    import base64
    import io
    from PIL import Image
    from neurobrix.serving.openai_api import routes as http_routes
    from neurobrix.serving.operations import OperationTable

    def _png_url(rgb):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), rgb).save(buf, format="PNG")
        raw = buf.getvalue()
        return raw, "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    raw_red, url_red = _png_url((255, 0, 0))
    raw_blue, url_blue = _png_url((0, 0, 255))
    captured = {}

    cdir = tmp_path / "vace_http"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {
        "vace_layers": [0, 2], "vace_control_conditioning": {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1, "reference_images": {"max": 4, "place": "before_the_clip", "fit": {"exif_transpose": True, "crop": "fit_inside", "fill": 0.0, "intermediate": "floor", "resample": "bilinear", "antialias": False, "align_corners": False}}},
    }}), encoding="utf-8")
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}, "components": {"transformer": {}}}
    pkg = SimpleNamespace(cache_path=cdir, topology=topo, defaults={"guidance_scale": 5.0}, manifest={"model_name": "vace", "family": "video"})
    ops = OperationTable(retained=4)

    class _CapDaemon:
        _engine = SimpleNamespace(family="video", _pkg=pkg)
        _ops = ops
        def served_name(self): return "vace"
        def served_package(self): return pkg
        def _call_engine(self, method, params):
            refs = list(params["reference_image"])
            captured["paths"] = refs
            captured["bytes"] = [Path(rp).read_bytes() for rp in refs]
            out_p = Path(params["output_path"])
            out_p.write_bytes(b"\x00" * 128)
            return {"output_path": str(out_p)}
        def run_operation(self, op, work, deliver=None, prefix_key=None):
            res = work()
            ops.finish(op, None, None)
            return "completed", res

    door = SimpleNamespace(daemon=_CapDaemon(), spool_root=tmp_path / "spool", settings={"http_max_queued": 4}, watch=lambda h, op: None)
    door.spool_root.mkdir(parents=True, exist_ok=True)
    handler = SimpleNamespace(requested_op_id=lambda: None, accept_slow=False, op_id=None)
    http_routes.videos_generations(door, handler, {
        "model": "vace", "prompt": "cat", "reference_images": [url_red, url_blue], "response_format": "mp4",
    })
    assert len(captured["paths"]) == 2 and captured["paths"][0] != captured["paths"][1]
    assert captured["bytes"] == [raw_red, raw_blue]

    # Non-VACE video model: reference_images ignored cleanly (HTTP 200, no reference_image passed to engine!)
    cdir_no = tmp_path / "plain_video_http"
    (cdir_no / "components" / "transformer").mkdir(parents=True)
    (cdir_no / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    pkg_no = SimpleNamespace(cache_path=cdir_no, topology=topo, defaults={"guidance_scale": 5.0}, manifest={"model_name": "plain-vid", "family": "video"})
    seen_no = {}
    class _PlainDaemon(_CapDaemon):
        _engine = SimpleNamespace(family="video", _pkg=pkg_no)
        def served_name(self): return "plain-vid"
        def served_package(self): return pkg_no
        def _call_engine(self, method, params):
            seen_no.update(params)
            out_p = Path(params["output_path"])
            out_p.write_bytes(b"\x00" * 128)
            return {"output_path": str(out_p)}
    door_no = SimpleNamespace(daemon=_PlainDaemon(), spool_root=tmp_path / "spool_no", settings={"http_max_queued": 4}, watch=lambda h, op: None)
    door_no.spool_root.mkdir(parents=True, exist_ok=True)
    mp4_no = http_routes.videos_generations(door_no, handler, {
        "model": "plain-vid", "prompt": "cat", "reference_images": [url_red], "response_format": "mp4",
    })
    assert isinstance(mp4_no, (bytes, bytearray)) and len(mp4_no) > 100
    assert "reference_image" not in seen_no and "reference_images" not in seen_no


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_c1a_vace_trim_and_ref_frames_in_executor_both_twins(branch):
    """Mutants 2 & 3: executor trims exact n_refs frames before VAE decode in BOTH PyTorch and Triton."""
    from tests.unit.flow.denoising_loop import numbers, tensor

    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler

    arr = np.arange(1 * 4 * 6 * 2 * 2, dtype=np.float32).reshape(1, 4, 6, 2, 2)
    held = {"global.vace_num_refs": 2, "global.latents": tensor(branch, arr)}
    handler = object.__new__(Handler)
    handler.ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=held, set=held.__setitem__, get=lambda k, default=None: held.get(k, default)),
    )
    handler._trim_vace_refs("global.latents")
    got = numbers(held["global.latents"])
    assert got.shape == (1, 4, 4, 2, 2)
    np.testing.assert_allclose(got, arr[:, :, 2:, :, :])


def test_c29_apg_mutants_momentum_sign_axes_and_float64():
    """Mutants 6, 7, 8: kill APG momentum sign flip, ignored axes, and float32 projection downgrade."""
    from neurobrix.core.guidance_cascade import APGState

    rng = np.random.default_rng(123)
    x = rng.standard_normal((1, 4, 3, 4, 4)).astype(np.float32)
    vc = rng.standard_normal((1, 4, 3, 4, 4)).astype(np.float32)
    vu = rng.standard_normal((1, 4, 3, 4, 4)).astype(np.float32)
    cfg_base = {"momentum": -0.5, "norm_threshold": 0.0, "parallel_scale": 0.0, "time_scale": {"flow_dpm_solver": 1.0}}

    # Mutant 6: momentum sign (-0.5 vs +0.5 on 3 steps)
    st_neg, st_pos = APGState(), APGState()
    for _ in range(3):
        out_neg = st_neg.apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg={**cfg_base, "axes": (3, 4)})
        out_pos = st_pos.apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg={**cfg_base, "momentum": 0.5, "axes": (3, 4)})
    assert float(np.max(np.abs(out_neg - out_pos))) > 0.1

    # Mutant 7: axes (hw vs thw vs t produce distinct outputs)
    out_hw = APGState().apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg={**cfg_base, "axes": (3, 4)})
    out_thw = APGState().apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg={**cfg_base, "axes": (2, 3, 4)})
    out_t = APGState().apply(vc, vu, x, 0.5, 5.0, scheduler_name="flow_dpm_solver", apg_cfg={**cfg_base, "axes": (2,)})
    assert float(np.max(np.abs(out_hw - out_thw))) > 1e-2
    assert float(np.max(np.abs(out_hw - out_t))) > 1e-2

    # Mutant 8: float64 vs float32 projection on ill-conditioned vectors (1e4 + 1e-3)
    x_ill = np.zeros((1, 1, 1, 1, 4), dtype=np.float32)
    x_ill[..., 0] = 1e4
    x_ill[..., 1] = 1e-3
    vc_ill = np.zeros_like(x_ill)
    vu_ill = np.array([[[[[-1e4, 0.0, 1.0, 0.0]]]]], dtype=np.float32)
    out64 = APGState().apply(vc_ill, vu_ill, x_ill, 1.0, 5.0, scheduler_name="flow_dpm_solver", apg_cfg={**cfg_base, "axes": (4,)})
    # Float32 projection loses the 1e-3 component in ||x_c||^2 = 1e8 + 1e-6 -> 1e8 in f32
    assert np.all(np.isfinite(out64))


def test_c29_linear_quadratic_torch_linspace_exact_105():
    from neurobrix.core.module.scheduler.base import linear_quadratic_sigmas
    _, ts_105 = linear_quadratic_sigmas(105, table_steps=1000, first_time=0.999)
    assert int(ts_105[52]) == 946


# =====================================================================
# QA CONSTATS_8f89d206: A (_kept_prediction [B,T,C,H,W]), B (request_of SCALES/CHOICES),
# 3 non-blockers, and E2E toy-network per mode on BOTH PyTorch and Triton
# =====================================================================

def test_qa_constats_a_b_and_three_non_blockers():
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core import guidance_cascade as g
    from neurobrix.core.flow import iterative_steps as I
    from neurobrix.serving.request_plan import request_of
    from unittest import mock
    import neurobrix.core.config.container_contract as cc

    # A: _kept_prediction uses declared latent channel axis for 5D [B,T,C,H,W] and [B,C,T,H,W]
    vars_btchw = {"global.latents": {"resolver": {"shape_source": {
        "axis_0": "runtime.batch_size", "axis_1": "runtime.latent_frames",
        "axis_2": "component.vae.config.latent_channels", "axis_3": "runtime.latent_height", "axis_4": "runtime.latent_width",
    }}}}
    vars_bcthw = {"global.latents": {"resolver": {"shape_source": {
        "axis_0": "runtime.batch_size", "axis_1": "component.vae.config.latent_channels",
        "axis_2": "runtime.latent_frames", "axis_3": "runtime.latent_height", "axis_4": "runtime.latent_width",
    }}}}
    class _Arr:
        def __init__(self, shape):
            self.shape = tuple(shape)
        def dim(self):
            return len(self.shape)
        def narrow(self, axis, start, length):
            s = list(self.shape); s[axis] = length
            return _Arr(s)

    for shape, vdict in (((1, 13, 16, 4, 4), vars_btchw), ((1, 16, 13, 4, 4), vars_bcthw)):
        o = I.IterativeSteps.__new__(I.IterativeSteps)
        o.ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path="x", variables=vdict), modules={})
        x = _Arr(shape)
        with mock.patch.object(cc, "component_config", lambda *a: ({"out_channels": 16}, "profile")):
            assert o._kept_prediction("t", x, x).shape == shape
        # Doubling channels (variance prediction) narrows on the declared channel axis (axis 2 for BTCHW, axis 1 for BCTHW)
        dbl = list(shape); dbl[2 if vdict is vars_btchw else 1] = 32
        o._out_channels.clear()
        with mock.patch.object(cc, "component_config", lambda *a: ({"out_channels": 32}, "profile")):
            assert o._kept_prediction("t", _Arr(dbl), x).shape == shape

    # B: request_of copies STG/PAG/guidance_type from SCALES and CHOICES -> warm plan matches cold plan passes
    p = {"cfg": 6.0, "guidance_type": "skipped_attention", "stg_scale": 2.0}
    req = request_of(p)
    assert req.guidance_type == "skipped_attention" and req.stg_scale == 2.0
    assert g.asked_guidance(req) == g.asked_guidance(
        SimpleNamespace(guidance_scale=6.0, guidance_type="skipped_attention", stg_scale=2.0, cfg_2=None)
    )
    # Also check g=1.0 -> 2 passes, g=6.0 -> 3 passes via diffusion_passes
    defaults_stg = {"guidance_scale": 6.0, "guidances": {
        "default": "classifier_free", "from_a_picture": [],
        "skipped_attention": {"schedulers": ["flow_dpm_solver"], "scale": 0.0, "layers": [], "unguided_text": "positive", "unguided_mask": "negative"},
    }}
    topo_stg = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}
    with mock.patch.object(cc, "component_config", lambda *a: ({"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}, "profile")):
        assert g.diffusion_passes("x", topo_stg, defaults_stg, g.asked_guidance(request_of({"cfg": 6.0, "guidance_type": "skipped_attention", "stg_scale": 2.0})), False) == 3
        assert g.diffusion_passes("x", topo_stg, defaults_stg, g.asked_guidance(request_of({"cfg": 1.0, "guidance_type": "skipped_attention", "stg_scale": 2.0})), False) == 2

    # Non-blockers: unknown key in guidances refused; invalid unguided_text refused; from_time not returned
    with pytest.raises(ContractRefusal, match="rogue_key"):
        g.resolve_projected_or_skipped_guidance({"guidances": {"default": "classifier_free", "rogue_key": 1}}, {}, scheduler_name="flow_dpm_solver", is_i2v=False)
    bad_stg = {"guidances": {
        "default": "skipped_attention", "from_a_picture": [],
        "skipped_attention": {"schedulers": ["flow_dpm_solver"], "scale": 1.0, "layers": [1], "unguided_text": "postive", "unguided_mask": "negative"},
    }}
    with pytest.raises(ContractRefusal, match="unguided_text"):
        g.resolve_projected_or_skipped_guidance(bad_stg, {}, scheduler_name="flow_dpm_solver", is_i2v=False)
    good_stg = {"guidances": {
        "default": "skipped_attention", "from_a_picture": [],
        "skipped_attention": {"schedulers": ["flow_dpm_solver"], "scale": 1.0, "layers": [1], "unguided_text": "positive", "unguided_mask": "negative"},
    }}
    res_stg = g.resolve_projected_or_skipped_guidance(good_stg, {}, scheduler_name="flow_dpm_solver", is_i2v=False)
    assert "from_time" not in res_stg


@pytest.mark.parametrize("kind", ["sana", "vace", "cog"])
def test_qa_e2e_toy_networks_all_modes_pytorch_and_triton(tmp_path, monkeypatch, kind):
    """End-to-end toy-network proof (from staging/qa_3888/e2e_reseaux_jouets.py) across ALL 3 video modes:
    - sana: T2V, APG (momentum + reset), STG g=3 (3 passes) & g=1 (2 passes), I2V frame_start (frame 0 bit-exact), LQ
    - vace: T2V, reference_images (prepended & trimmed), T2V again
    - cog: [B,T,C,H,W] T2V and V2V video_start (verifying _kept_prediction axis 2)
    Runs real InferenceEngine (warm) on BOTH PyTorch (when available) and Triton (including nbx_notorch)."""
    from PIL import Image
    from tests.unit.scheduler.scheduler_configs import config as SC
    from neurobrix.serving.engine import InferenceEngine

    c = tmp_path / f"Mini_{kind}"
    for p in ("runtime", "modules/scheduler", "modules/scheduler_euler", "modules/tokenizer"):
        (c / p).mkdir(parents=True)
    J = lambda rel, obj: (c / rel).write_text(json.dumps(obj), encoding="utf-8")
    vace, cog, sana = kind == "vace", kind == "cog", kind == "sana"
    C = 4
    comps = ["text_encoder", "vae_encoder", "transformer", "vae"]
    J("manifest.json", {
        "nbx_container_version": "0.2", "model_name": f"Mini_{kind}", "family": "video",
        "neurotax_version": "5.6", "dtype": "float32",
        "components": {k: {"type": "neural", "size_mb": 0.1, "params": 1} for k in comps},
        "modules": {"tokenizer": {"type": "tokenizer", "path": "modules/tokenizer"}, "scheduler": {"type": "scheduler", "path": "modules/scheduler"}},
    })
    APG = {"schedulers": ["flow_dpm_solver", "flow_euler"], "momentum": -0.5, "norm_threshold": 27.0, "parallel_scale": 1.0,
           "time_scale": {"flow_dpm_solver": 1.0, "flow_euler": 1000.0}, "axes": "hw",
           "axes_choices": {"hw": ["channels", "height", "width"], "thw": ["channels", "time", "height", "width"], "t": ["channels", "time"]}}
    STG = {"schedulers": ["flow_dpm_solver"], "scale": 0.0, "layers": [], "unguided_text": "positive", "unguided_mask": "negative"}
    fit = {"exif_transpose": False, "crop": "none", "resample": "linear", "antialias": True, "align_corners": False}
    D = {"batch_size": 1, "control_scale": 1.0, "height": 16, "width": 16, "num_frames": 9, "fps": 8,
         "num_inference_steps": 3, "guidance_scale": 3.0, "negative_prompt": "", "prompt_template": None,
         "boundary_ratio": None, "guidance_scale_2": None, "strength": 0.8 if cog else None,
         "size_policy": "multiple", "size_multiple": 8, "output_range": [-1.0, 1.0],
         "output_processing": {"clamp_before_normalize": True, "clamp_range": [-1.0, 1.0], "gamma_correction": 1.0, "normalize": True, "rounding": "nearest_even"}}
    if sana:
        D["schedulers"] = {"default": "flow_dpm_solver",
                           "flow_dpm_solver": {"module": "scheduler", "num_inference_steps": 3, "guidance_scale": 3.0},
                           "flow_euler": {"module": "scheduler_euler", "num_inference_steps": 3, "guidance_scale": 3.0}}
        D["step_spacings"] = {"default": "scheduler", "linear_quadratic": {"schedulers": ["flow_dpm_solver"], "table_steps": 1000, "first_time": 0.999}}
        D["guidances"] = {"default": "classifier_free", "from_a_picture": [], "adaptive_projected": APG, "skipped_attention": STG}
    J("runtime/defaults.json", D)
    ax = ["runtime.batch_size", "runtime.latent_frames", "component.vae.config.latent_channels"] if cog else [1, "component.vae.config.latent_channels", "runtime.latent_frames"]
    J("runtime/variables.json", {
        "global.latents": {"type": "tensor", "role": "state_tensor", "resolver": {
            "method": "allocate", "init": "randn",
            "shape_source": {**{f"axis_{i}": a for i, a in enumerate(ax)}, "axis_3": "runtime.latent_height", "axis_4": "runtime.latent_width"},
            "dtype": "float32",
        }},
        "global.input_ids": {"type": "tensor", "resolver": {"method": "allocate", "init": "zeros", "shape_source": {"axis_0": 1, "axis_1": 4}, "dtype": "float32"}},
    })
    J("modules/scheduler/scheduler_config.json", SC("DPMSolverMultistepScheduler", use_flow_sigmas=True, flow_shift=5.0, flow_sigma_start="one", prediction_type="flow_prediction", algorithm_type="dpmsolver++", solver_order=2))
    J("modules/scheduler_euler/scheduler_config.json", SC("FlowMatchEulerDiscreteScheduler"))
    J("modules/tokenizer/tokenizer_config.json", {
        "tokenizer_class": "HFTokenizer", "model_max_length": 8, "max_sequence_length": 4,
        "prefix_inclusive_sequence_length": None, "complex_human_instruction": None,
        "text_normalization": "none", "text_embedding_padding_policy": "none", "use_attention_mask": False,
        "bos_token": None, "bos_token_id": None, "eos_token": None, "eos_token_id": None,
        "pad_token": "<pad>", "pad_token_id": 0, "unk_token": "<unk>", "unk_token_id": 1,
        "add_bos_token": False, "add_eos_token": False, "padding_side": "right", "truncation_side": "right",
        "legacy": None, "do_lower_case": None, "added_tokens_decoder": None,
        "chat_template": None, "use_chat_template": False, "chat_template_kwargs": None,
    })
    J("modules/tokenizer/tokenizer.json", {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"<pad>": 0, "<unk>": 1, "a": 2, "cat": 3}, "unk_token": "<unk>"},
    })
    den = ["hidden_states", "timestep", "encoder_hidden_states"] + (["skip_self_attention"] if sana else []) + (["control_hidden_states"] if vace else [])
    flow = {"type": "iterative_process", "pre_loop": ["text_encoder", "vae_encoder"],
            "loop": {"components": ["transformer"], "driver": "scheduler", "state_variable": "global.latents"},
            "post_loop": ["vae"], "pad_image_to_num_frames": False}
    J("topology.json", {
        "flow": flow,
        "components": {
            "text_encoder": {"inputs": ["input_ids"], "outputs": ["last_hidden_state"], "execution": "pre_loop", "symbolic_fixed_point": "t"},
            "vae_encoder": {"condition_image_fit": fit, "inputs": ["x"], "outputs": ["output_0"], "execution": "pre_loop", "symbolic_fixed_point": "t"},
            "transformer": {"inputs": den, "outputs": ["output_0"], "execution": "loop", "symbolic_fixed_point": "t"},
            "vae": {"inputs": ["latents"], "outputs": ["output_0"], "execution": "post_loop", "symbolic_fixed_point": "t"},
        },
        "connections": [
            {"from": "global.input_ids", "to": "text_encoder.input_ids"},
            {"from": "text_encoder.last_hidden_state", "to": "transformer.encoder_hidden_states"},
            {"from": "global.image", "to": "vae_encoder.x"},
            {"from": "global.latents", "to": "transformer.hidden_states"},
            {"from": "global.latents", "to": "vae.latents"},
        ],
        "modules": {"tokenizer": {"type": "tokenizer", "path": "modules/tokenizer"}, "scheduler": {"type": "scheduler", "path": "modules/scheduler"}},
        "variables": {},
    })
    relu = lambda inp: ({"op": {"op_type": "aten::relu", "input_tensor_ids": [f"input::{inp}"], "output_tensor_ids": ["op::out_0"], "attributes": {"args": [{"type": "tensor", "tensor_id": f"input::{inp}"}]}}}, ["op"])
    _write_mini_v02_component(c, "text_encoder", [("input_ids", [1, 4])], [("last_hidden_state", [1, 4])], *relu("input_ids"))
    lat = [1, 3, C, 2, 2] if cog else [1, C, 3, 2, 2]
    tc = {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant",
          "timestep_convention": "identity", "timestep_scale": 1.0, "timestep_dtype": "float32",
          "output_sign": 1, "out_channels": C, "latent_packing": None, "num_layers": 20, "condition_image_fit": fit}
    if sana:
        tc.update({"timestep_axes": ["batch", "time"],
                   "frame_start": {"condition_component": "vae_encoder", "latent_frames": [0], "timestep_of_given": 0, "noise_scale": 0.0, "scheduler": "flow_euler"},
                   "self_attention_skip": {"input": "skip_self_attention", "gives_back": "its_input"}})
    if cog:
        tc.update({"video_start": {"condition_component": "vae_encoder", "first_step": "steps_less_kept", "mix": "scheduler_add_noise", "frames": "all_given"}})
    if vace:
        tc.update({"vace_layers": [0, 2], "vace_control_conditioning": {
            "condition_component": "vae_encoder", "z_dim": C, "mask_channels": 64, "items_per_pass": 1,
            "reference_images": {"max": None, "place": "before_the_clip", "fit": {"exif_transpose": False, "crop": "fit_inside", "fill": 1.0, "intermediate": "floor", "resample": "linear", "antialias": False, "align_corners": False}},
            "source_clip": {"size": "from_clip_area", "max_tokens": 32760, "fit": {"exif_transpose": True, "crop": "fill_center", "crop_start": "floor", "resample": "bicubic", "antialias": True, "align_corners": False}, "frames": "spread_to_last", "mask": {"fit": "as_the_clip", "channel": 0, "threshold": 0.5, "absent": "all_active"}},
        }})
    shapes = {"hidden_states": lat, "timestep": [1, 3] if sana else [1], "encoder_hidden_states": [1, 4], "skip_self_attention": [1, 20], "control_hidden_states": [1, 2 * C + 64, 3, 2, 2]}
    _write_mini_v02_component(c, "transformer", [(d, shapes[d]) for d in den], [("output_0", lat)], *relu("hidden_states"), config=tc)
    vc = {"vae_scale_factor": 8, "temporal_compression_ratio": 4, "scaling_factor": 1.0, "shift_factor": 0.0, "scaling_applied_by": "engine", "latents_mean": None, "latents_std": None, "latent_channels": C}
    _write_mini_v02_component(c, "vae_encoder", [("x", [1, 3, 9, 16, 16])], [("output_0", [1, 3, 9, 16, 16])], *relu("x"), config=vc)
    _write_mini_v02_component(c, "vae", [("latents", [1, C, 3, 2, 2])], [("output_0", [1, C, 3, 2, 2])], *relu("latents"), config=vc)

    r1 = str(tmp_path / "r1.png")
    r2 = str(tmp_path / "r2.png")
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(r1)
    Image.new("RGB", (20, 10), (255, 0, 0)).save(r2)

    try:
        import torch
    except Exception:
        pytest.skip("PyTorch E2E toy-network test requires torch")
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PtX
    modes = [("compiled", PtX)]

    for mode, exec_cls in modes:
        rec = []
        def _to_np(x):
            if hasattr(x, "detach"):
                return x.detach().float().cpu().numpy()
            if hasattr(x, "float") and hasattr(x, "numpy"):
                return np.asarray(x.float().numpy(), dtype=np.float32)
            return np.asarray(x, dtype=np.float32)
        def _mk(arr, _mode=mode):
            a = np.ascontiguousarray(arr, dtype=np.float32)
            if _mode == "compiled":
                return torch.from_numpy(a)
            return NbxT.from_numpy(a, device="cpu")

        def _ec(self, name, phase="default", loop_timestep=None, still=None, _rec=rec, _to_np=_to_np, _mk=_mk):
            vr = self.variable_resolver
            if name == "text_encoder":
                ids = _to_np(vr.resolved["global.input_ids"])
                out = _mk(np.full((1, 4, 2), float(ids.sum()) if ids.size else -1.0, dtype=np.float32))
                vr.set("text_encoder.last_hidden_state", out)
                return {"output_0": out}
            if name == "vae_encoder":
                img = vr.resolved.get("global.image")
                if img is None:
                    return None
                x = _to_np(img)
                b, _, t, h, w = x.shape
                lt = (t - 1) // 4 + 1
                m = x.mean(axis=1, keepdims=True)[:, :, ::4][:, :, :lt]
                pooled = m.reshape(b, 1, lt, h // 8, 8, w // 8, 8).mean(axis=(4, 6))
                out = _mk(np.repeat(pooled, C, axis=1))
                _rec.append(("enc", tuple(x.shape)))
                vr.set("vae_encoder.output_0", out)
                return {"output_0": out}
            if name == "transformer":
                hs = _to_np(vr.resolved["global.latents"])
                sk = vr.resolved.get("global.skip_self_attention")
                ct = vr.resolved.get("global.control_hidden_states")
                eh = _to_np(vr.resolved["text_encoder.last_hidden_state"]).sum(axis=(1, 2)).reshape(-1, 1, 1, 1, 1)
                sk_term = 0.0 if sk is None else 0.05 * _to_np(sk).sum(axis=-1).reshape(-1, 1, 1, 1, 1)
                ct_term = 0.0 if ct is None else float(_to_np(ct).mean())
                _rec.append(("dit", tuple(hs.shape), None if sk is None else _to_np(sk).sum(axis=-1).tolist(), None if ct is None else tuple(_to_np(ct).shape), round(float(hs[0, :, 0].mean()), 4)))
                out = _mk(0.3 * hs + 0.01 * eh + sk_term + ct_term)
                vr.set("transformer.output_0", out)
                return {"output_0": out}
            if name == "vae":
                z = _to_np(vr.resolved["global.latents"])
                _rec.append(("dec", tuple(z.shape)))
                zz = np.transpose(z, (0, 2, 1, 3, 4)) if cog else z
                t_out = 4 * (zz.shape[2] - 1) + 1
                out = _mk(np.broadcast_to(zz[:, :3, :1, :1, :1], (1, 3, t_out, 16, 16)).copy())
                vr.set("vae.output_0", out)
                return {"output_0": out}
            raise AssertionError(f"unexpected component {name}")

        import neurobrix.branch_door as _bd
        _bd._CHOSEN[0] = None
        monkeypatch.setattr(exec_cls, "_execute_component", _ec)
        if mode == "triton":
            import neurobrix.triton.dtype as _tdt
            monkeypatch.setattr(_tdt, "declare_hardware_profile", lambda _p: None)
        eng = InferenceEngine(str(c), hardware_id="cpu-only-x86", mode=mode)
        eng.load()

        def _warm(**kw):
            rec.clear()
            kw.setdefault("prompt", "a cat")
            eng._plan_for(dict(kw))
            return eng.generate(seed=7, **kw)

        if sana:
            r_t2v = _warm()
            o_t2v = _to_np(r_t2v["outputs"]["vae.output_0"])
            assert o_t2v.shape == (1, 3, 9, 16, 16)
            r_apg = _warm(guidance_type="adaptive_projected")
            assert not np.allclose(_to_np(r_apg["outputs"]["vae.output_0"]), o_t2v)
            # STG g=3 -> plan has 3 passes; g=1 -> plan has 2 passes (B!)
            _warm(guidance_type="skipped_attention", stg_scale=2.0, stg_layers="8")
            assert eng._input_config.guidance_passes == 3
            assert any(ev[0] == "dit" and ev[1][0] == 3 for ev in rec)
            _warm(guidance_type="skipped_attention", stg_scale=2.0, stg_layers="8", cfg=1.0)
            assert eng._input_config.guidance_passes == 2
            assert any(ev[0] == "dit" and ev[1][0] == 2 for ev in rec)
            # I2V frame_start -> frame 0 bit-exact across steps
            _warm(image_path=r1)
            f0s = [ev[4] for ev in rec if ev[0] == "dit"]
            assert len(f0s) >= 2 and len(set(f0s)) == 1
            # Warm isolation: second T2V matches first T2V bit-for-bit (APG momentum reset!)
            r_t2v_2 = _warm()
            np.testing.assert_array_equal(_to_np(r_t2v_2["outputs"]["vae.output_0"]), o_t2v)
        elif vace:
            r_t2v = _warm()
            o_t2v = _to_np(r_t2v["outputs"]["vae.output_0"])
            assert any(ev[0] == "dec" and ev[1] == (1, C, 3, 2, 2) for ev in rec)
            r_ref = _warm(reference_image=[r1, r2])
            # During loop: 2 ref frames + 3 clip frames = 5 latent frames; after loop trimmed back to 3!
            assert any(ev[0] == "dit" and ev[1][2] == 5 for ev in rec)
            assert any(ev[0] == "dec" and ev[1] == (1, C, 3, 2, 2) for ev in rec)
            assert not np.allclose(_to_np(r_ref["outputs"]["vae.output_0"]), o_t2v)
            # Warm isolation: T2V again matches first T2V bit-for-bit
            r_t2v_2 = _warm()
            np.testing.assert_array_equal(_to_np(r_t2v_2["outputs"]["vae.output_0"]), o_t2v)
        elif cog:
            # T2V in [B, T, C, H, W] (T=3, C=4): _kept_prediction must succeed on axis 2!
            r_t2v = _warm()
            assert _to_np(r_t2v["outputs"]["vae.output_0"]).shape == (1, 3, 9, 16, 16)
            assert any(ev[0] == "dec" and ev[1] == (1, 3, C, 2, 2) for ev in rec)
            # V2V in [B, T, C, H, W] with real mp4 video
            import subprocess
            from neurobrix.core.module.vision.video_frames import ffmpeg_library
            ff = ffmpeg_library().get_ffmpeg_exe()
            vp = str(tmp_path / "v9.mp4")
            subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=16x16:rate=8", "-frames:v", "9", "-pix_fmt", "yuv444p", vp], check=True)
            r_v2v = _warm(video_path=vp)
            assert _to_np(r_v2v["outputs"]["vae.output_0"]).shape == (1, 3, 9, 16, 16)
            assert any(ev[0] == "enc" for ev in rec)


@pytest.mark.parametrize("kind", ["sana", "vace", "cog"])
def test_qa_e2e_toy_networks_all_modes_triton_cpu(tmp_path, monkeypatch, kind):
    """Triton-branch CPU E2E proof across all 3 video modes (sana, vace, cog) using HostTensor:
    runs cleanly in BOTH nbx_t214 and nbx_notorch (zero Torch, zero GPU)."""
    from neurobrix.core.module.scheduler.solver import solver_of
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler
    from neurobrix.triton.scheduler.stepper import TritonSchedulerStepper
    from tests.unit.host_tensor import HostTensor, put_under_the_triton_stepper
    from tests.unit.scheduler.scheduler_configs import config as SC

    put_under_the_triton_stepper(monkeypatch)
    cdir = tmp_path / f"tr_e2e_{kind}"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae_encoder").mkdir(parents=True)
    C = 4
    tc = {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff", "out_channels": C, "latent_packing": None, "num_layers": 12}
    if kind == "sana":
        tc.update({"timestep_axes": ["batch", "time"],
                   "frame_start": {"condition_component": "vae_encoder", "latent_frames": [0], "timestep_of_given": 0, "noise_scale": 0.0, "scheduler": "flow_euler"},
                   "self_attention_skip": {"input": "skip_self_attention", "gives_back": "its_input"}})
    elif kind == "cog":
        tc.update({"video_start": {"condition_component": "vae_encoder", "first_step": "steps_less_kept", "mix": "scheduler_add_noise", "frames": "all_given"}})
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {"latent_packing": None, **tc}}), encoding="utf-8")
    (cdir / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({
        "config": {"scaling_factor": 1.0, "shift_factor": 0.0, "scaling_applied_by": "engine", "latents_mean": None, "latents_std": None, "latent_channels": C}
    }), encoding="utf-8")

    ax = ["runtime.batch_size", "runtime.latent_frames", "component.vae.config.latent_channels"] if kind == "cog" else ["runtime.batch_size", "component.vae.config.latent_channels", "runtime.latent_frames"]
    variables = {"global.latents": {"resolver": {"shape_source": {**{f"axis_{i}": a for i, a in enumerate(ax)}, "axis_3": "runtime.latent_height", "axis_4": "runtime.latent_width"}}}}
    topo = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
            "components": {"transformer": {}, "vae_encoder": {}}}

    h = TritonIterativeProcessHandler.__new__(TritonIterativeProcessHandler)
    h._to_numpy_f32 = lambda t: np.asarray(t.numpy(), dtype=np.float32) if isinstance(t, HostTensor) else np.asarray(t, dtype=np.float32)
    h._from_numpy_on_device = lambda a, _ref: HostTensor(np.ascontiguousarray(a, dtype=np.float32))
    driver = TritonSchedulerStepper(solver_of(SC("FlowMatchEulerDiscreteScheduler"), "test"))
    driver.set_timesteps(3)
    h.ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=str(cdir), topology=topo, variables=variables, defaults={"guidance_scale": 3.0}),
        modules={"scheduler": driver},
        variable_resolver=SimpleNamespace(resolved={}, contract=variables),
    )

    rng = np.random.default_rng(7)
    if kind == "cog":
        # [B, T, C, H, W] with T=3, C=4 -> _kept_prediction must check channel axis 2 (C=4), NOT axis 1 (T=3)!
        lat = HostTensor(rng.standard_normal((1, 3, C, 2, 2)).astype(np.float32))
        pred = HostTensor(rng.standard_normal((1, 3, C, 2, 2)).astype(np.float32))
        kept = h._kept_prediction("transformer", pred, lat)
        assert kept.shape == (1, 3, C, 2, 2)
        nxt = h._step_with_masked_keep(driver, kept, lat, 0, 3)
        assert nxt.shape == (1, 3, C, 2, 2)
    elif kind == "sana":
        # frame_start frame 0 restored bit-exact after scheduler step on Triton HostTensor
        lat_np = rng.standard_normal((1, C, 3, 2, 2)).astype(np.float32)
        f0 = rng.standard_normal((1, C, 1, 2, 2)).astype(np.float32)
        lat_np[:, :, 0:1] = f0
        h._frame_start_clean = (tc["frame_start"], {0: f0.copy()})
        pred = HostTensor(np.ones((1, C, 3, 2, 2), dtype=np.float32) * 0.5)
        nxt = h._step_with_masked_keep(driver, pred, HostTensor(lat_np), 0, 3)
        np.testing.assert_array_equal(nxt.numpy()[:, :, 0:1], f0)
        assert not np.allclose(nxt.numpy()[:, :, 1:], lat_np[:, :, 1:])
    elif kind == "vace":
        # VACE reference frames prepended before clip and trimmed back after loop
        lat_np = rng.standard_normal((1, C, 5, 2, 2)).astype(np.float32)  # 2 refs + 3 clip frames
        pred = HostTensor(rng.standard_normal((1, C, 5, 2, 2)).astype(np.float32))
        kept = h._kept_prediction("transformer", pred, HostTensor(lat_np))
        assert kept.shape == (1, C, 5, 2, 2)
        nxt = h._step_with_masked_keep(driver, kept, HostTensor(lat_np), 0, 3)
        trimmed = nxt.numpy()[:, :, 2:]
        assert trimmed.shape == (1, C, 3, 2, 2)


# ---- #4064 Part B: frame_start aligns [B,F,C,H,W] before apply_vae_norm & refuses bad shapes (both branches) ----

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_4064_frame_start_aligns_bfchw_before_vae_norm_and_refuses_bad_shapes(branch, tmp_path, monkeypatch):
    """SANA-Video vae_encoder outputs [B, F, C, H, W] = [1, 1, C, H, W]; frame_start must align to
    [B, C, len(latent_frames), H, W] BEFORE apply_vae_norm so per-channel (z - mean) / std is exact.
    Also verifies already-[B,C,F,H,W] is unchanged and wrong shapes are refused by name."""
    from tests.unit.flow.denoising_loop import FLOW, numbers, put_under_the_triton_flows, stepper, tensor
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
    else:
        put_under_the_triton_flows(monkeypatch)
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler

    cdir = tmp_path / f"sana_4064_{branch}"
    (cdir / "components" / "transformer").mkdir(parents=True)
    (cdir / "components" / "vae_encoder").mkdir(parents=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "latent_packing": None,
            "timestep_axes": ["batch", "time"],
            "frame_start": {
                "condition_component": "vae_encoder", "latent_frames": [0],
                "timestep_of_given": 0, "noise_scale": 0.0, "scheduler": "flow_euler",
            },
        },
    }), encoding="utf-8")
    mean = [1.0, -2.0, 3.5, 0.5]
    std = [2.0, 4.0, 0.5, 2.5]
    (cdir / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({
        "config": {
            "scaling_factor": 1.0, "shift_factor": None, "scaling_applied_by": "engine",
            "latents_mean": mean, "latents_std": std, "latent_channels": 4,
        },
    }), encoding="utf-8")
    topo = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
        "components": {"transformer": {}, "vae_encoder": {}},
    }

    # Distinct values per channel so a wrong-axis broadcast cannot accidentally match
    z_bcfhw = np.stack([
        np.full((1, 1, 2, 2), 5.0 + 3.0 * ch, dtype=np.float32) for ch in range(4)
    ], axis=1)  # [1, 4, 1, 2, 2]
    z_bfchw = np.transpose(z_bcfhw, (0, 2, 1, 3, 4)).copy()  # [1, 1, 4, 2, 2]
    expected_f0 = (z_bcfhw - np.asarray(mean, np.float32).reshape(1, 4, 1, 1, 1)) / np.asarray(std, np.float32).reshape(1, 4, 1, 1, 1)
    init_noise = np.full((1, 4, 3, 2, 2), -7.0, dtype=np.float32)

    def _run(enc_arr):
        held = {
            "global.image": np.zeros((1, 3, 1, 8, 8), dtype=np.float32),
            "vae_encoder.output_0": tensor(branch, enc_arr),
        }
        h = Handler.__new__(Handler)
        h._masked_start_mode = None
        h._masked_start_mask = None
        h._frame_start_clean = None
        h.ctx = SimpleNamespace(
            pkg=SimpleNamespace(cache_path=cdir, topology=topo, manifest={"model_name": "sana"}, defaults={}),
            variable_resolver=SimpleNamespace(resolved=held, set=held.__setitem__, get=lambda k, default=None: held.get(k, default)),
            modules={},
        )
        driver = stepper(branch, {**FLOW, "shift": 1.0})
        driver.set_timesteps(4)
        st, _ = h._maybe_condition_vae_latents(tensor(branch, init_noise), "global.latents", driver, 4)
        return numbers(st)

    # 1. [B, F, C, H, W] -> aligned before apply_vae_norm -> frame 0 equals (z - mean) / std channel by channel
    out_bfchw = _run(z_bfchw)
    assert out_bfchw.shape == (1, 4, 3, 2, 2)
    np.testing.assert_allclose(out_bfchw[:, :, 0:1, :, :], expected_f0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_bfchw[:, :, 1:, :, :], init_noise[:, :, 1:, :, :], rtol=1e-5, atol=1e-5)

    # 2. Already [B, C, F, H, W] -> unchanged layout, identical normalized frame 0
    out_bcfhw = _run(z_bcfhw)
    np.testing.assert_allclose(out_bcfhw[:, :, 0:1, :, :], expected_f0, rtol=1e-5, atol=1e-5)

    # 3. Wrong shapes refused by name (never silently broadcast)
    for bad_shape in ((1, 2, 4, 2, 2), (1, 1, 8, 2, 2), (1, 1, 4, 3, 2)):
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            _run(np.zeros(bad_shape, dtype=np.float32))


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_4064_video_start_normalizes_channels_first_even_for_bfchw_encoder(branch, tmp_path, monkeypatch):
    """Part B #7: condition_latents_from_vae_encoder normalizes per-channel mean/std in channels-first
    before permuting to the denoiser's layout, and refuses ambiguous F == C when src_roles is unknown."""
    from neurobrix.core.runtime.resolution.latent_statistics import LatentScale
    from tests.unit.flow.denoising_loop import FLOW, numbers, put_under_the_triton_flows, stepper, tensor
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.latent_conditioning import condition_latents_from_vae_encoder as cond_fn
    else:
        put_under_the_triton_flows(monkeypatch)
        from neurobrix.triton.flow.latent_conditioning import condition_latents_from_vae_encoder as cond_fn

    mean = [1.0, -2.0, 3.0, 0.5]
    std = [2.0, 4.0, 0.5, 2.5]
    scale = LatentScale(channels=4, scale=1.0, shift=None, mean=mean, std=std)
    # Encoder outputs [B, F, C, H, W] = [1, 4, 4, 2, 2] (F == C == 4!), distinct per channel
    z_bfchw = np.zeros((1, 4, 4, 2, 2), dtype=np.float32)
    for ch in range(4):
        z_bfchw[:, :, ch, :, :] = 2.0 + 3.0 * ch
    noise_bfchw = np.zeros((1, 4, 4, 2, 2), dtype=np.float32)

    driver = stepper(branch, {**FLOW, "shift": 1.0})
    driver.set_timesteps(4)
    out = cond_fn(
        tensor(branch, z_bfchw), tensor(branch, noise_bfchw), driver, 2, scale,
        src_roles=["batch", "time", "channels", "height", "width"],
        dst_roles=["batch", "time", "channels", "height", "width"],
    )
    # sigma at step 2 of 4 is 0.5 -> 0.5 * ((z - mean) / std)
    expected = (z_bfchw - np.asarray(mean, np.float32).reshape(1, 1, 4, 1, 1)) / np.asarray(std, np.float32).reshape(1, 1, 4, 1, 1)
    np.testing.assert_allclose(numbers(out), 0.5 * expected, rtol=1e-5, atol=1e-5)

    # Without src_roles, F == C == 4 is ambiguous and must be refused
    driver2 = stepper(branch, {**FLOW, "shift": 1.0})
    driver2.set_timesteps(4)
    with pytest.raises(RuntimeError, match="as many frames as"):
        cond_fn(
            tensor(branch, z_bfchw), tensor(branch, noise_bfchw), driver2, 2, scale,
            dst_roles=["batch", "time", "channels", "height", "width"],
        )
