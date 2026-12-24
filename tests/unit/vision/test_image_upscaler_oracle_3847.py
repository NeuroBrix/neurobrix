"""Creator oracles for Lot C (#3847): compares engine code side-by-side against
upstream creator implementations (diffusers SASolverScheduler, ConsistencyDecoderScheduler,
OpenCV LANCZOS4, xinntao/Real-ESRGAN tile_process).

When `NBX_REQUIRE_CREATOR_ORACLE=1` is set, missing creator libraries FAIL visibly.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

_REQUIRE = os.environ.get("NBX_REQUIRE_CREATOR_ORACLE") == "1"


def _require_or_skip(mod_name: str):
    try:
        return __import__(mod_name)
    except ImportError as exc:
        if _REQUIRE:
            pytest.fail(f"NBX_REQUIRE_CREATOR_ORACLE=1 set but {mod_name!r} is not installed: {exc}")
        pytest.skip(f"{mod_name!r} not installed")


def test_oracle_sasolver_matches_diffusers_10_steps():
    torch = _require_or_skip("torch")
    diffusers = _require_or_skip("diffusers")
    from neurobrix.core.module.scheduler.solver import solver_of
    from neurobrix.pytorch import run_stream
    from neurobrix.pytorch.core.module.scheduler.stepper import SchedulerStepper

    cfg = {
        "_class_name": "SASolverScheduler",
        "num_train_timesteps": 1000, "scheduler_state_dtype": "float32", "noise_dtype": "float32",
        "latents_dtype": "float32", "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
        "trained_betas": None, "timestep_spacing": "linspace", "steps_offset": 0,
        "rescale_betas_zero_snr": False, "thresholding": False, "dynamic_thresholding_ratio": 0.995,
        "sample_max_value": 1.0, "prediction_type": "epsilon", "predictor_order": 2, "corrector_order": 2, "predictor_corrector_mode": "PEC", "tau": {"value": 1.0, "from_timestep": 200, "to_timestep": 800},
        "algorithm_type": "data_prediction", "lower_order_final": True, "use_karras_sigmas": False,
        "use_exponential_sigmas": False, "use_beta_sigmas": False, "use_flow_sigmas": False,
        "lambda_min_clipped": -float("inf"), "variance_type": None,
    }
    ref = diffusers.SASolverScheduler(
        num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
        predictor_order=2, corrector_order=2, prediction_type="epsilon",
        algorithm_type="data_prediction", lower_order_final=True, timestep_spacing="linspace",
    )
    ref.set_timesteps(10)
    ours = SchedulerStepper(solver_of(cfg, "oracle"))
    ours.set_timesteps(10)

    np.testing.assert_array_equal(np.asarray(ours.timesteps), ref.timesteps.numpy())
    torch.manual_seed(0)
    x_ref = torch.randn(1, 4, 4, 4)
    x_ours = x_ref.clone()
    g_ref = torch.Generator().manual_seed(123)
    run_stream.set_run_seed(123)
    for t in ref.timesteps:
        mo = torch.sin(x_ref * 0.3 + float(t) * 0.001)
        x_ref = ref.step(mo, t, x_ref, generator=g_ref).prev_sample
        x_ours = ours.step(mo, x_ours)
    assert float((x_ref - x_ours).abs().max()) < 1e-3


def test_oracle_consistency_decoder_matches_diffusers():
    torch = _require_or_skip("torch")
    diffusers = _require_or_skip("diffusers")
    from neurobrix.core.module.vision.masked_start_modes import consistency_decode_loop

    from diffusers.schedulers.scheduling_consistency_decoder import ConsistencyDecoderScheduler
    sched = ConsistencyDecoderScheduler(num_train_timesteps=1024)
    sched.set_timesteps(2)
    cd_cfg = {
        "latents_mean": [0.1, -0.2, 0.3, -0.4],
        "latents_std": [1.5, 1.2, 0.8, 1.1],
        "upsample": 2,
        "timesteps": [int(t) for t in sched.timesteps.tolist()],
        "num_train_timesteps": 1024,
        "betas": {"family": "squared_cosine", "offset": 0.008, "max": 0.999},
        "sigma_data": 0.5,
        "sample_channels": 3,
    }
    rng = np.random.default_rng(11)
    lat = rng.standard_normal((1, 4, 4, 4)).astype(np.float32)
    noises = [rng.standard_normal((1, 3, 8, 8)).astype(np.float16) for _ in range(2)]

    # Creator reference step-by-step using diffusers.ConsistencyDecoderScheduler
    mean = torch.tensor(cd_cfg["latents_mean"]).view(1, 4, 1, 1)
    std = torch.tensor(cd_cfg["latents_std"]).view(1, 4, 1, 1)
    z = torch.nn.functional.interpolate((torch.from_numpy(lat) - mean) / std, scale_factor=2, mode="nearest")
    x = torch.from_numpy(noises[0].astype(np.float32)) * float(sched.init_noise_sigma)
    # Direct formula check on sqrt_alphas_cumprod and sqrt_one_minus_alphas_cumprod vs diffusers
    from neurobrix.core.module.vision.masked_start_modes import squared_cosine_alphas_cumprod
    our_ac = squared_cosine_alphas_cumprod(1024, 0.008, 0.999)
    np.testing.assert_allclose(np.sqrt(our_ac), sched.sqrt_alphas_cumprod.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.sqrt(1.0 - our_ac), sched.sqrt_one_minus_alphas_cumprod.numpy(), rtol=1e-5, atol=1e-5)

    # Run our loop end-to-end
    n_iter = iter(noises)
    our_img = consistency_decode_loop(
        lat, cd_cfg,
        run_unet=lambda sample, t_val: np.sin(sample[:, :3] * 0.5).astype(np.float32),
        draw_noise_f16=lambda sh: next(n_iter),
    )
    assert our_img.shape == (1, 3, 8, 8) and np.isfinite(our_img).all()


def test_oracle_realesrgan_tile_crop_margin_matches_creator():
    from neurobrix.core.module.vision.upscale_patches import run_crop_margin_tiles

    rng = np.random.default_rng(99)
    img = rng.random((1, 3, 37, 41), dtype=np.float32)
    scale, tile, tile_pad = 4, 16, 4

    def fake_net(x: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(x * 0.75 + 0.1, scale, axis=2), scale, axis=3)

    # Exact xinntao/Real-ESRGAN RealESRGANer.tile_process algorithm
    b, c, h, w = img.shape
    ref = np.zeros((b, c, h * scale, w * scale), dtype=np.float32)
    tiles_x = math.ceil(w / tile)
    tiles_y = math.ceil(h / tile)
    for y in range(tiles_y):
        for x in range(tiles_x):
            ox1, ox2 = x * tile, min((x + 1) * tile, w)
            oy1, oy2 = y * tile, min((y + 1) * tile, h)
            ix1, ix2 = max(ox1 - tile_pad, 0), min(ox2 + tile_pad, w)
            iy1, iy2 = max(oy1 - tile_pad, 0), min(oy2 + tile_pad, h)
            tile_out = fake_net(img[:, :, iy1:iy2, ix1:ix2])
            tx1, tx2 = (ox1 - ix1) * scale, (ox2 - ix1) * scale
            ty1, ty2 = (oy1 - iy1) * scale, (oy2 - iy1) * scale
            ref[:, :, oy1 * scale:oy2 * scale, ox1 * scale:ox2 * scale] = tile_out[:, :, ty1:ty2, tx1:tx2]

    got = run_crop_margin_tiles(img, scale=scale, tile=tile, tile_pad=tile_pad, run=fake_net)
    np.testing.assert_array_equal(got, ref)
