"""Unit tests for Universal Engine Bricks Lot A (#3424):
- Brick A1: --negative-prompt CLI/HTTP/serving + ZERO FALLBACK CFG honesty gate
- Brick A2: vae_encoder latent conditioning (PyTorch + Triton parity), --strength, honest inpainting refusal
- Brick A3: --thinking / --no-thinking CLI + top-level enable_thinking on serve + multimodal.yml
"""
from __future__ import annotations

import json
import numpy as np

import math
from types import SimpleNamespace

import pytest
import torch
import yaml
from pathlib import Path

from neurobrix.cli import create_parser
from neurobrix.core.flow.latent_conditioning import (
    DEFAULT_STRENGTH,
    has_inpaint_mask_input,
    has_vae_encoder,
    is_cfg_iterative_diffusion,
    strength_start_step,
    read_vae_latent_spec,
    validate_diffusion_conditioning_gates,
    validate_negative_prompt,
    validate_strength,
)
from neurobrix.core.module.tokenizer.chat_template import validate_thinking_toggle
from neurobrix.pytorch.core.flow.latent_conditioning import (
    condition_latents_from_vae_encoder as pt_condition_latents,
)
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.openai_api import errors as api_errors
from neurobrix.serving.openai_api.routes import _parse_chat_template_kwargs, images_generations


# ---------------------------------------------------------------------------
# Brick A1: --negative-prompt CLI, honesty gate, and /v1/images/generations
# ---------------------------------------------------------------------------

def test_cli_parses_negative_prompt_strength_and_thinking_flags():
    parser = create_parser()
    ns = parser.parse_args([
        "run", "--model", "dummy-model", "--prompt", "a cat",
        "--negative-prompt", "blurry", "--strength", "0.6", "--thinking",
    ])
    assert ns.negative_prompt == "blurry"
    assert ns.strength == pytest.approx(0.6)
    assert ns.thinking is True

    ns_no = parser.parse_args(["run", "--model", "dummy-model", "--prompt", "hi", "--no-thinking"])
    assert ns_no.thinking is False

    ns_default = parser.parse_args(["run", "--model", "dummy-model", "--prompt", "hi"])
    assert ns_default.thinking is None
    assert ns_default.negative_prompt is None
    assert ns_default.strength is None

    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--model", "dummy-model", "--prompt", "hi", "--thinking", "--no-thinking"])


def test_validate_negative_prompt_accepts_cfg_diffusion_and_refuses_non_cfg():
    topo_diff = {"flow": {"type": "iterative_process"}}
    validate_negative_prompt("blurry", family="image", mode=None, topology=topo_diff, guidance_scale=7.5)
    validate_negative_prompt("blurry", family="video", mode="t2v", topology=topo_diff, guidance_scale=5.0)
    validate_negative_prompt("blurry", family="multimodal", mode="image", topology=topo_diff, guidance_scale=4.0)
    validate_negative_prompt("", family="llm", mode=None, topology={"flow": {"type": "autoregressive"}}, guidance_scale=1.0)
    validate_negative_prompt(None, family="llm", mode=None, topology=None, guidance_scale=1.0)

    for bad_family in ("llm", "stt", "tts", "vlm", "embeddings", "upscaler"):
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            validate_negative_prompt("blurry", family=bad_family, mode=None, topology=None, guidance_scale=7.5)

    for bad_cfg in (1.0, 0.5, 0.0):
        with pytest.raises(RuntimeError, match="guidance_scale <= 1.0"):
            validate_negative_prompt("blurry", family="image", mode=None, topology=topo_diff, guidance_scale=bad_cfg)


def test_serving_engine_generate_inputs_maps_new_flags():
    mapping = InferenceEngine._GENERATE_INPUTS
    assert mapping["negative_prompt"] == "global.negative_prompt"
    assert "strength" not in mapping  # guarded in _request_inputs to img2img/v2v only (3424-7)
    assert mapping["enable_thinking"] == "global.enable_thinking"


def test_images_generations_forwards_negative_prompt_and_validates_type(monkeypatch):
    from neurobrix.serving.openai_api import routes as oa_routes

    captured = {}

    class _ServedStub:
        family = "image"

        def __init__(self, _engine):
            pass

        def mode_with(self, ext, prompt_only=False):
            return "t2i"

        def refusal(self, mode):
            return None

        def mode_arg(self, mode):
            return {"mode": mode}

    def _fake_binary(door, handler, route, mode, params, ext):
        captured["params"] = dict(params)
        return b"\x89PNG\r\n\x1a\nfake"

    monkeypatch.setattr(oa_routes, "Served", _ServedStub)
    monkeypatch.setattr(oa_routes, "_binary", _fake_binary)

    door = SimpleNamespace(daemon=SimpleNamespace(served_name=lambda: "demo-image", _engine=object()))
    handler = SimpleNamespace()

    resp = images_generations(
        door, handler,
        {
            "model": "demo-image",
            "prompt": "a mountain",
            "negative_prompt": "low quality",
            "guidance_scale": 7.5,
            "response_format": "b64_json",
        },
    )
    assert captured["params"]["prompt"] == "a mountain"
    assert captured["params"]["negative_prompt"] == "low quality"
    assert captured["params"]["cfg"] == 7.5
    assert "data" in resp and len(resp["data"]) == 1

    with pytest.raises(api_errors.ApiError) as exc:
        images_generations(
            door, handler,
            {"model": "demo-image", "prompt": "a mountain", "negative_prompt": 123},
        )
    assert exc.value.status == 400


# ---------------------------------------------------------------------------
# Brick A2: vae_encoder latent conditioning, --strength, honest inpainting gate
# ---------------------------------------------------------------------------

def test_strength_and_schedule_truncation():
    assert validate_strength(None) == DEFAULT_STRENGTH
    assert validate_strength(None, defaults={"strength": 0.5}) == 0.5
    assert validate_strength(1.0) == 1.0
    assert strength_start_step(20, 0.75) == (5, 15)
    assert strength_start_step(20, 1.0) == (0, 20)
    assert strength_start_step(20, 0.01) == (19, 1)

    for bad in (0.0, -0.2, 1.01, True, "0.5"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_strength(bad)


def test_diffusion_conditioning_honesty_gates():
    topo_no_vae = {"components": {"denoiser": {"inputs": ["latents"]}}}
    topo_with_vae = {"components": {"vae_encoder": {"inputs": ["image"]}, "denoiser": {"inputs": ["latents"]}}}
    topo_inpaint = {
        "components": {"vae_encoder": {}, "denoiser": {"inputs": ["latents", "inpaint_mask"]}},
    }

    assert has_vae_encoder(topo_no_vae) is None
    assert has_vae_encoder(topo_with_vae) == "vae_encoder"
    assert has_inpaint_mask_input(topo_no_vae) is False
    assert has_inpaint_mask_input(topo_inpaint) is True
    assert is_cfg_iterative_diffusion("image", None, {"flow": {"type": "iterative_process"}}) is True

    # Inpainting refused without inpaint_mask
    with pytest.raises(RuntimeError, match="inpaint_mask"):
        validate_diffusion_conditioning_gates("image", "inpainting", SimpleNamespace(mask_image="m.png"), topo_with_vae)
    with pytest.raises(RuntimeError, match="inpaint_mask"):
        validate_diffusion_conditioning_gates("image", "img2img", SimpleNamespace(mask_image="m.png"), topo_with_vae)
    # Inpainting accepted when topology declares inpaint_mask
    validate_diffusion_conditioning_gates("image", "inpainting", SimpleNamespace(mask_image="m.png"), topo_inpaint)

    # img2img / v2v refused without vae_encoder
    with pytest.raises(RuntimeError, match="vae_encoder"):
        validate_diffusion_conditioning_gates("image", "img2img", SimpleNamespace(strength=0.7), topo_no_vae)
    validate_diffusion_conditioning_gates("image", "img2img", SimpleNamespace(strength=0.7), topo_with_vae)

    # --strength refused outside img2img/v2v
    with pytest.raises(RuntimeError, match="img2img/v2v"):
        validate_diffusion_conditioning_gates("image", "t2i", SimpleNamespace(strength=0.5), topo_with_vae)


def test_read_vae_latent_spec_from_component_profiles_and_refusal(tmp_path):
    # Scale/shift from components/vae/profile.json (3424-4)
    vae_dir = tmp_path / "components" / "vae"
    vae_dir.mkdir(parents=True)
    (vae_dir / "profile.json").write_text(
        json.dumps({"config": {"scaling_factor": 0.18215, "shift_factor": 0.1159, "latent_channels": 4}}),
        encoding="utf-8",
    )
    spec = read_vae_latent_spec(tmp_path, None)
    assert spec["mode"] == "scale_shift"
    assert spec["scaling_factor"] == pytest.approx(0.18215)
    assert spec["shift_factor"] == pytest.approx(0.1159)
    assert spec["latent_channels"] == 4

    # Channel stats from profile.json
    (vae_dir / "profile.json").write_text(
        json.dumps({"config": {"latents_mean": [0.1, 0.2], "latents_std": [0.5, 0.5]}}),
        encoding="utf-8",
    )
    spec2 = read_vae_latent_spec(tmp_path, None)
    assert spec2["mode"] == "channel_stats"
    assert spec2["latent_channels"] == 2

    # Missing config -> refused by name (no silent (1.0, 0.0) fallback)
    with pytest.raises(RuntimeError, match="neither scaling_factor nor latents_mean"):
        read_vae_latent_spec(None, {})


def test_pytorch_all_schedulers_set_begin_index_add_noise_and_step():
    from neurobrix.pytorch.core.module.scheduler.consistency.lcm import LCMScheduler
    from neurobrix.pytorch.core.module.scheduler.diffusion.ddim import DDIMScheduler
    from neurobrix.pytorch.core.module.scheduler.diffusion.dpm_solver_pp import DPMSolverPPScheduler
    from neurobrix.pytorch.core.module.scheduler.diffusion.euler import (
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
    )
    from neurobrix.pytorch.core.module.scheduler.diffusion.unipc_multistep import UniPCMultistepScheduler
    from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import (
        FlowEulerScheduler,
        RectifiedFlowScheduler,
    )

    spec = {"mode": "scale_shift", "scaling_factor": 1.0, "shift_factor": 0.0, "latent_channels": 4}
    clean = torch.full((1, 4, 4, 4), 2.0, dtype=torch.float32)
    noise = torch.full((1, 4, 4, 4), -1.0, dtype=torch.float32)

    # 1. FlowEuler (normal + inverted) and RectifiedFlow (3424-1: must step cleanly!)
    for cls, cfg in (
        (FlowEulerScheduler, {"num_train_timesteps": 1000, "shift": 1.0, "invert_sigmas": False}),
        (FlowEulerScheduler, {"num_train_timesteps": 1000, "shift": 1.0, "invert_sigmas": True}),
        (RectifiedFlowScheduler, {"num_train_timesteps": 1000, "shift": 1.0}),
    ):
        sched = cls(cfg)
        sched.set_timesteps(10)
        out = pt_condition_latents(clean, noise, sched, 0.6, vae_spec=spec)
        assert len(sched.timesteps) == 6
        sigma = float((sched.sigmas[0] if getattr(sched, "sigmas", None) is not None else sched.timesteps[0]).item())
        exp = (2.0 * sigma + (-1.0) * (1.0 - sigma)) if cfg.get("invert_sigmas") else (2.0 * (1.0 - sigma) + (-1.0) * sigma)
        assert torch.allclose(out, torch.full_like(out, exp), atol=1e-5)
        res = sched.step(noise, sched.timesteps[0], out)
        assert res["prev_sample"].shape == out.shape

    # 2. EulerDiscrete & EulerAncestralDiscrete -> EDM x + sigma*n (3424-2)
    for cls in (EulerDiscreteScheduler, EulerAncestralDiscreteScheduler):
        sched = cls({"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "epsilon", "timestep_spacing": "linspace", "solver_order": 2, "lower_order_final": True, "solver_type": "midpoint"})
        sched.set_timesteps(10)
        out = pt_condition_latents(clean, noise, sched, 0.5, vae_spec=spec)
        assert len(sched.timesteps) == 5
        sigma = float(sched.sigmas[0].item())
        assert torch.allclose(out, torch.full_like(out, 2.0 + (-1.0) * sigma), atol=1e-4)
        res = sched.step(noise, sched.timesteps[0], out)
        assert res["prev_sample"].shape == out.shape

    # 3. DDIM, LCM, DPMSolverPP (VP + flow), UniPC (VP + flow) (3424-2, M15)
    for cls, cfg in (
        (DDIMScheduler, {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "epsilon", "timestep_spacing": "linspace", "solver_order": 2, "lower_order_final": True, "solver_type": "midpoint"}),
        (LCMScheduler, {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "original_inference_steps": 50, "prediction_type": "epsilon", "timestep_spacing": "linspace"}),
        (DPMSolverPPScheduler, {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "epsilon", "timestep_spacing": "linspace", "solver_order": 2, "lower_order_final": True, "solver_type": "midpoint"}),
        (DPMSolverPPScheduler, {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "flow_prediction", "timestep_spacing": "linspace", "solver_order": 2, "lower_order_final": True, "solver_type": "midpoint", "use_flow_sigmas": True, "flow_shift": 3.0}),
        (UniPCMultistepScheduler, {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "epsilon", "timestep_spacing": "linspace", "solver_order": 2, "lower_order_final": True, "solver_type": "bh2"}),
        (UniPCMultistepScheduler, {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "flow_prediction", "timestep_spacing": "linspace", "solver_order": 2, "lower_order_final": True, "solver_type": "bh2", "use_flow_sigmas": True, "flow_shift": 3.0, "_diffusers_version": "0.37.0"}),
    ):
        sched = cls(cfg)
        sched.set_timesteps(10)
        out = pt_condition_latents(clean, noise, sched, 0.6, vae_spec=spec)
        assert len(sched.timesteps) == 6
        if cfg.get("use_flow_sigmas"):
            sigma = float(sched.sigmas[0].item())
            exp = 2.0 * (1.0 - sigma) + (-1.0) * sigma
        else:
            t_idx = int(round(float(sched.timesteps[0].item())))
            ab = float(sched.alphas_cumprod[t_idx].item())
            exp = 2.0 * math.sqrt(ab) + (-1.0) * math.sqrt(1.0 - ab)
        assert torch.allclose(out, torch.full_like(out, exp), atol=1e-4)
        res = sched.step(noise, sched.timesteps[0], out)
        assert res["prev_sample"].shape == out.shape


def test_pytorch_triton_latent_conditioning_parity(monkeypatch):
    from nbxtensor import Tensor
    from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import FlowEulerScheduler
    from neurobrix.triton.flow.latent_conditioning import condition_latents_from_vae_encoder as tr_condition_latents
    from neurobrix.triton.scheduler.flow_euler import TritonFlowEulerScheduler

    torch.manual_seed(42)
    clean_pt = torch.randn((1, 4, 4, 4), dtype=torch.float32)
    noise_pt = torch.randn((1, 4, 4, 4), dtype=torch.float32)
    spec = {"mode": "scale_shift", "scaling_factor": 0.18215, "shift_factor": 0.1, "latent_channels": 4}

    drv_pt = FlowEulerScheduler({"num_train_timesteps": 1000, "shift": 1.0})
    drv_pt.set_timesteps(8)
    out_pt = pt_condition_latents(clean_pt, noise_pt, drv_pt, 0.75, vae_spec=spec)

    from tests.unit.triton.test_triton_latent_conditioning import _CpuArrayTensor
    import neurobrix.triton.scheduler.flow_euler as s_flow
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda arr, *a, **kw: _CpuArrayTensor(arr)))
    monkeypatch.setattr(s_flow, "Tensor", _CpuArrayTensor)
    monkeypatch.setattr(_CpuArrayTensor, "from_numpy", staticmethod(lambda arr, *a, **kw: _CpuArrayTensor(arr)), raising=False)
    drv_tr = TritonFlowEulerScheduler({"num_train_timesteps": 1000, "shift": 1.0})
    drv_tr.set_timesteps(8)
    out_tr = tr_condition_latents(
        Tensor.from_numpy(clean_pt.numpy()),
        Tensor.from_numpy(noise_pt.numpy()),
        drv_tr,
        0.75,
        vae_spec=spec,
    )
    assert len(drv_pt.timesteps) == len(drv_tr.timesteps) == 6
    np.testing.assert_allclose(out_pt.numpy(), out_tr.numpy(), atol=1e-5)


def test_validate_thinking_toggle_and_serve_enable_thinking():
    tpl_with = "{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}"
    tpl_without = "{% for m in messages %}{{ m.content }}{% endfor %}"

    assert validate_thinking_toggle(None, tpl_without) == {}
    assert validate_thinking_toggle(True, tpl_with) == {"enable_thinking": True}
    assert validate_thinking_toggle(False, tpl_with) == {"enable_thinking": False}
    assert validate_thinking_toggle(True, None, defaults={"chat_template_options": {"enable_thinking": True}}) == {
        "enable_thinking": True
    }
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        validate_thinking_toggle(True, tpl_without)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        validate_thinking_toggle(False, None)

    # HTTP /v1/chat/completions _parse_chat_template_kwargs
    assert _parse_chat_template_kwargs({"enable_thinking": True}, tpl_with) == {"enable_thinking": True}
    assert _parse_chat_template_kwargs({"enable_thinking": False}, tpl_with) == {"enable_thinking": False}
    with pytest.raises(api_errors.ApiError) as e_undecl:
        _parse_chat_template_kwargs({"enable_thinking": True}, tpl_without)
    assert e_undecl.value.status == 400
    with pytest.raises(api_errors.ApiError) as e_type:
        _parse_chat_template_kwargs({"enable_thinking": "yes"}, tpl_with)
    assert e_type.value.status == 400
    with pytest.raises(api_errors.ApiError) as e_conflict:
        _parse_chat_template_kwargs(
            {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}},
            tpl_with,
        )
    assert e_conflict.value.status == 400


def test_family_yamls_declare_new_optional_flags():
    def _opt_flags(data):
        return {entry["flag"] if isinstance(entry, dict) else entry for entry in data["inputs"]["optional"]}

    fam_dir = Path("src/neurobrix/config/families")
    mm = yaml.safe_load((fam_dir / "multimodal.yml").read_text(encoding="utf-8"))
    mm_opt = _opt_flags(mm)
    for flag in ("--input-image", "--input-video", "--audio", "--voice", "--speaker", "--negative-prompt", "--thinking", "--no-thinking"):
        assert flag in mm_opt, f"multimodal.yml missing optional flag {flag!r}"

    for fam in ("image", "video"):
        data = yaml.safe_load((fam_dir / f"{fam}.yml").read_text(encoding="utf-8"))
        flags = _opt_flags(data)
        assert "--negative-prompt" in flags
        assert "--strength" in flags

    for fam in ("llm", "vlm"):
        data = yaml.safe_load((fam_dir / f"{fam}.yml").read_text(encoding="utf-8"))
        flags = _opt_flags(data)
        assert "--thinking" in flags
        assert "--no-thinking" in flags
    allm_flags = _opt_flags(yaml.safe_load((fam_dir / "audio_llm.yml").read_text(encoding="utf-8")))
    assert "--thinking" not in allm_flags and "--no-thinking" not in allm_flags


def test_prompt_token_ids_enforces_thinking_toggle_for_triton_ar_and_wrappers():
    from neurobrix.core.runtime.prompt_length import prompt_token_ids

    class _WrappedTok:
        def __init__(self, tpl: str):
            self._tpl = tpl
            self.last_kwargs = None

        def has_chat_template(self):
            return bool(self._tpl)

        def chat_template_text(self):
            return self._tpl

        def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
            self.last_kwargs = dict(kwargs)
            return [1, 2, 3]

    tok_yes = _WrappedTok("{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}")
    ids = prompt_token_ids(tok_yes, "hi", {}, False, True, enable_thinking=True)
    assert ids == [1, 2, 3]
    assert tok_yes.last_kwargs == {"enable_thinking": True}

    ids_no = prompt_token_ids(tok_yes, "hi", {}, False, True, enable_thinking=False)
    assert ids_no == [1, 2, 3]
    assert tok_yes.last_kwargs == {"enable_thinking": False}

    tok_plain = _WrappedTok("{% for m in messages %}{{ m.content }}{% endfor %}")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        prompt_token_ids(tok_plain, "hi", {}, False, True, enable_thinking=True)

    # Also refused when chat_mode=False
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        prompt_token_ids(tok_yes, "hi", {}, False, False, enable_thinking=True)


def test_pytorch_latent_conditioning_5d_axis_swap_and_batch_slice():
    from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import FlowEulerScheduler
    drv = FlowEulerScheduler({"num_train_timesteps": 1000, "shift": 1.0})
    drv.set_timesteps(6)
    # Unambiguous frames_first [B=2, T=5, C=16, 2, 2] -> sliced to B=1 and permuted to [1, 16, 5, 2, 2]
    clean = torch.ones((2, 5, 16, 2, 2), dtype=torch.float32)
    noise = torch.zeros((1, 16, 5, 2, 2), dtype=torch.float32)
    spec = {"mode": "scale_shift", "scaling_factor": 1.0, "shift_factor": 0.0, "latent_channels": 16}
    out = pt_condition_latents(clean, noise, drv, 0.5, vae_spec=spec)
    assert tuple(out.shape) == (1, 16, 5, 2, 2)
    assert len(drv.timesteps) == 3


def test_pytorch_layout_ambiguity_shape_guard_and_missing_latent_refusal():
    from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
    from neurobrix.pytorch.core.module.scheduler.flow.flow_euler import FlowEulerScheduler

    spec = {"mode": "scale_shift", "scaling_factor": 1.0, "shift_factor": 0.0, "latent_channels": 4}
    sched = FlowEulerScheduler({"num_train_timesteps": 1000, "shift": 1.0})
    sched.set_timesteps(4)
    # 3424-3: T == C == 4 without output_layout refused
    x5 = torch.zeros((1, 4, 4, 2, 2))
    n5 = torch.ones((1, 4, 4, 2, 2))
    with pytest.raises(RuntimeError, match="ambiguous 5D"):
        pt_condition_latents(x5, n5, sched, 0.5, vae_spec=spec)
    # M12: shape mismatch refused
    bad = torch.zeros((1, 4, 8, 8))
    n4 = torch.ones((1, 4, 4, 4))
    with pytest.raises(RuntimeError, match="does not match"):
        pt_condition_latents(bad, n4, sched, 0.5, vae_spec=spec)
    # 3424-1: scheduler without set_begin_index refused
    with pytest.raises(RuntimeError, match="set_begin_index"):
        pt_condition_latents(n4, n4, SimpleNamespace(timesteps=[1, 2]), 0.5, vae_spec=spec)
    # M18: PyTorch IterativeProcessHandler._maybe_condition_vae_latents refuses missing vae_encoder latent
    h = object.__new__(IterativeProcessHandler)
    vr = SimpleNamespace(resolved={}, get=lambda k, default=None: "img2img" if k == "global.mode" else default)
    h.ctx = SimpleNamespace(
        variable_resolver=vr,
        pkg=SimpleNamespace(topology={"components": {"vae_encoder": {}}}, manifest={}, defaults={}, cache_path=None),
    )
    with pytest.raises(RuntimeError, match="requires a resolved vae_encoder latent"):
        h._maybe_condition_vae_latents(n4, "global.latents", sched, 4)


def test_plan_gates_m6_m20_upfront_thinking_and_vace_strength_refusal(tmp_path, monkeypatch):
    from neurobrix.cli.commands.run import _validate_plan_bricks
    from neurobrix.core.flow.latent_conditioning import has_inpaint_mask_input

    # 3424-14: interface.inputs check
    assert has_inpaint_mask_input({"components": {"denoiser": {"interface": {"inputs": ["inpaint_mask"]}}}})

    # Setup fake container dir on disk
    (tmp_path / "topology.json").write_text(
        json.dumps({"flow": {"type": "iterative_process"}, "components": {"vae_encoder": {}}}),
        encoding="utf-8",
    )
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"guidance_scale": 5.0}), encoding="utf-8")
    (tmp_path / "modules" / "tokenizer").mkdir(parents=True)
    (tmp_path / "modules" / "tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages[0].content }}"}), encoding="utf-8",
    )

    # M20: --set guidance_scale=1.0 with --negative-prompt refused upfront
    args_cfg = SimpleNamespace(negative_prompt="bad", cfg=None, set_var=["global.guidance_scale=1.0"], mask_image=None, strength=None, thinking=None)
    with pytest.raises(RuntimeError, match="guidance_scale <= 1.0"):
        _validate_plan_bricks(tmp_path, "image", "t2i", args_cfg, {"model_name": "m"})

    # Invalid --set guidance_scale=abc raises ValueError (no empty except)
    args_bad = SimpleNamespace(negative_prompt="bad", cfg=None, set_var=["guidance_scale=abc"], mask_image=None, strength=None, thinking=None)
    with pytest.raises(ValueError, match="expected float"):
        _validate_plan_bricks(tmp_path, "image", "t2i", args_bad, {"model_name": "m"})

    # 3424-6 / M6: --thinking refused upfront at plan time before weight load
    args_th = SimpleNamespace(negative_prompt=None, cfg=None, set_var=[], mask_image=None, strength=None, thinking=True)
    with pytest.raises(RuntimeError, match="enable_thinking"):
        _validate_plan_bricks(tmp_path, "llm", "chat", args_th, {"model_name": "m"})

    # 3424-5 / M16: --strength on VACE-declared container refused upfront
    (tmp_path / "topology.json").write_text(json.dumps({
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}},
        "components": {"vae_encoder": {}, "transformer": {}}}), encoding="utf-8")
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": {
        "vace_control_conditioning": {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64,
                                      "items_per_pass": 1},
        "vace_layers": [0, 2]}}), encoding="utf-8")
    args_vace = SimpleNamespace(negative_prompt=None, cfg=None, set_var=[], mask_image=None, strength=0.6, thinking=None)
    with pytest.raises(RuntimeError, match="VACE control containers"):
        _validate_plan_bricks(tmp_path, "video", "v2v", args_vace, {"model_name": "wan-vace"})


def test_video_reader_m17_and_m19_and_serving_unread_guards_3424_7(monkeypatch):
    from neurobrix.cli.commands.run import _attach_run_conditioning_inputs
    from neurobrix.core.module.vision import image_dsp
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import errors as api_errors
    from neurobrix.serving.openai_api.routes import _prepare_non_agent_chat

    # M19: --video + --input-image refused
    args_both = SimpleNamespace(prompt=None, audio=None, negative_prompt=None, strength=None, thinking=None, video="a.mp4", input_image="b.png")
    with pytest.raises(RuntimeError, match="--video and --input-image"):
        _attach_run_conditioning_inputs(args_both, SimpleNamespace(manifest={}), {}, 64, 64, 4)

    # M17 / 3424-13: streaming v2v_vae_condition_np normalization & short-clip refusal (imageio_ffmpeg runtime dep)
    frames = [np.full((32, 32, 3), 255, dtype=np.uint8).tobytes() for _ in range(5)]

    def _fake_read_frames(_path):
        yield {"size": (32, 32)}
        for raw in frames:
            yield raw

    fake_ff = SimpleNamespace(
        count_frames_and_secs=lambda _p: (len(frames), 1.0),
        read_frames=_fake_read_frames,
    )
    monkeypatch.setattr(image_dsp, "ensure_python_dep", lambda *a, **kw: fake_ff)
    fit = {"crop": "none", "resample": "bicubic"}
    clip = image_dsp.v2v_vae_condition_np("fake.mp4", height=16, width=16, num_frames=3, fit=fit)
    assert clip.shape == (1, 3, 3, 16, 16)
    np.testing.assert_allclose(clip, 1.0, atol=1e-5)
    # Fewer frames than requested -> refused by name (no silent padding)
    with pytest.raises(RuntimeError, match="fewer than the requested"):
        image_dsp.v2v_vae_condition_np("fake.mp4", height=16, width=16, num_frames=10, fit=fit)

    # 3424-7: _prepare_non_agent_chat refuses enable_thinking
    served = SimpleNamespace(family="vlm", supported=("chat",), strict=False, refusal=lambda m: None)
    with pytest.raises(api_errors.ApiError, match="enable_thinking"):
        _prepare_non_agent_chat(None, served, "m", {"enable_thinking": True, "messages": [{"role": "user", "content": "hi"}]}, {}, [], None)

    # 3424-7: InferenceEngine._request_inputs refuses strength on t2i
    eng = object.__new__(InferenceEngine)
    class _Tracked(dict):
        def refuse_unread(self, also_read=()):
            pass
    with pytest.raises(RuntimeError, match="strength only applies to img2img/v2v"):
        eng._request_inputs("a cat", _Tracked(mode="t2i", strength=0.5))

def test_serving_engine_validates_negative_prompt_and_thinking_upfront(tmp_path):
    """448-3: InferenceEngine._request_inputs validates negative_prompt and enable_thinking upfront."""
    from neurobrix.serving.engine import InferenceEngine

    class _Tracked(dict):
        def refuse_unread(self, also_read=()):
            pass

    (tmp_path / "modules" / "tokenizer").mkdir(parents=True)
    (tmp_path / "modules" / "tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages[0].content }}"}), encoding="utf-8",
    )
    eng = object.__new__(InferenceEngine)
    eng._family = "llm"
    eng._pkg = SimpleNamespace(topology={"flow": {"type": "autoregressive_text"}}, defaults={})
    eng._container = SimpleNamespace(_cache_path=tmp_path)
    eng._executor = None

    with pytest.raises(RuntimeError, match="--negative-prompt requires an iterative CFG diffusion flow"):
        eng._request_inputs("hi", _Tracked(negative_prompt="bad"))
    with pytest.raises(RuntimeError, match="enable_thinking"):
        eng._request_inputs("hi", _Tracked(enable_thinking=True))
