"""Unit tests for Universal Engine Bricks Lot A (#3424):
- Brick A1: --negative-prompt CLI/HTTP/serving + ZERO FALLBACK CFG honesty gate
- Brick A2: vae_encoder latent conditioning (PyTorch + Triton parity), --strength, honest inpainting refusal
- Brick A3: --thinking / --no-thinking CLI + top-level enable_thinking on serve + multimodal.yml
"""
from __future__ import annotations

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
    vae_latent_scale_shift,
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
    assert mapping["strength"] == "global.strength"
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


def test_vae_latent_scale_shift_from_topology_and_defaults():
    topo = {"extracted_values": {"vae_encoder": {"scaling_factor": 0.18215, "shift_factor": 0.1159}}}
    assert vae_latent_scale_shift(topo, None) == pytest.approx((0.18215, 0.1159))
    assert vae_latent_scale_shift(None, {"vae_scaling_factor": 0.3611, "vae_shift_factor": 0.0}) == pytest.approx((0.3611, 0.0))
    assert vae_latent_scale_shift(None, None) == (1.0, 0.0)


def test_pytorch_condition_latents_flow_and_diffusion_and_posterior():
    # Flow-matching scheduler
    class _FlowDriver:
        is_flow_matching = True

        def __init__(self):
            self.timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0])
            self.sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])

    drv = _FlowDriver()
    clean = torch.ones((1, 4, 2, 2), dtype=torch.float32) * 2.0
    noise = torch.ones((1, 4, 2, 2), dtype=torch.float32) * -1.0
    out, start_idx = pt_condition_latents(clean, noise, drv, 0.5, scaling_factor=0.5, shift_factor=1.0)
    assert start_idx == 2
    assert len(drv.timesteps) == 2
    assert len(drv.sigmas) == 3
    # scaled = (2.0 - 1.0) * 0.5 = 0.5; sigma = 0.5 => 0.5 * 0.5 + 0.5 * (-1.0) = -0.25
    assert torch.allclose(out, torch.full_like(out, -0.25), atol=1e-6)

    # 2*C posterior moments -> takes mean half [:, :C]
    drv2 = _FlowDriver()
    posterior = torch.cat([clean, torch.full_like(clean, 99.0)], dim=1)
    out2, _ = pt_condition_latents(posterior, noise, drv2, 0.5, scaling_factor=0.5, shift_factor=1.0)
    assert torch.allclose(out2, out, atol=1e-6)

    # Diffusion scheduler (alphas_cumprod)
    class _DiffDriver:
        is_flow_matching = False

        def __init__(self):
            self.timesteps = torch.tensor([9, 6, 3, 0])
            self.alphas_cumprod = torch.linspace(0.9, 0.1, 10)

    ddrv = _DiffDriver()
    out_d, start_d = pt_condition_latents(clean, noise, ddrv, 0.5, scaling_factor=1.0, shift_factor=0.0)
    assert start_d == 2
    assert len(ddrv.timesteps) == 2
    alpha_bar = float(ddrv.alphas_cumprod[3].item())
    expected = math.sqrt(alpha_bar) * 2.0 + math.sqrt(1.0 - alpha_bar) * (-1.0)
    assert torch.allclose(out_d, torch.full_like(out_d, expected), atol=1e-5)


def test_pytorch_triton_latent_conditioning_parity():
    from neurobrix.triton.flow.latent_conditioning import condition_latents_from_vae_encoder as tr_condition_latents
    from tests.unit.triton.test_triton_latent_conditioning import _CpuArrayTensor

    class _FlowDriver:
        is_flow_matching = True

        def __init__(self):
            self.timesteps = [1000.0, 750.0, 500.0, 250.0]
            self.sigmas = [1.0, 0.75, 0.5, 0.25, 0.0]

    torch.manual_seed(42)
    clean_pt = torch.randn((1, 4, 4, 4), dtype=torch.float32)
    noise_pt = torch.randn((1, 4, 4, 4), dtype=torch.float32)

    drv_pt = _FlowDriver()
    out_pt, idx_pt = pt_condition_latents(clean_pt, noise_pt, drv_pt, 0.75, scaling_factor=0.18215, shift_factor=0.1)

    drv_tr = _FlowDriver()
    clean_tr = _CpuArrayTensor(clean_pt.numpy())
    noise_tr = _CpuArrayTensor(noise_pt.numpy())
    out_tr, idx_tr = tr_condition_latents(clean_tr, noise_tr, drv_tr, 0.75, scaling_factor=0.18215, shift_factor=0.1)

    assert idx_pt == idx_tr == 1
    assert drv_pt.timesteps == drv_tr.timesteps
    assert torch.allclose(out_pt, torch.from_numpy(out_tr.numpy()), atol=1e-6)


# ---------------------------------------------------------------------------
# Brick A3: --thinking / --no-thinking, serve enable_thinking, multimodal.yml
# ---------------------------------------------------------------------------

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

    for fam in ("llm", "vlm", "audio_llm"):
        data = yaml.safe_load((fam_dir / f"{fam}.yml").read_text(encoding="utf-8"))
        flags = _opt_flags(data)
        assert "--thinking" in flags
        assert "--no-thinking" in flags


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
    class _FlowDriver:
        is_flow_matching = True

        def __init__(self):
            self.timesteps = torch.tensor([1000.0, 500.0])
            self.sigmas = torch.tensor([1.0, 0.5, 0.0])

    # Distinct per-(batch, time, channel) values so wrong axis order or batch slice fails
    clean = torch.zeros((2, 5, 16, 4, 4), dtype=torch.float32)
    for b in range(2):
        for t in range(5):
            for c in range(16):
                clean[b, t, c] = float(b * 1000 + t * 100 + c)
    noise = torch.zeros((1, 16, 5, 4, 4), dtype=torch.float32)
    drv = _FlowDriver()
    out, start_idx = pt_condition_latents(clean, noise, drv, 0.5)
    assert start_idx == 1
    assert tuple(out.shape) == (1, 16, 5, 4, 4)
    expected = clean[:1].permute(0, 2, 1, 3, 4) * 0.5
    assert torch.allclose(out, expected, atol=1e-6)
