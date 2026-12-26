"""Unit and creator-parity tests for #3938 (Ming image editing, Amendment 62, both branches and all doors)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

class _CpuTensor:
    """Pure-numpy Tensor double for cardless CPU unit tests of Triton flow paths (0 skips)."""
    def __init__(self, arr):
        self._a = np.asarray(arr)
        self.shape = self._a.shape
        self.dtype = self._a.dtype
        self.device = SimpleNamespace(index=0)

    def to(self, dtype=None):
        return _CpuTensor(self._a.astype(np.float32) if self._a.dtype != bool else self._a)

    def reshape(self, *shape):
        return _CpuTensor(self._a.reshape(*shape))

    def contiguous(self):
        return _CpuTensor(np.ascontiguousarray(self._a))

    def narrow(self, dim, start, length):
        sl = [slice(None)] * self._a.ndim
        sl[dim] = slice(start, start + length)
        return _CpuTensor(self._a[tuple(sl)])

    def to_numpy(self):
        return self._a

    def __add__(self, other):
        return _CpuTensor(self._a + (other._a if isinstance(other, _CpuTensor) else other))

    def __radd__(self, other):
        return _CpuTensor((other._a if isinstance(other, _CpuTensor) else other) + self._a)

    def __sub__(self, other):
        return _CpuTensor(self._a - (other._a if isinstance(other, _CpuTensor) else other))

    def __mul__(self, other):
        return _CpuTensor(self._a * (other._a if isinstance(other, _CpuTensor) else other))

    def __rmul__(self, other):
        return _CpuTensor((other._a if isinstance(other, _CpuTensor) else other) * self._a)

    def __truediv__(self, other):
        return _CpuTensor(self._a / (other._a if isinstance(other, _CpuTensor) else other))



def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_ming_like_container(tmp_path: Path):
    """Minimal container directory with Ming Amendment 62 configs (no weights)."""
    _write_json(tmp_path / "modules" / "processor" / "preprocessor_config.json", {
        "type": "native_patch_grid",
        "exif_transpose": False,
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "min_pixels": 78400,
        "max_pixels": 802816,
        "pixel_budget_counts_frames": False,
        "pre_resize": {"factor": 28, "min_pixels": 3136, "max_pixels": 802816, "resample": 3},
        "do_resize": True,
        "resample": 3,
        "do_rescale": True,
        "rescale_factor": 1.0 / 255.0,
        "do_normalize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "text_after": "\n",
    })
    _write_json(tmp_path / "modules" / "scheduler" / "scheduler_config.json", {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "prediction_type": "flow_prediction",
        "scheduler_state_dtype": "float32",
        "noise_dtype": "float32",
        "latents_dtype": "float32",
        "shift": 3.0,
        "use_dynamic_shifting": False,
        "invert_sigmas": False,
        "sigma_schedule": {"family": "linspace_to_sigma_min"},
        "custom_sigmas": None,
    })
    rg = {
        "active_above": 1.0,
        "passes": ["none", "image", "text", "both"],
        "formulas": {
            "image_then_text": "u + gi (i - u) + gt (f - i)",
            "image_only": "u + gi (i - u)",
            "image_after_text": "t + gi (f - t)",
            "text_only": "u + gt (t - u)",
            "text_after_image": "i + gt (f - i)",
            "image_plus_text": "u + gt (t - u) + gi (i - u)",
        },
        "default": "image_then_text",
    }
    _write_json(tmp_path / "components" / "image_denoiser_reference" / "profile.json", {
        "config": {
            "timestep_scale": 1.0,
            "timestep_convention": "identity",
            "output_sign": 1,
            "cfg_formula": "uncond_plus_scale_diff",
            "guidance_schedule": "constant",
            "timestep_dtype": "float32",
            "guidance_mode": "cfg",
            "reference_guidance": rg,
        }
    })
    _write_json(tmp_path / "components" / "image_denoiser" / "profile.json", {
        "config": {
            "timestep_scale": 1.0,
            "timestep_convention": "identity",
            "output_sign": 1,
            "cfg_formula": "uncond_plus_scale_diff",
            "guidance_schedule": "constant",
            "timestep_dtype": "float32",
            "guidance_mode": "cfg",
        }
    })
    for comp in ("image_vae", "image_vae_encoder"):
        _write_json(tmp_path / "components" / comp / "profile.json", {
            "config": {
                "scaling_factor": 1.5305,
                "scaling_applied_by": "engine",
                "shift_factor": 0.0609,
                "vae_scale_factor": 8,
                "latent_channels": 4,
                "latents_mean": None,
                "latents_std": None,
            }
        })
    topology = {
        "flow": {
            "type": "vlm",
            "vlm": {"vision_component": "vis", "audio_component": None, "image_variable": "global.visual", "prompt_variable": "global.prompt"},
            "image_gen": {
                "components": {
                    "condition_lm": "lm",
                    "connector": "conn",
                    "denoiser": "image_denoiser",
                    "denoiser_with_reference": "image_denoiser_reference",
                    "vae": "image_vae",
                    "vae_encoder": "image_vae_encoder",
                },
                "reference": {"picture": "first", "seen_by_condition_lm": True, "size": "from_reference"},
                "input_pixels": 451584,
                "img_gen_scales": [1, 2],
                "query_tokens_constant": "qt",
            },
            "resolution_binning": {
                "default": True,
                "classify": "nearest_ratio",
                "restore": None,
                "interpolate": None,
                "bins": {"0.5": [32, 64], "1.0": [64, 64], "2.0": [64, 32]},
            },
        },
        "components": {
            "image_vae_encoder": {
                "condition_image_fit": {
                    "exif_transpose": False,
                    "crop": "fill_center",
                    "intermediate": "floor",
                    "resample": "linear",
                    "antialias": True,
                }
            }
        },
    }
    defaults = {
        "prompt_template": "<role>HUMAN</role>{modality}{text}{audio}<role>ASSISTANT</role>",
        "max_tokens": 32,
        "num_inference_steps": 2,
        "guidance_scale": 5.0,
        "image_guidance_scale": 2.0,
        "reference_guidance": "image_then_text",
        "height": 64,
        "width": 64,
        "prompt_translation": {
            "when": "holds_chinese",
            "prefix": "Translate: ",
            "max_new_tokens": 32,
            "by": "condition_lm",
        },
        "lm_config": {"image_token_id": 100, "image_start_token_id": 101, "image_end_token_id": 102},
    }
    return topology, defaults


def test_reference_guidance_all_six_formulas_and_refusals(tmp_path):
    """Contract 2.2.3: all 6 formulas match inclusionAI/Ming pipeline_stable_diffusion_3.py:1154-1168."""
    from neurobrix.core.cfg_steps import CFGSteps, reference_guidance_spec
    from neurobrix.core.config.container_contract import ContractRefusal

    _make_ming_like_container(tmp_path)
    spec = reference_guidance_spec(tmp_path, "image_denoiser_reference")
    assert spec["active_above"] == 1.0
    assert spec["passes"] == ["none", "image", "text", "both"]

    u = np.array([1.0, 2.0], dtype=np.float32)
    i = np.array([3.0, 5.0], dtype=np.float32)
    t = np.array([7.0, 11.0], dtype=np.float32)
    f = np.array([13.0, 17.0], dtype=np.float32)
    passes = {"none": u, "image": i, "text": t, "both": f}
    gt, gi = 5.0, 2.0

    expected = {
        "image_then_text": u + gi * (i - u) + gt * (f - i),
        "image_only": u + gi * (i - u),
        "image_after_text": t + gi * (f - t),
        "text_only": u + gt * (t - u),
        "text_after_image": i + gt * (f - i),
        "image_plus_text": u + gt * (t - u) + gi * (i - u),
    }
    for name, ref in expected.items():
        got = CFGSteps.apply_reference_guidance(passes, name, gt, gi)
        assert np.allclose(got, ref), f"Mismatch for {name}"

    with pytest.raises(ContractRefusal, match="unknown_mode"):
        CFGSteps.apply_reference_guidance(passes, "unknown_mode", gt, gi)


def test_condition_image_fit_ming_floor_bilinear_matches_creator(tmp_path):
    """Amendment 62: fill_center + intermediate=floor + resample=linear + antialias=true matches Ming processing_bailingmm.py:199-203."""
    from neurobrix.core.module.vision.image_dsp import fit_pil_condition

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(137, 211, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    H, W = 64, 64
    fit = {"exif_transpose": False, "crop": "fill_center", "intermediate": "floor", "resample": "linear", "antialias": True}
    got = fit_pil_condition(img, H, W, fit)

    # Creator reference (bailingmm_utils.py:591-595 + processing_bailingmm.py:201-203)
    ori_h, ori_w = img.size[1], img.size[0]
    if H / ori_h > W / ori_w:
        resize_h, resize_w = H, int(ori_w * H / ori_h)
    else:
        resize_h, resize_w = int(ori_h * W / ori_w), W
    ref_pil = img.resize((resize_w, resize_h), Image.BILINEAR)
    top, left = round((resize_h - H) / 2.0), round((resize_w - W) / 2.0)
    ref_pil = ref_pil.crop((left, top, left + W, top + H))
    ref = ((np.asarray(ref_pil, dtype=np.float32) / np.float32(255.0)) - np.float32(0.5)) * np.float32(2.0)
    ref = ref.transpose(2, 0, 1)[np.newaxis]

    assert got.dtype == np.float32 and got.shape == (1, 3, H, W)
    assert np.array_equal(got, ref)


def test_prepare_image_inputs_mode_image_sets_input_pixels_and_reference(tmp_path):
    """Amendment 62: --mode image uses flow.image_gen.input_pixels for vision tower while pre_resize feeds reference."""
    from neurobrix.core.module.vision.input_processor import prepare_image_inputs

    topology, _ = _make_ming_like_container(tmp_path)
    img_path = tmp_path / "photo.png"
    Image.fromarray(np.full((120, 240, 3), 128, dtype=np.uint8)).save(img_path)

    out = prepare_image_inputs(topology, "Ming", str(img_path), tmp_path, mode="image")
    assert "global.visual" in out
    assert "global.image_gen_reference" in out
    # 120x240 has aspect h/w = 0.5 -> bin "0.5": [32, 64]
    assert out["global.height"] == 32 and out["global.width"] == 64
    assert out["global.image_gen_reference"].shape == (1, 3, 32, 64)
    # Vision tower received input_pixels = 451584 (min_pixels == max_pixels == 451584), while pre_resize kept 3136..802816
    vis = out["global.visual"]
    assert vis.facts["min_pixels"] == 451584 and vis.facts["max_pixels"] == 451584
    assert vis.facts["pre_resize"]["min_pixels"] == 3136 and vis.facts["pre_resize"]["max_pixels"] == 802816


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("image_cfg,expected_batch", [(2.0, 4), (1.0, 2)])
def test_image_gen_leg_reference_parity_both_branches(branch, image_cfg, expected_batch, tmp_path, monkeypatch):
    """Both branches run vae_encoder -> (z - shift) * scale -> denoiser_with_reference (4-pass or 2-pass) matching creator."""
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.image_gen import ImageGenLeg
        from neurobrix.pytorch import run_stream
        run_stream.set_run_seed(42)
    else:
        nbxtensor = pytest.importorskip("nbxtensor")
        from nbxtensor import DType, Tensor
        from neurobrix.triton.flow import image_gen as tr_ig
        from neurobrix.triton.flow.image_gen import ImageGenLeg
        from neurobrix.triton.scheduler import factory as tr_sf
        monkeypatch.setattr(tr_ig.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _CpuTensor(arr)))
        monkeypatch.setattr(tr_ig.nbxtensor, "cat", lambda xs, dim=0: _CpuTensor(np.concatenate([x._a for x in xs], axis=dim)))
        monkeypatch.setattr(tr_ig.run_stream, "normal", lambda shape, dtype, dev: _CpuTensor(np.ones(shape, dtype=np.float32) * 0.1))
        class _FakeSched:
            noise_dtype = "float32"
            latents_dtype = "float32"
            timesteps = [1000.0, 500.0]
            def set_timesteps(self, steps):
                self.timesteps = [1000.0, 500.0][:steps]
            def step(self, pred, lat):
                return lat - pred * 0.1
        monkeypatch.setattr(tr_sf.TritonSchedulerFactory, "create", staticmethod(lambda *a, **kw: _FakeSched()))

    topology, defaults = _make_ming_like_container(tmp_path)
    ref_np = np.full((1, 3, 64, 64), 0.25, dtype=np.float32)
    resolved = {
        "global.mode": "image",
        "global.seed": 42,
        "global.height": 64,
        "global.width": 64,
        "global.num_inference_steps": 2,
        "global.guidance_scale": 5.0,
        "global.image_guidance_scale": image_cfg,
        "global.reference_guidance": "image_then_text",
        "global.image_gen_reference": ref_np,
    }
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "Ming"}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        compute_dtype=lambda name: (torch.float32 if branch == "pytorch" else DType.float32),
    )
    handler = SimpleNamespace(ctx=ctx)
    leg = ImageGenLeg(handler)

    calls = []
    def fake_run(comp, **kwargs):
        calls.append((comp, {k: (tuple(int(d) for d in v.shape) if hasattr(v, "shape") else v) for k, v in kwargs.items()}))
        if comp == "conn":
            return kwargs["hidden_states"] * 0.5
        if comp == "image_vae_encoder":
            if branch == "pytorch":
                return torch.ones(1, 4, 8, 8, dtype=torch.float32) * 0.5
            return _CpuTensor(np.ones((1, 4, 8, 8), dtype=np.float32) * 0.5)
        if comp == "image_denoiser_reference":
            # Verify ref_hidden_states is passed and img_zero is 0 for pass 0 and 2 when batch == 4
            ref_h = kwargs["ref_hidden_states"]
            assert int(ref_h.shape[0]) == expected_batch
            if expected_batch == 4:
                ref_arr = ref_h.detach().cpu().numpy() if branch == "pytorch" else ref_h.to_numpy()
                assert np.allclose(ref_arr[0], 0.0) and np.allclose(ref_arr[2], 0.0)
                expected_scaled = (0.5 - 0.0609) * 1.5305
                assert np.allclose(ref_arr[1], expected_scaled, atol=1e-4)
                assert np.allclose(ref_arr[3], expected_scaled, atol=1e-4)
            return kwargs["hidden_states"] * 0.1 + ref_h * 0.2
        if comp == "image_vae":
            return kwargs["sample"]
        raise AssertionError(f"Unexpected component {comp}")

    leg._run = fake_run
    if branch == "pytorch":
        gen_hidden = torch.ones(1, 4, 8, dtype=torch.float32)
        leg.run({"gen_hidden": gen_hidden, "device": torch.device("cpu")})
    else:
        gen_hidden = _CpuTensor(np.ones((1, 4, 8), dtype=np.float32))
        leg.run({"gen_hidden": gen_hidden, "device": 0})

    comp_names = [c[0] for c in calls]
    assert comp_names == ["conn", "image_vae_encoder", "image_denoiser_reference", "image_denoiser_reference", "image_vae"]
    assert "global.output_image" in resolved


def test_request_options_mode_image_refuses_missing_prompt_and_doors_sync(tmp_path):
    """Point 2 & 3: --mode image without text raises MissingInput(--prompt); new options in FLAGS & multimodal.yml; height/width dropped on ref edit."""
    from neurobrix.core.config import get_family_config
    from neurobrix.core.runtime.request_options import (
        FLAGS, MissingInput, Model, RefusedInput, refuse_a_missing_input, settle,
    )

    topology, defaults = _make_ming_like_container(tmp_path)
    model = Model("Ming-Lite-Omni-1.5", "multimodal", tmp_path, topology, defaults)

    # Point 2: --mode image without prompt or message text -> MissingInput("--prompt")
    with pytest.raises(MissingInput) as exc_info:
        refuse_a_missing_input(model, {"mode": "image", "input_image": "a.png"}, "image")
    assert exc_info.value.flag == "--prompt"

    # With prompt + input_image: image_cfg and reference_guidance are read; height and width are dropped with info line
    req = {
        "mode": "image",
        "prompt": "add sunglasses",
        "input_image": "a.png",
        "image_cfg": 2.5,
        "reference_guidance": "image_plus_text",
        "translate_prompt": True,
        "height": 768,
        "width": 768,
    }
    settled = settle(model, req)
    refuse_a_missing_input(model, req, settled.mode)
    assert "input_image" not in settled.unread
    assert "image_cfg" not in settled.unread
    assert "reference_guidance" not in settled.unread
    assert "translate_prompt" not in settled.unread
    assert "height" in settled.unread and "width" in settled.unread
    assert settled.said is not None

    # Unknown reference_guidance is refused by name
    with pytest.raises(RefusedInput) as bad_rg:
        refuse_a_missing_input(model, {
            "mode": "image",
            "prompt": "add sunglasses",
            "input_image": "a.png",
            "reference_guidance": "not_a_formula",
        }, "image")
    assert bad_rg.value.flag == "--reference-guidance"

    # Point 3: FLAGS and config/families/multimodal.yml stay in sync
    fam_flags = {item["flag"] for item in get_family_config("multimodal")["inputs"]["optional"]}
    for opt, flag in (("image_cfg", "--image-cfg"), ("reference_guidance", "--reference-guidance"), ("translate_prompt", "--translate-prompt")):
        assert FLAGS[opt] == flag
        assert flag in fam_flags


def test_cli_warm_engine_and_http_routes_accept_new_options():
    """Point 3: CLI parser, warm kwargs, serving/engine.py, and HTTP /v1/images/generations all wire the new options."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs, _attach_vision_cold_inputs
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import routes

    parser = create_parser()
    args = parser.parse_args([
        "run", "--model", "Ming", "--mode", "image", "--prompt", "edit",
        "--input-image", "in.png", "--image-cfg", "2.5",
        "--reference-guidance", "text_after_image", "--translate-prompt",
    ])
    assert args.image_cfg == 2.5
    assert args.reference_guidance == "text_after_image"
    assert args.translate_prompt is True

    cold = {}
    _attach_vision_cold_inputs(args, cold)
    assert cold["global.reference_guidance"] == "text_after_image"
    assert cold["global.translate_prompt"] is True

    warm = {}
    _attach_optional_warm_kwargs(args, warm)
    assert warm["reference_guidance"] == "text_after_image"
    assert warm["translate_prompt"] is True

    assert InferenceEngine._GENERATE_INPUTS["reference_guidance"] == "global.reference_guidance"
    assert InferenceEngine._GENERATE_INPUTS["translate_prompt"] == "global.translate_prompt"
    assert {"image_guidance_scale", "reference_guidance", "translate_prompt"} <= routes._IMAGE_KEYS


def test_placed_prompt_mode_image_allows_reference_images_and_refuses_video_audio(tmp_path):
    """placed_prompt.read_request allows images on --mode image iff flow.image_gen.reference is declared; still refuses videos/sounds."""
    from neurobrix.core.flow.placed_prompt import read_request
    from neurobrix.core.module.vision.visual import Visual, VisualGroup

    topology, defaults = _make_ming_like_container(tmp_path)
    img_vis = Visual("image", (), (VisualGroup((4,), (1, 2, 2)),), {})
    vid_vis = Visual("video", (), (VisualGroup((4,), (1, 2, 2)),), {})

    def _ctx(topo, resolved):
        return SimpleNamespace(
            pkg=SimpleNamespace(topology=topo, defaults=defaults, cache_path=tmp_path),
            variable_resolver=SimpleNamespace(resolved=resolved),
        )

    # Allowed: image + prompt when reference is declared
    req = read_request(_ctx(topology, {"global.mode": "image", "global.prompt": "add hat", "global.visual": img_vis}), topology["flow"]["vlm"])
    assert len(req.visuals) == 1 and req.visuals[0].sense == "image"

    # Refused: video on --mode image
    with pytest.raises(RuntimeError, match="videos or sounds"):
        read_request(_ctx(topology, {"global.mode": "image", "global.prompt": "add hat", "global.visual": vid_vis}), topology["flow"]["vlm"])

    # Refused: image on --mode image when flow.image_gen.reference is absent
    topo_no_ref = {**topology, "flow": {**topology["flow"], "image_gen": {k: v for k, v in topology["flow"]["image_gen"].items() if k != "reference"}}}
    with pytest.raises(RuntimeError, match="flow.image_gen.reference"):
        read_request(_ctx(topo_no_ref, {"global.mode": "image", "global.prompt": "add hat", "global.visual": img_vis}), topo_no_ref["flow"]["vlm"])


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_vlm_mode_image_with_input_image_preserves_embeds_masks_and_segments(branch, tmp_path, monkeypatch):
    """On --mode image with an input image, VLM splice keeps input img_embeds before query_tokens and keeps input image mask spans."""
    from neurobrix.core.module.vision.visual import Visual, VisualGroup

    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import vlm as vlm_mod
        from neurobrix.pytorch.core.flow import image_gen as ig_mod
    else:
        nbxtensor = pytest.importorskip("nbxtensor")
        from nbxtensor import DType
        from neurobrix.triton.flow import vlm as vlm_mod
        from neurobrix.triton.flow import image_gen as ig_mod

    H = 8
    scales = [1, 2]  # 5 query tokens; input image has 3 visual tokens -> 8 total image_embeds rows
    topology, defaults = _make_ming_like_container(tmp_path)
    lm_tensors = {
        f"input::{n}": {"shape": [3, 1, 4] if n == "position_ids" else [1, 4, H]}
        for n in ("inputs_embeds", "position_ids", "image_pos_masks", "image_embeds", "audio_pos_masks", "audio_embeds")
    }
    resolved = {"global.mode": "image", "global.prompt": "add glasses"}
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "Ming"}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        primary_device="cpu",
        executors={"lm": SimpleNamespace(_dag={"tensors": lm_tensors})},
        modules={"tokenizer": SimpleNamespace(eos_token_id=2)},
        persistent_mode=True,
        plan=None,
        compute_dtype=lambda name: (torch.float32 if branch == "pytorch" else DType.float32),
    )

    rec = {}
    if branch == "pytorch":
        handler = vlm_mod.VLMEngine.__new__(vlm_mod.VLMEngine)
        handler.ctx = ctx
        handler._talks = lambda: False
        handler._decoder = lambda: ("lm", lambda ids_batch, device=None, dtype=None: torch.zeros(1, len(ids_batch[0]), H, dtype=torch.float32), None)
        handler._request_sampler = lambda d: None
        handler._configure_moe = lambda d, e: defaults["lm_config"]
        handler._ensure_weights_loaded = lambda name: None
        handler._execute_component = lambda name, method, step: rec.update({
            "img_embeds": resolved["image_embeds"].detach().cpu().numpy(),
            "mask": resolved["image_pos_masks"][0, :, 0].detach().cpu().numpy(),
            "pos_shape": tuple(int(d) for d in resolved["position_ids"].shape),
        })
        handler._get_component_output = lambda name: torch.zeros(1, resolved["inputs_embeds"].shape[1], H, dtype=torch.float32)
        handler._resolved_with_the_prefilled_ids = lambda gen_ids: {"gen_ids": gen_ids}
        monkeypatch.setattr(vlm_mod, "visual_vectors", lambda self, vlm, vis: SimpleNamespace(main=torch.full((3, H), 7.0, dtype=torch.float32)))
        monkeypatch.setattr(ig_mod.ImageGenLeg, "_load_query_tokens", lambda self: {
            f"qt.{s}x{s}": torch.full((s * s, H), float(s), dtype=torch.float32) for s in scales
        })
    else:
        monkeypatch.setattr(vlm_mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _CpuTensor(arr)))
        monkeypatch.setattr(vlm_mod.nbxtensor, "cat", lambda xs, dim=0: _CpuTensor(np.concatenate([x._a for x in xs], axis=dim)))
        handler = vlm_mod.TritonVLMEngine.__new__(vlm_mod.TritonVLMEngine)
        handler.ctx = ctx
        handler._talks = lambda: False
        handler._decoder = lambda: ("lm", lambda ids_batch, dtype=None: _CpuTensor(np.zeros((1, len(ids_batch[0]), H), dtype=np.float32)), None)
        handler._request_sampler = lambda d: None
        handler._configure_moe = lambda d, e: defaults["lm_config"]
        handler._ensure_weights_loaded = lambda name: None
        handler._execute_component = lambda name, method, step: rec.update({
            "img_embeds": resolved["image_embeds"].to_numpy(),
            "mask": resolved["image_pos_masks"].to_numpy()[0, :, 0],
            "pos_shape": tuple(int(d) for d in resolved["position_ids"].shape),
        })
        handler._get_component_output = lambda name: _CpuTensor(np.zeros((1, int(resolved["inputs_embeds"].shape[1]), H), dtype=np.float32))
        handler._resolved_with_the_prefilled_ids = lambda gen_ids: {"gen_ids": gen_ids}
        monkeypatch.setattr(vlm_mod, "visual_vectors", lambda self, vlm, vis: SimpleNamespace(main=_CpuTensor(np.full((3, H), 7.0, dtype=np.float32))))
        monkeypatch.setattr(ig_mod.ImageGenLeg, "_load_query_tokens_np", lambda self: {
            f"qt.{s}x{s}": np.full((s * s, H), float(s), dtype=np.float32) for s in scales
        })

    monkeypatch.setattr(ig_mod.ImageGenLeg, "run", lambda self, state: None)
    fake_vis = Visual("image", (), (VisualGroup((3,), (1, 1, 3)),), {})
    monkeypatch.setattr(vlm_mod, "read_request", lambda c, v: SimpleNamespace(messages=[{"role": "user", "content": "edit"}], visuals=(fake_vis,), sounds=()))
    monkeypatch.setattr(vlm_mod, "placed_prompt", lambda c, v, m, vis, cnt: SimpleNamespace(
        ids=[10, 100, 100, 100, 11],
        segments=lambda: [("text", 1, None), ("visual", 3, (1, 1, 3, 1.0)), ("text", 1, None)],
        spans=lambda *senses: [(1, 4)],
    ))
    monkeypatch.setattr(vlm_mod, "facts_of", lambda t, w: SimpleNamespace(require=lambda k: 2))

    if branch == "pytorch":
        handler._execute_mrope_masked_splice(topology["flow"]["vlm"])
    else:
        handler._execute_mrope_masked_splice(topology["flow"]["vlm"], lm_tensors)

    assert rec["img_embeds"].shape == (8, H)
    assert np.allclose(rec["img_embeds"][:3], 7.0)  # input image embeds first
    assert np.allclose(rec["img_embeds"][3:4], 1.0)  # 1x1 query token
    assert np.allclose(rec["img_embeds"][4:], 2.0)   # 2x2 query tokens
    assert int(rec["mask"].sum()) == 8
    assert rec["mask"][1:4].all()  # input image span preserved in image_pos_masks
    assert rec["pos_shape"] == (3, 1, 14)  # 5 + 3 + 6 = 14


def test_prompt_translation_helper_chinese_vs_english(tmp_path):
    """Amendment 62: prompt_translation triggers only on Chinese text and leaves English untouched."""
    from neurobrix.core.flow.image_gen import prompt_translation_spec, should_translate_prompt, translate_messages_text

    _, defaults = _make_ming_like_container(tmp_path)
    spec = prompt_translation_spec(defaults)
    assert should_translate_prompt("给人物戴上墨镜", spec) is True
    assert should_translate_prompt("add sunglasses", spec) is False

    seen = []
    zh_msgs = [{"role": "user", "content": [{"type": "image", "path": "a.png"}, {"type": "text", "text": "给人物戴上墨镜"}]}]
    out_zh = translate_messages_text(zh_msgs, spec, lambda p: (seen.append(p), "put sunglasses on the person")[1])
    assert seen == ["Translate: 给人物戴上墨镜"]
    assert out_zh[0]["content"][1]["text"] == "put sunglasses on the person"

    en_msgs = [{"role": "user", "content": "add sunglasses"}]
    out_en = translate_messages_text(en_msgs, spec, lambda p: (_ for _ in ()).throw(AssertionError("must not translate English")))
    assert out_en[0]["content"] == "add sunglasses"
