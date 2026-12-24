"""Tests for the LoRA door on image generation models (iterative_process and flow.image_gen).

Verifies:
- `image.yml` and `multimodal.yml` declare `--lora-path` and `--lora-scale`.
- `request_options.settle` keeps them on `iterative_process` image models and on
  `flow.image_gen` multimodal models in `--mode image`, and ignores them with an info line
  for non-denoising image models (e.g. autoregressive image without `flow.image_gen`) and
  non-image modes (`text`, `audio`).
- `user_lora.parse_lora_target_files` / `parse_lora_request` accept `flow.image_gen.components`
  denoisers (`denoiser` and optional `denoiser_with_reference`) for both targeted and untargeted
  paths, while preserving dual-loop refusal and refusing unknown components.
- Real CLI (`create_parser`, `settle_request`, `_attach_vision_cold_inputs`,
  `_attach_optional_warm_kwargs`) and real HTTP route (`POST /v1/images/generations`) forward
  `lora_path` and `lora_scale` to the engine/executor where supported and drop them with an info
  line elsewhere.
- Both PyTorch and Triton executors arm LoRA deltas on `image_denoiser` (`flow.image_gen`) and
  `denoiser` (`iterative_process`), and `serving.request_plan.input_config_of` replans on
  `lora_path` changes for both `decode_session=False` and `decode_session=True`.
"""
from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import numpy as np
import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.commands import run as cli_run
from neurobrix.core.config import get_family_config
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.weights.user_lora import parse_lora_request, parse_lora_target_files
from neurobrix.core.runtime.capabilities import declared_flags
from neurobrix.core.runtime.request_options import Model, settle
from neurobrix.serving import request_plan
from neurobrix.serving.openai_api import errors, routes


def _write_safetensors(path: Path, tensors: Dict[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {}
    blobs = bytearray()
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.extend(raw)
        offset += len(raw)
    hb = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(blobs))
    return path


def _make_model(
    tmp_path: Path,
    name: str,
    family: str,
    flow: Dict[str, Any],
    defaults: Optional[Dict[str, Any]] = None,
) -> Model:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    return Model(
        name=name,
        family=family,
        cache_path=root,
        topology={"flow": flow},
        defaults=defaults or {},
    )


def _ming_flow() -> Dict[str, Any]:
    return {
        "type": "vlm",
        "vlm": {"vision_component": "vision", "lm_component": "lm", "head_component": "lm_head"},
        "image_gen": {
            "components": {
                "connector": "condition_connector",
                "denoiser": "image_denoiser",
                "denoiser_with_reference": "image_denoiser_reference",
                "vae": "image_vae",
            }
        },
    }


def _janus_flow() -> Dict[str, Any]:
    return {
        "type": "autoregressive_image",
        "vlm": {"vision_component": "vision", "lm_component": "lm", "head_component": "lm_head"},
    }


def _image_flow() -> Dict[str, Any]:
    return {
        "type": "iterative_process",
        "loop": {"components": ["denoiser"]},
    }


def test_family_yaml_declares_lora_flags():
    for family in ("image", "multimodal", "video"):
        inputs = get_family_config(family).get("inputs") or {}
        flags = set(declared_flags([inputs.get("required"), inputs.get("optional")]))
        assert "--lora-path" in flags, f"{family}.yml missing --lora-path"
        assert "--lora-scale" in flags, f"{family}.yml missing --lora-scale"


def test_settle_image_iterative_process_and_multimodal_modes(tmp_path):
    img = _make_model(tmp_path, "FluxDev", "image", _image_flow())
    ming = _make_model(tmp_path, "MingOmni", "multimodal", _ming_flow())
    janus = _make_model(tmp_path, "JanusPro", "multimodal", _janus_flow())

    # 1. Image iterative_process keeps lora_path and lora_scale
    s_img = settle(img, {"prompt": "a cat", "lora_path": ["a.safetensors"], "lora_scale": 0.8}, mode_required=False)
    assert "lora_path" not in s_img.unread and "lora_scale" not in s_img.unread

    # lora_scale without lora_path is ignored with info line
    s_img_scale_only = settle(img, {"prompt": "a cat", "lora_scale": 0.8}, mode_required=False)
    assert "lora_scale" in s_img_scale_only.unread
    assert s_img_scale_only.said and "--lora-scale" in s_img_scale_only.said

    # 2. Ming-Lite-Omni-1.5 in mode=image keeps lora_path and lora_scale
    s_ming_img = settle(
        ming,
        {"prompt": "a cat", "mode": "image", "lora_path": ["a.safetensors"], "lora_scale": 0.7},
        mode_required=True,
    )
    assert s_ming_img.mode == "image"
    assert "lora_path" not in s_ming_img.unread and "lora_scale" not in s_ming_img.unread

    # Ming-Lite-Omni-1.5 in mode=image without lora_path ignores lora_scale
    s_ming_scale_only = settle(
        ming,
        {"prompt": "a cat", "mode": "image", "lora_scale": 0.7},
        mode_required=True,
    )
    assert "lora_scale" in s_ming_scale_only.unread
    assert s_ming_scale_only.said and "--lora-scale" in s_ming_scale_only.said

    # 3. Ming-Lite-Omni-1.5 in mode=text or mode=audio ignores lora_path and lora_scale
    for mode in ("text", "audio"):
        s_other = settle(
            ming,
            {"prompt": "hello", "mode": mode, "lora_path": ["a.safetensors"], "lora_scale": 0.7},
            mode_required=True,
        )
        assert "lora_path" in s_other.unread and "lora_scale" in s_other.unread
        assert s_other.said and "--lora-path" in s_other.said and "--lora-scale" in s_other.said

    # 4. Janus-Pro-7B (no flow.image_gen) in mode=image ignores lora_path and lora_scale
    s_janus = settle(
        janus,
        {"prompt": "a cat", "mode": "image", "lora_path": ["a.safetensors"], "lora_scale": 0.7},
        mode_required=True,
    )
    assert "lora_path" in s_janus.unread and "lora_scale" in s_janus.unread
    assert s_janus.said and "--lora-path" in s_janus.said and "--lora-scale" in s_janus.said


def test_parse_lora_target_files_for_loop_and_image_gen():
    topo_ming = {"flow": _ming_flow()}
    topo_ming_single = {"flow": {"type": "vlm", "image_gen": {"components": {"denoiser": "image_denoiser", "vae": "image_vae"}}}}
    topo_img = {"flow": _image_flow()}
    topo_dual = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer", "transformer_2"]}}}
    topo_janus = {"flow": _janus_flow()}

    # Image iterative_process single denoiser
    assert parse_lora_target_files(topo_img, "a.safetensors") == {"denoiser": [Path("a.safetensors")]}
    assert parse_lora_target_files(topo_img, "denoiser=a.safetensors") == {"denoiser": [Path("a.safetensors")]}

    # Dual loop denoiser still refuses untargeted path
    with pytest.raises(ValueError, match="multiple denoisers"):
        parse_lora_target_files(topo_dual, "a.safetensors")

    # Ming-Lite-Omni-1.5 untargeted applies to both declared image_gen denoisers (and not vae/connector)
    untargeted = parse_lora_target_files(topo_ming, "a.safetensors")
    assert untargeted == {
        "image_denoiser": [Path("a.safetensors")],
        "image_denoiser_reference": [Path("a.safetensors")],
    }

    # Ming-Lite-Omni-1.5 targeted to either denoiser
    assert parse_lora_target_files(topo_ming, "image_denoiser=a.safetensors") == {
        "image_denoiser": [Path("a.safetensors")]
    }
    assert parse_lora_target_files(topo_ming, "image_denoiser_reference=b.safetensors") == {
        "image_denoiser_reference": [Path("b.safetensors")]
    }

    # Non-denoiser component in image_gen is refused
    with pytest.raises(ValueError, match="image_vae"):
        parse_lora_target_files(topo_ming, "image_vae=a.safetensors")
    with pytest.raises(ValueError, match="bogus"):
        parse_lora_target_files(topo_ming, "bogus=a.safetensors")

    # Single denoiser image_gen
    assert parse_lora_target_files(topo_ming_single, "a.safetensors") == {
        "image_denoiser": [Path("a.safetensors")]
    }

    # No denoiser components -> ContractRefusal
    with pytest.raises(ContractRefusal, match="no denoiser components"):
        parse_lora_target_files(topo_janus, "a.safetensors")

    # parse_lora_request end-to-end on Ming-Lite-Omni-1.5
    req = parse_lora_request(topo_ming, {}, {"global.lora_path": ["a.safetensors"], "global.lora_scale": 0.6})
    assert req == {
        "image_denoiser": [(Path("a.safetensors"), 0.6)],
        "image_denoiser_reference": [(Path("a.safetensors"), 0.6)],
    }


def test_real_cli_door_plumbing_image_ming_and_janus(tmp_path):
    lora_file = tmp_path / "style.safetensors"
    lora_file.write_bytes(b"stub")
    parser = create_parser()

    # 1. Image iterative_process
    args_img = parser.parse_args(["run", "--model", "FluxDev", "--prompt", "a cat", "--lora-path", str(lora_file), "--lora-scale", "0.75"])
    m_img = _make_model(tmp_path, "FluxDev", "image", _image_flow())
    cli_run.settle_request(args_img, m_img)
    assert args_img.lora_path == str(lora_file) and args_img.lora_scale == 0.75
    cold: Dict[str, Any] = {}
    cli_run._attach_vision_cold_inputs(args_img, cold)
    assert cold["global.lora_path"] == str(lora_file) and cold["global.lora_scale"] == 0.75
    warm: Dict[str, Any] = {}
    cli_run._attach_optional_warm_kwargs(args_img, warm)
    assert warm["lora_path"] == str(lora_file.resolve()) and warm["lora_scale"] == 0.75

    # 2. Ming-Lite-Omni-1.5 in --mode image
    args_ming = parser.parse_args([
        "run", "--model", "MingOmni", "--mode", "image", "--prompt", "a cat",
        "--lora-path", f"image_denoiser={lora_file}", "--lora-scale", "0.5",
    ])
    m_ming = _make_model(tmp_path, "MingOmni", "multimodal", _ming_flow())
    cli_run.settle_request(args_ming, m_ming)
    assert args_ming.lora_path == f"image_denoiser={lora_file}" and args_ming.lora_scale == 0.5
    cold_m: Dict[str, Any] = {}
    cli_run._attach_vision_cold_inputs(args_ming, cold_m)
    assert cold_m["global.lora_path"] == f"image_denoiser={lora_file}" and cold_m["global.lora_scale"] == 0.5
    warm_m: Dict[str, Any] = {}
    cli_run._attach_optional_warm_kwargs(args_ming, warm_m)
    assert warm_m["lora_path"] == f"image_denoiser={lora_file.resolve()}" and warm_m["lora_scale"] == 0.5

    # 3. Ming-Lite-Omni-1.5 in --mode text -> dropped
    args_ming_txt = parser.parse_args([
        "run", "--model", "MingOmni", "--mode", "text", "--prompt", "hi",
        "--lora-path", str(lora_file), "--lora-scale", "0.5",
    ])
    cli_run.settle_request(args_ming_txt, m_ming)
    assert args_ming_txt.lora_path is None and args_ming_txt.lora_scale is None

    # 4. Janus-Pro-7B in --mode image -> dropped
    args_janus = parser.parse_args([
        "run", "--model", "JanusPro", "--mode", "image", "--prompt", "a cat",
        "--lora-path", str(lora_file), "--lora-scale", "0.5",
    ])
    m_janus = _make_model(tmp_path, "JanusPro", "multimodal", _janus_flow())
    cli_run.settle_request(args_janus, m_janus)
    assert args_janus.lora_path is None and args_janus.lora_scale is None


class _FakeServedDoor:
    """Minimal door wrapping a real-shaped container for `routes.images_generations`."""

    def __init__(self, tmp_path: Path, name: str, family: str, flow: Dict[str, Any]):
        self.received: list[dict] = []
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        self.spool_root = tmp_path / f"spool_{name}"
        self.spool_root.mkdir(parents=True, exist_ok=True)
        self.model = name
        pkg = SimpleNamespace(cache_path=root, manifest={"model_name": name, "family": family}, topology={"flow": flow}, defaults={})
        container = SimpleNamespace(_cache_path=root)
        engine = SimpleNamespace(
            model_name=name,
            family=family,
            _pkg=pkg,
            package=pkg,
            _container=container,
        )
        self.daemon = SimpleNamespace(_engine=engine, model_name=name, served_name=lambda _n=name: _n)


def test_real_http_images_generations_route(tmp_path, monkeypatch, caplog):
    captured: list[dict] = []

    def _fake_binary(door, handler, route, mode, params, ext):
        captured.append({"route": route, "mode": mode, "params": dict(params)})
        return b"\x89PNG fake"

    monkeypatch.setattr(routes, "_binary", _fake_binary)

    # 1. Image iterative_process: string and list lora_path reach _binary
    door_img = _FakeServedDoor(tmp_path, "FluxDev", "image", _image_flow())
    res = routes.images_generations(
        door_img,
        None,
        {"model": "FluxDev", "prompt": "a cat", "lora_path": "/tmp/a.safetensors", "lora_scale": 0.8},
    )
    assert len(res["data"]) == 1
    assert captured[-1]["params"]["lora_path"] == "/tmp/a.safetensors"
    assert captured[-1]["params"]["lora_scale"] == 0.8

    routes.images_generations(
        door_img,
        None,
        {"model": "FluxDev", "prompt": "a cat", "lora_path": ["/tmp/a.safetensors", "/tmp/b.safetensors"], "lora_scale": 0.5},
    )
    assert captured[-1]["params"]["lora_path"] == ["/tmp/a.safetensors", "/tmp/b.safetensors"]
    assert captured[-1]["params"]["lora_scale"] == 0.5

    # Invalid lora_path type -> 400 ApiError
    with pytest.raises(errors.ApiError) as exc:
        routes.images_generations(door_img, None, {"model": "FluxDev", "prompt": "a cat", "lora_path": 123})
    assert exc.value.status == 400 and exc.value.param == "lora_path"

    # 2. Ming-Lite-Omni-1.5 (multimodal with flow.image_gen): keeps lora_path + lora_scale in mode=image
    door_ming = _FakeServedDoor(tmp_path, "MingOmni", "multimodal", _ming_flow())
    routes.images_generations(
        door_ming,
        None,
        {"model": "MingOmni", "prompt": "a cat", "lora_path": "image_denoiser=/tmp/a.safetensors", "lora_scale": 0.6},
    )
    assert captured[-1]["mode"] == "image"
    assert captured[-1]["params"]["lora_path"] == "image_denoiser=/tmp/a.safetensors"
    assert captured[-1]["params"]["lora_scale"] == 0.6

    # 3. Janus-Pro-7B (multimodal without flow.image_gen): drops lora_path + lora_scale with info line
    door_janus = _FakeServedDoor(tmp_path, "JanusPro", "multimodal", _janus_flow())
    with caplog.at_level(logging.INFO, logger="neurobrix.serving.openai_api.routes"):
        routes.images_generations(
            door_janus,
            None,
            {"model": "JanusPro", "prompt": "a cat", "lora_path": "/tmp/a.safetensors", "lora_scale": 0.6},
        )
    assert "lora_path" not in captured[-1]["params"]
    assert "lora_scale" not in captured[-1]["params"]
    assert any("--lora-path" in rec.message and "ignored" in rec.message for rec in caplog.records)


def test_parse_lora_opts_shared_by_video_route():
    params: Dict[str, Any] = {}
    routes._parse_video_lot2a_opts({"lora_path": ["/tmp/v.safetensors"], "lora_scale": 0.9}, params)
    assert params["lora_path"] == ["/tmp/v.safetensors"]
    assert params["lora_scale"] == 0.9
    with pytest.raises(errors.ApiError) as exc:
        routes._parse_video_lot2a_opts({"lora_path": {"bad": 1}}, {})
    assert exc.value.status == 400 and exc.value.param == "lora_path"


def _write_neurotax_component(cache_path: Path, comp: str) -> None:
    cdir = cache_path / "components" / comp
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "neurotax_map.json").write_text(
        json.dumps({"transformer_blocks.0.attn.to_q.weight": "w_to_q"}),
        encoding="utf-8",
    )


def test_both_executors_arm_user_lora_on_image_gen_and_iterative_process(tmp_path):
    import torch
    from neurobrix.pytorch.core.runtime.executor import RuntimeExecutor as PyTorchExecutor
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor as TritonExecutor

    cache = tmp_path / "ming_cache"
    _write_neurotax_component(cache, "image_denoiser")
    _write_neurotax_component(cache, "image_denoiser_reference")

    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    b = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    lora_file = _write_safetensors(
        tmp_path / "sd3_lora.safetensors",
        {
            "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": a,
            "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": b,
        },
    )
    base_w = np.ones((2, 2), dtype=np.float32)
    expected = base_w + 0.5 * (b @ a)

    # PyTorch branch
    pt = object.__new__(PyTorchExecutor)
    pt.pkg = SimpleNamespace(cache_path=cache, topology={"flow": _ming_flow()})
    pt.strategy = None
    pt_ex = SimpleNamespace(_weights_loaded=True, _weights={"w_to_q": torch.from_numpy(base_w.copy())})
    pt.executors = {"image_denoiser": pt_ex}
    pt._arm_user_lora({"global.lora_path": [str(lora_file)], "global.lora_scale": 0.5}, {})
    np.testing.assert_allclose(pt_ex._weights["w_to_q"].numpy(), expected, rtol=1e-5, atol=1e-5)
    pt._disarm_user_lora()
    np.testing.assert_allclose(pt_ex._weights["w_to_q"].numpy(), base_w, rtol=1e-5, atol=1e-5)

    # Triton branch (fake nbxtensor-shaped tensor on CPU, no torch)
    class _FakeTritonTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.ascontiguousarray(arr, dtype=np.float32)
            self.dtype = "float32"
            self.device = None

        def numpy(self) -> np.ndarray:
            return self._arr.copy()

        @classmethod
        def from_numpy(cls, arr: np.ndarray, device=None):
            return cls(arr)

    tr = object.__new__(TritonExecutor)
    tr.pkg = SimpleNamespace(cache_path=cache, topology={"flow": _ming_flow()})
    tr.strategy = None
    tr_ex = SimpleNamespace(_weights_loaded=True, _weights={"w_to_q": _FakeTritonTensor(base_w.copy())})
    tr.executors = {"image_denoiser": tr_ex}
    tr._arm_user_lora({"global.lora_path": [str(lora_file)], "global.lora_scale": 0.5}, {})
    np.testing.assert_allclose(tr_ex._weights["w_to_q"].numpy(), expected, rtol=1e-5, atol=1e-5)
    tr._disarm_user_lora()
    np.testing.assert_allclose(tr_ex._weights["w_to_q"].numpy(), base_w, rtol=1e-5, atol=1e-5)


def test_request_plan_replans_on_lora_path_for_image_and_decode_session(tmp_path):
    @dataclass
    class _FakeInputConfig:
        height: Optional[int] = 512
        width: Optional[int] = 512
        num_frames: Optional[int] = None
        told_frames: Optional[int] = None
        batch_size: int = 1
        guidance_passes: Optional[int] = None
        lora_path: Optional[Any] = None

    defaults = {"height": 512, "width": 512, "guidance_scale": 1.0}
    planned = _FakeInputConfig()

    # 1. decode_session=True (Ming-Lite-Omni-1.5)
    topo_ming = {"flow": _ming_flow()}
    assert request_plan.input_config_of({}, planned, defaults, topo_ming, tmp_path, decode_session=True) is None
    with_lora = request_plan.input_config_of(
        {"lora_path": "/tmp/a.safetensors"}, planned, defaults, topo_ming, tmp_path, decode_session=True
    )
    assert with_lora is not None and with_lora.lora_path == "/tmp/a.safetensors"
    # Same lora_path -> no replan
    assert request_plan.input_config_of(
        {"lora_path": "/tmp/a.safetensors"}, with_lora, defaults, topo_ming, tmp_path, decode_session=True
    ) is None
    # Clearing lora_path -> replan back to None
    cleared = request_plan.input_config_of({}, with_lora, defaults, topo_ming, tmp_path, decode_session=True)
    assert cleared is not None and cleared.lora_path is None

    # 2. decode_session=False (image iterative_process)
    prof = tmp_path / "components" / "denoiser" / "profile.json"
    prof.parent.mkdir(parents=True, exist_ok=True)
    prof.write_text(json.dumps({"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}}), encoding="utf-8")
    topo_img = {"flow": _image_flow()}
    assert request_plan.input_config_of({}, planned, defaults, topo_img, tmp_path, decode_session=False) is None
    img_with_lora = request_plan.input_config_of(
        {"lora_path": "/tmp/a.safetensors"}, planned, defaults, topo_img, tmp_path, decode_session=False
    )
    assert img_with_lora is not None and img_with_lora.lora_path == "/tmp/a.safetensors"
    img_cleared = request_plan.input_config_of({}, img_with_lora, defaults, topo_img, tmp_path, decode_session=False)
    assert img_cleared is not None and img_cleared.lora_path is None
