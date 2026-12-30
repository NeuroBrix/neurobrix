"""Bijection, real-schema choices/defaults, settle() parity, HTTP routes validation, and flags_reference 0-drift tests."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from neurobrix.core.runtime import request_options as ro
from neurobrix.core.runtime.capabilities import describe_container_capabilities
from neurobrix.serving.openai_api import routes
from tests.unit.serving.test_http_capability_parity import _fake_door

REPO = Path(__file__).resolve().parents[4]
VALID_KINDS = frozenset({
    "integer", "number", "boolean", "string", "string_list",
    "file_image", "file_audio", "file_video", "object",
})


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _tok_config(tpl: str | None, added: dict | None = None) -> dict:
    return {
        "tokenizer_class": "HFTokenizer",
        "model_max_length": 32768,
        "bos_token": "<s>",
        "bos_token_id": 1,
        "eos_token": "</s>",
        "eos_token_id": 2,
        "pad_token": None,
        "pad_token_id": None,
        "unk_token": None,
        "unk_token_id": None,
        "add_bos_token": True,
        "add_eos_token": False,
        "padding_side": "right",
        "truncation_side": "right",
        "legacy": None,
        "do_lower_case": None,
        "chat_template": tpl,
        "added_tokens_decoder": added or {},
    }


def _assert_default_matches_kind(caps: dict) -> None:
    for opt, entry in caps["request_options"].items():
        val, kind = entry["default"], entry["kind"]
        if val is None:
            continue
        if kind == "string":
            assert isinstance(val, str), f"{opt}: expected str default, got {val!r}"
        elif kind == "boolean":
            assert isinstance(val, bool), f"{opt}: expected bool default, got {val!r}"
        elif kind == "integer":
            assert isinstance(val, int) and not isinstance(val, bool), f"{opt}: expected int default, got {val!r}"
        elif kind == "number":
            assert isinstance(val, (int, float)) and not isinstance(val, bool), f"{opt}: expected number default, got {val!r}"
        elif kind == "string_list":
            assert isinstance(val, list) and all(isinstance(x, str) for x in val), f"{opt}: expected list[str], got {val!r}"


def _make_llm(root: Path, *, thinking: bool, yarn: bool) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "manifest.json", {"family": "llm", "model_name": "org/synth-llm"})
    _write_json(root / "topology.json", {
        "flow": {"type": "autoregressive_generation", "generation": {"component": "lm", "head_component": "lm_head"}},
        "components": {"lm": {}, "lm_head": {}},
    })
    defaults = {"chat_mode": True, "temperature": 0.6, "top_p": 0.9, "max_tokens": 512}
    if thinking:
        defaults["enable_thinking"] = True
    if yarn:
        defaults["lm_config"] = {
            "max_position_embeddings": 32768,
            "long_context": {
                "method": "yarn", "component": "lm", "inv_freq": "inv_freq",
                "scale_ops": ["mul_0", "mul_1"], "original_max_position_embeddings": 32768,
                "factor": 4.0, "beta_fast": 32.0, "beta_slow": 1.0, "rope_theta": 1000000.0,
                "attention_factor": None,
            },
        }
    _write_json(root / "runtime" / "defaults.json", defaults)
    tpl = (
        "{% for m in messages %}{% if m.role == 'system' %}SYS:{{ m.content }}{% endif %}"
        "{% if enable_thinking %}<think>{% endif %}{{ m.content }}{% endfor %}"
        if thinking else "{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    _write_json(root / "modules" / "tokenizer" / "tokenizer_config.json", _tok_config(tpl))
    return root


def _make_image_real_schema(root: Path, *, guidance_mode: str, has_vae_encoder: bool,
                            has_cfg_switch: bool = False, masked_start: bool = False) -> Path:
    """Real Amendment 54/58/59 image container schema."""
    root.mkdir(parents=True, exist_ok=True)
    comps = {"dit": {}, "vae_decoder": {}}
    if has_vae_encoder:
        comps["vae_encoder"] = {}
    _write_json(root / "manifest.json", {"family": "image", "model_name": "org/synth-img", "components": comps})
    _write_json(root / "topology.json", {
        "flow": {"type": "iterative_process", "loop": {"components": ["dit"]}, "vae_encoder": "vae_encoder" if has_vae_encoder else None},
        "components": comps,
    })
    dit_cfg = {"guidance_mode": guidance_mode, "cfg_formula": "uncond_plus_scale_diff"}
    if masked_start:
        dit_cfg["masked_start"] = {"source": "test"}
    _write_json(root / "components" / "dit" / "profile.json", {"config": dit_cfg})
    defaults = {
        "width": 1024, "height": 1024, "num_inference_steps": 25, "guidance_scale": 5.0,
        "boundary_ratio": None,
        "schedulers": {"default": "euler", "source": "vendor", "euler": {"module": "euler"}, "dpmpp": {"module": "dpmpp"}},
        "decoders": {"default": "vae", "choices": ["vae", "consistency"], "source": "vendor"},
        "styles": [
            {"name": "Cinematic", "prompt": "{prompt}, cinematic", "negative_prompt": "blur"},
            {"name": "Anime", "prompt": "{prompt}, anime", "negative_prompt": "photo"},
        ],
        "step_spacings": {"default": "scheduler", "linear_quadratic": {"threshold": 0.5}, "source": "vendor"},
        "motion_score": {"default": 4, "positive": "fast", "zero": "still", "source": "vendor"},
    }
    if has_cfg_switch:
        defaults["guidances"] = {
            "default": "embedded",
            "classifier_free": {"guidance_scale": 3.5, "num_inference_steps": 25, "off_at_most": 1.0, "formula": "uncond_plus_scale_diff", "source": "vendor"},
            "adaptive_projected": {"axes": "spatial", "axes_choices": {"spatial": [2, 3], "spatiotemporal": [1, 2, 3]}, "source": "vendor"},
            "skipped_attention": {"scale": 1.0, "source": "vendor"},
            "source": "vendor",
        }
    if has_vae_encoder:
        defaults["strength"] = 0.7
    _write_json(root / "runtime" / "defaults.json", defaults)
    return root


def _make_multimodal_no_loop(root: Path, *, ar_image: bool) -> Path:
    """Synthetic multimodal container without flow.loop (Janus-like AR image or MiniCPM-like VLM+speech)."""
    root.mkdir(parents=True, exist_ok=True)
    if ar_image:
        topo = {
            "flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_image", "component": "lm"}, "vlm": {"vision_component": "vis", "audio_component": None}},
            "components": {"lm": {}, "vis": {}},
        }
        defaults = {"chat_mode": True, "guidance_scale": 5.0, "prompt_template": None}
    else:
        topo = {
            "flow": {
                "type": "vlm",
                "generation": {"component": "lm"},
                "vlm": {"vision_component": "vis", "audio_component": "aud"},
                "speech": {"speakers": {"chelsie": 1, "ethan": 2}, "default_speaker": "ethan", "vocoder": {"n_timesteps": 10}},
            },
            "components": {"lm": {}, "vis": {}, "aud": {}},
        }
        defaults = {"chat_mode": True, "enable_thinking": True, "prompt_template": None}
    _write_json(root / "manifest.json", {"family": "multimodal", "model_name": "org/synth-mm", "components": topo["components"]})
    _write_json(root / "topology.json", topo)
    _write_json(root / "runtime" / "defaults.json", defaults)
    tpl = "{% for m in messages %}{% if enable_thinking %}<think>{% endif %}{{ m.content }}{% endfor %}"
    _write_json(root / "modules" / "tokenizer" / "tokenizer_config.json", _tok_config(tpl))
    _write_json(root / "modules" / "processor" / "preprocessor_config.json", {"video": None})
    return root


def _make_stt_whisper(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "manifest.json", {"family": "stt", "model_name": "org/synth-stt", "components": {"encoder": {}, "decoder": {}}})
    _write_json(root / "topology.json", {
        "flow": {"type": "encoder_decoder", "generation": {"component": "decoder"}},
        "components": {"encoder": {}, "decoder": {}},
    })
    _write_json(root / "runtime" / "defaults.json", {
        "language_tokens": {"en": 1, "fr": 2},
        "suppress_tokens": [1, 2, 7, 11],
        "num_beams": 5,
    })
    def _t(c: str) -> dict:
        return {"content": c, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
    _write_json(root / "modules" / "tokenizer" / "tokenizer_config.json", _tok_config(None, {"1": _t("<|en|>"), "2": _t("<|fr|>"), "3": _t("<|translate|>")}))
    return root


def test_option_specs_bijection_and_http_api_fields(tmp_path):
    assert list(ro.OPTION_SPECS.keys()) == list(ro.FLAGS.keys())
    all_http_keys = (
        routes._CHAT_KEYS | routes._COMPLETION_KEYS | routes._IMAGE_KEYS | routes._VIDEO_KEYS
        | routes._SPEECH_KEYS | routes._TRANSCRIPTION_KEYS | routes._TRANSLATION_KEYS
    )
    for opt, api_field in ro.API_FIELDS.items():
        if api_field is not None:
            assert api_field in all_http_keys, f"{opt} -> {api_field!r} is not accepted by any HTTP route in routes.py"
            assert api_field not in {"image_path", "last_image_path", "video_path", "mask_path", "audio_path"}, f"{opt} -> {api_field!r} leaked internal IPC name"

    caps = describe_container_capabilities(_make_llm(tmp_path / "llm", thinking=True, yarn=True))
    _assert_default_matches_kind(caps)
    req_opts = caps["request_options"]
    assert list(req_opts.keys()) == list(ro.FLAGS.keys())
    for opt, entry in req_opts.items():
        assert entry["cli_flag"] == ro.FLAGS[opt]
        assert entry["api_field"] == ro.API_FIELDS[opt]
        assert entry["kind"] in VALID_KINDS
        assert isinstance(entry["supported"], bool)
        if entry["supported"]:
            assert entry["reason"] is None
        else:
            assert isinstance(entry["reason"], str) and entry["reason"]
            assert entry["modes"] == []
            assert entry["default"] is None
            assert entry["choices"] is None


def test_multimodal_without_flow_loop_does_not_crash_and_thinking_matches(tmp_path):
    c_ar = _make_multimodal_no_loop(tmp_path / "mm_ar", ar_image=True)
    caps_ar = describe_container_capabilities(c_ar)
    _assert_default_matches_kind(caps_ar)
    assert caps_ar["request_options"]["image_cfg"]["supported"] is False
    assert caps_ar["controls"]["thinking"]["supported"] == caps_ar["request_options"]["thinking"]["supported"] is True

    c_vlm = _make_multimodal_no_loop(tmp_path / "mm_vlm", ar_image=False)
    caps_vlm = describe_container_capabilities(c_vlm)
    _assert_default_matches_kind(caps_vlm)
    assert caps_vlm["request_options"]["image_cfg"]["supported"] is False
    assert caps_vlm["controls"]["thinking"]["supported"] is True
    assert caps_vlm["request_options"]["thinking"]["supported"] is True
    assert caps_vlm["request_options"]["steps"]["default"] == 10
    assert caps_vlm["request_options"]["speaker"]["choices"] == ["chelsie", "ethan"]
    assert caps_vlm["request_options"]["speaker"]["default"] == "ethan"


def test_real_diffusion_amendment_54_58_59_choices_defaults_and_settle_parity(tmp_path):
    # Flex-like embedded image container with guidances.classifier_free -> negative_prompt MUST be supported
    c_flex = _make_image_real_schema(tmp_path / "img_flex", guidance_mode="embedded", has_vae_encoder=False, has_cfg_switch=True)
    caps = describe_container_capabilities(c_flex)
    _assert_default_matches_kind(caps)
    ro_map = caps["request_options"]
    assert ro_map["negative_prompt"]["supported"] is True
    assert caps["controls"]["negative_prompt"] is True
    assert ro_map["steps"]["default"] == 25
    assert ro_map["style"]["choices"] == ["Cinematic", "Anime"]
    assert ro_map["decoder"]["choices"] == ["vae", "consistency"]
    assert ro_map["decoder"]["default"] == "vae"
    assert ro_map["scheduler"]["choices"] == ["dpmpp", "euler"]
    assert ro_map["scheduler"]["default"] == "euler"
    assert ro_map["guidance_mode"]["choices"] == ["classifier_free", "embedded"]
    assert caps["serve_options"]["decode_session"]["supported"] is False

    # Video container with Amendment 54/58 guidances, apg_mode, step_spacing, motion_score
    c_vid = _make_image_real_schema(tmp_path / "vid_am58", guidance_mode="cfg", has_vae_encoder=False, has_cfg_switch=True)
    _write_json(c_vid / "manifest.json", {"family": "video", "model_name": "org/synth-vid", "components": {"dit": {}, "vae_decoder": {}}})
    caps_v = describe_container_capabilities(c_vid)
    _assert_default_matches_kind(caps_v)
    v_opts = caps_v["request_options"]
    assert v_opts["guidance_type"]["choices"] == ["adaptive_projected", "classifier_free", "skipped_attention"]
    assert v_opts["apg_mode"]["choices"] == ["spatial", "spatiotemporal"]
    assert v_opts["apg_mode"]["default"] == "spatial"
    assert v_opts["step_spacing"]["choices"] == ["linear_quadratic", "scheduler"]
    assert v_opts["step_spacing"]["default"] == "scheduler"
    assert v_opts["motion_score"]["choices"] is None
    assert v_opts["motion_score"]["default"] == "4"

    m_flex = ro.installed_model(c_flex, json.loads((c_flex / "manifest.json").read_text()))
    settled = ro.settle(m_flex, {"prompt": "a cat", "negative_prompt": "blurry", "scheduler": "euler"})
    assert "negative_prompt" not in settled.unread

    # PixArt-like masked_start without vae_encoder -> strength conditional=True and controls.strength.supported=True
    c_ms = _make_image_real_schema(tmp_path / "img_ms", guidance_mode="cfg", has_vae_encoder=False, masked_start=True)
    caps_ms = describe_container_capabilities(c_ms)
    assert caps_ms["controls"]["strength"]["supported"] is True
    assert caps_ms["request_options"]["strength"]["supported"] is True
    assert caps_ms["request_options"]["strength"]["conditional"] is True


def test_stt_suppress_tokens_coerced_to_string_and_beam_default(tmp_path):
    c_stt = _make_stt_whisper(tmp_path / "stt")
    caps = describe_container_capabilities(c_stt)
    _assert_default_matches_kind(caps)
    assert caps["request_options"]["suppress_tokens"]["default"] == "1,2,7,11"
    assert caps["request_options"]["beam_size"]["default"] == 5
    assert caps["request_options"]["language"]["choices"] == ["en", "fr"]
    assert caps["request_options"]["task"]["choices"] == ["transcribe", "translate"]
    assert caps["serve_options"]["decode_session"]["supported"] is True


def test_http_capabilities_route_exposes_request_and_serve_options(tmp_path):
    door, _, _ = _fake_door(tmp_path, family="llm")
    rec = routes.capabilities(door)
    assert "request_options" in rec and len(rec["request_options"]) == len(ro.FLAGS)
    assert "serve_options" in rec and "decode_session" in rec["serve_options"]
    assert rec["capabilities"]["request_options"] == rec["request_options"]
    assert rec["capabilities"]["serve_options"] == rec["serve_options"]


def test_flags_reference_zero_drift_deduped_and_accurate():
    spec = importlib.util.spec_from_file_location("flags_reference", REPO / "tools" / "flags_reference.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    committed = tool.DOC.read_text(encoding="utf-8")
    rendered = tool.render()
    assert committed == rendered, f"docs/reference/flags.md drifted: run `{tool.REGENERATE}`"

    poisoned = dict(os.environ, NEUROBRIX_REGISTRY="http://registry.machine.invalid:3000", NBX_HOME="/tmp/invalid")
    assert tool.render(poisoned) == rendered
    assert "machine.invalid" not in rendered

    # No duplicate family names in Section 3 rows, accurate default branch rule, run/upscale flags present
    for line in rendered.splitlines():
        if line.startswith("| `") and line.count("|") >= 6:
            fams = [x.strip() for x in line.split("|")[5].split(",") if x.strip() and x.strip() != "-"]
            assert len(fams) == len(set(fams)), f"duplicate family in flags.md row: {line}"
    assert "`--triton` is the default on Linux and macOS" in rendered
    for flag in ("--ephemeral", "--explain-plan", "--seed", "--output"):
        assert f"`{flag}`" in rendered, f"general run/upscale flag {flag} missing from docs/reference/flags.md"
    for opt, cli_flag in ro.FLAGS.items():
        assert f"`{opt}`" in rendered, f"option {opt} missing from docs/reference/flags.md"
        assert f"`{cli_flag}`" in rendered, f"flag {cli_flag} missing from docs/reference/flags.md"

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "int4_hadamard" in readme and "int8|int4|fp8" not in readme

    for doc_rel in ("docs/reference/flags.md", "docs/guide/embedding.md", "README.md", "tools/flags_reference.py"):
        content = (REPO / doc_rel).read_text(encoding="utf-8")
        assert "\u2014" not in content, f"forbidden U+2014 found in {doc_rel}"
