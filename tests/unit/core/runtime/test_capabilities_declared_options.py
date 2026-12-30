"""Bijection, settle() parity, GET /v1/capabilities exposure, and flags_reference.py 0-drift tests."""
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
                "method": "yarn",
                "component": "lm",
                "inv_freq": "inv_freq",
                "scale_ops": ["mul_0", "mul_1"],
                "original_max_position_embeddings": 32768,
                "factor": 4.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "rope_theta": 1000000.0,
                "attention_factor": None,
            },
        }
    _write_json(root / "runtime" / "defaults.json", defaults)
    tpl = (
        "{% for m in messages %}{% if m.role == 'system' %}SYS:{{ m.content }}{% endif %}"
        "{% if enable_thinking %}<think>{% endif %}{{ m.content }}{% endfor %}"
        if thinking else
        "{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    _write_json(root / "modules" / "tokenizer" / "tokenizer_config.json", {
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
        "added_tokens_decoder": {},
    })
    return root


def _make_image(root: Path, *, guidance_mode: str, has_vae_encoder: bool) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    comps = {"dit": {}, "vae_decoder": {}}
    if has_vae_encoder:
        comps["vae_encoder"] = {}
    _write_json(root / "manifest.json", {"family": "image", "model_name": "org/synth-img", "components": comps})
    _write_json(root / "topology.json", {
        "flow": {"type": "iterative_process", "loop": {"components": ["dit"]}, "vae_encoder": "vae_encoder" if has_vae_encoder else None},
        "components": comps,
    })
    _write_json(root / "components" / "dit" / "profile.json", {
        "config": {"guidance_mode": guidance_mode, "cfg_formula": "uncond_plus_scale_diff"},
    })
    defaults = {
        "width": 1024, "height": 1024, "steps": 20, "guidance_scale": 5.0,
        "boundary_ratio": None,
        "schedulers": {"euler": {}, "dpmpp": {}},
        "styles": ["cinematic", "anime"],
    }
    if has_vae_encoder:
        defaults["strength"] = 0.7
    _write_json(root / "runtime" / "defaults.json", defaults)
    return root


def _make_video(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    comps = {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}
    _write_json(root / "manifest.json", {"family": "video", "model_name": "org/synth-vid", "components": comps})
    _write_json(root / "topology.json", {
        "flow": {"type": "iterative_process", "loop": {"components": ["dit"]}, "vae_encoder": "vae_encoder"},
        "components": comps,
    })
    _write_json(root / "components" / "dit" / "profile.json", {
        "config": {
            "guidance_mode": "cfg",
            "cfg_formula": "uncond_plus_scale_diff",
            "vace_control_conditioning": {
                "condition_component": "dit",
                "z_dim": 16,
                "mask_channels": 64,
                "items_per_pass": 1,
            },
            "vace_layers": [0, 2, 4],
        },
    })
    _write_json(root / "runtime" / "defaults.json", {
        "width": 832, "height": 480, "num_frames": 33, "fps": 16, "steps": 25,
        "guidance_scale": 6.0, "boundary_ratio": None,
    })
    return root


def _make_tts(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "manifest.json", {"family": "tts", "model_name": "org/synth-tts", "components": {"acoustic": {}}})
    _write_json(root / "topology.json", {
        "flow": {
            "type": "forward_pass",
            "text_front_end": {
                "brick": "misaki",
                "versions": {"misaki": "0.9.4", "espeak_ng": "1.51"},
                "languages": ["a", "b"],
                "tagger": "spacy",
                "split_pattern": "\\n+",
                "max_phonemes": 510,
                "cut_marks": [".", "!", "?"],
                "cut_closers": ["\"", ")"],
                "chunk_chars": 400,
            },
        },
        "components": {"acoustic": {}},
    })
    _write_json(root / "runtime" / "defaults.json", {
        "voice": "af_heart", "voices": ["af_heart", "bf_emma"],
        "word_timestamps": {"method": "predicted_durations", "lead_frames": 1, "samples_per_frame": 600, "languages": ["a"]},
    })
    return root


def _make_stt(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "manifest.json", {"family": "stt", "model_name": "org/synth-stt", "components": {"encoder": {}, "decoder": {}}})
    _write_json(root / "topology.json", {
        "flow": {"type": "encoder_decoder", "generation": {"component": "decoder"}},
        "components": {"encoder": {}, "decoder": {}},
    })
    _write_json(root / "runtime" / "defaults.json", {"language_tokens": {"en": 1, "fr": 2}})
    def _tok_entry(content: str) -> dict:
        return {"content": content, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
    _write_json(root / "modules" / "tokenizer" / "tokenizer_config.json", {
        "added_tokens_decoder": {"1": _tok_entry("<|en|>"), "2": _tok_entry("<|fr|>"), "3": _tok_entry("<|translate|>")},
    })
    return root


def _make_upscaler(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "manifest.json", {"family": "upscaler", "model_name": "org/synth-up", "components": {"net": {}}})
    _write_json(root / "topology.json", {"flow": {"type": "forward_pass"}, "components": {"net": {}}})
    _write_json(root / "runtime" / "defaults.json", {"outscale": 4.0})
    return root


def test_option_specs_bijection_with_flags(tmp_path):
    assert list(ro.OPTION_SPECS.keys()) == list(ro.FLAGS.keys())
    for opt, spec in ro.OPTION_SPECS.items():
        assert spec.kind in VALID_KINDS, f"{opt} has invalid kind {spec.kind}"
        assert spec.requirement.strip(), f"{opt} has empty requirement"

    caps = describe_container_capabilities(_make_llm(tmp_path / "llm", thinking=True, yarn=True))
    req_opts = caps["request_options"]
    assert list(req_opts.keys()) == list(ro.FLAGS.keys())
    for api_field, canonical in ro.SERVED.items():
        assert req_opts[canonical]["api_field"] == api_field
    for opt, entry in req_opts.items():
        assert entry["cli_flag"] == ro.FLAGS[opt]
        assert entry["kind"] in VALID_KINDS
        assert isinstance(entry["supported"], bool)
        if entry["supported"]:
            assert entry["reason"] is None
        else:
            assert isinstance(entry["reason"], str) and entry["reason"]
            assert entry["modes"] == []
            assert entry["default"] is None
            assert entry["choices"] is None


def test_llm_thinking_and_yarn_parity_with_settle(tmp_path):
    c_yes = _make_llm(tmp_path / "llm_yes", thinking=True, yarn=True)
    caps_yes = describe_container_capabilities(c_yes)
    assert caps_yes["request_options"]["thinking"]["supported"] is True
    assert caps_yes["request_options"]["thinking"]["default"] is True
    assert caps_yes["request_options"]["thinking"]["api_field"] == "enable_thinking"
    assert caps_yes["request_options"]["rope_factor"]["supported"] is True
    assert caps_yes["request_options"]["negative_prompt"]["supported"] is False
    assert caps_yes["serve_options"]["decode_session"]["supported"] is True
    assert caps_yes["serve_options"]["rope_scaling"]["supported"] is True

    m_yes = ro.installed_model(c_yes, json.loads((c_yes / "manifest.json").read_text()))
    settled_yes = ro.settle(m_yes, {"prompt": "hi", "thinking": True, "rope_factor": 2.0, "negative_prompt": "blur"})
    assert "thinking" not in settled_yes.unread
    assert "rope_factor" not in settled_yes.unread
    assert "negative_prompt" in settled_yes.unread

    c_no = _make_llm(tmp_path / "llm_no", thinking=False, yarn=False)
    caps_no = describe_container_capabilities(c_no)
    assert caps_no["request_options"]["thinking"]["supported"] is False
    assert caps_no["request_options"]["thinking"]["reason"]
    assert caps_no["request_options"]["rope_factor"]["supported"] is False
    assert caps_no["serve_options"]["decode_session"]["supported"] is True
    assert caps_no["serve_options"]["rope_scaling"]["supported"] is False

    m_no = ro.installed_model(c_no, json.loads((c_no / "manifest.json").read_text()))
    settled_no = ro.settle(m_no, {"prompt": "hi", "thinking": True, "rope_factor": 2.0})
    assert "thinking" in settled_no.unread
    assert "rope_factor" in settled_no.unread


def test_image_cfg_vs_embedded_parity_with_settle(tmp_path):
    c_cfg = _make_image(tmp_path / "img_cfg", guidance_mode="cfg", has_vae_encoder=True)
    caps_cfg = describe_container_capabilities(c_cfg)
    assert caps_cfg["request_options"]["negative_prompt"]["supported"] is True
    assert caps_cfg["request_options"]["strength"]["supported"] is True
    assert caps_cfg["request_options"]["strength"]["default"] == 0.7
    assert caps_cfg["request_options"]["cfg"]["default"] == 5.0
    assert caps_cfg["request_options"]["scheduler"]["choices"] == ["dpmpp", "euler"]
    assert caps_cfg["request_options"]["style"]["choices"] == ["cinematic", "anime"]
    assert caps_cfg["serve_options"]["decode_session"]["supported"] is False
    assert caps_cfg["serve_options"]["decode_session"]["reason"]

    m_cfg = ro.installed_model(c_cfg, json.loads((c_cfg / "manifest.json").read_text()))
    s_cfg = ro.settle(m_cfg, {"prompt": "cat", "negative_prompt": "dog", "scheduler": "euler"})
    assert "negative_prompt" not in s_cfg.unread and "scheduler" not in s_cfg.unread

    c_emb = _make_image(tmp_path / "img_emb", guidance_mode="embedded", has_vae_encoder=False)
    caps_emb = describe_container_capabilities(c_emb)
    assert caps_emb["request_options"]["negative_prompt"]["supported"] is False
    assert caps_emb["request_options"]["negative_prompt"]["reason"]
    assert caps_emb["request_options"]["strength"]["supported"] is False

    m_emb = ro.installed_model(c_emb, json.loads((c_emb / "manifest.json").read_text()))
    s_emb = ro.settle(m_emb, {"prompt": "cat", "negative_prompt": "dog", "strength": 0.5})
    assert "negative_prompt" in s_emb.unread and "strength" in s_emb.unread


def test_video_tts_stt_upscaler_parity_with_settle(tmp_path):
    c_vid = _make_video(tmp_path / "vid")
    caps_vid = describe_container_capabilities(c_vid)
    assert caps_vid["request_options"]["control_scale"]["supported"] is True
    assert caps_vid["request_options"]["reference_image"]["supported"] is True
    assert caps_vid["request_options"]["num_frames"]["default"] == 33
    assert caps_vid["serve_options"]["decode_session"]["supported"] is False
    m_vid = ro.installed_model(c_vid, json.loads((c_vid / "manifest.json").read_text()))
    s_vid = ro.settle(m_vid, {"prompt": "clouds", "control_scale": 1.0, "thinking": True})
    assert "control_scale" not in s_vid.unread and "thinking" in s_vid.unread

    c_tts = _make_tts(tmp_path / "tts")
    caps_tts = describe_container_capabilities(c_tts)
    assert caps_tts["request_options"]["speaker"]["supported"] is True
    assert caps_tts["request_options"]["speaker"]["choices"] == ["af_heart", "bf_emma"]
    assert caps_tts["request_options"]["speaker"]["default"] == "af_heart"
    assert caps_tts["request_options"]["phonemes"]["supported"] is True
    assert caps_tts["request_options"]["language"]["choices"] == ["a", "b"]
    assert caps_tts["serve_options"]["decode_session"]["supported"] is False
    m_tts = ro.installed_model(c_tts, json.loads((c_tts / "manifest.json").read_text()))
    s_tts = ro.settle(m_tts, {"prompt": "hello", "speaker": "af_heart", "phonemes": True, "negative_prompt": "noise"})
    assert "speaker" not in s_tts.unread and "phonemes" not in s_tts.unread and "negative_prompt" in s_tts.unread

    c_stt = _make_stt(tmp_path / "stt")
    caps_stt = describe_container_capabilities(c_stt)
    assert caps_stt["request_options"]["language"]["supported"] is True
    assert caps_stt["request_options"]["language"]["choices"] == ["en", "fr"]
    assert caps_stt["request_options"]["task"]["supported"] is True
    assert caps_stt["request_options"]["task"]["choices"] == ["transcribe", "translate"]
    assert caps_stt["request_options"]["beam_size"]["supported"] is True
    assert caps_stt["request_options"]["decoding_strategy"]["supported"] is False
    assert caps_stt["serve_options"]["decode_session"]["supported"] is True
    m_stt = ro.installed_model(c_stt, json.loads((c_stt / "manifest.json").read_text()))
    s_stt = ro.settle(m_stt, {"audio": "a.wav", "language": "en", "task": "translate", "decoding_strategy": "greedy"})
    assert "language" not in s_stt.unread and "task" not in s_stt.unread and "decoding_strategy" in s_stt.unread

    c_up = _make_upscaler(tmp_path / "up")
    caps_up = describe_container_capabilities(c_up)
    assert caps_up["request_options"]["outscale"]["supported"] is True
    assert caps_up["request_options"]["outscale"]["default"] == 4.0
    assert caps_up["request_options"]["ext"]["choices"] == ["auto", "png", "jpg"]
    assert caps_up["request_options"]["alpha_upsampler"]["choices"] == ["realesrgan", "bicubic"]
    assert caps_up["serve_options"]["decode_session"]["supported"] is False
    m_up = ro.installed_model(c_up, json.loads((c_up / "manifest.json").read_text()))
    s_up = ro.settle(m_up, {"input_image": "a.png", "outscale": 4.0, "prompt": "ignore"})
    assert "outscale" not in s_up.unread and "prompt" in s_up.unread


def test_http_capabilities_route_exposes_request_and_serve_options(tmp_path):
    door, _, _ = _fake_door(tmp_path, family="llm")
    rec = routes.capabilities(door)
    assert "request_options" in rec and len(rec["request_options"]) == len(ro.FLAGS)
    assert "serve_options" in rec and "decode_session" in rec["serve_options"]
    assert rec["capabilities"]["request_options"] == rec["request_options"]
    assert rec["capabilities"]["serve_options"] == rec["serve_options"]


def test_flags_reference_zero_drift_and_machine_free():
    spec = importlib.util.spec_from_file_location("flags_reference", REPO / "tools" / "flags_reference.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    committed = tool.DOC.read_text(encoding="utf-8")
    rendered = tool.render()
    assert committed == rendered, f"docs/reference/flags.md drifted: run `{tool.REGENERATE}`"

    poisoned = dict(os.environ, NEUROBRIX_REGISTRY="http://registry.machine.invalid:3000", NBX_HOME="/tmp/invalid")
    assert tool.render(poisoned) == rendered
    assert "machine.invalid" not in rendered

    for opt, cli_flag in ro.FLAGS.items():
        assert f"`{opt}`" in rendered, f"option {opt} missing from docs/reference/flags.md"
        assert f"`{cli_flag}`" in rendered, f"flag {cli_flag} missing from docs/reference/flags.md"

    for doc_rel in ("docs/reference/flags.md", "docs/guide/embedding.md", "README.md", "tools/flags_reference.py"):
        content = (REPO / doc_rel).read_text(encoding="utf-8")
        assert "\u2014" not in content, f"forbidden U+2014 found in {doc_rel}"
