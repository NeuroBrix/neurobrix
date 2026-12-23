"""Device-free, zero-Torch unit tests for core/runtime/capabilities.py."""
from pathlib import Path
import json
import sys

from neurobrix.core.runtime.capabilities import describe_container_capabilities
from tests.unit.tokenizer_facts import config as contract_config


def _write_container(root, *, manifest, topology=None, defaults=None, chat_template=None, added_tokens=None,
                     guidance_mode=None):
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if guidance_mode is not None:
        # the diffusion loop's denoiser and its contract 2.2 config.guidance_mode
        topology = {**topology, "flow": {**topology["flow"], "loop": {"components": ["dit"]}}}
        (root / "components" / "dit").mkdir(parents=True, exist_ok=True)
        (root / "components" / "dit" / "profile.json").write_text(
            json.dumps({"config": {"guidance_mode": guidance_mode}}), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive_generation", **(topology.get("flow") or {})}, **{k: v for k, v in topology.items() if k != "flow"}} if isinstance(topology, dict) else {"flow": {"type": "autoregressive_generation"}}), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults or {}), encoding="utf-8")
    if chat_template is not None or added_tokens is not None:
        tok_dir = root / "modules" / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        (tok_dir / "tokenizer_config.json").write_text(json.dumps(contract_config()), encoding="utf-8")
        if chat_template is not None:
            (tok_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
        if added_tokens is not None:
            (tok_dir / "added_tokens.json").write_text(json.dumps(added_tokens), encoding="utf-8")


def test_zero_torch_and_zero_nbxtensor_imported():
    import os
    import subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    code = (
        "import sys; "
        "import neurobrix.core.runtime.capabilities; "
        "import neurobrix.serving.openai_api.media_params; "
        "import neurobrix.serving.openai_api.routes; "
        "import neurobrix.serving.openai_api.door; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "assert 'nbxtensor' not in sys.modules, 'nbxtensor imported'"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_llm_with_and_without_enable_thinking(tmp_path):
    c_think = tmp_path / "llm_think"
    c_think.mkdir()
    _write_container(
        c_think,
        manifest={"family": "llm", "model_name": "m1"},
        defaults={"temperature": 0.6, "max_tokens": 2048, "enable_thinking": True},
        chat_template="{% if enable_thinking %}<think>{% endif %}{{ messages }}",
    )
    caps = describe_container_capabilities(c_think)
    assert caps["family"] == "llm"
    assert caps["controls"]["thinking"] == {"supported": True, "default": True}
    assert caps["controls"]["negative_prompt"] is False
    assert caps["defaults"]["temperature"] == 0.6

    c_plain = tmp_path / "llm_plain"
    c_plain.mkdir()
    _write_container(
        c_plain,
        manifest={"family": "llm", "model_name": "m2"},
        chat_template="{{ messages }}",
    )
    caps2 = describe_container_capabilities(c_plain)
    assert caps2["controls"]["thinking"] == {"supported": False, "default": None}


def test_image_with_and_without_vae_encoder(tmp_path):
    c_no = tmp_path / "img_t2i"
    c_no.mkdir()
    _write_container(
        c_no,
        manifest={"family": "image", "components": {"dit": {}, "vae_decoder": {}}},
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_decoder": {}}},
        defaults={"width": 1024, "height": 1024, "steps": 20, "guidance_scale": 5.0},
        guidance_mode="cfg",
    )
    caps_no = describe_container_capabilities(c_no)
    assert "t2i" in caps_no["modes"]["supported"]
    assert "img2img" not in caps_no["modes"]["supported"]
    assert caps_no["controls"]["negative_prompt"] is True
    assert caps_no["controls"]["strength"] == {"supported": False, "default": None}
    assert caps_no["controls"]["resolution"] == {"supported": True, "default_width": 1024, "default_height": 1024}

    c_yes = tmp_path / "img_edit"
    c_yes.mkdir()
    _write_container(
        c_yes,
        manifest={"family": "image", "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
        defaults={"width": 1024, "height": 1024, "strength": 0.65},
        guidance_mode="embedded",
    )
    caps_yes = describe_container_capabilities(c_yes)
    # an embedded guidance runs one pass: no negative branch to feed, whatever the scale
    assert caps_yes["controls"]["negative_prompt"] is False
    assert "img2img" in caps_yes["modes"]["supported"]
    assert caps_yes["inputs"]["image"] is True
    assert caps_yes["controls"]["strength"] == {"supported": True, "default": 0.65}


def test_video_and_upscaler_capabilities(tmp_path):
    c_vid = tmp_path / "vid"
    c_vid.mkdir()
    _write_container(
        c_vid,
        manifest={"family": "video", "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
        defaults={"width": 832, "height": 480, "num_frames": 33, "fps": 16},
        guidance_mode="cfg",
    )
    caps = describe_container_capabilities(c_vid)
    assert "v2v" not in caps["modes"]["supported"]
    assert caps["inputs"]["video"] is False
    assert caps["controls"]["strength"] == {"supported": False, "default": None}
    assert caps["controls"]["video"] == {"supported": True, "default_num_frames": 33, "default_fps": 16}
    assert caps["controls"]["negative_prompt"] is True

    c_v2v = tmp_path / "vid_v2v"
    c_v2v.mkdir()
    _write_container(
        c_v2v,
        manifest={"family": "video", "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
        topology={"flow": {"type": "iterative_process", "v2v": True}, "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
        defaults={"width": 832, "height": 480, "num_frames": 33, "fps": 16, "strength": 0.6},
        guidance_mode="none",
    )
    caps_v2v = describe_container_capabilities(c_v2v)
    assert "v2v" in caps_v2v["modes"]["supported"]
    assert caps_v2v["inputs"]["video"] is True
    assert caps_v2v["controls"]["strength"] == {"supported": True, "default": 0.6}
    assert caps_v2v["controls"]["negative_prompt"] is False   # guidance_mode none: one unguided pass

    c_up = tmp_path / "up"
    c_up.mkdir()
    _write_container(c_up, manifest={"family": "upscaler"})
    caps_up = describe_container_capabilities(c_up)
    assert caps_up["inputs"]["image"] is True
    assert caps_up["inputs"]["required"] == ["image"]


def test_tts_voices_and_reference_audio_cloning(tmp_path):
    c_tpl = tmp_path / "tts_tpl"
    c_tpl.mkdir()
    _write_container(
        c_tpl,
        manifest={"family": "tts"},
        defaults={"voices": ["tara", "leo"], "voice": "tara"},
    )
    caps = describe_container_capabilities(c_tpl)
    assert caps["controls"]["voices"] == {
        "supported": True,
        "default": "tara",
        "items": [{"id": "tara"}, {"id": "leo"}],
        "cloning": False,
    }
    assert caps["inputs"]["reference_audio"] is False

    from neurobrix.core.flow.audio_utils import has_reference_audio_cloning

    # Speaker encoder alone (without speech_tokenizer) MUST NOT claim cloning (3427-5 parity with PR #447)
    c_partial = tmp_path / "tts_partial"
    c_partial.mkdir()
    topo_partial = {
        "components": {"ve": {}, "flow_encoder": {}, "flow_decoder": {}, "vocoder": {}},
        "flow": {"speech": {"components": {"speaker_encoder": "ve", "flow_encoder": "flow_encoder"}}},
    }
    _write_container(c_partial, manifest={"family": "tts", "components": topo_partial["components"]}, topology=topo_partial)
    caps_p = describe_container_capabilities(c_partial)
    assert caps_p["inputs"]["reference_audio"] is False
    assert caps_p["controls"]["voices"]["cloning"] is False
    assert caps_p["controls"]["voices"]["cloning"] == has_reference_audio_cloning(topo_partial, list(topo_partial["components"]))

    # Both speaker_encoder AND speech_tokenizer -> cloning True, matching has_reference_audio_cloning
    c_clone = tmp_path / "tts_clone"
    c_clone.mkdir()
    topo_full = {
        "components": {"ve": {}, "s3_tok": {}, "flow_encoder": {}, "flow_decoder": {}, "vocoder": {}},
        "flow": {"speech": {"components": {"speaker_encoder": "ve", "speech_tokenizer": "s3_tok", "flow_encoder": "flow_encoder"}}},
    }
    _write_container(
        c_clone,
        manifest={"family": "tts", "components": topo_full["components"]},
        topology=topo_full,
        defaults={"voice": {"reference_clip_required": True}},
    )
    caps_c = describe_container_capabilities(c_clone)
    assert caps_c["inputs"]["reference_audio"] is True
    assert caps_c["controls"]["voices"]["cloning"] is True
    assert caps_c["controls"]["voices"]["cloning"] == has_reference_audio_cloning(topo_full, list(topo_full["components"]))
    assert "voice" not in caps_c["defaults"]

    # Parity across dual_ar / ntd / preset-only flows
    for flow_name in ("dual_ar", "next_token_diffusion", "audio"):
        c_f = tmp_path / f"tts_{flow_name}"
        c_f.mkdir()
        topo_f = {"components": {"lm": {}}, "flow": {"type": flow_name}}
        _write_container(c_f, manifest={"family": "tts", "components": {"lm": {}}}, topology=topo_f)
        caps_f = describe_container_capabilities(c_f)
        assert caps_f["controls"]["voices"]["cloning"] == has_reference_audio_cloning(topo_f, ["lm"])


def test_stt_multilingual_with_and_without_translate(tmp_path):
    c_tr = tmp_path / "stt_tr"
    c_tr.mkdir()
    _write_container(
        c_tr,
        manifest={"family": "stt"},
        defaults={"forced_decoder_ids": [[1, 50259], [2, 50359]]},
        added_tokens={"<|en|>": 50259, "<|fr|>": 50265, "<|transcribe|>": 50359, "<|translate|>": 50358},
    )
    caps = describe_container_capabilities(c_tr)
    assert caps["controls"]["stt"] == {
        "supported": True,
        "languages": ["en", "fr"],
        "supports_auto_language": True,
        "tasks": ["transcribe", "translate"],
    }

    c_mono = tmp_path / "stt_mono"
    c_mono.mkdir()
    _write_container(c_mono, manifest={"family": "stt"})
    caps_m = describe_container_capabilities(c_mono)
    assert caps_m["controls"]["stt"] == {
        "supported": True,
        "languages": [],
        "supports_auto_language": False,
        "tasks": ["transcribe"],
    }
