"""Device-free, zero-Torch unit tests for HTTP capability discovery and route parity."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.serving.openai_api import errors, routes


def _fake_door(tmp_path, *, family, manifest=None, topology=None, defaults=None,
               chat_template="", added_tokens=None, out_bytes=b"FAKE"):
    root = tmp_path / f"pkg_{family}"
    root.mkdir(parents=True, exist_ok=True)
    man = dict(manifest or {"family": family, "model_name": f"demo-{family}"})
    (root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps(topology or {}), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults or {}), encoding="utf-8")
    if chat_template or added_tokens:
        td = root / "modules" / "tokenizer"
        td.mkdir(parents=True, exist_ok=True)
        if chat_template:
            (td / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
        if added_tokens:
            (td / "added_tokens.json").write_text(json.dumps(added_tokens), encoding="utf-8")

    pkg = SimpleNamespace(cache_path=root, path=root, manifest=man, topology=topology or {}, defaults=defaults or {}, modules={})
    calls = []

    def _call_engine(method, params):
        calls.append((method, dict(params)))
        if "output_path" in params:
            Path(params["output_path"]).write_bytes(out_bytes)
            return {"output_path": params["output_path"]}
        return {"text": "ok", "transcription": "ok"}

    engine = SimpleNamespace(
        family=family,
        package=pkg,
        _warm_serving=True,
        _tokenizer=None,
        chat_template_text=lambda: chat_template,
        holds_decode_session=lambda: False,
    )
    op = SimpleNamespace(op_id="op1", stop_event=SimpleNamespace(set=lambda: None))
    daemon = SimpleNamespace(
        _engine=engine,
        served_name=lambda: man["model_name"],
        served_package=lambda: pkg,
        _call_engine=_call_engine,
        admit=lambda *a, **kw: op,
        run_op=lambda o, fn, **kw: fn(),
        finish_op=lambda *a, **kw: None,
    )
    door = SimpleNamespace(daemon=daemon, started=12345, spool_root=tmp_path / "spool")
    handler = SimpleNamespace(op_id="op1", note=None, served_by_plan=False, accept_slow=True)
    return door, handler, calls


def test_get_capabilities_and_model_record(tmp_path):
    door, _, _ = _fake_door(
        tmp_path,
        family="llm",
        chat_template="{% if enable_thinking %}<think>{% endif %}{{ messages }}",
    )
    cap_resp = routes.capabilities(door)
    assert cap_resp["object"] == "neurobrix.capabilities"
    assert cap_resp["family"] == "llm"
    assert cap_resp["capabilities"]["controls"]["thinking"]["supported"] is True

    mr = routes.model_record(door)
    assert mr["neurobrix"]["capabilities"]["controls"]["thinking"]["supported"] is True


def test_enable_thinking_merge_and_refusals():
    tpl_think = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"
    tpl_plain = "{{ messages }}"
    assert routes._parse_chat_template_kwargs({"enable_thinking": True}, tpl_think) == {"enable_thinking": True}
    with pytest.raises(errors.ApiError) as exc:
        routes._parse_chat_template_kwargs({"enable_thinking": True}, tpl_plain)
    assert exc.value.status == 400
    with pytest.raises(errors.ApiError) as exc2:
        routes._parse_chat_template_kwargs(
            {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}}, tpl_think
        )
    assert exc2.value.status == 400


def test_images_generations_img2img_upscaler_and_refusals(tmp_path, monkeypatch):
    b64_png = "data:image/png;base64," + base64.b64encode(b"PNGDATA").decode("ascii")
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))

    # Image without vae_encoder refuses img2img and strength
    door_no, h_no, _ = _fake_door(
        tmp_path / "no",
        family="image",
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_decoder": {}}},
    )
    with pytest.raises(errors.ApiError) as exc:
        routes.images_generations(door_no, h_no, {"model": "demo-image", "prompt": "cat", "input_image": b64_png})
    assert exc.value.status == 400
    with pytest.raises(errors.ApiError) as exc2:
        routes.images_generations(door_no, h_no, {"model": "demo-image", "prompt": "cat", "strength": 0.5})
    assert exc2.value.status == 400

    # Image with vae_encoder accepts img2img + negative_prompt + strength
    door_yes, h_yes, calls = _fake_door(
        tmp_path / "yes",
        family="image",
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
    )
    out = routes.images_generations(
        door_yes, h_yes,
        {"model": "demo-image", "prompt": "cat", "negative_prompt": "blur", "input_image": b64_png, "strength": 0.6},
    )
    assert out["data"][0]["b64_json"] == base64.b64encode(b"FAKE").decode("ascii")
    assert calls[-1][1]["negative_prompt"] == "blur"
    assert calls[-1][1]["strength"] == 0.6
    assert "image_path" in calls[-1][1]

    # Upscaler over /v1/images/generations
    door_up, h_up, calls_up = _fake_door(tmp_path / "up", family="upscaler")
    out_up = routes.images_generations(door_up, h_up, {"model": "demo-upscaler", "input_image": b64_png})
    assert len(out_up["data"]) == 1
    assert "image_path" in calls_up[-1][1]


def test_videos_generations_t2v_i2v_v2v_and_refusal(tmp_path, monkeypatch):
    b64_vid = "data:video/mp4;base64," + base64.b64encode(b"MP4DATA").decode("ascii")
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))

    door_v, h_v, calls = _fake_door(
        tmp_path / "vid",
        family="video",
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_encoder": {}, "vae_decoder": {}}},
    )
    resp = routes.videos_generations(
        door_v, h_v,
        {"model": "demo-video", "prompt": "waves", "input_video": b64_vid, "strength": 0.7, "num_frames": 17, "fps": 16},
    )
    assert resp["data"][0]["mime_type"] == "video/mp4"
    assert calls[-1][1]["mode"] == "v2v"
    assert calls[-1][1]["strength"] == 0.7
    assert calls[-1][1]["fps"] == 16

    # Without vae_encoder, v2v is refused 400
    door_no, h_no, _ = _fake_door(
        tmp_path / "vid_no",
        family="video",
        topology={"flow": {"type": "iterative_process"}, "components": {"dit": {}, "vae_decoder": {}}},
    )
    with pytest.raises(errors.ApiError) as exc:
        routes.videos_generations(door_no, h_no, {"model": "demo-video", "prompt": "waves", "input_video": b64_vid})
    assert exc.value.status == 400


def test_speech_reference_audio_and_stt_translations_refusals(tmp_path, monkeypatch):
    b64_wav = "data:audio/wav;base64," + base64.b64encode(b"RIFFWAVE").decode("ascii")
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))

    # Preset-only TTS refuses reference_audio 400
    door_tts, h_tts, _ = _fake_door(tmp_path / "tts", family="tts", defaults={"voices": ["tara", "leo"], "voice": "tara"})
    with pytest.raises(errors.ApiError) as exc:
        routes.audio_speech(door_tts, h_tts, {"model": "demo-tts", "input": "hello", "reference_audio": b64_wav})
    assert exc.value.status == 400

    # STT without <|translate|> refuses /v1/audio/translations 400
    door_stt, h_stt, _ = _fake_door(tmp_path / "stt", family="stt")
    with pytest.raises(errors.ApiError) as exc2:
        routes.audio_translations(door_stt, h_stt, {"model": "demo-stt", "file": ("a.wav", b"RIFF")})
    assert exc2.value.status == 400

    # STT with <|translate|> succeeds on /v1/audio/translations
    door_tr, h_tr, calls_tr = _fake_door(
        tmp_path / "stt_tr",
        family="stt",
        added_tokens={"<|en|>": 50259, "<|fr|>": 50265, "<|transcribe|>": 50359, "<|translate|>": 50358},
    )
    res = routes.audio_translations(door_tr, h_tr, {"model": "demo-stt", "file": ("a.wav", b"RIFF")})
    assert res == {"text": "ok"}
    assert calls_tr[-1][1]["task"] == "translate"
