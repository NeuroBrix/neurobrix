"""Device-free, zero-Torch unit tests for HTTP capability discovery and route parity."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.serving.openai_api import errors, routes
from tests.unit.tokenizer_facts import config as contract_config


def _diffusion(components, guidance_mode):
    """A diffusion topology as the contract writes it: its denoiser `dit` named in flow.loop.components, its
    guidance in components/dit/profile.json config.guidance_mode (contract 2.2, written by `_profiles`)."""
    return {"flow": {"type": "iterative_process", "loop": {"components": ["dit"]}},
            "components": {c: {} for c in components}, "_guidance_mode": guidance_mode}


def _profiles(root, topology):
    """Write each loop denoiser's profile.json with the guidance mode `_diffusion` carries; returns the topology
    the container holds (without the test's own key)."""
    topology = dict(topology or {})
    mode = topology.pop("_guidance_mode", None)
    for comp in ((topology.get("flow") or {}).get("loop") or {}).get("components") or []:
        d = root / "components" / comp
        d.mkdir(parents=True, exist_ok=True)
        (d / "profile.json").write_text(json.dumps({"config": {"guidance_mode": mode, "cfg_formula": "uncond_plus_scale_diff"}}), encoding="utf-8")
    return topology


def _fake_door(tmp_path, *, family, manifest=None, topology=None, defaults=None,
               chat_template="", added_tokens=None, out_bytes=b"FAKE"):
    root = tmp_path / f"pkg_{family}"
    root.mkdir(parents=True, exist_ok=True)
    topology = _profiles(root, {"flow": {"type": "autoregressive_generation", **(topology.get("flow") or {})}, **{k: v for k, v in topology.items() if k != "flow"}} if isinstance(topology, dict) else {"flow": {"type": "autoregressive_generation"}})
    man = dict(manifest or {"family": family, "model_name": f"demo-{family}"})
    (root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps(topology or {}), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults or {}), encoding="utf-8")
    if chat_template or added_tokens:
        td = root / "modules" / "tokenizer"
        td.mkdir(parents=True, exist_ok=True)
        (td / "tokenizer_config.json").write_text(json.dumps(contract_config()), encoding="utf-8")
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
    assert routes._parse_chat_template_kwargs({"enable_thinking": True}, tpl_plain) == {}
    with pytest.raises(errors.ApiError) as exc2:
        routes._parse_chat_template_kwargs(
            {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}}, tpl_think
        )
    assert exc2.value.status == 400


def test_images_generations_img2img_upscaler_and_refusals(tmp_path, monkeypatch):
    b64_png = "data:image/png;base64," + base64.b64encode(b"PNGDATA").decode("ascii")
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))

    # Image without vae_encoder reads neither the image nor its strength
    door_no, h_no, calls_no = _fake_door(
        tmp_path / "no",
        family="image",
        topology=_diffusion(("dit", "vae_decoder"), "cfg"),
    )
    routes.images_generations(door_no, h_no, {"model": "demo-image", "prompt": "cat", "input_image": b64_png, "strength": 0.5})
    assert set(calls_no[-1][1]) == {"prompt", "output_path"}

    # Image with vae_encoder accepts img2img + negative_prompt + strength
    door_yes, h_yes, calls = _fake_door(
        tmp_path / "yes",
        family="image",
        topology=_diffusion(("dit", "vae_encoder", "vae_decoder"), "cfg"),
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

    topology = _diffusion(("dit", "vae_encoder", "vae_decoder"), "cfg")
    topology["flow"]["v2v"] = True
    door_v, h_v, calls = _fake_door(tmp_path / "vid", family="video", topology=topology)
    # t2v succeeds and forwards num_frames + fps
    resp = routes.videos_generations(
        door_v, h_v,
        {"model": "demo-video", "prompt": "waves", "num_frames": 17, "fps": 16},
    )
    assert resp["data"][0]["mime_type"] == "video/mp4"
    assert calls[-1][1]["mode"] == "t2v"
    assert calls[-1][1]["num_frames"] == 17
    assert calls[-1][1]["fps"] == 16

    # a video is written to a file of its kind for the engine, and leaves with the request
    routes.videos_generations(door_v, h_v, {"model": "demo-video", "prompt": "waves", "input_video": b64_vid, "strength": 0.7})
    asked = calls[-1][1]
    assert (asked["mode"], asked["strength"], Path(asked["video_path"]).name) == ("v2v", 0.7, "input_video.mp4")
    assert not Path(asked["video_path"]).exists()

    # A model that reads no video ignores it
    door_no, h_no, calls_no = _fake_door(
        tmp_path / "vid_no",
        family="video",
        topology=_diffusion(("dit", "vae_decoder"), "cfg"),
    )
    routes.videos_generations(door_no, h_no, {"model": "demo-video", "prompt": "waves", "input_video": b64_vid})
    assert set(calls_no[-1][1]) == {"prompt", "mode", "output_path"}


def test_speech_reference_audio_and_stt_translations_refusals(tmp_path, monkeypatch):
    b64_wav = "data:audio/wav;base64," + base64.b64encode(b"RIFFWAVE").decode("ascii")
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))

    # Preset-only TTS ignores reference_audio
    door_tts, h_tts, calls_tts = _fake_door(tmp_path / "tts", family="tts", defaults={"voices": ["tara", "leo"], "voice": "tara"})
    routes.audio_speech(door_tts, h_tts, {"model": "demo-tts", "input": "hello", "reference_audio": b64_wav})
    assert set(calls_tts[-1][1]) == {"prompt", "output_path"}

    # STT without <|translate|> refuses /v1/audio/translations 400
    door_stt, h_stt, _ = _fake_door(tmp_path / "stt", family="stt")
    with pytest.raises(errors.ApiError) as exc2:
        routes.audio_transcriptions(door_stt, h_stt, {"model": "demo-stt", "file": ("a.wav", b"RIFF")}, default_task="translate", endpoint="/v1/audio/translations")
    assert exc2.value.status == 400

    # STT with <|translate|> succeeds on /v1/audio/translations
    door_tr, h_tr, calls_tr = _fake_door(
        tmp_path / "stt_tr",
        family="stt",
        topology={"flow": {"type": "encoder_decoder"}},
        added_tokens={"<|en|>": 50259, "<|fr|>": 50265, "<|transcribe|>": 50359, "<|translate|>": 50358},
    )
    res = routes.audio_transcriptions(door_tr, h_tr, {"model": "demo-stt", "file": ("a.wav", b"RIFF")}, default_task="translate", endpoint="/v1/audio/translations")
    assert res == {"text": "ok"}
    assert calls_tr[-1][1]["task"] == "translate"


def test_real_inference_engine_request_inputs_and_cached_capabilities(tmp_path):
    from neurobrix.serving.engine import InferenceEngine, _ReadKeys

    # 3427-10: real InferenceEngine._request_inputs accepts every HTTP-mapped key and maps to real flow globals
    def _real(name, family, **kw):
        door, _, _ = _fake_door(tmp_path / name, family=family, **kw)
        eng = InferenceEngine.__new__(InferenceEngine)
        eng._family, eng._pkg = family, door.daemon._engine.package
        eng._container = SimpleNamespace(_cache_path=eng._pkg.cache_path, cache_path=eng._pkg.cache_path)
        return eng

    inp, _ = _real("img", "image", topology=_diffusion(("dit", "vae_encoder"), "cfg"))._request_inputs(
        "sunset",
        _ReadKeys({"steps": 4, "cfg": 7.0, "negative_prompt": "blur", "strength": 0.6, "mode": "img2img"}),
    )
    assert inp["global.negative_prompt"] == "blur"
    assert inp["global.strength"] == 0.6
    assert inp["global.num_inference_steps"] == 4
    assert inp["global.guidance_scale"] == 7.0

    eng_vid = _real("vid", "video", topology=_diffusion(("dit",), "cfg"))
    inp_v, _ = eng_vid._request_inputs("waves", _ReadKeys({"num_frames": 17, "fps": 16, "mode": "t2v"}))
    assert inp_v["global.num_frames"] == 17
    assert inp_v["global.fps"] == 16

    eng_stt = _real("stt", "stt", topology={"flow": {"type": "encoder_decoder"}},
                    defaults={"language_tokens": {"fr": 1}, "task_tokens": {"translate": 2}})
    inp_s, _ = eng_stt._request_inputs("", _ReadKeys({"language": "fr", "task": "translate"}))
    assert inp_s["global.language"] == "fr"
    assert inp_s["global.task"] == "translate"

    eng_tts = _real("tts", "tts", topology={"flow": {"speech": {"components": {"speaker_encoder": "ve", "speech_tokenizer": "tok"}}, "type": "tts_llm"}, "components": {"ve": {}, "tok": {}}}, defaults={"voices": ["af_bella"]})
    inp_t, _ = eng_tts._request_inputs("hi", _ReadKeys({"speaker": "af_bella", "reference_audio": "/tmp/r.wav"}))
    assert inp_t["global.speaker"] == "af_bella"
    assert inp_t["global.reference_audio"] == "/tmp/r.wav"

    # Unwired keys (chat_template_kwargs, reference_audio_path) MUST be refused by _request_inputs (video_path is now wired)
    for dead_key in ("chat_template_kwargs", "reference_audio_path"):
        with pytest.raises(ValueError, match="not read"):
            eng_vid._request_inputs("waves", _ReadKeys({dead_key: "x"}))

    # 3427-13: InferenceEngine.capabilities() caches once when loaded and clears on unload
    cdir = tmp_path / "cached_cap"
    cdir.mkdir()
    (cdir / "manifest.json").write_text(json.dumps({"family": "llm", "components": {}}))
    (cdir / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive"}}))
    (cdir / "runtime").mkdir()
    (cdir / "runtime" / "defaults.json").write_text(json.dumps({}))
    eng_cap = InferenceEngine.__new__(InferenceEngine)
    eng_cap._is_loaded = True
    eng_cap._capabilities = None
    eng_cap._tokenizer = None
    eng_cap._pkg = SimpleNamespace(
        cache_path=cdir,
        manifest={"family": "llm", "components": {}},
        topology={"flow": {"type": "autoregressive"}},
        defaults={},
        modules={},
    )
    c1 = eng_cap.capabilities()
    c2 = eng_cap.capabilities()
    assert c1 is c2
    assert c1["family"] == "llm"


def test_audio_llm_no_stt_tasks_no_thinking_and_video_non_cfg_negative_prompt_ignored(tmp_path, monkeypatch):
    from neurobrix.core.runtime.capabilities import describe_container_capabilities
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))

    # 449-2a & 449-2b: audio_llm never advertises stt.tasks or thinking, and does not serve /v1/audio/translations
    c_al = tmp_path / "audio_llm_c"
    c_al.mkdir()
    (c_al / "manifest.json").write_text(json.dumps({"family": "audio_llm", "components": {"audio_encoder": {}, "lm": {}}}))
    (c_al / "topology.json").write_text(json.dumps({"flow": {"type": "audio_llm"}}))
    (c_al / "runtime").mkdir()
    (c_al / "runtime" / "defaults.json").write_text(json.dumps({"language_tokens": {"en": 1}}))
    caps_al = describe_container_capabilities(
        c_al, chat_template_text="{% if enable_thinking %}<think>{% endif %}{{ messages }}",
    )
    assert caps_al["controls"]["stt"]["tasks"] == []
    assert caps_al["controls"]["thinking"]["supported"] is False

    door_al, h_al, _ = _fake_door(tmp_path / "al_door", family="audio_llm", topology={"flow": {"type": "audio_llm"}})
    with pytest.raises(errors.ApiError) as exc_t:
        routes.audio_transcriptions(
            door_al, h_al, {"model": "demo-audio_llm", "file": ("a.wav", b"RIFF"), "prompt": "transcribe"},
            default_task="translate", endpoint="/v1/audio/translations",
        )
    assert exc_t.value.status == 400

    # 449-3: non-CFG video reports negative_prompt=False and videos_generations ignores negative_prompt
    c_v = tmp_path / "vid_nocfg"
    c_v.mkdir()
    (c_v / "manifest.json").write_text(json.dumps({"family": "video", "components": {"dit": {}, "vae_decoder": {}}}))
    (c_v / "topology.json").write_text(json.dumps(_profiles(c_v, _diffusion(("dit", "vae_decoder"), "none"))))
    (c_v / "runtime").mkdir()
    (c_v / "runtime" / "defaults.json").write_text(json.dumps({"guidance_scale": 1.0}))
    caps_v = describe_container_capabilities(c_v)
    assert caps_v["controls"]["negative_prompt"] is False

    door_vn, h_vn, calls_vn = _fake_door(
        tmp_path / "vn_door", family="video",
        topology=_diffusion(("dit", "vae_decoder"), "none"),
        defaults={"guidance_scale": 1.0},
    )
    routes.videos_generations(door_vn, h_vn, {"model": "demo-video", "prompt": "waves", "negative_prompt": "blur"})
    assert "negative_prompt" not in calls_vn[-1][1]

    with pytest.raises(errors.ApiError) as exc_type:
        routes.videos_generations(door_vn, h_vn, {"model": "demo-video", "prompt": "waves", "negative_prompt": 123})
    assert exc_type.value.status == 400
