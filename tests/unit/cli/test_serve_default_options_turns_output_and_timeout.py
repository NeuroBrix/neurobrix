"""Card #4141 proofs:
1. `run` uses the serving daemon by default for all models and all inputs; only `--ephemeral`, `NBX_EPHEMERAL=1`,
   `--explain-plan`, `--certified-only` / `NBX_AUTOTUNE_CERTIFIED_ONLY=1`, `--profile-kernels`, `--proof-card`,
   and `NBX_CENSUS=1` stay ephemeral.
2. Every option that previously forced ephemeral (`--input-image`, `--last-image`, `--image-cfg`, `--input-video`,
   `--mask-image`, `--video`, `--fps`, `--num-frames`, `--set`, `--no-resolution-binning`, `--messages`, `--turns`)
   reaches the service with its value and is accepted by `Engine._request_inputs` / `request_plan.request_of`.
3. `--turns` plays through the service (`_DaemonsChat` with `new_chat()` on LLM, `_KeptChat` with images on VLM).
4. Windowless KV container passes `request_decode_bound` as `max_context` to `ensure_serving`.
5. `--output` writes warm single-shot text (all text families) and `--turns`, never on empty answer.
6. `idle_timeout_s` lives in `config/system.yml`, is configurable via `neurobrix config set idle_timeout_s <seconds>`,
   read by `serve` and `run`, overridden per launch by `serve --timeout`, and refuses non-positive / non-int values.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import neurobrix.core.paths as paths
from neurobrix.cli import create_parser
from neurobrix.cli.commands import run as run_mod
from neurobrix.cli.commands import vlm_turns
from neurobrix.cli.commands import serve as serve_mod
from neurobrix.core import settings
from neurobrix.serving import request_plan
from neurobrix.serving.engine import InferenceEngine, _ReadKeys
from neurobrix.serving.server import ServingDaemon


def _base_args(**kw):
    d = dict(
        model="demo-model", prompt="hi", ephemeral=False, explain_plan=False, certified_only=False,
        profile_kernels=None, proof_card=None, max_context=None, input_image=None, last_image=None,
        image_cfg=None, input_video=None, mask_image=None, video=None, fps=None, num_frames=None,
        set=None, no_resolution_binning=False, messages=None, turns=None, output=None, mode=None,
        audio=None, system=None, max_tokens=None, temperature=None, top_k=None, top_p=None, min_p=None,
        repetition_penalty=None, presence_penalty=None, seed=None, steps=None, height=None, width=None,
        cfg=None, cfg_2=None, control_scale=None, chat_mode=None, accept_slow=False, hardware=None,
        ssd_stream_budget_mb=0, compiled=False, sequential=False, triton=False, triton_sequential=False,
    )
    d.update(kw)
    return SimpleNamespace(**d)


@pytest.mark.parametrize("kw,turns", [
    ({"input_image": "a.png"}, None),
    ({"last_image": "b.png"}, None),
    ({"image_cfg": 1.5}, None),
    ({"input_video": "v.mp4"}, None),
    ({"mask_image": "m.png"}, None),
    ({"video": "in.mp4"}, None),
    ({"fps": 24}, None),
    ({"num_frames": 16}, None),
    ({"set": ["global.foo=1"]}, None),
    ({"no_resolution_binning": True}, None),
    ({"messages": "conv.json"}, None),
    ({"turns": "turns.json"}, ["hello"]),
])
def test_previously_ephemeral_options_now_use_service(monkeypatch, kw, turns):
    for env in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env, raising=False)
    assert run_mod._should_use_ephemeral(_base_args(**kw), turns=turns) is False


@pytest.mark.parametrize("kw,env", [
    ({"ephemeral": True}, {}),
    ({}, {"NBX_EPHEMERAL": "1"}),
    ({"explain_plan": True}, {}),
    ({"certified_only": True}, {}),
    ({}, {"NBX_AUTOTUNE_CERTIFIED_ONLY": "1"}),
    ({"profile_kernels": ""}, {}),
    ({"proof_card": "0"}, {}),
    ({}, {"NBX_CENSUS": "1"}),
])
def test_only_point_1_cases_remain_ephemeral(monkeypatch, kw, env):
    for k in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert run_mod._should_use_ephemeral(_base_args(**kw)) is True


def test_every_warm_option_reaches_service_with_resolved_value(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("img.png", "last.png", "vid.mp4", "mask.png", "clip.mp4", "m_img.png"):
        (tmp_path / name).write_bytes(b"x")
    msgs_file = tmp_path / "msgs.json"
    msgs_file.write_text(json.dumps([
        {"role": "user", "content": [{"type": "image", "path": "m_img.png"}, {"type": "text", "text": "what?"}]}
    ]), encoding="utf-8")

    args = _base_args(
        input_image="img.png", last_image="last.png", image_cfg=1.7, input_video="vid.mp4",
        mask_image="mask.png", video="clip.mp4", fps=16, num_frames=49,
        set=["global.custom_int=7", "global.use_resolution_binning=false"],
        no_resolution_binning=True, messages=str(msgs_file),
    )
    kwargs = {k: getattr(args, k) for k in ("fps", "num_frames", "image_cfg") if getattr(args, k) is not None}
    run_mod._attach_optional_warm_kwargs(args, kwargs)

    assert kwargs["image_path"] == str((tmp_path / "img.png").resolve())
    assert kwargs["last_image_path"] == str((tmp_path / "last.png").resolve())
    assert kwargs["input_video"] == str((tmp_path / "vid.mp4").resolve())
    assert kwargs["mask_path"] == str((tmp_path / "mask.png").resolve())
    assert kwargs["video_path"] == str((tmp_path / "clip.mp4").resolve())
    assert kwargs["image_cfg"] == 1.7
    assert kwargs["fps"] == 16
    assert kwargs["num_frames"] == 49
    assert kwargs["set"] == ["global.custom_int=7", "global.use_resolution_binning=false"]
    assert kwargs["no_resolution_binning"] is True
    assert kwargs["messages"][0]["content"][0]["path"] == str((tmp_path / "m_img.png").resolve())

    # request_plan.request_of propagates no_resolution_binning, set, and input_video
    req = request_plan.request_of(kwargs)
    assert req.no_resolution_binning is True
    assert req.set == ["global.custom_int=7", "global.use_resolution_binning=false"]
    assert req.input_video == str((tmp_path / "vid.mp4").resolve())
    assert run_mod.binning_asked(req) is False


def test_engine_request_inputs_consumes_set_no_resolution_binning_and_input_video(tmp_path, monkeypatch):
    eng = InferenceEngine.__new__(InferenceEngine)
    eng._container = SimpleNamespace(_cache_path=tmp_path, cache_path=tmp_path)
    eng._pkg = SimpleNamespace(
        topology={"flow": {"type": "vlm", "vlm": {"image_variable": "global.image"}}},
        manifest={"model_name": "fake-vlm"},
        defaults={},
    )
    eng._family = "vlm"
    monkeypatch.setattr(eng, "_settle", lambda prompt, kw, asked=None: None)
    monkeypatch.setattr("neurobrix.core.module.vision.input_processor.prepare_video_inputs",
                        lambda topo, name, vp, cp, det: {"global.video_frames_ready": vp})
    monkeypatch.setattr("neurobrix.core.module.vision.vace_inputs.prepare_vace_inputs", lambda *a, **kw: None)

    raw = {"input_video": "/abs/v.mp4", "no_resolution_binning": True, "set": ["global.extra=42", "global.flag=true"]}
    rk = _ReadKeys(raw)
    inputs, _ = eng._request_inputs("describe", rk, dict(raw))
    assert inputs["global.video_frames_ready"] == "/abs/v.mp4"
    assert inputs["global.use_resolution_binning"] is False
    assert inputs["global.extra"] == 42
    assert inputs["global.flag"] is True


def test_warm_turns_llm_resets_session_and_writes_output(tmp_path, capsys):
    calls = []

    class FakeClient:
        def new_chat(self):
            calls.append(("new_chat",))

        def chat(self, text, **kw):
            calls.append(("chat", text, kw))
            return {"text": f"reply:{text}", "tokens": 3}

        def close(self):
            calls.append(("close",))

    out_txt = tmp_path / "transcript.txt"
    args = _base_args(model="m", output=str(out_txt), system="Be concise")
    vlm_turns.run_warm_turns(FakeClient(), args, ["hello", "again"], "llm", None, {"max_tokens": 32, "system": "Be concise"}, run_mod._empty_answer)

    assert calls[0] == ("new_chat",)
    assert calls[1][0] == "chat" and calls[1][1] == "hello" and calls[1][2]["system"] == "Be concise"
    assert calls[2][0] == "chat" and calls[2][1] == "again"
    saved = out_txt.read_text(encoding="utf-8")
    assert "[User 1] hello" in saved and "[Assistant 1] reply:hello" in saved
    assert "[User 2] again" in saved and "[Assistant 2] reply:again" in saved
    assert "SAVED:" in capsys.readouterr().out


def test_warm_turns_vlm_attaches_images_and_writes_json_output(tmp_path):
    img = tmp_path / "photo.png"
    img.write_bytes(b"png")
    seen_messages = []

    class FakeClient:
        def generate(self, prompt, **kw):
            seen_messages.append(kw["messages"])
            return {"text": f"saw {len(kw['messages'])} msgs", "tokens": 4}

        def close(self):
            pass

    out_json = tmp_path / "turns.json"
    args = _base_args(model="vlm-m", input_image=str(img), output=str(out_json))
    vlm_turns.run_warm_turns(FakeClient(), args, ["what is this?", "and its color?"], "vlm", "text", {"max_tokens": 64}, run_mod._empty_answer)

    assert len(seen_messages) == 2
    first_content = seen_messages[0][0]["content"]
    assert any(isinstance(p, dict) and p.get("type") == "image" and p["path"] == str(img.resolve()) for p in first_content)
    assert len(seen_messages[1]) == 3  # user1, assistant1, user2
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert [r["turn"] for r in data] == [1, 2]
    assert data[0]["assistant"] == "saw 1 msgs"


def test_warm_text_output_writes_file_for_all_text_families_and_not_on_empty(tmp_path, capsys):
    out_file = tmp_path / "answer.txt"
    args = _base_args(model="m", output=str(out_file))
    run_mod._print_warm_text_output(args, {"text": "42", "tokens": 2}, "llm", 0.1, mode=None)
    assert out_file.read_text(encoding="utf-8") == "42"
    assert "SAVED:" in capsys.readouterr().out

    empty_out = tmp_path / "empty.txt"
    with pytest.raises(SystemExit) as exc:
        run_mod._print_warm_text_output(_base_args(model="m", output=str(empty_out)), {"text": "   ", "tokens": 1}, "vlm", 0.1)
    assert exc.value.code == 1
    assert not empty_out.exists()


def _write_windowless_tts_llm_container(root: Path, *, max_tokens=1000) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({
        "model_name": "chatterbox-fake",
        "family": "tts",
        "modules": {"tokenizer": {"type": "tokenizer"}},
    }), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps({
        "flow": {
            "type": "tts_llm",
            "generation": {"type": "autoregressive", "lm_component": "t3_cfg", "head_component": None},
            "stages": [
                {"component": "cond_enc", "role": "conditioning"},
                {"component": "t3_cfg", "role": "speech_lm", "execution": "autoregressive"},
            ],
            "speech": {"components": {"speech_tokenizer": "s3gen_tokenizer"}},
        },
        "components": {
            "cond_enc": {"type": "encoder"},
            "t3_cfg": {"type": "lm"},
            "s3gen_tokenizer": {"type": "encoder"},
        },
        "state": {
            "t3_cfg": [{"kind": "kv", "layers": 2, "kv_heads": 2, "k_dim": 64, "v_dim": 64, "window": None}],
        },
    }), encoding="utf-8")
    (root / "components" / "cond_enc").mkdir(parents=True, exist_ok=True)
    (root / "components" / "cond_enc" / "graph.json").write_text(json.dumps({
        "output_tensor_ids": ["out"],
        "tensors": {"out": {"shape": [1, 34, 128]}},
    }), encoding="utf-8")
    (root / "components" / "t3_cfg").mkdir(parents=True, exist_ok=True)
    (root / "components" / "t3_cfg" / "graph.json").write_text(json.dumps({
        "inputs": [], "outputs": [], "tensors": {}, "nodes": [],
    }), encoding="utf-8")
    (root / "components" / "s3gen_tokenizer").mkdir(parents=True, exist_ok=True)
    (root / "components" / "s3gen_tokenizer" / "graph.json").write_text(json.dumps({
        "inputs": [], "outputs": [], "tensors": {}, "nodes": [],
    }), encoding="utf-8")
    (root / "modules" / "tokenizer").mkdir(parents=True, exist_ok=True)
    (root / "modules" / "tokenizer" / "tokenizer_config.json").write_text(json.dumps({
        "text_rules": {
            "empty_text": ".",
            "capitalize_first": True,
            "collapse_whitespace": True,
            "replacements": [],
            "sentence_enders": [".", "!", "?"],
            "final_mark": ".",
        },
    }), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    defaults = {
        "start_text_token": 255,
        "stop_text_token": 0,
        "text_space_marker": " ",
        "speech_start_positions": [0],
    }
    if max_tokens is not None:
        defaults["max_tokens"] = max_tokens
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    return root


def _write_windowless_flow_container(root: Path, *, family: str, flow_type: str, max_tokens=448) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({
        "model_name": f"fake-{flow_type}",
        "family": family,
        "modules": {},
    }), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps({
        "flow": {"type": flow_type, "generation": {"type": "autoregressive", "lm_component": "lm", "head_component": None}},
        "components": {"lm": {"type": "lm"}},
        "state": {
            "lm": [{"kind": "kv", "layers": 2, "kv_heads": 2, "k_dim": 64, "v_dim": 64, "window": None}],
        },
    }), encoding="utf-8")
    (root / "components" / "lm").mkdir(parents=True, exist_ok=True)
    (root / "components" / "lm" / "graph.json").write_text(json.dumps({
        "inputs": [], "outputs": [], "tensors": {}, "nodes": [],
    }), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    defaults = {"max_tokens": max_tokens} if max_tokens is not None else {}
    if flow_type == "audio_llm" and max_tokens is not None:
        defaults["conversation"] = {"max_tokens": max_tokens}
        defaults["transcription"] = {"max_tokens": max_tokens}
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")
    return root


def test_windowless_kv_tts_llm_counts_voice_text_and_max_tokens_and_reuses_daemon(tmp_path, monkeypatch):
    from neurobrix.core.state.price import kv_cache_size
    for env in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env, raising=False)
    cdir = _write_windowless_tts_llm_container(tmp_path / "chatterbox", max_tokens=1000)

    class _FakeTok:
        def encode(self, text, padding=False, add_special_tokens=False):
            return [10, 11, 12, 13, 14, 15]

    monkeypatch.setattr("neurobrix.core.module.tokenizer.sp_tokenizer.load_tokenizer_from_path",
                        lambda folder, label: _FakeTok())
    captured = {}
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: False))
    monkeypatch.setattr("neurobrix.cli.commands.serve.ensure_serving",
                        lambda model, **kw: captured.update({"model": model, **kw}))
    monkeypatch.setattr(run_mod, "_try_warm_path", lambda a, turns=None: True)

    args = _base_args(model=str(cdir), prompt="Hello world")
    with pytest.raises(SystemExit) as exc:
        run_mod._dispatch_served_or_guard_ephemeral(args, turns=None)
    assert exc.value.code == 0
    # 34 voice rows + (1 start + 6 text + 1 stop) + 1 speech_start_position + 1000 max_tokens = 1043
    assert captured["max_context"] == 1043
    priced = kv_cache_size({"window": None}, token_bytes=1024, max_tokens=1000, prompt_margin=0,
                           serve=True, remaining_bytes=100_000_000, max_context=captured["max_context"])
    assert priced["max_cache_len"] == 1043

    # Reuse: running daemon already holds >= bound -> _served_max_context_for_run returns None (no reload)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: True))
    monkeypatch.setattr("neurobrix.cli.commands.serve.query_running_daemon",
                        lambda: {"model": str(cdir), "max_context": 2048})
    assert run_mod._served_max_context_for_run(args) is None

    # Smaller running daemon (< bound) -> returns bound so ensure_serving reloads to fit
    monkeypatch.setattr("neurobrix.cli.commands.serve.query_running_daemon",
                        lambda: {"model": str(cdir), "max_context": 512})
    assert run_mod._served_max_context_for_run(args) == 1043

    # Different model running with larger max_context -> must NOT reuse; returns bound for this model
    monkeypatch.setattr("neurobrix.cli.commands.serve.query_running_daemon",
                        lambda: {"model": "other-model", "max_context": 8192})
    assert run_mod._served_max_context_for_run(args) == 1043


def test_windowless_kv_audio_llm_and_messages_count_full_prompt_rows_and_refuse_unbounded(tmp_path, monkeypatch):
    # 1. audio_llm (canary-like): audio + prompt rows counted via request_input_config, not max_tokens alone
    audio_dir = _write_windowless_flow_container(tmp_path / "canary", family="audio_llm", flow_type="audio_llm", max_tokens=448)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF")

    class _FakeFlow:
        def __init__(self, topology, cache_path, model_name, **kw):
            self.topology = topology
            self.flow = topology["flow"]
            self.voice = kw.get("voice") or {}
            self.messages = kw.get("messages")
            self.sound_path = kw.get("sound_path")

        def graph(self, comp):
            return {"inputs": [], "outputs": [], "tensors": {}, "nodes": []}

        def prompt_rows(self, asked):
            if self.sound_path:
                return 120
            if self.messages:
                return 85
            return 0

    monkeypatch.setattr("neurobrix.pytorch.prism.flow_bindings.FlowBindings", _FakeFlow)
    monkeypatch.setattr("neurobrix.triton.prism.flow_bindings.FlowBindings", _FakeFlow)

    bound_audio = run_mod._windowless_request_max_context(_base_args(model=str(audio_dir), audio=str(wav), prompt="transcribe"))
    assert bound_audio == 120 + 448

    # 2. --messages on a windowless VLM container counts message rows + max_tokens
    vlm_dir = _write_windowless_flow_container(tmp_path / "win_vlm", family="vlm", flow_type="vlm", max_tokens=128)
    msgs_file = tmp_path / "msgs.json"
    msgs_file.write_text(json.dumps([{"role": "user", "content": "hi"}]), encoding="utf-8")
    bound_msgs = run_mod._windowless_request_max_context(_base_args(model=str(vlm_dir), messages=str(msgs_file)))
    assert bound_msgs == 85 + 128

    # 3. Unbounded windowless container (no max_tokens in defaults or CLI) raises ZERO FALLBACK (never silent None)
    unbounded_dir = _write_windowless_flow_container(tmp_path / "unbounded", family="vlm", flow_type="vlm", max_tokens=None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        run_mod._windowless_request_max_context(_base_args(model=str(unbounded_dir), messages=str(msgs_file)))


def test_idle_timeout_s_config_set_read_by_serve_and_run_and_refuses_invalid(tmp_path, monkeypatch):
    cfg = tmp_path / "paths.json"
    monkeypatch.setattr(paths, "CONFIG_FILE", cfg)

    assert settings.get("idle_timeout_s") == 1800
    assert settings.put("idle_timeout_s", "900") == 900
    assert settings.get("idle_timeout_s") == 900

    # ServingDaemon without explicit idle_timeout reads idle_timeout_s (used by `run` via `ensure_serving`)
    d = ServingDaemon(model_name="m", hardware_id="hw", engine=SimpleNamespace(model_name="m", hardware_id="hw", mode="triton"))
    assert d._idle_timeout == 900.0

    # `neurobrix serve` parser defaults --timeout to None so cmd_serve reads idle_timeout_s; --timeout overrides it
    p = create_parser()
    assert p.parse_args(["serve", "--model", "m"]).timeout is None
    assert p.parse_args(["serve", "--model", "m", "--timeout", "120"]).timeout == 120

    # Invalid values refused by name (both parse/put and hand-edited file on get)
    for bad in ("0", "-10", "abc", "3.5", "true", True):
        with pytest.raises(settings.SettingRefused, match="idle_timeout_s"):
            settings.parse("idle_timeout_s", bad)

    for bad_val in (0, -5, "900", True, 1.5):
        cfg.write_text(json.dumps({"idle_timeout_s": bad_val}), encoding="utf-8")
        with pytest.raises(settings.SettingRefused, match="idle_timeout_s"):
            settings.get("idle_timeout_s")


@pytest.mark.parametrize("mode_flag,expected_mode", [({"compiled": True}, "compiled"), ({"triton": True}, "triton")])
def test_two_images_same_vision_model_reuses_daemon_without_reload(tmp_path, monkeypatch, mode_flag, expected_mode):
    """Two consecutive image requests on the same vision model (`--compiled` and `--triton`):
    request 1 starts the daemon once, request 2 reuses it with zero reload."""
    for env in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env, raising=False)
    img1, img2 = tmp_path / "img1.png", tmp_path / "img2.png"
    img1.write_bytes(b"img1")
    img2.write_bytes(b"img2")

    state = {"running": False, "model": None, "mode": None, "starts": 0, "stops": 0, "seen_images": []}

    class FakeDaemon:
        def __init__(self, model_name, hardware_id=None, mode="triton", **kw):
            self.model_name = model_name
            self.mode = mode

        def start(self, **kw):
            state["running"] = True
            state["model"] = self.model_name
            state["mode"] = self.mode
            state["starts"] += 1

    class FakeClient:
        @staticmethod
        def is_running():
            return state["running"]

        @staticmethod
        def another_is_running():
            return False

        @staticmethod
        def get_pid():
            return 4242 if state["running"] else None

        def connect(self):
            pass

        def status(self):
            return {"model": state["model"], "mode": state["mode"], "family": "vlm", "hardware": "auto", "defaults": {}}

        def generate(self, prompt, **kw):
            state["seen_images"].append(kw.get("image_path"))
            return {"text": f"saw {Path(kw['image_path']).name}", "tokens": 3}

        def close(self):
            pass

    monkeypatch.setattr("neurobrix.serving.server.ServingDaemon", FakeDaemon)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient", FakeClient)
    monkeypatch.setattr("neurobrix.cli.commands.serve._query_running_daemon", lambda: FakeClient().status())
    monkeypatch.setattr("neurobrix.cli.commands.serve.stop_daemon", lambda **kw: (state.__setitem__("stops", state["stops"] + 1), True)[1])
    monkeypatch.setattr("neurobrix.core.runtime.engines.require_engine", lambda mode: None)
    monkeypatch.setattr("neurobrix.core.runtime.engines.gpu_in_sight", lambda: True)
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)
    monkeypatch.setattr(run_mod, "_settle_before_any_work", lambda a: None)

    for img in (img1, img2):
        with pytest.raises(SystemExit) as exc:
            run_mod.cmd_run(_base_args(model="fake-vlm", input_image=str(img), prompt="describe", **mode_flag))
        assert exc.value.code == 0

    assert state["starts"] == 1
    assert state["stops"] == 0
    assert state["mode"] == expected_mode
    assert state["seen_images"] == [str(img1.resolve()), str(img2.resolve())]


def test_serve_timeout_flag_overrides_configured_idle_timeout_s(tmp_path, monkeypatch):
    from neurobrix.cli.commands import serve as serve_mod
    cfg = tmp_path / "paths.json"
    monkeypatch.setattr(paths, "CONFIG_FILE", cfg)
    assert settings.put("idle_timeout_s", "900") == 900
    assert serve_mod._resolve_serve_timeout(SimpleNamespace(timeout=120)) == 120
    assert serve_mod._resolve_serve_timeout(SimpleNamespace(timeout=None)) == 900


def test_engine_decode_inputs_forwards_min_p_and_chat_preserves_system(monkeypatch):
    from neurobrix.serving.engine import InferenceEngine
    eng = InferenceEngine.__new__(InferenceEngine)
    decoded = eng._decode_inputs({"min_p": 0.05, "top_p": 0.9})
    assert decoded["global.min_p"] == 0.05
    assert decoded["global.top_p"] == 0.9

    # Exercise real InferenceEngine.chat system prompt initialization on a fresh session
    eng._loaded = True
    eng._family = "llm"
    eng._pkg = SimpleNamespace(
        topology={"flow": {"type": "autoregressive_generation"}},
        defaults={"max_tokens": 32, "context": {"keeps": True}},
        cache_path=Path("."),
    )
    eng._plan = SimpleNamespace(kv_cache_plan={"max_cache_len": 256})
    eng._session = None
    eng._last_chat_notes = []
    eng._executor = SimpleNamespace(modules={"tokenizer": SimpleNamespace(apply_chat_template=lambda *a, **k: "")}, kv_tier=None)
    eng._reach_for = lambda rf=None: (256, "test")
    eng._settle_request = lambda req: (req, [])
    eng._decode_inputs = lambda kw: {"global.max_tokens": 32}

    seen_session = {}

    def _fake_play_turn(session, message, max_tokens, generate):
        seen_session["messages"] = list(session.messages)
        return {"text": "ok"}

    monkeypatch.setattr("neurobrix.serving.engine.play_turn", _fake_play_turn)
    monkeypatch.setattr("neurobrix.serving.session.session_ceiling", lambda kv: (256, "test"))
    monkeypatch.setattr("neurobrix.serving.session.compaction_policy", lambda d, f: None)
    out = eng.chat("hello", system="Be terse.", max_tokens=32)
    assert out == "ok"
    assert seen_session["messages"] == [{"role": "system", "content": "Be terse."}]


def test_warm_turns_forwards_accept_slow_and_vlm_clear_thinking_and_aligns_header(tmp_path, capsys):
    # 1. LLM DaemonsChat receives accept_slow
    assert "accept_slow" in vlm_turns._DAEMON_CHAT_KEYS
    sent_llm = []

    class FakeLLMClient:
        def new_chat(self):
            pass

        def chat(self, message, **kw):
            sent_llm.append(kw)
            return {"text": "hi", "tokens": 2}

        def close(self):
            pass

    vlm_turns.run_warm_turns(
        FakeLLMClient(),
        _base_args(model="llm-m", accept_slow=True),
        ["turn 1"],
        "llm",
        None,
        {"max_tokens": 32, "accept_slow": True},
        run_mod._empty_answer,
    )
    assert sent_llm[0].get("accept_slow") is True
    out_text = capsys.readouterr().out
    assert "[Turns] 1 turns, one session" in out_text

    # 2. VLM KeptChat receives clear_thinking, documents, controls in chat_template_kwargs
    sent_vlm = []

    class FakeVLMClient:
        def generate(self, prompt, **kw):
            sent_vlm.append(kw)
            return {"text": "vlm ok", "tokens": 2}

        def close(self):
            pass

    vlm_turns.run_warm_turns(
        FakeVLMClient(),
        _base_args(model="vlm-m", clear_thinking=True),
        ["turn 1"],
        "vlm",
        "text",
        {"max_tokens": 32, "documents": [{"title": "d", "text": "t"}], "controls": {"k": "v"}},
        run_mod._empty_answer,
    )
    ctk = sent_vlm[0].get("chat_template_kwargs") or {}
    assert ctk.get("clear_thinking") is True
    assert ctk.get("documents") == [{"title": "d", "text": "t"}]
    assert ctk.get("controls") == {"k": "v"}


def test_serving_engine_does_not_import_parse_set_overrides_from_cli():
    eng_src = Path("src/neurobrix/serving/engine.py").read_text(encoding="utf-8")
    assert "neurobrix.cli.commands.vlm_turns" not in eng_src


def test_windowless_tts_llm_cli_main_serves_text_and_voice_conversion_and_reuses_daemon(tmp_path, monkeypatch):
    import sys
    import wave
    import neurobrix.cli as cli_mod
    from neurobrix.branch_door import package_installed
    from neurobrix.core.state.price import DEFAULT_PROMPT_MARGIN, kv_cache_size
    mode_flag = [] if package_installed("torch") else ["--triton"]

    for env in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env, raising=False)
    cdir = _write_windowless_tts_llm_container(tmp_path / "chatterbox-fake", max_tokens=1000)
    wav = tmp_path / "x.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(bytes(4800))
    ref_wav = tmp_path / "v.wav"
    ref_wav.write_bytes(wav.read_bytes())
    out_wav = tmp_path / "out.wav"

    class _FakeTok:
        def encode(self, text, padding=False, add_special_tokens=False):
            return [10, 11, 12, 13, 14, 15]

    monkeypatch.setattr("neurobrix.core.module.tokenizer.sp_tokenizer.load_tokenizer_from_path",
                        lambda folder, label: _FakeTok())
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: False))
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.another_is_running", staticmethod(lambda: False))

    calls = []

    def _fake_ensure(model, **kw):
        calls.append({"model": model, "max_context": kw.get("max_context")})

    warm_args = []
    monkeypatch.setattr("neurobrix.cli.commands.serve.ensure_serving", _fake_ensure)
    monkeypatch.setattr(run_mod, "_try_warm_path", lambda a, turns=None: (warm_args.append(a), True)[1])

    # 1. Cold daemon: text, --audio (voice conversion), --audio + --reference-audio, --audio + --max-tokens, --max-context
    cases = [
        (["--prompt", "Hello world"], 1043),
        (["--audio", str(wav)], 1000 + DEFAULT_PROMPT_MARGIN),
        (["--audio", str(wav), "--reference-audio", str(ref_wav)], 1000 + DEFAULT_PROMPT_MARGIN),
        (["--audio", str(wav), "--max-tokens", "500"], 1000 + DEFAULT_PROMPT_MARGIN),
        (["--audio", str(wav), "--max-context", "1000"], 1000),
    ]
    for extra, expected_mc in cases:
        calls.clear()
        warm_args.clear()
        monkeypatch.setattr(sys, "argv", ["neurobrix", "run", *mode_flag, "--model", str(cdir), "--output", str(out_wav), *extra])
        with pytest.raises(SystemExit) as exc:
            cli_mod.main()
        assert exc.value.code == 0, f"case {extra} exited {exc.value.code}"
        assert len(calls) == 1 and calls[0]["max_context"] == expected_mc, f"case {extra}: {calls}"
        assert len(warm_args) == 1
        priced = kv_cache_size({"window": None}, token_bytes=1024, max_tokens=1000, prompt_margin=DEFAULT_PROMPT_MARGIN,
                               serve=True, remaining_bytes=100_000_000, max_context=calls[0]["max_context"])
        assert priced["max_cache_len"] == expected_mc

    # 2. Already-running daemon for the SAME model (even with smaller max_context=512): --audio draws nothing -> max_context=None (0 reload)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: True))
    monkeypatch.setattr("neurobrix.cli.commands.serve.query_running_daemon",
                        lambda: {"model": str(cdir), "max_context": 512})
    calls.clear()
    warm_args.clear()
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", *mode_flag, "--model", str(cdir), "--output", str(out_wav), "--audio", str(wav)])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    assert exc.value.code == 0
    assert calls == [{"model": str(cdir), "max_context": None}]

    # 2b. Same model referenced by name in daemon status vs directory path on CLI -> still reuses (0 reload)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", lambda name: str(cdir) if name == "chatterbox-fake" else name)
    monkeypatch.setattr("neurobrix.cli.commands.serve.query_running_daemon",
                        lambda: {"model": "chatterbox-fake", "max_context": 200})
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", *mode_flag, "--model", str(cdir), "--output", str(out_wav), "--audio", str(wav)])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    assert exc.value.code == 0
    assert calls == [{"model": str(cdir), "max_context": None}]

    # 3. Already-running daemon for ANOTHER model: --audio still sends the container default bound
    monkeypatch.setattr("neurobrix.cli.commands.serve.query_running_daemon",
                        lambda: {"model": "other-model", "max_context": 8192})
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["neurobrix", "run", *mode_flag, "--model", str(cdir), "--output", str(out_wav), "--audio", str(wav)])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    assert exc.value.code == 0
    assert calls == [{"model": str(cdir), "max_context": 1000 + DEFAULT_PROMPT_MARGIN}]

    # 4. Unbounded windowless container (no max_tokens in defaults.json): refuses and advises ONLY --max-context
    unbounded_vc = _write_windowless_tts_llm_container(tmp_path / "unb" / "chatterbox-fake", max_tokens=None)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: False))
    with pytest.raises(RuntimeError) as exc_info:
        run_mod._windowless_request_max_context(_base_args(model=str(unbounded_vc), audio=str(wav)))
    msg = str(exc_info.value)
    assert "ZERO FALLBACK" in msg and "--max-context" in msg and "--max-tokens" not in msg


def test_plan_for_rebuilds_kv_after_non_decoding_voice_conversion_request(tmp_path, monkeypatch):
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving import request_plan

    cdir = _write_windowless_tts_llm_container(tmp_path / "chatterbox-fake", max_tokens=1000)
    topo = json.loads((cdir / "topology.json").read_text(encoding="utf-8"))
    vc_topo = {**topo, "flow": {**topo["flow"], "type": "voice_conversion"}}

    class _Flow:
        def __init__(self, t):
            self.topology = t
            self.flow = t["flow"]
            self.graph = lambda c: {"inputs": [], "outputs": [], "tensors": {}, "nodes": []}

    planned_vc = SimpleNamespace(batch_size=1, guidance_passes=None, seq_len=34, decode_tokens=None, height=None, width=None, num_frames=None,
                                 flow=_Flow(vc_topo))
    asked_tts = SimpleNamespace(batch_size=1, guidance_passes=None, seq_len=34, decode_tokens=1000, height=None, width=None, num_frames=None,
                                flow=_Flow(topo))
    seen = {}

    def _fake_input_config_of(params, planned, defaults, topology, cache_path, decode_session, max_cache_len=None):
        seen["decode_session"] = decode_session
        return asked_tts if decode_session else None

    monkeypatch.setattr(request_plan, "input_config_of", _fake_input_config_of)
    monkeypatch.setattr("neurobrix.pytorch.prism.loop_state.refuse_a_state_the_loop_cannot_keep", lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.triton.prism.loop_state.refuse_a_state_the_loop_cannot_keep", lambda *a, **k: None)

    eng = object.__new__(InferenceEngine)
    eng.model_name = "chatterbox-fake"
    eng._container = SimpleNamespace(_cache_path=cdir)
    eng._pkg = SimpleNamespace(topology=topo, defaults={"max_tokens": 1000})
    eng._plan = SimpleNamespace(kv_cache_plan=None)   # after a voice_conversion replan
    eng._input_config = planned_vc
    eng._hw_profile = SimpleNamespace()
    eng._topo_path = cdir / "topology.json"
    eng._session = None
    eng._agent_kv = None
    eng._agent_folds = []
    eng._resolve_warm_serving = lambda plan, tp: True
    eng._adopt_plan = lambda plan: setattr(eng, "_plan", plan)
    rebuilt_plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=1128))
    eng._plan_asked = lambda hw, asked, params: (rebuilt_plan, asked)

    class _Exec:
        plan = eng._plan
        def release_kept_kv_caches(self):
            seen["released"] = True
        def replan_between_requests(self, solve_fn, persistent=None):
            self.plan = solve_fn()
            seen["replanned"] = True
            return []

    eng._executor = _Exec()
    eng._plan_for({"prompt": "Second sentence"})
    assert seen.get("decode_session") is True
    assert seen.get("replanned") is True
    assert eng._plan.kv_cache_plan is not None
