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


def test_windowless_kv_passes_request_decode_bound_to_ensure_serving(tmp_path, monkeypatch):
    for env in ("NBX_CENSUS", "NBX_EPHEMERAL", "NBX_AUTOTUNE_CERTIFIED_ONLY"):
        monkeypatch.delenv(env, raising=False)
    captured = {}
    monkeypatch.setattr(run_mod, "_windowless_request_max_context", lambda a: 1536)
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.is_running", staticmethod(lambda: False))
    monkeypatch.setattr("neurobrix.cli.commands.serve.ensure_serving",
                        lambda model, **kw: captured.update({"model": model, **kw}))
    monkeypatch.setattr(run_mod, "_try_warm_path", lambda a, turns=None: True)

    with pytest.raises(SystemExit) as exc:
        run_mod._dispatch_served_or_guard_ephemeral(_base_args(model="windowless-m"), turns=None)
    assert exc.value.code == 0
    assert captured["max_context"] == 1536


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
    monkeypatch.setattr(run_mod, "_windowless_request_max_context", lambda a: None)

    for img in (img1, img2):
        with pytest.raises(SystemExit) as exc:
            run_mod.cmd_run(_base_args(model="fake-vlm", input_image=str(img), prompt="describe", **mode_flag))
        assert exc.value.code == 0

    assert state["starts"] == 1
    assert state["stops"] == 0
    assert state["mode"] == expected_mode
    assert state["seen_images"] == [str(img1.resolve()), str(img2.resolve())]
