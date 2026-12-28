"""Device-free, zero-Torch unit tests for /v1/audio/speech read_aloud default, task handling,
and 409 / capabilities / CLI gating on multimodal builds without topology.flow.speech."""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.cli.commands.run import _PlanGateRefusal, _check_build_mode_gates
from neurobrix.core.flow import placed_prompt, reference_turn
from neurobrix.core.runtime.capabilities import describe_container_capabilities
from neurobrix.serving.openai_api import errors, routes


_B64_WAV = "data:audio/wav;base64," + base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode("ascii")


def _voice_defaults(*, with_read_aloud: bool = True) -> dict:
    defaults = {
        "voice_prompts": {
            "tasks": {
                "default": {
                    "en": {
                        "before": "Imitate this voice.",
                        "after": "Answer concisely.",
                        "without_sound": ["You are a helpful assistant."],
                    }
                },
                "omni": {
                    "en": {
                        "before": "Voice sample:",
                        "after": "Reply in English.",
                        "without_sound": ["Omni assistant in English."],
                    },
                    "zh": {
                        "before": "Voice sample zh:",
                        "after": "Reply in Chinese.",
                        "without_sound": ["Omni assistant in Chinese."],
                    },
                },
                "audio_assistant": {
                    "en": {
                        "before": "Assistant voice:",
                        "after": "Help the user in English.",
                        "without_sound": ["Audio assistant in English."],
                    },
                    "zh": {
                        "before": "Assistant voice zh:",
                        "after": "Help the user in Chinese.",
                        "without_sound": ["Audio assistant in Chinese."],
                    },
                },
            }
        }
    }
    if with_read_aloud:
        defaults["read_aloud"] = {
            "before": "Imitate the timbre of the audio sample.",
            "after": "Use this voice style. Respond directly without redundancy.",
            "user": "Please read the following content aloud. {text}",
        }
    return defaults


def _speech_topology(*, with_speech: bool = True, flow_type: str = "autoregressive_generation",
                     gen_type: str = "autoregressive_text", speech_tokenizer: bool = False) -> dict:
    flow: dict = {"type": flow_type}
    if gen_type:
        flow["generation"] = {"type": gen_type}
    if with_speech:
        comps = {"talker": "talker", "speaker_encoder": "speaker_encoder", "speech_tokenizer": "speech_tokenizer"}
        if speech_tokenizer:
            comps["speech_tokenizer"] = "speech_tokenizer"
        flow["speech"] = {
            "components": comps,
            "default_speaker": None,
            "speaker_constants": "voices",
            "speaker_encoder_dsp": {"sample_rate": 16000},
            "reference_turn": {"before": "Fallback before", "after": "Fallback after"},
        }
    return {"flow": flow, "components": {"speaker_encoder": {}, "speech_tokenizer": {}} if with_speech else {}}


def _make_door(tmp_path: Path, *, family: str, topology: dict, defaults: dict | None = None,
               model_name: str = "demo-model", out_bytes: bytes = b"WAVDATA"):
    root = tmp_path / f"pkg_{family}_{model_name}"
    root.mkdir(parents=True, exist_ok=True)
    man = {"family": family, "model_name": model_name}
    defaults = dict(defaults or {})
    (root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    pkg = SimpleNamespace(cache_path=root, path=root, manifest=man, topology=topology, defaults=defaults, modules={})
    calls: list[tuple[str, dict]] = []

    def _call_engine(method, params):
        calls.append((method, dict(params)))
        if "output_path" in params:
            Path(params["output_path"]).write_bytes(out_bytes)
            return {"output_path": params["output_path"]}
        return {"text": "ok"}

    engine = SimpleNamespace(
        family=family,
        package=pkg,
        _warm_serving=True,
        _tokenizer=None,
        chat_template_text=lambda: "",
        holds_decode_session=lambda: False,
    )
    op = SimpleNamespace(op_id="op1", stop_event=SimpleNamespace(set=lambda: None))
    daemon = SimpleNamespace(
        _engine=engine,
        served_name=lambda: model_name,
        served_package=lambda: pkg,
        _call_engine=_call_engine,
        admit=lambda *a, **kw: op,
        run_op=lambda o, fn, **kw: fn(),
        finish_op=lambda *a, **kw: None,
    )
    door = SimpleNamespace(daemon=daemon, started=12345, spool_root=tmp_path / "spool")
    handler = SimpleNamespace(op_id="op1", note=None, served_by_plan=False, accept_slow=True)
    return door, handler, calls, root


def _stub_run(monkeypatch):
    monkeypatch.setattr(routes, "_run", lambda door, handler, m, fn, **kw: (SimpleNamespace(op_id="1"), fn()))


# ---------------------------------------------------------------------------
# 1. Implicit read_aloud, end-to-end prompt/reference_turn, and ORCH 32239 edge cases
# ---------------------------------------------------------------------------

def test_audio_speech_defaults_to_read_aloud_with_voice_and_shapes_turn(tmp_path, monkeypatch):
    _stub_run(monkeypatch)
    defaults = _voice_defaults(with_read_aloud=True)
    topo = _speech_topology(with_speech=True)
    door, handler, calls, root = _make_door(tmp_path, family="multimodal", topology=topo, defaults=defaults)

    out = routes.audio_speech(door, handler, {
        "model": "demo-model",
        "input": "Hello world. The weather is nice today.",
        "voice": "HT_ref_audio",
    })
    assert out == b"WAVDATA"
    assert len(calls) == 1
    method, params = calls[0]
    assert method == "generate"
    assert params["task"] == reference_turn.READ_ALOUD
    assert params["speaker"] == "HT_ref_audio"
    assert params["prompt"] == "Hello world. The weather is nice today."

    # Verify end-to-end placement through core/flow/reference_turn and core/flow/placed_prompt
    # (shared by both pytorch/core/flow/vlm.py and triton/flow/vlm.py).
    resolved = {
        "global.mode": "audio",
        "global.task": params["task"],
        "global.speaker": params["speaker"],
        "global.prompt": params["prompt"],
    }
    monkeypatch.setattr(reference_turn, "_provided_sound", lambda sp, cp, res: np.zeros(160, dtype=np.float32))
    turn = reference_turn.reference_turn(topo, root, resolved)
    assert turn is not None
    assert turn.before == (defaults["read_aloud"]["before"],)
    assert turn.after == (defaults["read_aloud"]["after"],)
    assert isinstance(turn.sound, np.ndarray)

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(defaults=defaults),
        variable_resolver=SimpleNamespace(resolved=resolved),
    )
    messages = placed_prompt.conversation_of(ctx, topo["flow"], params["prompt"])
    assert messages == [{
        "role": "user",
        "content": "Please read the following content aloud. Hello world. The weather is nice today.",
    }]


def test_audio_speech_defaults_to_read_aloud_with_reference_audio(tmp_path, monkeypatch):
    _stub_run(monkeypatch)
    door, handler, calls, _ = _make_door(
        tmp_path, family="multimodal", topology=_speech_topology(with_speech=True), defaults=_voice_defaults()
    )
    out = routes.audio_speech(door, handler, {
        "model": "demo-model",
        "input": "Read this with my voice.",
        "reference_audio": _B64_WAV,
    })
    assert out == b"WAVDATA"
    assert len(calls) == 1
    assert calls[0][1]["task"] == reference_turn.READ_ALOUD
    assert "reference_audio" in calls[0][1]


def test_audio_speech_read_aloud_default_skipped_when_said_again(tmp_path, monkeypatch):
    """ORCH 32239: read_aloud must NOT be defaulted when input_audio is re-voiced (said_again=True)."""
    _stub_run(monkeypatch)
    topo = _speech_topology(with_speech=True, flow_type="tts_llm", gen_type="", speech_tokenizer=True)
    door, handler, calls, _ = _make_door(
        tmp_path, family="tts", topology=topo, defaults=_voice_defaults(with_read_aloud=True)
    )
    # Without input (pure voice conversion)
    out = routes.audio_speech(door, handler, {
        "model": "demo-model",
        "input_audio": _B64_WAV,
        "reference_audio": _B64_WAV,
    })
    assert out == b"WAVDATA"
    assert "task" not in calls[-1][1]

    # Even if input text is also present alongside input_audio (said_again=True)
    # and no voice/reference_audio is given (re-voiced in the model's own voice):
    # read_aloud must NOT be defaulted and no missing-voice 400 may fire.
    out2 = routes.audio_speech(door, handler, {
        "model": "demo-model",
        "input": "ignored text",
        "input_audio": _B64_WAV,
    })
    assert out2 == b"WAVDATA"
    assert "task" not in calls[-1][1]


def test_audio_speech_without_voice_on_read_aloud_model_refuses_about_voice_not_task(tmp_path, monkeypatch):
    """ORCH 32239: when the caller omits task and omits voice/reference_audio on a read_aloud model,
    the 400 error must talk about `voice` or `reference_audio`, never about `--task` or `read_aloud`."""
    _stub_run(monkeypatch)
    door, handler, calls, _ = _make_door(
        tmp_path, family="multimodal", topology=_speech_topology(with_speech=True), defaults=_voice_defaults()
    )
    with pytest.raises(errors.ApiError) as exc:
        routes.audio_speech(door, handler, {
            "model": "demo-model",
            "input": "Hello world.",
        })
    assert exc.value.status == 400
    assert exc.value.param in ("voice", "reference_audio")
    msg = str(exc.value).lower()
    assert "voice" in msg and "reference_audio" in msg
    assert "read_aloud" not in msg
    assert "--task" not in msg
    assert calls == []


# ---------------------------------------------------------------------------
# 2. Explicit task overrides, 400 validations, and unread task on TTS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("body_extra,expected_task", [
    ({"task": "default"}, "default"),
    ({"task": "omni", "language": "en"}, "omni"),
    ({"task": "audio_assistant", "language": "en"}, "audio_assistant"),
    ({"task": "read_aloud"}, "read_aloud"),
])
def test_audio_speech_explicit_task_overrides_default(tmp_path, monkeypatch, body_extra, expected_task):
    _stub_run(monkeypatch)
    door, handler, calls, _ = _make_door(
        tmp_path, family="multimodal", topology=_speech_topology(with_speech=True), defaults=_voice_defaults()
    )
    out = routes.audio_speech(door, handler, {
        "model": "demo-model",
        "input": "Hello.",
        "voice": "HT_ref_audio",
        **body_extra,
    })
    assert out == b"WAVDATA"
    assert calls[0][1]["task"] == expected_task


@pytest.mark.parametrize("bad_task", [123, True, False, "", "   ", ["read_aloud"], {"name": "read_aloud"}])
def test_audio_speech_rejects_non_string_or_empty_task(tmp_path, monkeypatch, bad_task):
    _stub_run(monkeypatch)
    door, handler, calls, _ = _make_door(
        tmp_path, family="multimodal", topology=_speech_topology(with_speech=True), defaults=_voice_defaults()
    )
    with pytest.raises(errors.ApiError) as exc:
        routes.audio_speech(door, handler, {
            "model": "demo-model",
            "input": "Hello.",
            "voice": "HT_ref_audio",
            "task": bad_task,
        })
    assert exc.value.status == 400
    assert exc.value.param == "task"
    assert calls == []


def test_audio_speech_rejects_unknown_task_and_missing_language(tmp_path, monkeypatch):
    _stub_run(monkeypatch)
    door, handler, calls, _ = _make_door(
        tmp_path, family="multimodal", topology=_speech_topology(with_speech=True), defaults=_voice_defaults()
    )
    with pytest.raises(errors.ApiError) as exc_unknown:
        routes.audio_speech(door, handler, {
            "model": "demo-model",
            "input": "Hello.",
            "voice": "HT_ref_audio",
            "task": "not_a_real_task",
        })
    assert exc_unknown.value.status == 400
    assert exc_unknown.value.param == "task"

    with pytest.raises(errors.ApiError) as exc_lang:
        routes.audio_speech(door, handler, {
            "model": "demo-model",
            "input": "Hello.",
            "voice": "HT_ref_audio",
            "task": "omni",
        })
    assert exc_lang.value.status == 400
    assert exc_lang.value.param == "language"

    # Explicit task=read_aloud without voice/reference_audio still refuses with 400
    with pytest.raises(errors.ApiError) as exc_no_voice:
        routes.audio_speech(door, handler, {
            "model": "demo-model",
            "input": "Hello.",
            "task": "read_aloud",
        })
    assert exc_no_voice.value.status == 400
    assert exc_no_voice.value.param == "reference_audio"
    assert calls == []


def test_audio_speech_ignores_task_on_tts_model_that_does_not_read_it(tmp_path, monkeypatch, caplog):
    _stub_run(monkeypatch)
    topo = {"flow": {"type": "tts_phoneme"}, "components": {}}
    door, handler, calls, _ = _make_door(tmp_path, family="tts", topology=topo, defaults={})
    with caplog.at_level(logging.INFO, logger=routes._log.name):
        out = routes.audio_speech(door, handler, {
            "model": "demo-model",
            "input": "Hello world.",
            "task": "read_aloud",
        })
    assert out == b"WAVDATA"
    assert len(calls) == 1
    assert "task" not in calls[0][1]
    assert any("task" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 3. Multimodal without flow.speech: capabilities, CLI gate, 409 Conflict;
#    multimodal with flow.speech and tts without flow.speech remain served.
# ---------------------------------------------------------------------------

def test_multimodal_without_flow_speech_omits_audio_and_refuses_cli_and_http_409(tmp_path, monkeypatch):
    _stub_run(monkeypatch)
    topo = _speech_topology(with_speech=False, gen_type="autoregressive_text")
    door, handler, calls, root = _make_door(tmp_path, family="multimodal", topology=topo, defaults={})

    caps = describe_container_capabilities(root)
    assert "audio" not in caps["modes"]["supported"]
    assert "text" in caps["modes"]["supported"]

    with pytest.raises(_PlanGateRefusal) as cli_exc:
        _check_build_mode_gates(root, "demo-model", "multimodal", "audio")
    assert "topology.flow.speech" in str(cli_exc.value)

    with pytest.raises(errors.ApiError) as http_exc:
        routes.audio_speech(door, handler, {"model": "demo-model", "input": "Hello."})
    assert http_exc.value.status == 409
    assert http_exc.value.code == "model_does_not_serve_endpoint"
    assert "topology.flow.speech" in str(http_exc.value)
    assert calls == []


def test_multimodal_with_flow_speech_keeps_audio_and_serves_200(tmp_path, monkeypatch):
    _stub_run(monkeypatch)
    topo = _speech_topology(with_speech=True, gen_type="autoregressive_text")
    door, handler, calls, root = _make_door(tmp_path, family="multimodal", topology=topo, defaults={})

    caps = describe_container_capabilities(root)
    assert "audio" in caps["modes"]["supported"]

    _check_build_mode_gates(root, "demo-model", "multimodal", "audio")

    out = routes.audio_speech(door, handler, {"model": "demo-model", "input": "Hello."})
    assert out == b"WAVDATA"
    assert len(calls) == 1
    assert calls[0][1]["mode"] == "audio"
    assert "task" not in calls[0][1]


def test_tts_without_flow_speech_keeps_audio_and_serves_200(tmp_path, monkeypatch):
    _stub_run(monkeypatch)
    topo = {"flow": {"type": "tts_phoneme"}, "components": {}}
    door, handler, calls, root = _make_door(tmp_path, family="tts", topology=topo, defaults={})

    caps = describe_container_capabilities(root)
    assert "audio" in caps["modes"]["supported"]

    _check_build_mode_gates(root, "demo-model", "tts", "audio")

    out = routes.audio_speech(door, handler, {"model": "demo-model", "input": "Hello."})
    assert out == b"WAVDATA"
    assert len(calls) == 1
