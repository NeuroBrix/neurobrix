"""An answer of a text family with no visible text is a failed run, never a success printed as nothing.

Granite 3.1 on the Triton branch (2026-12-21) ended its answer at once under a wrong precision record: the run exited 0,
printed an empty line and wrote a 0-byte file, and only reading the file showed it. The cold run, the warm daemon's
answer and each `--turns` turn now refuse it alike (`run._empty_answer`), naming the tokens generated.

What this test would do if the code were wrong: an empty or blank answer accepted (red), a real answer refused (red),
the warm client printing an empty answer and returning success (red)."""
from __future__ import annotations

import types

import pytest


@pytest.mark.parametrize("text, tokens", [(None, 0), ("", 0), ("", 3), ("  \n\t", 5)])
def test_no_visible_text_is_refused(text, tokens):
    from neurobrix.cli.commands import run as R
    why = R._empty_answer(text, tokens)
    assert why
    if text is not None:
        assert f"{tokens} token(s)" in why


@pytest.mark.parametrize("text", ["1. Deterministic", " a", "\n0\n"])
def test_visible_text_is_an_answer(text):
    from neurobrix.cli.commands import run as R
    assert R._empty_answer(text, 7) is None


def _warm(monkeypatch, answer, audio=None, seen=None):
    from neurobrix.cli.commands import run as R
    from neurobrix.serving import client as C

    class _Client:
        @staticmethod
        def is_running():
            return True

        @staticmethod
        def get_pid():
            return 1

        def connect(self):
            pass

        def status(self):
            return {"model": "org/m", "family": "llm", "state": "ready"}

        def close(self):
            pass

        def generate(self, **kw):
            (seen if seen is not None else {}).update(kw)
            return answer
    monkeypatch.setattr(C, "DaemonClient", _Client)
    args = types.SimpleNamespace(model="org/m", prompt="p", output=None, mode=None, speaker=None, seed=None,
                                 audio=audio, steps=None, cfg=None, temperature=None, repetition_penalty=None, presence_penalty=None,
                                 top_k=None, top_p=None, max_tokens=None, chat_mode=None, height=None, width=None)
    return R._try_warm_path(args)


def test_the_warm_client_refuses_an_empty_answer(monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        _warm(monkeypatch, {"text": "", "tokens": 2, "timing": {"total_s": 0.1}})
    assert e.value.code == 1
    assert capsys.readouterr().out == ""


def test_the_warm_client_prints_a_real_answer(monkeypatch, capsys):
    assert _warm(monkeypatch, {"text": "hello", "tokens": 2, "timing": {"total_s": 0.1}}) is True
    assert "hello" in capsys.readouterr().out


class _Tok:
    def __init__(self, text):
        self._text = text

    def decode(self, ids, skip_special_tokens=True):
        return self._text


def _executor(text):
    return types.SimpleNamespace(modules={"tokenizer": _Tok(text)}, variable_resolver=None,
                                 pkg=types.SimpleNamespace(defaults={"chat_mode": False}))


def test_the_cold_run_refuses_an_empty_answer_and_writes_nothing(tmp_path, capsys):
    from neurobrix.cli.commands import run as R
    written = []
    args = types.SimpleNamespace(output=str(tmp_path / "a.txt"), model="m")
    rc = R.finish_text(args, {"output_tokens": [0]}, _executor(""), None, "llm", None,
                       lambda *a, **k: written.append(a))
    assert rc == 1 and not written and capsys.readouterr().out == ""


def test_the_cold_run_prints_a_real_answer(capsys):
    from neurobrix.cli.commands import run as R
    args = types.SimpleNamespace(output=None, model="m")
    assert R.finish_text(args, {"output_tokens": [5, 6]}, _executor("an answer"), None, "llm", None, None) == 0
    assert "an answer" in capsys.readouterr().out


def _turns(monkeypatch, capsys, text):
    """`neurobrix run --turns` played on one turn: the session module's own turn replaced by a call of the run's
    `generate`, the executor answering `text`. Returns the exit code and what the run printed."""
    from neurobrix.cli.commands import run as R
    from neurobrix.serving import session as S
    monkeypatch.setattr(S, "session_ceiling", lambda kv_plan: (64, "the test plan"))

    class _Session:
        def __init__(self, **kw):
            self.messages, self.compact = [], kw["compact"]
    monkeypatch.setattr(S, "ConversationSession", _Session)
    monkeypatch.setattr(S, "play_turn", lambda session, message, max_tokens, generate: {
        **generate([1, 2], None, max_tokens),
        "kv": {"prompt": 2, "matched": 0, "prefilled": 2, "padded": 0, "held": 3}})
    executor = _executor(text)
    executor.mode = "triton"
    executor.setup = lambda: None
    executor.execute = lambda inputs, kv_session=None: {"output_tokens": [0]}
    pkg = types.SimpleNamespace(defaults={"chat_mode": False, "context": {"keeps": True}},
                                manifest={"family": "llm"})
    args = types.SimpleNamespace(profile_kernels=None, system=None, max_tokens=4)
    from neurobrix.core.runtime import run_timings
    run_timings.reset()
    run_timings.open_container()
    try:
        with pytest.raises(SystemExit) as e:
            R.play_turns(args, ["hi"], executor, pkg, types.SimpleNamespace(kv_cache_plan=object()), {},
                         lambda: None)
    finally:
        run_timings.reset()
    return e.value.code, capsys.readouterr().out


def test_a_turn_with_a_blank_answer_fails_the_run(monkeypatch, capsys):
    code, out = _turns(monkeypatch, capsys, "  \n")
    assert code == 1
    assert "ZERO FALLBACK" in out and "1 token(s)" in out
    assert "[Assistant 1]" not in out


def test_a_turn_with_a_real_answer_is_printed(monkeypatch, capsys):
    code, out = _turns(monkeypatch, capsys, "an answer")
    assert code == 0
    assert "[Assistant 1] an answer" in out


def test_the_applied_precision_record_is_said_at_info(tmp_path, monkeypatch, caplog):
    """Which precision record a run applied is an INFO line, never a debug detail: Granite's second run answered
    nothing and only -vv showed it ran under a record."""
    import json
    import logging
    from neurobrix.core.dtype import calibration as cal
    from neurobrix.core.runtime.precision_contract import resolve
    monkeypatch.delenv("NBX_ACTIVATIONS_FP16_SAFE", raising=False)
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    dag = {"ops": {"aten.mm::0": {"op_type": "aten::mm", "input_tensor_ids": ["x", "w"],
                                  "output_tensor_ids": ["y"]}},
           "execution_order": ["aten.mm::0"], "output_tensor_ids": ["y"]}
    cache = tmp_path / "M"
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({"model_name": "M", "components": {"model": {}}}))
    cal.CalibrationRecord.build("M", "model", dag, {"aten.mm::0": 4.0}, stimulus={}, passes=1,
                                reference="conservative").save(cal.store_path("M", "model"))
    caplog.set_level(logging.DEBUG, logger="neurobrix")
    safe, _, _ = resolve(str(cache), "model", dag, compute_dtype="float16")
    assert safe is True
    said = [r for r in caplog.records if "precision contract from calibration" in r.getMessage()]
    assert said and all(r.levelno == logging.INFO for r in said)


def test_the_sound_to_read_reaches_the_daemon_by_its_whole_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = {}
    assert _warm(monkeypatch, {"text": "hello", "tokens": 2, "timing": {"total_s": 0.1}}, audio="said.wav", seen=seen) is True
    assert seen["audio_path"] == str(tmp_path.resolve() / "said.wav")
