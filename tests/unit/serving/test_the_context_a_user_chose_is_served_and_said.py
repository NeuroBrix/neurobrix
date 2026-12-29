"""What a user chooses about the context is what is served, and it is said: a running daemon answers a request only in
the KV format it was started with; the start line states what the machine holds of the model's window; `--no-compact`
refuses a conversation past it, and compacts nothing, at every door; a one-shot run says it ignores `--hicache-*`.

What this test does if the code is wrong: the daemon cells fail when `get_status` does not state the format, or the
client reuses a daemon in another one; the `--no-compact` cells fail when one door still writes a summary; the last
ones when the start line or the ignored options are not said.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace as NS

import pytest

from neurobrix import decode_progress
from neurobrix.cli import create_parser
from neurobrix.cli.commands import run as run_command
from neurobrix.cli.commands.serve import _can_reuse_daemon, _daemon_swap_reason, kv_runtime_kwargs_from
from neurobrix.core.runtime import run_timings
from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
from neurobrix.serving import engine as engine_module
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.session import ConversationSession, context_line, play_turn
from tests.unit.cli.test_serve_default_options_turns_output_and_timeout import _base_args
from tests.unit.serving.test_a_conversation_past_its_ceiling_is_compacted_and_said import POLICY, _Model, _Tokenizer

REFUSED = pytest.raises(ContextLengthExceeded, match="--no-compact")


def _status(monkeypatch, kv_opts):
    monkeypatch.setattr(engine_module, "daemon_identity", lambda: {})
    e = object.__new__(InferenceEngine)
    e.__dict__.update(model_name="m", hardware_id="v100-16g", _family="llm", _is_loaded=True, _device="cpu",
                      _kv_opts=kv_opts, mode="compiled", max_context=None, _warm_serving=True, _speculative="none",
                      _quantize_weights="none", _drop_original_weights=False, _plan=None, _session=None, _executor=None,
                      one_name=lambda: "m", get_loaded_components=lambda: {})
    return e.get_status()


@pytest.mark.parametrize("served", ["none", "int8", "fp8", "int4_asymmetric"])
@pytest.mark.parametrize("asked", ["none", "int8", "fp8", "int4_asymmetric"])
def test_a_daemon_is_reused_only_in_the_format_asked(monkeypatch, served, asked):
    st = _status(monkeypatch, {"kv_quant": served})
    assert st["kv_quant"] == served
    wanted = kv_runtime_kwargs_from(NS(kv_quant=asked))
    assert _can_reuse_daemon(st, "m", "compiled", None, None, wanted) is (served == asked)
    if served != asked:
        assert f"{served} -> {asked}" in _daemon_swap_reason(st, "m", "m", "compiled", None, None, wanted)


@pytest.mark.parametrize("served,asked", [(True, False), (False, True), (True, True), (False, False)])
def test_a_daemon_is_reused_only_with_the_same_word_on_compaction(monkeypatch, served, asked):
    st = _status(monkeypatch, {"no_compact": served})
    wanted = kv_runtime_kwargs_from(NS(no_compact=asked))
    assert _can_reuse_daemon(st, "m", "compiled", None, None, wanted) is (served == asked)


def test_the_warm_client_carries_the_option_from_the_command_line():
    from neurobrix.cli import create_parser
    args = create_parser().parse_args(["run", "--model", "m", "--prompt", "p", "--kv-quant", "int8", "--no-compact"])
    assert kv_runtime_kwargs_from(args) == {"kv_quant": "int8", "no_compact": True}


def test_a_kept_conversation_is_refused_at_its_limit_and_left_as_written():
    s = ConversationSession(_Tokenizer(), 50, "the card", POLICY, compact=False)
    s.messages.append({"role": "system", "content": "SYS"})
    model = _Model()
    for msg in ("a" * 10, "b" * 10, "c" * 10):
        play_turn(s, msg, 4, model)
    before = [dict(m) for m in s.messages]
    with REFUSED:
        play_turn(s, "d" * 10, 4, model)
    assert s.messages == before and [kind for kind, _ in model.calls] == ["turn"] * 3


def _engine(no_compact):
    e = InferenceEngine.__new__(InferenceEngine)
    e.max_context, e._family, e._agent_kv = None, "llm", None
    e._kv_opts = {"no_compact": no_compact}
    e._executor = NS(modules={"tokenizer": _Tokenizer()}, kv_tier=None)
    e._pkg = NS(defaults={"lm_config": {"max_position_embeddings": 64},
                          "context": {"keeps": True, "compaction": POLICY}})
    e._plan = NS(kv_cache_plan=NS(session_reach=64, max_cache_len=64))
    e._generated = []

    def generate(token_ids, decode, kv_session=None, constraint=None):
        e._generated.append(len(token_ids))
        return {"token_ids": [7], "text": "S"}
    e._generate_from_token_ids = generate
    return e


LONG = [{"role": "user", "content": "a" * 30}, {"role": "assistant", "content": "b" * 20},
        {"role": "user", "content": "c" * 20}]


@pytest.mark.parametrize("door", [
    lambda e: e.check_context(LONG, max_tokens=4),
    lambda e: e.complete_turn(LONG, max_tokens=4),
    lambda e: next(e.complete_turn_steps(LONG, max_tokens=4)),
], ids=["the HTTP check", "one request", "a request beside others"])
def test_a_request_with_its_history_past_the_limit_is_refused_over_http(door):
    e = _engine(no_compact=True)
    with REFUSED:
        door(e)
    assert e._generated == [], "no summary was written"


def test_the_same_request_is_compacted_without_the_option():
    e = _engine(no_compact=False)
    assert e.check_context(LONG, max_tokens=4) is None
    assert e.complete_turn(LONG, max_tokens=4)["compaction"]["compacted_messages"] >= 1


def _chat_until_past_the_limit(no_compact):
    e = _engine(no_compact)
    e._session = None
    for _ in range(4):
        e.chat("a" * 20, max_tokens=4)
    return e


def test_a_served_chat_past_the_limit_is_refused():
    with REFUSED:
        _chat_until_past_the_limit(no_compact=True)


def test_the_same_chat_is_compacted_without_the_option():
    e = _chat_until_past_the_limit(no_compact=False)
    assert len(e._generated) > 4, "a summary was written beside the four answers"


@pytest.mark.parametrize("chosen", ["none", "int8", "fp8", "int4_asymmetric"])
def test_a_session_and_a_run_ask_their_plan_in_the_format_chosen(tmp_path, chosen):
    (tmp_path / "topology.json").write_text('{"flow": {"type": "autoregressive"}, "components": {}}')
    e = InferenceEngine.__new__(InferenceEngine)
    e._kv_opts, e._topo_path = {"kv_quant": chosen}, tmp_path / "topology.json"
    e.max_context, e._quantize_weights, e._speculative = None, None, None
    assert e._served_input_config({"family": "llm"}, {}, tmp_path).kv_quant == chosen
    args = create_parser().parse_args(["run", "--model", "m", "--prompt", "p", "--max-tokens", "4", "--kv-quant", chosen])
    assert run_command.request_input_config(args, {"family": "llm", "model_name": "m"}, "llm", tmp_path).kv_quant == chosen


class _Executor:
    modules = {"tokenizer": _Tokenizer()}

    def __init__(self):
        self.asked = []

    def setup(self):
        pass

    def execute(self, inputs, kv_session=None):
        ids = inputs["global.input_token_ids"]
        self.asked.append(len(ids))
        decode_progress.emit(0, 1, 100, False)
        decode_progress.emit(1, 2, 101, True)
        kv_session.record(ids, 0, len(ids), len(ids), 0)
        return {"global.transcription": "ok"}


def _turns(no_compact, turns):
    run_timings.open_container()
    ex = _Executor()
    pkg = NS(manifest={"family": "llm"}, defaults={"max_tokens": 8, "context": {"keeps": True, "compaction": POLICY},
                                                   "lm_config": {"max_position_embeddings": 4096}})
    plan = NS(kv_cache_plan=NS(session_reach=64, max_cache_len=64))
    args = NS(model="m", system=None, max_tokens=8, no_compact=no_compact)
    try:
        run_command.play_turns(args, turns, ex, pkg, plan, {}, lambda: None)
    except SystemExit as done:
        return ex, done.code
    except ContextLengthExceeded as refusal:
        return ex, str(refusal)


def test_run_turns_says_its_context_and_refuses_past_it(capsys):
    ex, end = _turns(True, ["a" * 25, "b" * 25, "c" * 25])
    said = capsys.readouterr()
    assert end != 0 and "--no-compact" in f"{end}{said.out}{said.err}"
    assert len(ex.asked) < 3, "neither the turn past the limit nor a summary ran"
    assert "64" in said.out and "refused (--no-compact)" in said.out


def test_run_turns_says_a_longer_conversation_is_compacted(capsys):
    _turns(False, ["hello"])
    assert "a longer conversation is compacted" in capsys.readouterr().out


def test_the_start_line_states_the_reach_against_the_window():
    line = context_line(10000, 32768, True)
    assert "10,000" in line and "32,768" in line and "compacted" in line and "--no-compact" in line
    assert "refused (--no-compact)" in context_line(10000, 32768, False)
    whole = context_line(32768, 32768, True)
    assert "whole context" in whole and "32,768" in whole


def test_the_served_engine_states_its_context_line(monkeypatch):
    e = _engine(no_compact=True)
    monkeypatch.setattr(InferenceEngine, "holds_decode_session", lambda self: True)
    e._pkg.defaults["lm_config"]["max_position_embeddings"] = 4096
    assert e.context_line() == context_line(64, 4096, False)


@pytest.mark.parametrize("kw,said", [
    ({"hicache_l2_mb": 512}, ["--hicache-l2-mb ignored"]), ({"hicache_l3_dir": "/x"}, ["--hicache-l3-dir ignored"]),
    ({"hicache_l2_mb": 512, "hicache_l3_dir": "/x"}, ["--hicache-l2-mb and --hicache-l3-dir ignored"]), ({}, [])])
def test_a_one_shot_run_says_once_that_it_ignores_the_prefix_cache_options(monkeypatch, caplog, kw, said):
    monkeypatch.setattr("neurobrix.serving.client.DaemonClient.another_is_running", lambda *a, **k: False)
    logging.getLogger("neurobrix").propagate = True
    with caplog.at_level(logging.INFO):
        run_command._dispatch_served_or_guard_ephemeral(_base_args(ephemeral=True, **kw), None)
    lines = [r.getMessage() for r in caplog.records if "--hicache-" in r.getMessage()]
    assert len(lines) == len(said) and all(part in line for part, line in zip(said, lines)), lines
