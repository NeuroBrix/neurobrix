"""`neurobrix run --turns` states each turn's own timings: its time to first token, its rate, its time per token.

The Dell's campaign (D10): from the second turn on, the [Timings] line repeated the first turn's time to first token.
The run ledger keeps the FIRST instant of each mark since it was opened (core/runtime/phase_trace), and the turns of
one process shared one ledger: every turn read turn 1's request start and first token, beside its own token tally.

The real `play_turns` runs here on a stand-in executor that emits its tokens through the engines' one emit site, on a
clock the test sets, so each turn's true figures are known. What this test does if the code is wrong: the second turn
says turn 1's 1.000 s to its first token instead of its own 3.000 s (red on main); a turn's steady step is another
turn's, or its first steps' one-time work (red on main: the line has no step_ms).
"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import pytest

from neurobrix import decode_progress
from neurobrix.cli.commands.run import play_turns
from neurobrix.core.runtime import run_timings

NOW = [0.0]
# per turn: (seconds before its first token, the seconds of each decode step after it)
TURNS = [(1.0, [1.0]), (3.0, [1.0, 1.0])]


class _Tokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **_):
        return [ord(c) for m in messages for c in m["content"]] + [1]


class _Executor:
    modules = {"tokenizer": _Tokenizer()}

    def __init__(self):
        self.turn = 0

    def setup(self):
        pass

    def execute(self, inputs, kv_session=None):
        to_first, steps = TURNS[self.turn]
        self.turn += 1
        NOW[0] += to_first
        for i, step in enumerate([0.0] + steps):
            NOW[0] += step
            decode_progress.emit(i, i + 1, 100 + i, i == len(steps))      # the request ends at its last token
        ids = inputs["global.input_token_ids"]
        kv_session.record(ids, 0, len(ids), len(ids), 0)
        return {"global.transcription": "ok"}


def _turn_lines(monkeypatch, capsys):
    """Every turn's [Timings] line, parsed: TURNS played through the real `play_turns`."""
    monkeypatch.setattr(time, "monotonic", lambda: NOW[0])
    NOW[0] = 0.0
    run_timings.open_container()
    NOW[0] = 10.0
    args = SimpleNamespace(model="stand-in", system=None, max_tokens=8)
    pkg = SimpleNamespace(manifest={"family": "llm"}, defaults={"max_tokens": 8, "context": {"keeps": True}})
    plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=4096, max_cache_len=4096))

    def drain():
        NOW[0] += 5.0                                   # the time between two turns: never a turn's own

    with pytest.raises(SystemExit) as done:
        play_turns(args, ["hello", "and then?"], _Executor(), pkg, plan, {}, drain)
    assert done.value.code == 0
    return [run_timings.parse_line(line) for line in capsys.readouterr().out.splitlines()
            if line.startswith(run_timings.TAG)]


def test_each_turn_states_its_own_time_to_first_token(monkeypatch, capsys):
    lines = _turn_lines(monkeypatch, capsys)
    assert [(t["ttft_s"], t["tokens"]) for t in lines] == [(1.0, 2), (3.0, 3)], lines
    assert lines[1]["tpot_ms"] == pytest.approx(1000.0) and lines[1]["tok_s"] == pytest.approx(3 / 5), lines[1]
    assert lines[1]["load_s"] == pytest.approx(0.0), "a later turn loads nothing: its load time is its own"


def test_each_turn_states_its_own_steady_step(monkeypatch, capsys):
    """Turn 1 decodes at 0.2 s a step; turn 2's first steps carry one-time work (2 s, 1 s, 0.5 s), then 0.1 s a step:
    turn 2's tpot rises with that work, its step_ms is its own steady 0.1 s, never turn 1's 0.2 s."""
    monkeypatch.setattr(sys.modules[__name__], "TURNS", [(1.0, [0.2] * 8), (3.0, [2.0, 1.0, 0.5] + [0.1] * 8)])
    lines = _turn_lines(monkeypatch, capsys)
    assert [t["step_ms"] for t in lines] == [pytest.approx(200.0), pytest.approx(100.0)], lines
    assert lines[1]["tpot_ms"] == pytest.approx(1000.0 * 4.3 / 11, abs=0.005), "tpot averages turn 2's one-time work in"


def test_play_turns_refuses_profile_kernels_on_pytorch_mode_before_any_turn():
    ex = _Executor()
    ex.mode = "compiled"
    args = SimpleNamespace(model="stand-in", system=None, max_tokens=8, profile_kernels="")
    pkg = SimpleNamespace(manifest={"family": "llm"}, defaults={"max_tokens": 8, "context": {"keeps": True}})
    plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=4096, max_cache_len=4096))
    with pytest.raises(RuntimeError, match="--profile-kernels"):
        play_turns(args, ["hello"], ex, pkg, plan, {}, lambda: None)
    assert ex.turn == 0
