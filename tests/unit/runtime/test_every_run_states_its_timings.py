"""Every `neurobrix run` states its timings on one parseable line, in both engines.

The line is read from hooks the engines already carry - the phase ledger (container open,
request begin/end, `flow.first_token`, the load spans of setup and weight loads) and the
per-token tally of `decode_progress` - never from a parallel timer. A value the run does not
define is `na`, never a number. On a CLI that stopped printing the line, or a producer whose
line the parser cannot read back, these fail.

The steady step (`step_ms`): a run whose first decode steps carry one-time work (an engine's
warm-up and capture, the first sample) has a tpot_ms that rises with that work (it averages
every step) and a step_ms that does not (the median from `STEADY_FROM_STEP`). Two A/Bs read a
moved tpot_ms as a moved decode (2026-12-15, Qwen2.5-Coder-7B: 600 and 199 ms for steps 1 and 2,
53 ms after). Red on main: the line has no step_ms.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from neurobrix import decode_progress
from neurobrix.core.runtime import phase_trace, run_timings as RT

SRC = Path(RT.__file__).resolve().parents[3]


def _instants(first, steps):
    """Every token's instant: the first at `first`, each next one a step later."""
    out = [first]
    for s in steps:
        out.append(out[-1] + s)
    return tuple(out)


def test_a_decoding_run_states_load_ttft_tpot_and_rate():
    # open 0, begin 10, a 2 s weight load inside the request (10..12), first token 13, last 16
    t = RT.compute(t_open=0.0, t_begin=10.0, t_end=17.0, load_spans=[(10.0, 12.0), (10.5, 11.0)],
                   t_first=13.0, t_tokens=(13.0, 14.0, 15.0, 16.0))
    assert t["load_s"] == pytest.approx(12.0), "container to request + the load inside it"
    assert t["ttft_s"] == pytest.approx(1.0), "the load is never time to first token"
    assert t["tpot_ms"] == pytest.approx(1000.0), "three decode steps in three seconds"
    assert t["tok_s"] == pytest.approx(1.0), "four tokens over a four-second generation wall"
    assert (t["tokens"], t["first"]) == (4, "token")


def test_a_run_without_tokens_is_timed_to_its_output_and_says_na():
    t = RT.compute(0.0, 5.0, 9.0, [(5.0, 6.0)], None, ())
    assert t["load_s"] == pytest.approx(6.0)
    assert t["ttft_s"] == pytest.approx(3.0)
    assert t["first"] == "output"
    assert t["tpot_ms"] is None and t["step_ms"] is None and t["tok_s"] is None and t["tokens"] is None
    line = RT.format_line(t)
    assert line == "[Timings] load_s=6.000 ttft_s=3.000 tpot_ms=na step_ms=na tok_s=na tokens=na first=output"


def test_a_single_token_has_no_per_token_time():
    t = RT.compute(0.0, 1.0, 3.0, [], 2.0, (2.0,))
    assert t["tpot_ms"] is None and t["step_ms"] is None and t["tokens"] == 1 and t["tok_s"] == pytest.approx(1.0)


def test_tokens_without_a_first_token_mark_are_refused():
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        RT.compute(0.0, 1.0, 3.0, [], None, (1.5, 1.8, 2.0))


def test_the_line_is_read_back_by_the_one_parser():
    t = RT.compute(0.0, 10.0, 17.0, [(10.0, 12.0)], 13.0, (13.0, 14.0, 15.0, 16.0))
    line = RT.format_line(t)
    assert line == "[Timings] load_s=12.000 ttft_s=1.000 tpot_ms=1000.00 step_ms=na tok_s=1.00 tokens=4 first=token"
    log = f"[Timing] Total execution: 7.00s\n{line}\n[Output] Generated 4 tokens\n"
    assert RT.parse_line(log) == {"load_s": 12.0, "ttft_s": 1.0, "tpot_ms": 1000.0, "step_ms": None, "tok_s": 1.0,
                                  "tokens": 4, "first": "token"}
    assert RT.parse_line("no line here\n") is None
    with pytest.raises(ValueError, match="lacks"):
        RT.parse_line("[Timings] load_s=1.000 ttft_s=na\n")


def test_one_time_work_in_the_first_decode_steps_moves_tpot_and_not_the_steady_step():
    """The probe's shape (Qwen2.5-Coder-7B, 2026-12-15): steps 1 and 2 carry the warm-up, the capture and the first
    sample, every later step is the decode. Two runs alike but for that one-time work: tpot_ms moves, step_ms does
    not. What this test does if the code is wrong: no step_ms (main), or a step_ms that averages the first steps."""
    steady = [0.053] * 60
    plain = RT.compute(0.0, 1.0, 9.0, [], 2.0, _instants(2.0, [0.053, 0.053] + steady))
    burdened = RT.compute(0.0, 1.0, 9.0, [], 2.0, _instants(2.0, [0.600, 0.199] + steady))
    assert burdened["tpot_ms"] > plain["tpot_ms"] + 10.0, "tpot averages the one-time work in"
    assert burdened["step_ms"] == pytest.approx(53.0) and plain["step_ms"] == pytest.approx(53.0)
    assert RT.parse_line(RT.format_line(burdened))["step_ms"] == pytest.approx(53.0)


def test_the_steady_step_starts_at_the_first_step_both_engines_replay():
    """Steps 1 to 3 are each engine's one-time work (PyTorch: warm-up, capture; Triton: measure, record, verify), step
    4 the first replay on both: a run of three slow steps and one steady step says the steady one."""
    assert RT.STEADY_FROM_STEP == 4
    t = RT.compute(0.0, 1.0, 9.0, [], 2.0, _instants(2.0, [1.0, 1.0, 1.0, 0.05]))
    assert t["step_ms"] == pytest.approx(50.0)
    assert RT.compute(0.0, 1.0, 9.0, [], 2.0, _instants(2.0, [1.0, 1.0, 1.0]))["step_ms"] is None, \
        "no step from STEADY_FROM_STEP: na, never a number"


def test_a_load_inside_a_steady_step_is_not_decode_time():
    """A weight loaded between two tokens (a streamed layer, a component swapped in) is load time: removed from the
    step it falls in, as from tpot_ms. Two of the three steady steps hold a 2 s load, so a median that kept them would
    read 2050 ms."""
    tokens = _instants(2.0, [0.1, 0.1, 0.1, 2.05, 2.05, 0.05])     # steps 4 and 5 each hold a 2 s load
    t = RT.compute(0.0, 1.0, 9.0, [(2.325, 4.325), (4.375, 6.375)], 2.0, tokens)
    assert t["step_ms"] == pytest.approx(50.0)


def test_the_steady_step_is_the_median_so_one_late_stall_does_not_move_it():
    """One-time work can land after the warm-up too (a recapture for a new step key, a collector pause): the steady
    step is the MEDIAN of its window, so one 500 ms stall among nine 50 ms steps leaves it at 50 ms (a mean would read
    95 ms)."""
    tokens = _instants(2.0, [0.6, 0.2, 0.05] + [0.05] * 4 + [0.5] + [0.05] * 5)
    t = RT.compute(0.0, 1.0, 9.0, [], 2.0, tokens)
    assert t["step_ms"] == pytest.approx(50.0)


def test_a_line_of_an_older_tree_reads_its_steady_step_none():
    """An A/B reads its base tree's logs: their line has no step_ms, read None; any other field missing is refused."""
    old = "[Timings] load_s=12.000 ttft_s=1.000 tpot_ms=1000.00 tok_s=1.00 tokens=4 first=token\n"
    assert RT.parse_line(old)["step_ms"] is None and RT.parse_line(old)["tpot_ms"] == 1000.0
    with pytest.raises(ValueError, match="lacks"):
        RT.parse_line("[Timings] load_s=12.000 ttft_s=1.000 step_ms=50.00 tok_s=1.00 tokens=4 first=token\n")


def test_the_hooks_fill_the_ledger_the_line_is_read_from():
    """The real hooks, end to end: the CLI's marks, a load span, the per-token emit site."""
    RT.open_container()
    with phase_trace.load_span():
        pass
    RT.begin_request()
    with phase_trace.load_span():
        pass
    for i in range(3):
        decode_progress.emit(i, i + 1, 100 + i, i == 2)
    RT.end_request()
    t = RT.measured()
    assert phase_trace.first(RT.FIRST_TOKEN) is not None, "the first emit stamps flow.first_token"
    assert t["tokens"] == 3 and t["first"] == "token" and t["step_ms"] is None
    assert t["tpot_ms"] is not None and t["tok_s"] is not None
    assert RT.parse_line(RT.format_line(t))["tokens"] == 3
    # a fresh request starts a fresh tally: no token of the previous one is counted
    RT.open_container()
    RT.begin_request()
    RT.end_request()
    assert RT.measured()["first"] == "output"


def test_the_emit_site_keeps_every_token_s_instant_and_a_withheld_decode_leaves_them(monkeypatch):
    """The steady step is read from the one tally the emit site already keeps: every token's instant on the same clock
    as the first-token mark; a withheld decode (a serving turn's summary) adds none."""
    now = [100.0]
    monkeypatch.setattr(decode_progress.time, "monotonic", lambda: now[0])
    RT.open_container()
    RT.begin_request()
    for i, step in enumerate([0.6, 0.2, 0.05, 0.05, 0.05, 0.05]):
        decode_progress.emit(i, i + 1, 100 + i, False)
        now[0] += step
    with decode_progress.withheld():
        decode_progress.emit(0, 1, 7, True)
    decode_progress.emit(6, 7, 106, True)
    RT.end_request()
    assert decode_progress.tally()["at"] == _instants(100.0, [0.6, 0.2, 0.05, 0.05, 0.05, 0.05])
    assert RT.measured()["step_ms"] == pytest.approx(50.0)


def _cmd_run_calls():
    tree = ast.parse((SRC / "neurobrix" / "cli" / "commands" / "run.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "cmd_run")
    return [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)]


def test_the_run_command_prints_the_line_after_the_request():
    calls = _cmd_run_calls()
    printed = [c for c in calls if c.startswith("log.debug(run_timings.format_line(run_timings.measured())")]
    assert printed, "cmd_run must say the [Timings] line (a debug line: the gate runs with NBX_LOG=debug), for every engine, after the request"
    for hook in ("run_timings.open_container()", "run_timings.begin_request()", "run_timings.end_request()"):
        assert hook in calls, f"cmd_run lost the {hook} mark the line is read from"


def test_every_decoding_flow_reaches_the_emit_site_on_both_engines():
    """R30: the first-token mark and the tally come from ONE site, reached from each engine."""
    for rel in ("pytorch/core/module/autoregressive/generator.py", "triton/generator.py",
                "pytorch/core/flow/encoder_decoder.py", "triton/flow/encoder_decoder.py",
                "pytorch/core/flow/vlm.py", "triton/flow/vlm.py"):
        text = (SRC / "neurobrix" / rel).read_text()
        assert "decode_progress.emit(" in text, rel
    for rel in ("pytorch/core/flow/audio_llm.py", "triton/flow/audio_llm.py"):
        assert "decode_progress.record(" in (SRC / "neurobrix" / rel).read_text(), rel


def test_the_peak_line_round_trips_and_says_na():
    """Rule 3 (2026-10-26): every run states its device peak on its own line; producer and parser are one pair.
    What this test would do if the code were wrong: a peak lost or invented - RED."""
    from neurobrix.core.runtime import run_timings as rt
    assert rt.parse_peak("x\n" + rt.format_peak(14290.4) + "\n") == 14290.0
    assert rt.parse_peak(rt.format_peak(None)) is None
    import pytest
    with pytest.raises(ValueError, match="no \\[Peak\\] line"):
        rt.parse_peak("[Timings] load_s=1.0")


def test_a_second_request_does_not_count_the_first_ones_tokens():
    """Two requests of one process (a daemon, `run --turns`): the second opens its own tally, so its token count and
    first token are its own, never the first request's carried over."""
    RT.reset()
    RT.begin_request()
    for step in range(3):
        decode_progress.record(step, step + 1, 7, False)
    RT.end_request()
    assert decode_progress.tally()["n"] == 3
    RT.begin_request()
    assert decode_progress.tally()["n"] == 0
    decode_progress.record(0, 1, 7, True)
    assert decode_progress.tally()["n"] == 1
    RT.reset()
