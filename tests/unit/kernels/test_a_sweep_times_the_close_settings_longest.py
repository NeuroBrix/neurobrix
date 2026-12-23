"""On a held clock a sweep times every setting briefly, and only those close to the fastest at length: the winner is the
fastest of the long times. A kernel of 3 us was launched over ten thousand times for each of its thirty settings. No card."""
from __future__ import annotations

import pytest

from neurobrix.triton.kernels import autotune_certify as AC


def _sweep(brief, long, bench=None):
    asked = []

    def time_one(cfg, by):
        asked.append((cfg, by))
        return (brief if by is AC._bench_short else long)[cfg]
    rows = [(cfg, 1e-4, 0.0) for cfg in long]
    return AC.clocked_bench(rows, time_one, bench or AC._bench_long), asked


def test_the_long_times_choose_among_the_close_ones():
    (timed, at_length), asked = _sweep({"a": 1.00, "b": 1.04, "c": 1.06, "d": 2.0}, {"a": 1.02, "b": 1.01, "c": 0.5, "d": 0.5})
    assert timed == [("b", 1e-4, 1.01), ("a", 1e-4, 1.02), ("c", 1e-4, 1.06), ("d", 1e-4, 2.0)]
    assert [c for c, by in asked if by is AC._bench_long] == ["a", "b"] and len(asked) == 6
    assert at_length == 2, "c and d hold brief times, whatever their long ones would have been"


def test_every_setting_within_the_margin_is_timed_at_length_not_the_two_first_alone():
    (timed, at_length), asked = _sweep({"a": 1.00, "b": 1.02, "c": 1.05, "d": 1.051},
                                       {"a": 1.02, "b": 1.03, "c": 1.01, "d": 0.5})
    assert timed == [("c", 1e-4, 1.01), ("a", 1e-4, 1.02), ("b", 1e-4, 1.03), ("d", 1e-4, 1.051)]
    assert at_length == 3 and [c for c, by in asked if by is AC._bench_long] == ["a", "b", "c"]


def test_two_are_timed_at_length_when_one_leads_alone():
    (timed, at_length), asked = _sweep({"a": 1.0, "b": 1.5, "c": 1.4}, {"a": 1.0, "b": 9.0, "c": 1.41})
    assert [c for c, _d, _ms in timed] == ["a", "c", "b"] and timed[1][2] == 1.41 and at_length == 2
    assert [c for c, by in asked if by is AC._bench_long] == ["a", "c"]


@pytest.mark.parametrize("settings, bench", [("ab", None), ("a", None), ("abc", lambda fn: 0.0)])
def test_two_settings_or_a_bench_of_the_caller_are_timed_once(settings, bench):
    times = {c: float(ord(c)) for c in settings}
    (timed, at_length), asked = _sweep({}, times, bench)
    assert at_length == len(settings)
    assert [c for c, _d, _ms in timed] == sorted(settings) and len(asked) == len(settings)


def test_the_brief_time_asks_for_an_eighth_of_the_long_one(monkeypatch):
    asked = []
    monkeypatch.setattr(AC.H, "time_launch", lambda fn, warmup, rep: asked.append((warmup, rep)) or 1.0)
    AC._bench_short(None), AC._bench_long(None)
    assert asked == [(AC.BENCH_WARMUP_MS, AC.BENCH_SHORT_MS), (AC.BENCH_WARMUP_MS, AC.BENCH_REP_MS)] == [(10, 5), (10, 40)]
