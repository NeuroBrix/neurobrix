"""The busy-card note and the slow-plan warning say each thing once, and only what is true.

  * the note "machine busy: ... running X instead" was logged three times under -vv on a busy 16 GB card (Sana 1600M,
    284 MB free): the WARNING ("Prism: ..."), a debug copy ("[Prism] ..."), and the run's "Why:" line, which printed the
    plan's reason with the note at its head. It is logged once, as the WARNING; the plan's record keeps it whole, the
    "Why:" line prints the rest;
  * the slow-plan warning appended "This may take a very long time." beside an estimate of ~23 s: with an estimate it
    says the estimate only; without one it says "no estimate" and the caveat.

What each test would do if the code were wrong: two log records of the note (red); the "Why:" line opens with the note
(red); the caveat beside an estimate (red), or missing where there is none (red)."""
import logging

import pytest

from neurobrix.core.slow_consent import SLOW_CONSENT_WARNING, build_slow_consent_message
from tests.unit.prism.test_a_consented_busy_card_ends_on_the_cpu_never_refused import _solver

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

BRANCHES = ("pytorch", "triton")


def _busy_plan(branch, monkeypatch, caplog):
    """The proof's busy V100-16GB (294 MB free), Sana's components: the compiled plan is re-planned busy."""
    solver, container, profile, ic, mode, _mod = _solver(branch, monkeypatch)
    # on the package's logger: a test before this one may leave it at the CLI's level, where a debug copy goes unseen
    with caplog.at_level(logging.DEBUG, logger="neurobrix"):
        plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert plan.busy_replan is not None, plan.strategy
    return plan


def test_the_busy_note_is_logged_once(monkeypatch, caplog):
    p = _busy_plan("pytorch", monkeypatch, caplog)
    said = [r for r in caplog.records if "machine busy" in r.getMessage()]
    assert len(said) == 1, [f"{r.levelname}: {r.getMessage()[:120]}" for r in said]
    assert said[0].levelno == logging.WARNING
    assert "machine busy" in p.selection_reason        # the plan's record keeps the note whole


def test_the_why_line_prints_the_reason_without_the_note_already_said(monkeypatch, caplog):
    from neurobrix.cli.utils import plan_why_unsaid    # the brick under test (absent before: red by import)
    p = _busy_plan("pytorch", monkeypatch, caplog)
    why = plan_why_unsaid(p)
    assert why and "machine busy" not in why, why[:200]
    assert p.selection_reason.endswith(why)


def test_a_plan_with_no_busy_note_keeps_its_whole_reason():
    from neurobrix.cli.utils import plan_why_unsaid
    class P:
        selection_reason, busy_replan = "single_gpu scored fastest", None
    assert plan_why_unsaid(P()) == "single_gpu scored fastest"


@pytest.mark.parametrize("engine", [None, "pytorch"])
def test_an_estimate_is_said_alone(engine):
    said = build_slow_consent_message("Sana", "Full CPU execution", "~23s (~5.8 s/step)", engine=engine)
    assert "estimated: ~23s" in said and SLOW_CONSENT_WARNING not in said, said


@pytest.mark.parametrize("engine", [None, "pytorch"])
def test_no_estimate_keeps_the_caveat(engine):
    said = build_slow_consent_message("Sana", "Full CPU execution", None, engine=engine)
    assert "no estimate" in said and said.rstrip().endswith(SLOW_CONSENT_WARNING), said
