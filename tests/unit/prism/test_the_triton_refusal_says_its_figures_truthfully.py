"""The Triton engine's refusal where no plan fits the card (`triton/prism/slow_plan`) says its figures as a user
reads them. The PyTorch Prism never plans a Triton engine (the branch door): its twin carries none of these refusals.

  * never a negative "usable" figure: a busy 16 GB card with 284 MB free, less what the run keeps aside (the runtime's
    growth during a run, its reserves), read "-1,623 MB are usable"; when what is kept aside exceeds what is free, the
    refusal says what is free, what is kept aside, and that nothing is usable;
  * the busy re-plan's typed refusal is what the user reads (what the plan needs against what is free, `--compiled`):
    the plan's door text before the re-plan (the pool's internal figures, "ZERO FALLBACK: ...") stays at the debug
    level, never the first line of the one 'Error:' line a forced `--triton` prints.

What each test would do if the code were wrong: the refusal prints a negative figure (red); the forced engine's Error
line opens with the pool's internal text (red); that text is lost from the debug log (red)."""
from __future__ import annotations

import importlib
import logging
import re
from types import SimpleNamespace

import pytest

from neurobrix.cli.slow_consent import offer_the_cpu_plan
from neurobrix.core.slow_consent import CpuPlanUnderPyTorch

TWINS = ("neurobrix.triton.prism.slow_plan",)
DOOR = ("cuda:0: ZERO FALLBACK: the plan places 5062 MB on this pool and 284 MB are free now (15558 MB held by other "
        "processes)")


# the busy solve's own refusal: its capacity refusal, which established the CPU plan under the PyTorch engine (typed)
_SOLVE_SAID_CPU_PLAN = CpuPlanUnderPyTorch("No plan fits the card under the Triton engine.", strategy="cpu_execution",
                                           strategy_label="Full CPU execution")


def _capacity(twin: str, usable: float):
    sp = importlib.import_module(twin)
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=284.0, spec=SimpleNamespace(has_unified_memory=False))
    comps = [("vae", SimpleNamespace(total_mb=2102.0))]
    return sp.capacity_refusal("", on_card=True, unified=False, devices=[card], sorted_comps=comps, host_mb=196608.0,
                               overflow={"cpu_streaming": ("cuda:0", usable, {"vae": 2102.0})}, biggest=("vae", 2102.0))


@pytest.mark.parametrize("twin", TWINS)
def test_reserves_over_what_is_free_are_said_never_a_negative_figure(twin):
    said = str(_capacity(twin, -1623.0))
    assert not re.search(r"-\d", said), said
    assert ("vae needs 2,102 MB on cuda:0 while nothing is usable there: 284 MB are free and the run keeps 1,907 MB "
            "aside for the runtime's growth during a run and its reserves.") in said, said


@pytest.mark.parametrize("twin", TWINS)
def test_a_positive_usable_figure_is_said_as_before(twin):
    assert "vae needs 2,102 MB on cuda:0 while 150 MB are usable there." in str(_capacity(twin, 150.0))


@pytest.mark.parametrize("twin", TWINS)
def test_the_busy_refusal_is_the_typed_one_the_door_text_at_debug(twin, caplog):
    sp = importlib.import_module(twin)
    # on the module's own logger: a test before this one may leave the package's logger at the CLI's level, above DEBUG
    caplog.set_level(logging.DEBUG, logger=sp.__name__)
    refusal = sp.busy_refusal(DOOR, 15558.0, "single_gpu", (5062.0, 284.0, "on cuda:0"), _SOLVE_SAID_CPU_PLAN, True)
    assert isinstance(refusal, CpuPlanUnderPyTorch)
    said = str(refusal)
    assert "ZERO FALLBACK" not in said, said
    assert said.startswith("Re-planned on the memory free now (machine busy: 15558 MB taken by other applications)")
    assert "needs 5,062 MB on cuda:0 while 284 MB are free now" in said and "(`--compiled`)" in said, said
    assert any(DOOR in r.getMessage() and r.levelno == logging.DEBUG for r in caplog.records), caplog.text


def test_the_forced_engine_s_error_line_is_the_typed_refusal(caplog, monkeypatch):
    sp = importlib.import_module(TWINS[0])
    caplog.set_level(logging.DEBUG, logger=sp.__name__)
    caplog.set_level(logging.DEBUG, logger="neurobrix.cli.slow_consent")
    refusal = sp.busy_refusal(DOOR, 15558.0, "single_gpu", (5062.0, 284.0, "on cuda:0"), _SOLVE_SAID_CPU_PLAN, True)
    monkeypatch.setattr("neurobrix.process_restart.os.execv", lambda *_a: pytest.fail("a forced engine is never switched"))
    with pytest.raises(SystemExit) as out:
        offer_the_cpu_plan(refusal, forced=True, accept_slow=True, model="m")
    assert out.value.code == 1
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1 and errors[0].startswith("Error: Re-planned on the memory free now"), errors


SOLVERS = ("neurobrix.triton.prism.solver", "neurobrix.pytorch.prism.solver")


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_layer_streaming_rung_declines_without_a_negative_figure(solver):
    """The ladder's record under the refusal (each rung's 'declined' line) read 'the usable part of cuda:0's rung is
    -1623 MB' on the same busy card: the rung says nothing is usable and why, never a negative figure."""
    mod = importlib.import_module(solver)
    s = object.__new__(mod.PrismSolver)
    card = SimpleNamespace(device_string="cuda:0")
    assert s._try_layer_streaming_against([], {}, [card], {}, None, None, -1623.0) is None
    said = s._layer_streaming_declined
    assert "nothing is usable" in said and "cuda:0" in said
    assert not re.search(r"-\d", said), said


def _sizes_host_rungs_on_the_card(solver: str) -> bool:
    """The Triton engine computes a host-placed component on the card, so its Prism sizes the host rungs there; the
    compiled engine computes it on the host, and the PyTorch Prism prints no such line."""
    return solver.startswith("neurobrix.triton")


def _ladder_refusal(solver: str, usable: float) -> str:
    """`_fail_error`'s ladder lines on the busy card (284 MB free): a host-placed component the card cannot hold, and
    a rung's tiling declines beside the figure it held them to - both read the usable part of the rung."""
    mod = importlib.import_module(solver)
    s = object.__new__(mod.PrismSolver)
    s._strategies_tried, s._layer_streaming_declined = ["cpu_streaming"], None
    if _sizes_host_rungs_on_the_card(solver):
        s._host_device_overflow = {"cpu_streaming": ("cuda:0", usable, {"vae": 2102.0})}
    s._tiling_declined_by_rung = {"cpu_streaming": {"vae": "no axis"}, "zero3": {"transformer": "no axis"}}
    s._tiling_rung_figure = {"zero3": ("cuda:0", usable)}
    s._tiled_components, s._tiling_declined = {}, {}
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=284.0, spec=SimpleNamespace(has_unified_memory=False))
    comps = [("vae", SimpleNamespace(total_mb=2102.0, weight_mb=300.0, activation_mb=1802.0,
                                       weight_bytes=300 << 20, activation_bytes=1802 << 20, overhead_bytes=0))]
    try:
        return str(s._fail_error(comps, [card], host_mb=196608.0))
    except RuntimeError as refusal:
        return str(refusal)


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_ladder_lines_say_no_negative_usable_figure(solver):
    said = _ladder_refusal(solver, -1623.0)
    assert not re.search(r"-\d", said), said
    lines = 2 if _sizes_host_rungs_on_the_card(solver) else 1
    assert said.count("nothing is usable there: 284 MB are free and the run keeps 1,907 MB aside") == lines, said


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_ladder_lines_say_a_positive_usable_figure(solver):
    said = _ladder_refusal(solver, 150.0)
    assert "within its" not in said and "(150 MB usable)" not in said, said
    assert "no component tile on cuda:0 (150 MB are usable there)" in said, said
    if _sizes_host_rungs_on_the_card(solver):
        assert "activations (2,102 MB untiled; no tile: no axis) while 150 MB are usable there" in said, said
