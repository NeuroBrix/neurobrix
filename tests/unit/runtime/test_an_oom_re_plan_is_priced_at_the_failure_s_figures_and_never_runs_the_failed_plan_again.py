"""A device out-of-memory at a component re-plans with the failure's own figures, so the plan Prism gives is priced at
least at what the card refused and the plan that failed is never run again (RuntimeExecutor._replanned_plan, Triton
branch); below it, a slower rung, with the user's consent to a slow plan as before.

Why: a served image model's decoder ran out of device memory at its convolution (V100-32GB, triton, 2026-12-14); the
re-plan asked Prism without the failure's figures, got the very plan that had failed (single_gpu_lifecycle) and refused
"nothing else to try in this run", five requests of five, while a tighter rung (lazy_sequential) fitted the card.

No card: the three-component flow over fake executors and fake plans of the re-plan cells
(test_a_run_re_plans_once_after_a_device_oom_at_a_component.py). Red without the fix: the out-of-memory's figures never
reach Prism, nor the run's words."""
import pytest

from tests.unit.runtime.test_a_run_re_plans_once_after_a_device_oom_at_a_component import _OOM, _plan, _run

pytestmark = pytest.mark.usefixtures("branch_side")   # the Triton side (tests/conftest.py)

_GIB = 1024 ** 3


class _OOMWithFigures(_OOM):
    """An allocator out-of-memory that states its figures, as the Triton allocator's does: 26 GiB live, a 4 GiB ask."""

    def __init__(self, message):
        super().__init__(message)
        self.live, self.requested = 26 * _GIB, 4 * _GIB


def test_the_failure_s_figures_reach_prism_and_the_tighter_plan_they_give_is_the_one_run():
    asked = []
    ex, _, outputs, calls = _run([_plan("single_gpu_lifecycle"), _plan("lazy_sequential")], {"vae": 1}, asked=asked,
                                 error=_OOMWithFigures)
    assert asked == [{"observed": {"vae": 30 * 1024.0}}]      # 26 GiB live + the 4 GiB ask, nothing held before it
    assert ex.plan.strategy == "lazy_sequential" and outputs["vae.output_0"] == "vae under lazy_sequential"
    assert calls == {"text_encoder": 1, "transformer": 1, "vae": 2}


def test_the_failed_plan_given_again_is_never_run_again():
    with pytest.raises(RuntimeError, match=r"seen to need 30720 MB there; re-planned with it, Prism gives the same plan "
                                           r"\(single_gpu_lifecycle\)") as e:
        _run([_plan("single_gpu_lifecycle"), _plan("single_gpu_lifecycle")], {"vae": 1}, error=_OOMWithFigures)
    assert "--accept-slow" in str(e.value)        # the descent below it is the user's consent to a slower plan


def test_consented_each_further_out_of_memory_is_asked_below_every_strategy_that_failed_with_its_figures():
    asked = []
    _, _, outputs, _ = _run([_plan("single_gpu_lifecycle"), _plan("lazy_sequential"), _plan("zero3")], {"vae": 2},
                            asked=asked, error=_OOMWithFigures, consented=lambda: True)
    assert [kw.get("declined") for kw in asked] == [None, ("lazy_sequential", "single_gpu_lifecycle")]
    assert all(kw["observed"] == {"vae": 30 * 1024.0} for kw in asked)
    assert outputs["vae.output_0"] == "vae under zero3"


def test_the_demand_recorded_is_live_plus_the_ask_less_what_the_process_held_before_the_component_loaded(monkeypatch):
    """A component loaded in a window opened with 6 GiB already held: its observed demand is 26 + 4 - 6 GiB."""
    from types import SimpleNamespace

    from nbxtensor import memory as nbx_memory
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    monkeypatch.setattr(nbx_memory, "window_start", lambda token: 6 * _GIB if token == 7 else None)
    ex = object.__new__(RuntimeExecutor)
    ex.executors = {"vae": SimpleNamespace(_held_window=(0, 7)), "transformer": SimpleNamespace(_held_window=None)}
    assert ex._observed_demand_mb("vae", _OOMWithFigures("out of memory")) == 24 * 1024.0
    assert ex._observed_demand_mb("transformer", _OOMWithFigures("out of memory")) == 30 * 1024.0
    assert ex._observed_demand_mb("vae", _OOM("no figures")) is None
