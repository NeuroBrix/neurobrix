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


def test_what_the_card_holds_outside_the_run_is_said_and_never_asked_of_prism():
    class _Shared(_OOMWithFigures):
        def __init__(self, message):
            super().__init__(message)
            self.driver_total, self.driver_free = 32 * _GIB, 3 * _GIB            # 32 - 3 - 26 live: 3 GiB elsewhere
    asked = []
    with pytest.raises(RuntimeError, match=r"seen to need 30720 MB there, 3072 MB of the card held outside this run's "
                                           r"tensors; re-planned"):
        _run([_plan("single_gpu_lifecycle"), _plan("single_gpu_lifecycle")], {"vae": 1}, error=_Shared, asked=asked)
    assert asked == [{"observed": {"vae": 30 * 1024.0}}]


def test_consented_each_further_out_of_memory_is_asked_below_every_strategy_that_failed_with_its_figures():
    asked = []
    _, _, outputs, _ = _run([_plan("single_gpu_lifecycle"), _plan("lazy_sequential"), _plan("zero3")], {"vae": 2},
                            asked=asked, error=_OOMWithFigures, consented=lambda: True)
    assert [kw.get("declined") for kw in asked] == [None, ("lazy_sequential", "single_gpu_lifecycle")]
    assert all(kw["observed"] == {"vae": 30 * 1024.0} for kw in asked)
    assert outputs["vae.output_0"] == "vae under zero3"


def test_the_demand_recorded_is_live_plus_the_ask_less_the_weights_loaded_beside_it_on_its_card(monkeypatch):
    """A warm daemon: the encoder failed on card 0 while the transformer (6 GiB) is loaded beside it on card 0 and the
    decoder (5 GiB) on card 1. Its demand is 26 + 4 - 6 GiB, whatever the encoder's load window saw: the weights loaded
    after it on its card are not its demand, those on another card were never in its live figure."""
    from types import SimpleNamespace

    from nbxtensor import memory as nbx_memory
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    class _OnCard0(_OOMWithFigures):
        device_idx = 0

    monkeypatch.setattr(nbx_memory, "weight_bytes", lambda *tables: sum(sum(t.values()) for t in tables))
    monkeypatch.setattr(nbx_memory, "window_start", lambda token: 0)     # the encoder's load window: nothing before it
    ex = object.__new__(RuntimeExecutor)
    ex.executors = {
        "encoder": SimpleNamespace(_held_window=(0, 1), _weights_loaded=True, _weights={"e": 1 * _GIB}),
        "transformer": SimpleNamespace(_held_window=(0, 2), _weights_loaded=True, _weights={"t": 6 * _GIB}),
        "decoder": SimpleNamespace(_held_window=(1, 3), _weights_loaded=True, _weights={"d": 5 * _GIB}),
        "vocoder": SimpleNamespace(_held_window=None, _weights_loaded=False, _weights={}),
    }
    assert ex._observed_demand_mb("encoder", _OnCard0("out of memory")) == 24 * 1024.0
    assert ex._observed_demand_mb("encoder", _OOM("no figures")) is None
