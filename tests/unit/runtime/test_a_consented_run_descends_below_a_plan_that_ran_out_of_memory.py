"""A run whose user consented to a slow plan is never refused while a slower rung can run it (the owner's rule 11): a plan
that ran out of device memory is declined and Prism is asked below it, down to CPU offload, then the CPU. Without the
consent the run's named refusal is as it was.

Before, from two proofs on V100 cards with `--accept-slow`: Z-Image-Turbo, a warm daemon holding 20.6 GB of a V100-32GB
another process held 11 GB of, a 1536 px request out of device memory in its transformer; every component released, the
card read 20 590 MB free and Prism gave the SAME plan (single_gpu, whose price fits it) — "nothing else to try". Sana on a
V100-16GB with 294 MB free: the re-planned lazy plan ran out again at its text encoder — "again after its one re-plan".

No card: the executor's own boundary over fake executors and fake plans (the cells' helper, test_a_run_re_plans_once_
after_a_device_oom_at_a_component). What each cell would do if the code were wrong: with consent, the same plan (or a
second out-of-memory) ends the run (red), Prism is not asked below the failed strategies (red), the descent never ends
on the CPU (red); without consent, the run descends instead of its named refusal (red), or a slow re-planned plan escapes
the consent's named question (red)."""
import types

import pytest

from neurobrix.core.slow_consent import SlowPlanConsentRequired
from tests.unit.runtime.test_a_run_re_plans_once_after_a_device_oom_at_a_component import _run


def _plan(strategy, device="mps:0"):
    alloc = lambda: types.SimpleNamespace(devices=[device], device=device, dtype="float16", strategy=strategy)
    return types.SimpleNamespace(strategy=strategy, loading_mode="lazy",
                                 components={c: alloc() for c in ("text_encoder", "transformer", "vae")},
                                 component_stream={})


def test_with_consent_the_same_plan_descends_below_the_strategy_that_failed():
    """Z-Image-Turbo's 1536 px request: the transformer out of memory under single_gpu, Prism's plan with the facts in
    force the same single_gpu; asked below it, the lazy plan that holds one component at a time — the run goes on."""
    asked = []
    ex, log, outputs, calls = _run([_plan("single_gpu"), _plan("single_gpu"), _plan("lazy_sequential")],
                                   {"transformer": 1}, consented=lambda: True, asked=asked)
    assert asked == [{}, {"declined": ("single_gpu",)}], asked
    assert ex.plan.strategy == "lazy_sequential" and calls["transformer"] == 2
    assert outputs["text_encoder.output_0"] == "text_encoder under single_gpu"       # the finished output kept


def test_with_consent_a_second_out_of_memory_descends_again_and_ends_on_the_cpu():
    """Sana's text encoder: out of memory under single_gpu, then under the lazy plan it was re-planned to; asked below
    both, the plan on the CPU."""
    asked = []
    ex, log, outputs, calls = _run([_plan("single_gpu"), _plan("lazy_sequential"), _plan("cpu_execution", "cpu")],
                                   {"text_encoder": 2}, consented=lambda: True, asked=asked)
    assert asked == [{}, {"declined": ("lazy_sequential", "single_gpu")}], asked
    assert ex.plan.strategy == "cpu_execution" and calls["text_encoder"] == 3
    assert all(a.device == "cpu" for a in ex.plan.components.values())


def test_with_consent_prism_s_refusal_below_every_failed_strategy_is_named():
    with pytest.raises(RuntimeError, match=r"re-planned below single_gpu \(out of device memory in this run\), Prism "
                                           r"refuses:\nno rung left"):
        _run([_plan("single_gpu"), _plan("single_gpu"), RuntimeError("no rung left")], {"transformer": 1},
             consented=lambda: True)


@pytest.mark.parametrize("consented", [None, lambda: False])
def test_without_consent_the_same_plan_is_the_named_refusal_as_before(consented):
    asked = []
    with pytest.raises(RuntimeError, match=r"same plan \(single_gpu\) for the components left \(transformer, vae\): "
                                           r"nothing else to try in this run .*--accept-slow"):
        _run([_plan("single_gpu"), _plan("single_gpu")], {"transformer": 1}, consented=consented, asked=asked)
    assert asked == [{}], "never asked below the failed plan without consent"


def test_without_consent_a_second_out_of_memory_is_the_named_refusal_as_before():
    with pytest.raises(RuntimeError, match=r"text_encoder ran out of device memory again after its one re-plan"):
        _run([_plan("single_gpu"), _plan("lazy_sequential")], {"text_encoder": 2}, consented=lambda: False)


def test_a_slow_re_planned_plan_passes_the_consent_s_named_question():
    """The gate (`Replan.consent`) sees the plan before it is applied: refused there, the named question is the run's."""
    seen = []

    def gate(plan):
        seen.append(plan.strategy)
        raise SlowPlanConsentRequired("Sana", types.SimpleNamespace(strategy_label="Full CPU execution",
                                                                    estimate_display=None))
    with pytest.raises(SlowPlanConsentRequired, match=r"Loading Sana requires Full CPU execution \(no estimate\)\. "
                                                     r"This may take a very long time\."):
        _run([_plan("single_gpu"), _plan("cpu_execution", "cpu")], {"text_encoder": 1}, consent=gate)
    assert seen == ["cpu_execution"]
