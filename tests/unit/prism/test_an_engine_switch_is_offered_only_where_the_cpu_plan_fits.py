"""The Triton engine's refusal is typed as an engine switch (`CpuPlanUnderPyTorch`: the command's door offers the
PyTorch engine's CPU plan) only where the failed solve established that plan (`triton/prism/slow_plan`). The PyTorch
Prism plans the CPU plan itself: its refusals are plain, never an engine switch (the last two tests).

  * the busy re-plan (`busy_refusal`): its solve's refusal said the CPU plan fits (typed); a refusal that said it does
    not (its largest component over the host RAM available), or any other refusal, stays what it is;
  * the capacity refusal (`capacity_refusal`): a host budget READ as zero (a reading under the lowest rung) is a
    budget the CPU plan does not fit, never "not measured"; only an unknown budget (None) leaves the plan offered.

What each test would do if the code were wrong: the door asks consent for, and restarts under, a CPU plan already known
not to fit the host (red); a zero budget is said to be "not measured" (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.slow_consent import CpuPlanUnderPyTorch

TWINS = ("neurobrix.triton.prism.slow_plan",)
DOOR = "cuda:0: the plan places 5062 MB on this pool and 284 MB are free now"
NEED = (5062.0, 284.0, "on cuda:0")


def _capacity(sp, host_mb):
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=284.0, spec=SimpleNamespace(has_unified_memory=False))
    comps = [("transformer", SimpleNamespace(total_mb=57000.0))]
    return sp.capacity_refusal("", on_card=True, unified=False, devices=[card], sorted_comps=comps, host_mb=host_mb,
                               overflow={"cpu_streaming": ("cuda:0", 150.0, {"transformer": 2102.0})},
                               biggest=("transformer", 57000.0))


@pytest.mark.parametrize("twin", TWINS)
def test_a_busy_solve_whose_cpu_plan_does_not_fit_the_host_is_not_an_engine_switch(twin):
    sp = importlib.import_module(twin)
    over_the_host = _capacity(sp, 16000.0)
    assert not isinstance(over_the_host, CpuPlanUnderPyTorch)
    refusal = sp.busy_refusal(DOOR, 15558.0, "single_gpu", NEED, over_the_host, True)
    assert not isinstance(refusal, CpuPlanUnderPyTorch), str(refusal)
    assert "57,000 MB of host RAM for transformer" in str(refusal), str(refusal)


@pytest.mark.parametrize("twin", TWINS)
def test_any_other_busy_refusal_is_not_an_engine_switch(twin):
    sp = importlib.import_module(twin)
    refusal = sp.busy_refusal(DOOR, 15558.0, "single_gpu", NEED, RuntimeError("the weight file is unreadable"), True)
    assert not isinstance(refusal, CpuPlanUnderPyTorch) and "the weight file is unreadable" in str(refusal)


@pytest.mark.parametrize("twin", TWINS)
def test_a_busy_solve_that_established_the_cpu_plan_is_the_engine_switch(twin):
    sp = importlib.import_module(twin)
    fits = _capacity(sp, 65536.0)
    assert isinstance(fits, CpuPlanUnderPyTorch)
    assert isinstance(sp.busy_refusal(DOOR, 15558.0, "single_gpu", NEED, fits, True), CpuPlanUnderPyTorch)


@pytest.mark.parametrize("twin", TWINS)
def test_a_host_budget_read_as_zero_is_a_budget_the_cpu_plan_does_not_fit(twin):
    sp = importlib.import_module(twin)
    refusal = _capacity(sp, 0.0)
    assert not isinstance(refusal, CpuPlanUnderPyTorch), str(refusal)
    assert "0 MB are available" in str(refusal) and "not measured" not in str(refusal), str(refusal)


@pytest.mark.parametrize("twin", TWINS)
def test_an_unknown_host_budget_leaves_the_cpu_plan_offered(twin):
    sp = importlib.import_module(twin)
    refusal = _capacity(sp, None)
    assert isinstance(refusal, CpuPlanUnderPyTorch) and "not measured" in str(refusal), str(refusal)


BUDGETS = ("neurobrix.triton.prism.memory_budget", "neurobrix.pytorch.prism.memory_budget")


@pytest.mark.parametrize("module", BUDGETS)
def test_the_solver_says_an_unknown_host_budget_as_none(module, monkeypatch):
    """`host_budget_known`: None where there is no host reading and no installed figure, the budget otherwise (a
    zero included)."""
    budget = importlib.import_module(module)
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.setattr(budget, "host_reading", lambda: SimpleNamespace(measured=False, free_mb=0.0, capacity_mb=0.0))
    zero = lambda profile: 0.0
    assert budget.host_budget_known(SimpleNamespace(cpu=SimpleNamespace(ram_mb=0), devices=[]), zero) is None
    assert budget.host_budget_known(SimpleNamespace(cpu=SimpleNamespace(ram_mb=32768), devices=[]), zero) == 0.0
    monkeypatch.setattr(budget, "host_reading", lambda: SimpleNamespace(measured=True, free_mb=900.0, capacity_mb=0.0))
    assert budget.host_budget_known(SimpleNamespace(cpu=None, devices=[]), zero) == 0.0


@pytest.mark.parametrize("solver", ("neurobrix.triton.prism.solver", "neurobrix.pytorch.prism.solver"))
def test_the_capacity_refusal_reads_the_known_budget(solver):
    import inspect
    mod = importlib.import_module(solver)
    assert "host_mb=host_budget_known(profile, self._host_budget_mb)" in inspect.getsource(mod.PrismSolver)


def test_the_pytorch_busy_refusal_says_the_door_and_the_re_plan_s_refusal():
    """Injection: the door or the re-plan's first line dropped, or a typed engine switch returned -> RED."""
    from neurobrix.pytorch.prism import slow_plan as sp
    refusal = sp.busy_refusal(DOOR, 15558.0, RuntimeError("No plan fits the memory free\nthe ladder"))
    assert type(refusal) is RuntimeError, type(refusal)
    said = str(refusal)
    assert said.startswith(DOOR + "\nRe-planned on the memory free now (machine busy: 15558 MB taken by other "
                           "applications) - no plan fits it either:\nNo plan fits the memory free"), said
    assert "the ladder" not in said, said


def test_the_pytorch_capacity_refusal_names_the_cpu_plan_or_the_unified_pool():
    """Injection: a typed engine switch, the host budget unsaid, or the unified pool said as a host rung -> RED."""
    from neurobrix.pytorch.prism import slow_plan as sp
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=284.0)
    comps = [("transformer", SimpleNamespace(total_mb=57000.0))]
    kw = dict(devices=[card], sorted_comps=comps, biggest=("transformer", 57000.0))
    host = sp.capacity_refusal(" [ladder]", unified=False, host_mb=16000.0, **kw)
    assert type(host) is RuntimeError and str(host) == (
        "No plan fits the memory free: the last rung, the CPU plan, needs 57,000 MB of host RAM for transformer, the "
        "CPU plan's largest component, and 16,000 MB are available. It runs with that much host RAM free or a smaller "
        "input. [ladder]"), str(host)
    assert "the host RAM available is not measured" in str(sp.capacity_refusal("", unified=False, host_mb=None, **kw))
    pool = str(sp.capacity_refusal("", unified=True, host_mb=16000.0, **kw))
    assert pool.startswith("No plan fits the memory of cuda:0: transformer needs 57,000 MB and 284 MB are usable"), pool
