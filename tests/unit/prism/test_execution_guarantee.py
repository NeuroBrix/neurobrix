"""Prism guarantees execution: it says "slow", not "no".

Prism used to end its cascade with

    ZERO FALLBACK: No strategy can fit this model.

That contradicts the engine's own philosophy. Here a model never says it
will not run — it says it will run and that it will be slow. ZERO FALLBACK
forbids *silent defaults*; it does not forbid a slow path chosen out loud
and announced.

The ladder now ends in `cpu_streaming`: components load and release one at a
time, so the requirement drops from `sum(components)` to `max(component)` —
the same reduction that makes `lazy_sequential` viable on a GPU too small for
a whole model. A refusal survives only for real impossibility: the largest
single component does not fit even alone.

The second half of these pins is that the choice is EXPLAINED. Prism does not
take the first strategy that fits, it scores every viable one and takes the
fastest; that is invisible unless said, and an engine that decides without
saying so is indistinguishable from one that decides badly.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism.solver import ComponentMemory, PrismSolver


class _Mem:
    def __init__(self, total_mb):
        self.total_mb = total_mb
        self.weight_mb = total_mb * 0.9
        self.activation_mb = total_mb * 0.1


def _profile(ram_mb: int, devices=()):
    return SimpleNamespace(
        cpu=SimpleNamespace(ram_mb=ram_mb, architecture="x86_64", cores=8),
        devices=list(devices),
        topology=None,
    )


@pytest.fixture
def solver():
    return PrismSolver()


# --- the rung exists and is reachable ---------------------------------------

def test_cpu_streaming_is_registered_in_the_cascade():
    """A rung nobody calls is not a rung."""
    import inspect

    source = inspect.getsource(PrismSolver)
    assert '("cpu_streaming", self._try_cpu_streaming)' in source, (
        "cpu_streaming must be in the strategy list, after cpu_execution"
    )
    assert '"cpu_streaming": 5' in source, (
        "it must be scored below every other strategy so it is only ever "
        "chosen last"
    )


def test_streaming_accepts_what_cpu_execution_refuses(solver):
    """The exact gap that produced 'No strategy can fit'.

    Four components of 3 GB each: 12 GB total, so `cpu_execution` refuses on
    an 8 GB machine (budget: the 6 GB rung of the machine's own reading capped by its installed 8 GB). But the largest single
    component is 3 GB, which fits — so streaming runs it."""
    comps = [(f"c{i}", _Mem(3000)) for i in range(4)]
    profile = _profile(ram_mb=8000)

    assert solver._try_cpu_execution(comps, {}, [], {}, profile, None) is None, (
        "precondition: sum(12000MB) exceeds the 6144MB budget"
    )

    result = solver._try_cpu_streaming(comps, {}, [], {}, profile, None)
    assert result is not None, "streaming must accept: max(3000MB) fits in 6144MB"
    allocations, _devices = result
    assert set(allocations) == {"c0", "c1", "c2", "c3"}
    assert all(dev == "cpu" for dev, _shards in allocations.values())


def test_streaming_refuses_only_when_one_component_cannot_fit(solver):
    """The real bottom of the ladder: a single component larger than RAM."""
    comps = [("huge", _Mem(40000))]
    profile = _profile(ram_mb=8000)
    assert solver._try_cpu_streaming(comps, {}, [], {}, profile, None) is None


def test_missing_cpu_telemetry_does_not_cause_a_refusal(solver):
    """Refusing because we failed to measure the machine would be refusing on
    ignorance. `cpu_execution` already accepts in that case; so does this."""
    comps = [("c0", _Mem(999_999))]
    profile = _profile(ram_mb=0)
    assert solver._try_cpu_streaming(comps, {}, [], {}, profile, None) is not None


# --- the plan says what it is doing -----------------------------------------

def test_streaming_forces_lazy_loading():
    """Eager loading would restore the sum(components) requirement this rung
    exists to avoid, silently undoing it."""
    # Executed, not read from the source: the source pin broke when layer_streaming joined the rule
    # (2026-10-04) while the behaviour it pinned held. A small plan on a roomy card is what the
    # generic rule would have made eager.
    from neurobrix.pytorch.prism.solver import ComponentMemory, DeviceState
    from neurobrix.pytorch.prism.structure import DeviceBrand, DeviceSpec
    from tests.unit.prism._pinned_machine import V100_16GB, profile
    spec = DeviceSpec(index=0, name="dev", memory_mb=16384, compute_capability="7.0",
                      supports_dtypes=["float16"], architecture="volta", brand=DeviceBrand.NVIDIA)
    mem = {"m": ComponentMemory("m", 100 * 2**20, 100 * 2**20, 0)}
    for strategy, device in (("cpu_streaming", "cpu"), ("layer_streaming", "cuda:0")):
        dev = DeviceState(device_string="cuda:0", capacity_mb=15565.0, spec=spec, recommended_mb=15565.0)
        plan = PrismSolver()._build_plan({"m": (device, {})}, mem, [dev], {"m": "float16"},
                                         profile(V100_16GB), strategy)
        assert plan.loading_mode == "lazy", strategy


def test_the_plan_carries_a_selection_reason():
    from neurobrix.pytorch.prism.solver import ExecutionPlan

    assert "selection_reason" in ExecutionPlan.__dataclass_fields__, (
        "the reason must travel with the plan, not only be printed"
    )


def test_the_explanation_names_what_the_choice_beat(solver):
    ranked = [
        (1000.0, "single_gpu", {}, []),
        (850.0, "pipeline_parallel", {}, []),
        (100.0, "zero3", {}, []),
    ]
    reason = solver._explain_choice("single_gpu", 1000.0, ranked, _profile(8000))
    assert "single_gpu scored 1000" in reason
    assert "pipeline_parallel" in reason, "must name what it was preferred over"


def test_the_explanation_warns_that_streaming_is_slow(solver):
    """A slow run the user was told about is a decision; one they were not
    told about is a surprise."""
    ranked = [(5.0, "cpu_streaming", {}, [])]
    reason = solver._explain_choice("cpu_streaming", 5.0, ranked, _profile(8000))
    assert "slow" in reason.lower()
    assert "stream" in reason.lower()


def test_a_single_viable_strategy_is_said_to_be_the_only_one(solver):
    ranked = [(10.0, "cpu_execution", {}, [])]
    reason = solver._explain_choice("cpu_execution", 10.0, ranked, _profile(8000))
    assert "only viable" in reason


# --- the refusal that remains is honest -------------------------------------

def test_the_remaining_refusal_names_the_blocking_component(solver):
    """When it does refuse, it must say what would make it run rather than
    listing strategies the user cannot act on."""
    comps = [("small", _Mem(100)), ("enormous", _Mem(90000))]
    # The refusal lists what the cascade EVALUATED (no longer a list kept by hand): the cell
    # states the cascade that ran, ending on the rung that needs only the largest component.
    solver._strategies_tried = ["single_gpu", "lazy_sequential", "zero3", "cpu_execution",
                                "cpu_streaming"]
    with pytest.raises(RuntimeError) as excinfo:
        solver._fail_error(comps, [])
    message = str(excinfo.value)
    assert message.startswith("No plan fits") and "cannot run" not in message
    assert "enormous" in message, "must name the component that blocks it"
    assert "90000MB" in message.replace(",", "")
    assert "cpu_streaming" in message, "must show the ladder was exhausted"
    assert "More host RAM" in message, "must say what would fix it"


def test_the_one_refusal_names_the_card_and_the_host_memory():
    """Hocine Benkelaya, 2026-10-16 18:42: NeuroBrix refuses only when even the last resort cannot run the model, and then says
    so with the memory required and available — the host's too, which the last rung (execution on the CPU) uses."""
    solver = PrismSolver()
    comps = [("enormous", ComponentMemory(component_name="enormous", weight_bytes=90000 * 1024 * 1024,
                                          activation_bytes=0, overhead_bytes=0))]
    with pytest.raises(RuntimeError) as excinfo:
        solver._fail_error(comps, [], host_mb=24576)
    message = str(excinfo.value)
    assert message.startswith("No plan fits the memory free: the last rung, the CPU plan, needs 90,000 MB of host RAM "
                              "for enormous"), message
    assert "24,576 MB are available" in message.split("\n\n")[0], message
    assert "Host RAM available to the last rung: 24576MB" in message


def test_the_capacity_refusal_is_raised_from_one_place_only():
    """One place PER BRANCH opens the capacity refusal "No plan fits" (`slow_plan.capacity_refusal`, raised by
    `PrismSolver._fail_error` alone, in each branch's own Prism, RED_LINES line 16): a second in one branch would be a
    refusal above the bottom of the ladder."""
    import ast
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[3] / "src" / "neurobrix"

    def inside(text, needle, func):
        defs = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == func]
        lines = [i for i, line in enumerate(text.splitlines(), 1) if needle in line]
        return all(any(f.lineno <= i <= f.end_lineno for f in defs) for i in lines)
    opened, called = {}, {}
    for p in src.rglob("*.py"):
        text, name = p.read_text(errors="replace"), str(p.relative_to(src))
        if 'f"No plan fits' in text:
            opened[name] = inside(text, 'f"No plan fits', "capacity_refusal")
        if "capacity_refusal(" in text and "def capacity_refusal(" not in text:
            called[name] = inside(text, "capacity_refusal(", "_fail_error")
    assert opened == {"pytorch/prism/slow_plan.py": True, "triton/prism/slow_plan.py": True}, opened
    assert called == {"pytorch/prism/solver.py": True, "triton/prism/solver.py": True}, called
