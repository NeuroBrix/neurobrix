"""A unified-memory machine whose free memory is below even the smallest accelerator plan runs the cascade's LAST rung,
`cpu_streaming` (weights streamed from the container one component at a time), instead of being refused by the
execution door — and only when that rung does not fit either is the request refused, naming the shortfall.

Two owner rules meet here. The door (25/10): a plan sized by the pool's facts is never silently traded for a slower one
when memory is merely busy — the first plan's door is said, and the trade is made out loud (`busy_replan`, "machine
busy" in the selection reason; `cpu_streaming` is a slow strategy, so the consent path then asks the user,
`prism/slow_plan.py`). Nothing is refused (02/12): while a rung of the cascade fits what is free now, it is the answer.

No card, no container, no network: the solver runs its own `solve_smart` -> `solve` -> `_solve_at_rung` and its own
`_try_cpu_streaming`; only what reads a real container is stood in for (the harness of
test_execution_door_checks_device_window_only_on_assigned_cards.py), and each plan's host side is set per strategy so
the free reading falls between the rungs. NBX_FORCE_STRATEGY is never set: this is the unforced path.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

MB = 1 << 20
INSTALLED_MB = 24576            # the Apple-like machine: installed RAM, and the device's declared working set
DECLARED_MB = 18186
#: Each strategy's host side in MB (what `_price_host_footprint` would price): the two accelerator plans over the
#: free reading, the whole-host plan over it, the streamed host plan under it.
HOST_SIDE_MB = {"single_gpu": 9000, "lazy_sequential": 4562, "cpu_execution": 6000, "cpu_streaming": 1500}
FREE_BUSY_MB = 4496             # below every accelerator plan, above what cpu_streaming holds
FREE_FULL_MB = 1200             # below cpu_streaming too


def _solver(branch: str, monkeypatch, free_mb: int):
    if branch == "triton":
        import neurobrix.triton.prism.solver as mod
        from neurobrix.triton.prism.cpu_config import CPUConfig
        from neurobrix.triton.prism.structure import DeviceBrand, DeviceSpec, PrismProfile
        from neurobrix.triton.prism import owed_facts as of_mod
        mode = "triton"
    else:
        import neurobrix.pytorch.prism.solver as mod
        from neurobrix.pytorch.prism.cpu_config import CPUConfig
        from neurobrix.pytorch.prism.structure import DeviceBrand, DeviceSpec, PrismProfile
        from neurobrix.pytorch.prism import owed_facts as of_mod
        mode = "compiled"
    import nbxtensor.backend.host_memory as host_memory
    from nbxtensor.backend.host_memory import MemoryState

    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    reading = MemoryState(total_mb=INSTALLED_MB, available_mb=free_mb, source="injected: a busy unified machine")
    monkeypatch.setattr(mod, "memory_state", lambda: reading)
    monkeypatch.setattr(host_memory, "memory_state", lambda: reading)

    spec = DeviceSpec(index=0, name="unified accelerator", memory_mb=DECLARED_MB, compute_capability="0.0",
                      supports_dtypes=["float32", "float16", "bfloat16"], architecture="unified",
                      brand=DeviceBrand.APPLE, unified_memory=True)
    profile = PrismProfile(id="scenario-unified", vendor="apple", devices=[spec],
                           cpu=CPUConfig(model="host", cores=12, threads=12, ram_mb=INSTALLED_MB,
                                         architecture="arm64"))

    comp = SimpleNamespace(name="dit", get_dominant_dtype=lambda: "bfloat16")

    class _FakeContainer:
        cache_path = None

        def get_manifest(self):
            return {"family": "image"}

        def get_neural_components(self):
            return [comp]

        def get_component(self, name):
            return comp if name == "dit" else None

        def get_graph(self, name):
            return {}

        def get_shard_sizes(self):
            return {}

    solver = mod.PrismSolver()

    def _prepare_devices(_profile):
        # the rung the solver caps a unified pool at (`_unified_rung_cap_mb`), else the declared working set
        cap = getattr(solver, "_unified_rung_cap_mb", None)
        rung = float(cap) if cap is not None else float(DECLARED_MB)
        return [mod.DeviceState(device_string="mps:0", capacity_mb=rung, used_mb=0.0, live_free_mb=float(free_mb),
                                budget_mb=rung, recommended_mb=float(DECLARED_MB), spec=spec)]

    def _compute_memory(*a, **kw):
        return {"dit": mod.ComponentMemory(component_name="dit", weight_bytes=1024 * MB,
                                           activation_bytes=256 * MB, overhead_bytes=0)}

    def _on_card(sorted_comps, comp_mem, devices, *a, **kw):
        return {name: ("mps:0", {}) for name, _ in sorted_comps}, list(devices)

    def _on_host(sorted_comps, comp_mem, devices, *a, **kw):
        return {name: ("cpu", {}) for name, _ in sorted_comps}, list(devices)

    def _price_host_footprint(plan, *a, **kw):
        plan.host_footprint = {"engine": mode, "total_bytes": HOST_SIDE_MB[plan.strategy] * MB,
                               "resident_bytes": 0, "base_bytes": 0, "loading": plan.loading_mode}

    monkeypatch.setattr(of_mod, "measure_owed", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_prepare_devices", _prepare_devices)
    monkeypatch.setattr(solver, "_compute_memory", _compute_memory)
    for name in ("_try_single_gpu_lifecycle", "_try_component_placement", "_try_pipeline_parallel",
                 "_try_block_scatter", "_try_weight_sharding", "_try_component_placement_lazy", "_try_zero3",
                 "_try_op_level_tiling", "_try_layer_streaming"):
        if hasattr(solver, name):
            monkeypatch.setattr(solver, name, lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_try_single_gpu", _on_card)
    monkeypatch.setattr(solver, "_try_lazy_sequential", _on_card)
    monkeypatch.setattr(solver, "_try_cpu_execution", _on_host)
    # `_try_cpu_streaming` is the solver's own: the rung's viability (its largest component against the host budget)
    # is what it decides; only its on-card sizing reads a container graph, stood in for here
    monkeypatch.setattr(solver, "_size_host_placement_on_device", lambda *a, **kw: True)
    monkeypatch.setattr(solver, "_price_host_footprint", _price_host_footprint)
    monkeypatch.setattr(solver, "_estimate_times", lambda *a, **kw: {})
    monkeypatch.setattr(solver, "_detect_op_level_tiling_pairs", lambda *a, **kw: {})
    monkeypatch.setattr(solver, "_flow_topology", lambda *a, **kw: {})
    monkeypatch.setattr(solver, "_declared_vae_scale", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_read_lm_config", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_weight_sizes_by_component", lambda *a, **kw: {"dit": {"w": 1024 * MB}})
    monkeypatch.setattr(solver, "_assign_drain_cliffs", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_assign_attention_budgets", lambda *a, **kw: None)
    return solver, _FakeContainer(), profile, mod.InputConfig(batch_size=1), mode


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_a_busy_unified_machine_runs_the_last_rung_when_it_fits(branch, monkeypatch):
    solver, container, profile, ic, mode = _solver(branch, monkeypatch, FREE_BUSY_MB)
    idle = HOST_SIDE_MB[min(("single_gpu", "lazy_sequential"), key=HOST_SIDE_MB.get)]
    assert idle > FREE_BUSY_MB > HOST_SIDE_MB["cpu_streaming"]          # the scenario: below every accelerator plan
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert plan.strategy == "cpu_streaming", (plan.strategy, plan.execution_door, plan.selection_reason)
    assert not plan.execution_door, plan.execution_door
    assert plan.busy_replan is not None, plan.selection_reason            # said, never a silent trade
    assert "machine busy" in plan.selection_reason, plan.selection_reason


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_no_rung_fits_what_is_free_is_refused_by_name(branch, monkeypatch):
    solver, container, profile, ic, mode = _solver(branch, monkeypatch, FREE_FULL_MB)
    assert HOST_SIDE_MB["cpu_streaming"] > FREE_FULL_MB
    with pytest.raises(RuntimeError) as refusal:
        solver.solve_smart(container, profile, ic, mode=mode)
    text = str(refusal.value)
    assert "free now" in text and "machine busy" in text, text[:600]
