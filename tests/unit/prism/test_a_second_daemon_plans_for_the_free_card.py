"""A second model served on a card another daemon already holds is planned for the memory free there, the runtime's
growth during the run held back from it as on an idle card - placed off the card or refused at load, never a plan that
runs out of device memory at its first request. Before: a V100-16GB where a 7B model's daemon held 15 394 MB; the
second daemon (a 1.1B model, the compiled engine) read 422 MB free once its context was counted, re-planned zero3 on
the card "which fits what is free" with 34 MB kept for the runtime's growth (the whole-component fraction of the 422 MB
rung), and its requests ended HTTP 500: cuBLAS could not create its handle, then zero3's block prefetch asked 22 MiB
with 3.62 MiB free (the process held 720 MB: its 306 MB context, 336 MB the allocator reserved, 78 MB the runtime grew).
The Triton engine kept nothing for its measured 911 MB growth on a busy card (the busy rung was what is free).

What each test would do if the code were wrong, in both Prism twins: the busy rung keeps less room for the runtime's
growth than the idle card's plan keeps, or more than that room (red); the compiled engine's busy plan places a
component on the card's 422 MB (red); the execution door lets through a plan that fits what is free only without the
runtime's growth beside it (red); the Triton engine's refusal at load does not name the card, what is free, what other
processes hold and what the plan needs (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

MB = 1 << 20
TOTAL_MB, CONTEXT_MB = 16151.0, 306.0                  # the proof's V100-16GB as nvidia-smi reads it, the profile's context
HELD_MB, RAW_FREE_MB = 15394.0, 728.0                  # the first daemon's hold, the card's free before our context
FREE_NOW_MB = RAW_FREE_MB - CONTEXT_MB                 # 422 MB: the figure the busy re-plan is solved on
# {component: (weights MB, activations MB, largest block MB, non-block weights MB, largest of them MB)}: the served
# 1.1B model's figures as its plan read them (22 blocks, its embedding table outside them; the head a component alone)
COMPONENTS = {"model": (1984.0, 87.5, 84.5, 125.0, 125.0), "lm_head": (125.0, 0.13, 0.0, 125.0, 125.0)}
# its two components run at every step (the KV cache's own pricing is not this gate's: no state declared here)
FLOW = {"flow": {"type": "iterative_process", "pre_loop": [], "loop": {"components": ["model", "lm_head"]},
                 "post_loop": []}}


def _mod(branch, name):
    return importlib.import_module(f"neurobrix.{branch}.prism.{name}")


def _profile(branch):
    structure, CPUConfig = _mod(branch, "structure"), _mod(branch, "cpu_config").CPUConfig
    spec = structure.DeviceSpec(
        index=0, name="Tesla V100-SXM2-16GB", memory_mb=16151, compute_capability="7.0",
        supports_dtypes=["float32", "float16"], architecture="volta",
        brand=structure.DeviceBrand.NVIDIA, unified_memory=False)
    spec.runtime_context_mb = int(CONTEXT_MB)
    return structure.PrismProfile(id="v100-16g", vendor="nvidia", devices=[spec],
                                  cpu=CPUConfig(model="Xeon", cores=16, threads=32, ram_mb=131072,
                                                architecture="x86_64")), spec


def _reading(branch, raw_free_mb):
    """The card as the driver's tool reads it from a process with no context there yet (`read_device_sharing`)."""
    DeviceReading = _mod(branch, "memory_budget").DeviceReading
    return lambda _index: DeviceReading(kind="device", capacity_mb=TOTAL_MB, free_mb=raw_free_mb,
                                        held_by_others_mb=HELD_MB, own_context_mb=0.0,
                                        measured=True, source="nvidia-smi")


def _bare_solver(branch, monkeypatch, raw_free_mb=RAW_FREE_MB):
    mod = _mod(branch, "solver")
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    monkeypatch.setattr(mod, "read_device_sharing", _reading(branch, raw_free_mb))
    solver = mod.PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    solver._growth_model = None                       # never measured: the vendor file's envelope, as a first launch
    return solver, mod


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_busy_rung_keeps_the_room_the_idle_card_keeps_for_the_runtime_s_growth(branch, monkeypatch):
    """The room a plan leaves beside its components for what the runtime grows to during the run is an amount, the same
    on a busy card as on the idle one - never a share of what is free (34 MB of 422 under the compiled engine, none
    under the Triton engine where 911 MB are measured)."""
    profile, _spec = _profile(branch)
    solver, _mod_ = _bare_solver(branch, monkeypatch)
    idle, = solver._prepare_devices(profile)
    kept_idle = (TOTAL_MB - CONTEXT_MB) - solver._part_of_rung_mb(idle.budget_mb, idle.spec)
    solver._busy_caps = {"cuda:0": FREE_NOW_MB}
    busy, = solver._prepare_devices(profile)
    assert busy.live_free_mb == FREE_NOW_MB, busy.live_free_mb
    kept_busy = FREE_NOW_MB - solver._part_of_rung_mb(busy.budget_mb, busy.spec)
    assert kept_busy >= min(kept_idle, FREE_NOW_MB) - 1.0, (kept_busy, kept_idle, busy.budget_mb)
    assert 0.0 <= busy.budget_mb <= idle.budget_mb, (busy.budget_mb, idle.budget_mb)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_card_with_room_beyond_the_growth_is_re_planned_on_that_room(branch, monkeypatch):
    """The held-back amount is the growth, no more: a busy card with 6 GB free keeps a usable part of what is free less
    the idle card's room for the growth - the plan still uses the card."""
    profile, _spec = _profile(branch)
    solver, _mod_ = _bare_solver(branch, monkeypatch, raw_free_mb=6000.0 + CONTEXT_MB)
    idle, = solver._prepare_devices(profile)
    kept_idle = (TOTAL_MB - CONTEXT_MB) - solver._part_of_rung_mb(idle.budget_mb, idle.spec)
    solver._busy_caps = {"cuda:0": 6000.0}
    busy, = solver._prepare_devices(profile)
    assert solver._part_of_rung_mb(busy.budget_mb, busy.spec) == pytest.approx(6000.0 - kept_idle, abs=1.0)


def _parsed(name):
    _w, _a, block, nonblock, largest = COMPONENTS[name]
    n = 22 if block else 0
    return {"blocks": {i: [f"blocks.{i}.w"] for i in range(n)}, "block_sizes": {i: block for i in range(n)},
            "non_block_keys": ["big", "rest"],
            "key_sizes": {"big": int(largest * MB), "rest": int((nonblock - largest) * MB),
                          **{f"blocks.{i}.w": int(block * MB) for i in range(n)}},
            "key_dtypes": {k: "float16" for k in ["big", "rest", *(f"blocks.{i}.w" for i in range(n))]}}


def _served_solver(branch, monkeypatch, raw_free_mb=RAW_FREE_MB):
    """Prism serving the 1.1B model on the busy card: the real device reading and budget (`_prepare_devices`), the
    model's figures given, the cascade's strategies left to choose (the cut rungs aside: no graph here to cut)."""
    profile, _spec = _profile(branch)
    solver, mod = _bare_solver(branch, monkeypatch, raw_free_mb)
    comps = {n: SimpleNamespace(name=n, graph=None, profile={"config": {"creator_dtype": "float16"}}) for n in COMPONENTS}

    class _Container:
        cache_path = None

        def get_manifest(self):
            return {"family": "llm"}

        def get_neural_components(self):
            return list(comps.values())

        def get_component(self, name):
            return comps.get(name)

        def get_graph(self, name):
            return {}

        def get_shard_sizes(self):
            return {}

    monkeypatch.setattr(solver, "_compute_memory", lambda *a, **kw: {n: mod.ComponentMemory(
        component_name=n, weight_bytes=int(w * MB), activation_bytes=int(a * MB), overhead_bytes=0)
        for n, (w, a, *_r) in COMPONENTS.items()})
    monkeypatch.setattr(solver, "_parse_blocks", lambda _c, name: _parsed(name))
    monkeypatch.setattr(solver, "_host_budget_mb", lambda _p: 131072.0)
    monkeypatch.setattr(solver, "_flow_topology", lambda *a, **kw: FLOW)
    monkeypatch.setattr(solver, "_classify_lifecycle", lambda _c: ({"model", "lm_head"}, set()))
    monkeypatch.setattr(solver, "_get_component_dtype", lambda *a, **kw: "float16")
    monkeypatch.setattr(solver, "_try_layer_streaming", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_try_op_level_tiling", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_spatial_component_tiling", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_estimate_times", lambda group, *a, **kw: {
        n: "not estimated: no measured facts here" for _s, n, _a, _d in group})
    monkeypatch.setattr(solver, "_detect_op_level_tiling_pairs", lambda *a, **kw: {})
    monkeypatch.setattr(solver, "_declared_vae_scale", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_read_lm_config", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_weight_sizes_by_component", lambda *a, **kw: {
        n: {"w": int(w * MB)} for n, (w, *_r) in COMPONENTS.items()})
    if hasattr(solver, "_assign_drain_cliffs"):       # the Triton twin's drain cliffs
        monkeypatch.setattr(solver, "_assign_drain_cliffs", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_assign_attention_budgets", lambda *a, **kw: None)
    monkeypatch.setattr(solver, "_component_output_bytes", lambda *a, **kw: 0)
    solver._lm_component_name = None
    ic = mod.InputConfig(batch_size=1, seq_len=128)
    return solver, _Container(), profile, ic, mod


def test_the_compiled_second_daemon_is_placed_off_the_card(monkeypatch):
    """The served model on the card's 422 MB: the decoder on the host (through the slow-plan consent), never zero3 there
    with its window and activations over what the runtime's growth leaves. The growth is measured (242 MB), so the 180 MB
    it leaves are usable: what the plan puts there stays inside them."""
    solver, container, profile, ic, _mod_ = _served_solver("pytorch", monkeypatch)
    plan = solver.solve_smart(container, profile, ic, serve_mode=True, mode="compiled")
    assert not plan.execution_door and plan.busy_replan is not None, (plan.execution_door, plan.busy_replan)
    on_card = {n: (a.strategy, a.device) for n, a in plan.components.items() if a.device != "cpu"}
    assert "model" not in on_card and not any(s == "zero3" for s, _ in on_card.values()), on_card
    card = _mod_.DeviceState(device_string="cuda:0", capacity_mb=FREE_NOW_MB, used_mb=0.0, budget_mb=FREE_NOW_MB,
                             spec=profile.devices[0])
    held = sum(solver._held_as_planned_mb(container, n, plan.component_memory[n], card, plan.components[n])
               for n in on_card)
    assert held + solver._runtime_growth_fact(card.spec)[0] <= FREE_NOW_MB, (on_card, held)


def test_the_triton_second_daemon_is_refused_at_load_by_name(monkeypatch):
    """The Triton engine computes on the card in every plan: 422 MB free do not hold its 911 MB growth - refused at
    load, naming the card, what is free, what other processes hold and what the plan needs."""
    from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
    solver, container, profile, ic, _mod_ = _served_solver("triton", monkeypatch)
    with pytest.raises(CpuPlanUnderPyTorch) as refused:
        solver.solve_smart(container, profile, ic, serve_mode=True, mode="triton")
    said = str(refused.value)
    assert "cuda:0" in said and f"{FREE_NOW_MB:,.0f} MB are free now" in said, said
    assert f"{HELD_MB:.0f} MB taken by other applications" in said and "needs" in said, said


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_plan_that_fits_what_is_free_only_without_the_growth_is_not_let_through(branch, monkeypatch):
    """2 300 MB free: the plan of the facts (the whole model on the card, 2 197 MB) fits what is free, not with the room
    the runtime grows into beside it. The door shuts and the re-plan holds the card within what is free less that room
    (before, the door read the plan alone and let it run into the growth)."""
    from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
    free_mb = 2300.0
    solver, container, profile, ic, mod = _served_solver(branch, monkeypatch, raw_free_mb=free_mb + CONTEXT_MB)
    idle, = solver._prepare_devices(profile)
    kept = (TOTAL_MB - CONTEXT_MB) - solver._part_of_rung_mb(idle.budget_mb, idle.spec)
    try:
        plan = solver.solve_smart(container, profile, ic, serve_mode=True, mode=solver._mode)
    except CpuPlanUnderPyTorch:
        return                                        # the Triton engine refused at load by name (the test above)
    card = mod.DeviceState(device_string="cuda:0", capacity_mb=free_mb, used_mb=0.0, budget_mb=free_mb, spec=None)
    held = [solver._held_as_planned_mb(container, n, plan.component_memory[n], card, a)
            for n, a in plan.components.items() if a.device == "cuda:0"]
    assert plan.busy_replan is not None, plan.strategy
    assert sum(held) + kept <= free_mb, (plan.strategy, held, kept)


def test_the_triton_capacity_refusal_says_what_is_free_not_the_rung_left_after_the_growth():
    """The busy card's rung is what is free less the runtime's growth (283 MB of 1 194 free): the refusal says the
    1 194 MB free and all the run keeps aside, never the rung as "free" with the growth missing from what is kept."""
    sp = importlib.import_module("neurobrix.triton.prism.slow_plan")
    card = SimpleNamespace(device_string="cuda:0", capacity_mb=283.0, live_free_mb=1194.0,
                           spec=SimpleNamespace(has_unified_memory=False))
    said = str(sp.capacity_refusal("", on_card=True, unified=False, devices=[card],
                                   sorted_comps=[("model", SimpleNamespace(total_mb=2102.0))], host_mb=131072.0,
                                   overflow={"cpu_streaming": ("cuda:0", -1624.0, {"model": 249.0})},
                                   biggest=("model", 2102.0)))
    assert "nothing is usable there: 1,194 MB are free and the run keeps 2,818 MB aside" in said, said
