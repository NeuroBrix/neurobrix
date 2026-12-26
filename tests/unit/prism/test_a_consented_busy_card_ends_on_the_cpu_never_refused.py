"""A card another program holds all but a few hundred MB of is planned on what is free down to the ladder's end - CPU
offload, then the CPU - never a plan whose largest piece is over what is free, and never a refusal while the CPU can run
it (the owner's rule 11: with the user's consent a run is never refused). Before: Sana_1600M on a V100-16GB with 294 MB
free (15 546 MB held by another process), `--accept-slow`. The busy re-plan took lazy_sequential with the text encoder
under zero3 "which fits what is free": zero3 was priced at its activations alone (166 MB), never at what its pass moves
onto the card - two 148.5 MB blocks, or its 1 125 MB embedding table moved op by op. The run died moving that table
(CUDA out of memory, "Tried to allocate 1.10 GiB") and was refused after its one re-plan.

What each test would do if the code were wrong, in both Prism twins: a component goes to zero3 on a card whose free
memory is under its activations and its window (red); the busy plan places a component on the card over what is free, or
the compiled engine's busy plan is refused (red); the slow plan escapes the consent, or is not named as CPU execution
(red); a request for the host gives a plan that holds anything on the card (red); the Triton engine, which computes on
the card on every rung, is refused without naming `--compiled`, the engine that runs on the CPU (red)."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

MB = 1 << 20
DECLARED_MB, FREE_MB, HELD_MB = 15845.0, 294.0, 15546.0          # the proof's V100-16GB, read by nvidia-smi
SANA = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder"],
                 "loop": {"components": ["transformer"]}, "post_loop": ["vae"]}}
# {component: (weights MB, activations MB, largest block MB, its weights outside any block, largest of them MB)}: the
# container's own figures (its safetensors headers and the plan of the proof)
COMPONENTS = {"text_encoder": (4986.0, 166.0, 148.5, 1125.0, 1125.0),
              "transformer": (3060.0, 132.0, 148.6, 87.8, 57.4),
              "vae": (1191.0, 2048.0, 0.0, 1191.1, 36.0)}


def _parsed(name):
    _w, _a, block, nonblock, largest = COMPONENTS[name]
    n = 20 if block else 0
    return {"blocks": {i: [f"blocks.{i}.w"] for i in range(n)}, "block_sizes": {i: block for i in range(n)},
            "non_block_keys": ["big", "rest"],
            "key_sizes": {"big": int(largest * MB), "rest": int((nonblock - largest) * MB),
                          **{f"blocks.{i}.w": int(block * MB) for i in range(n)}},
            "key_dtypes": {k: "float16" for k in ["big", "rest", *(f"blocks.{i}.w" for i in range(n))]}}


def _solver(branch, monkeypatch, free_mb=FREE_MB):
    """Prism on the proof's V100-16GB with `free_mb` free now, the cascade's own strategies left to choose (the streamed
    and tiled rungs aside: no graph here to cut), the container's figures given."""
    P = f"neurobrix.{branch}.prism"
    mod = importlib.import_module(f"{P}.solver")
    structure = importlib.import_module(f"{P}.structure")
    CPUConfig = importlib.import_module(f"{P}.cpu_config").CPUConfig
    mode = "triton" if branch == "triton" else "compiled"
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    spec = structure.DeviceSpec(
        index=0, name="Tesla V100-SXM2-16GB", memory_mb=16151, compute_capability="7.0",
        supports_dtypes=["float32", "float16"], architecture="volta",
        brand=structure.DeviceBrand.NVIDIA, unified_memory=False)
    profile = structure.PrismProfile(id="v100-16g", vendor="nvidia", devices=[spec],
                                     cpu=CPUConfig(model="Xeon", cores=16, threads=32, ram_mb=257530,
                                                   architecture="x86_64"))
    comps = {n: SimpleNamespace(name=n, graph=None, profile={"config": {"creator_dtype": "float16"}}) for n in COMPONENTS}

    class _Container:
        cache_path = None

        def get_manifest(self):
            return {"family": "image"}

        def get_neural_components(self):
            return list(comps.values())

        def get_component(self, name):
            return comps.get(name)

        def get_graph(self, name):
            return {}

        def get_shard_sizes(self):
            return {}

    solver = mod.PrismSolver()

    def _prepare_devices(_profile):
        busy = (getattr(solver, "_busy_caps", None) or {}).get("cuda:0")
        # as the real one: under a busy cap the rung holds the runtime's growth and the whole-component headroom once
        cap = DECLARED_MB if busy is None else mod.busy_rung_mb(
            busy, DECLARED_MB, solver._runtime_growth_fact(spec), solver.whole_component_fraction)
        d = mod.DeviceState(device_string="cuda:0", capacity_mb=cap, used_mb=0.0, live_free_mb=free_mb,
                            budget_mb=cap, recommended_mb=DECLARED_MB, spec=spec)
        d.live_held_mb = DECLARED_MB - free_mb
        return [d]

    monkeypatch.setattr(solver, "_prepare_devices", _prepare_devices)
    monkeypatch.setattr(solver, "_busy_readings", lambda _p: ({"cuda:0": free_mb}, None, DECLARED_MB - free_mb))
    monkeypatch.setattr(solver, "_compute_memory", lambda *a, **kw: {n: mod.ComponentMemory(
        component_name=n, weight_bytes=int(w * MB), activation_bytes=int(a * MB), overhead_bytes=0)
        for n, (w, a, *_r) in COMPONENTS.items()})
    monkeypatch.setattr(solver, "_parse_blocks", lambda _c, name: _parsed(name))
    monkeypatch.setattr(solver, "_host_budget_mb", lambda _p: 131072.0)
    monkeypatch.setattr(solver, "_flow_topology", lambda *a, **kw: SANA)
    monkeypatch.setattr(solver, "_classify_lifecycle", lambda _c: ({"transformer"}, {"text_encoder", "vae"}))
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
    solver._lm_component_name = None                 # no language model (the streamed rung, stubbed, sets it)
    return solver, _Container(), profile, mod.InputConfig(batch_size=1, height=1024, width=1024), mode, mod


def _on_card_mb(solver, container, plan, mod):
    """The most the plan holds on cuda:0 at once, each component as it holds it (`_held_as_planned_mb`)."""
    d = mod.DeviceState(device_string="cuda:0", capacity_mb=FREE_MB, used_mb=0.0, budget_mb=FREE_MB, spec=None)
    return max([solver._held_as_planned_mb(container, n, plan.component_memory[n], d, a)
                for n, a in plan.components.items() if "cuda:0" in (a.devices or [])] or [0.0])


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_zero3_is_priced_at_what_its_pass_moves_onto_the_card(branch, monkeypatch):
    """The text encoder's activations (166 MB) fit the 294 MB free; its pass moves a 1 125 MB table: never zero3."""
    solver, container, profile, ic, mode, mod = _solver(branch, monkeypatch)
    solver._mode = mode
    solver._component_dtypes = {n: "float16" for n in COMPONENTS}       # the solve's run dtypes
    largest, = solver._prepare_devices(profile)
    largest.budget_mb = largest.capacity_mb = FREE_MB
    mem = mod.ComponentMemory(component_name="text_encoder", weight_bytes=int(4986 * MB),
                              activation_bytes=int(166 * MB), overhead_bytes=0)
    got = solver._place_component(container, "text_encoder", mem, [largest], {}, profile)
    assert got is None or not str(got[0]).startswith("zero3:"), got
    # the window: one block beside the table while it is not resident; two blocks once the grant holds it
    assert solver._zero3_window_mb(container, "text_encoder") == 148.5 + 1125.0
    assert solver._zero3_window_mb(container, "text_encoder", resident_mb=1125.0) == 2 * 148.5
    assert solver._zero3_window_mb(container, "text_encoder", resident_mb=None) == 2 * 148.5


def test_the_compiled_busy_plan_ends_on_the_cpu(monkeypatch):
    solver, container, profile, ic, mode, mod = _solver("pytorch", monkeypatch)
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert not plan.execution_door and plan.busy_replan is not None, (plan.execution_door, plan.busy_replan)
    assert _on_card_mb(solver, container, plan, mod) <= FREE_MB, {n: a.device for n, a in plan.components.items()}
    assert all(a.device == "cpu" for a in plan.components.values()), {n: a.device for n, a in plan.components.items()}


def test_the_cpu_end_goes_through_the_named_slow_plan_consent(monkeypatch):
    solver, container, profile, ic, mode, _mod = _solver("pytorch", monkeypatch)
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    slow_plan = importlib.import_module("neurobrix.pytorch.prism.slow_plan")
    got = slow_plan.assess_slow_plan(plan, profile)
    assert got.requires_slow_consent and got.strategy_label == "Full CPU execution", got
    from neurobrix.core.slow_consent import SlowPlanConsentRequired
    said = str(SlowPlanConsentRequired("Sana_1600M_1024px_MultiLing", got))
    assert said.startswith("Loading Sana_1600M_1024px_MultiLing requires Full CPU execution"), said


def test_a_card_with_room_keeps_its_plan_on_the_card(monkeypatch):
    """The window priced, a card with room for it still takes the streamed card plan, never the host."""
    solver, container, profile, ic, mode, mod = _solver("pytorch", monkeypatch, free_mb=4000.0)
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert any(a.device == "cuda:0" for a in plan.components.values()), {n: a.device for n, a in plan.components.items()}
    assert _on_card_mb(solver, container, plan, mod) <= 4000.0


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_strategy_that_ran_out_of_memory_is_never_given_again(branch, monkeypatch):
    """`declined` (a run that consented to a slow plan and whose plan ran out of device memory): Prism gives the next
    rung down, never the strategy that failed - on an idle card where the fast plan fits by its price (the plan the
    second proof got twice: single_gpu, "nothing else to try")."""
    solver, container, profile, ic, mode, mod = _solver(branch, monkeypatch, free_mb=DECLARED_MB)
    fast = solver.solve_smart(container, profile, ic, mode=mode)
    below = solver.solve_smart(container, profile, ic, mode=mode, declined=(fast.strategy,))
    assert below.strategy != fast.strategy, (fast.strategy, below.strategy)
    assert any(r[0] == fast.strategy and "ran out of device memory in this run" in r[2] for r in solver._rejected), \
        solver._rejected
    again = solver.solve_smart(container, profile, ic, mode=mode)
    assert again.strategy == fast.strategy, "the declined strategies are the one request's, never the solver's next"


def test_the_compiled_descent_ends_on_the_cpu(monkeypatch):
    """Every card strategy declined in turn, the compiled engine's ladder ends on the CPU, never on a refusal."""
    solver, container, profile, ic, mode, mod = _solver("pytorch", monkeypatch, free_mb=DECLARED_MB)
    declined, plan = [], solver.solve_smart(container, profile, ic, mode=mode)
    while any(a.device != "cpu" for a in plan.components.values()):
        declined.append(plan.strategy)
        assert len(declined) < 16, declined
        plan = solver.solve_smart(container, profile, ic, mode=mode, declined=tuple(declined))
    assert all(a.device == "cpu" for a in plan.components.values()), (declined, plan.strategy)


def test_the_triton_busy_refusal_names_the_engine_that_runs_on_the_cpu(monkeypatch):
    """294 MB free: under the Triton engine no rung fits the card (each computes there) - refused by name, never a plan
    whose largest piece is over what is free."""
    solver, container, profile, ic, mode, mod = _solver("triton", monkeypatch)
    try:
        plan = solver.solve_smart(container, profile, ic, mode=mode)
    except RuntimeError as refused:
        assert "The CPU plan runs under the PyTorch engine (`--compiled`)" in str(refused), refused
        return
    assert _on_card_mb(solver, container, plan, mod) <= FREE_MB, {n: a.device for n, a in plan.components.items()}


def test_the_triton_busy_refusal_is_named_with_the_card_s_figures_never_cannot_run(monkeypatch):
    """The refusal is the typed one the command's door answers (`CpuPlanUnderPyTorch`), its text what the plan needs on
    the card against what is free and the engine that has the CPU plan - never "This model cannot run on this machine",
    which is false: it runs, under the PyTorch engine."""
    from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
    solver, container, profile, ic, _mode, _mod = _solver("triton", monkeypatch)
    with pytest.raises(CpuPlanUnderPyTorch) as refused:
        solver.solve_smart(container, profile, ic, mode="triton")
    said = str(refused.value)
    assert "cannot run on this machine" not in said, said
    assert "are free now" in said and "needs" in said and "MB on cuda:0" in said, said
    assert said.endswith("The CPU plan runs under the PyTorch engine (`--compiled`)."), said
    assert refused.value.strategy == "cpu_execution" and refused.value.strategy_label == "Full CPU execution"


def test_the_busy_line_names_the_plan_that_runs(monkeypatch, caplog):
    """The compiled busy plan that ends with every component on the CPU is said as the CPU's, as the slow-plan consent
    says it ("Full CPU execution"), never as the rung that placed it (lazy_sequential, "which fits what is free")."""
    solver, container, profile, ic, mode, _mod = _solver("pytorch", monkeypatch)
    with caplog.at_level("WARNING"):
        plan = solver.solve_smart(container, profile, ic, mode=mode)
    assert all(a.device == "cpu" for a in plan.components.values())
    said = [r.getMessage() for r in caplog.records if "machine busy" in r.getMessage()]
    assert said and all("running cpu_execution instead" in m for m in said), said
