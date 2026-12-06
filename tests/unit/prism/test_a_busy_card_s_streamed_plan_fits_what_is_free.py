"""A streamed plan taken on a busy card fits the memory free now while it RUNS, and says what the fast plan needs against
what is free. Before: Sana on a V100-16GB another process held 12 390 MB of (3 452 MB free), the busy re-plan granted each
zero3 component the room its own phase leaves (text encoder 2 712 MB resident, transformer 2 746 MB on the compiled
engine; 1 171 and 914 MB on the Triton one) — priced phase by phase, as the flow releases a finished component. The
daemon served that plan warm (its residency tier host_pinned), and a warm daemon's flow releases nothing: the text
encoder's resident blocks stayed beside the transformer's, out of memory on both engines. The warning read "the fast plan
single_gpu (not estimated) lacks 30,088 MB of the 3452 MB free now" (compiled) and "lacks 0 MB" (Triton): the host side
of the plan, set against a card's free memory.

What each test would do if the code were wrong: the daemon serves the phase-priced plan warm, so what is on the card while
a component runs is every component's resident part beside its activations (6 585 MB of resident blocks on the compiled
engine; on the Triton one the decoder's activations beside 2 085 MB of them), past the 3 452 MB — RED; the warning
carries no "needs N MB on cuda:0" whose shortfall is the door's planned figure less the free one, or says "not
estimated" beside a figure — RED; what others hold is the budget less the free figure, not the card's reading — RED. A
flow that holds every component together (a text decode) keeps serving warm — RED if the rule made it cold."""
from __future__ import annotations

import importlib
import json
import re
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.residency import resident_beside
from neurobrix.core.state.residency_tier import ResidencyPlan
from tests.unit.prism import test_a_busy_card_with_no_reload_rate_is_planned_streamed_never_refused as busy_card

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

FREE_MB, HELD_MB = 3452.0, 12393.0        # the V100-16GB of the proof: 16 151 MB less 306 MB of context, 12 393 held
SANA = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder"],
                 "loop": {"components": ["transformer"]}, "post_loop": ["vae"]}}
# the busy plan Prism gives each engine at 3 452 MB free (its zero3 grants, MB) and each component's activations as the
# plan priced them (MB; the Triton ones times the arena's replay ratio the plan states)
BUSY_PLAN = {
    "compiled": {"text_encoder": (2712.0, 166.5), "transformer": (2746.0, 132.3), "vae": (1127.0, 2048.0)},
    "triton": {"text_encoder": (1171.0, 56.1 * 1.609), "transformer": (914.0, 246.2 * 1.824),
               "vae": (0.0, 1536.0 * 2.085)},
}


def _served(mode, plan, topo_path):
    from neurobrix.serving.engine import InferenceEngine
    eng = object.__new__(InferenceEngine)
    eng.mode = mode
    return eng._resolve_warm_serving(plan, topo_path)


def _busy_plan(mode):
    return SimpleNamespace(
        strategy="zero3", loading_mode="lazy",
        components={n: SimpleNamespace(strategy="zero3", resident_weight_mb=r) for n, (r, _a) in BUSY_PLAN[mode].items()},
        residency_plan=ResidencyPlan(residency_tier="host_pinned", vram_budget_mb=FREE_MB,
                                     host_pinned_budget_mb=104857.6, peer_spill_allowed=False,
                                     interconnect_bandwidth_gbps=0.0, prefetch_depth=3,
                                     reason="weights (9238 MB) exceed usable VRAM (3452 MB) but fit host pinned budget"))


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_the_busy_plans_components_on_the_card_at_once_fit_what_is_free(mode, tmp_path):
    topo = tmp_path / "topology.json"
    topo.write_text(json.dumps(SANA))
    plan = _busy_plan(mode)
    warm = _served(mode, plan, topo)
    figures = BUSY_PLAN[mode]
    on_card = {}
    for name, (resident, activations) in figures.items():
        # the flow's own release rule (core/flow/residency, both engines' iterative handlers): a warm daemon's flow is
        # persistent and releases nothing — every component's resident part is on the card beside the one running
        beside = resident_beside(SANA, name, persistent=warm)
        others = set(figures) - {name} if beside is None else set(beside)
        on_card[name] = resident + activations + sum(figures[o][0] for o in others)
    assert max(on_card.values()) <= FREE_MB, (warm, on_card)


def test_a_flow_that_holds_every_component_together_still_serves_warm(tmp_path):
    topo = tmp_path / "topology.json"
    topo.write_text(json.dumps({"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive"}}}))
    plan = SimpleNamespace(strategy="lazy_sequential", loading_mode="lazy",
                           components={"model": None, "lm_head": None}, residency_plan=_busy_plan("compiled").residency_plan)
    assert _served("compiled", plan, topo) and _served("triton", plan, topo)
    eager = SimpleNamespace(**{**vars(plan), "loading_mode": "eager"})
    sana = tmp_path / "sana.json"
    sana.write_text(json.dumps(SANA))
    assert _served("compiled", eager, sana), "an eager plan holds its components together: warm"
    disk = SimpleNamespace(**{**vars(plan), "residency_plan": ResidencyPlan(
        residency_tier="disk_stream", vram_budget_mb=FREE_MB, host_pinned_budget_mb=0.0, peer_spill_allowed=False,
        interconnect_bandwidth_gbps=0.0, prefetch_depth=0)})
    assert not _served("compiled", disk, topo), "a tier that streams from disk is cold"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_busy_warning_says_what_the_fast_plan_needs_against_what_is_free(branch, monkeypatch, tmp_path):
    monkeypatch.setattr(busy_card, "FREE_MB", FREE_MB)
    monkeypatch.setattr(busy_card, "HELD_MB", HELD_MB)
    solver, container, profile, ic, mode, _probes = busy_card._busy_card_solver(branch, monkeypatch, tmp_path)
    facts = solver.solve_smart(container, profile, ic, mode=mode, replan=False)
    door = facts.execution_door_mb if hasattr(facts, "execution_door_mb") else None
    plan = solver.solve_smart(container, profile, ic, mode=mode)
    why = plan.selection_reason
    m = re.search(r"the fast plan (\w+) needs ([\d,]+) MB on cuda:0 and ([\d,]+) MB are free now: it lacks ([\d,]+) MB",
                  why)
    assert m, why[:400]
    need, free, short = (float(g.replace(",", "")) for g in m.groups()[1:])
    # the door's own figures: the facts' plan places its window (half the 15 845 MB card) where 3 452 MB are free
    assert door and abs(need - door["planned_mb"]) <= 1 and free == FREE_MB, (door, why[:400])
    assert abs(short - (need - free)) <= 1 and short > 0, why[:400]
    assert "(not estimated)" not in why.split(";")[0], why[:400]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_busy_warning_names_what_the_cards_reading_says_others_hold(branch, monkeypatch):
    """The Triton engine's budget is net of the runtime's measured growth (14 934 MB here): the budget less the free
    figure read 11 482 MB "taken by other applications" where the card's reading said 12 393 — RED."""
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    monkeypatch.delenv("NBX_PRISM_BUDGET_MB", raising=False)
    solver = mod.PrismSolver()
    d = mod.DeviceState(device_string="cuda:0", capacity_mb=14934.0, used_mb=0.0, live_free_mb=FREE_MB,
                        budget_mb=14934.0, recommended_mb=15845.0, spec=None)
    d.live_held_mb = HELD_MB
    monkeypatch.setattr(solver, "_prepare_devices", lambda _p: [d])
    monkeypatch.setattr(mod, "memory_state", lambda: SimpleNamespace(available_mb=200000.0, measured=True))
    caps, host_free, held = solver._busy_readings(SimpleNamespace(devices=[]))
    assert caps == {"cuda:0": FREE_MB} and host_free is None and held == HELD_MB, (caps, host_free, held)
