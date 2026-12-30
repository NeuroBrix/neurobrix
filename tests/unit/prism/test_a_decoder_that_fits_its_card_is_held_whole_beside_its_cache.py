"""A decoder that fits its card beside its cache is held there whole, never streamed from the host.

Three text models of the catalogue ran many times slower than their creator on 2026-12-23, on both engines: a fixed
3 072 MB was kept back when the cache was sized, whatever the card, beside what already stands for the runtime's growth
(measured: off the budget; not measured: a share of the card, `_part_of_rung_mb`). DeepSeek-Prover-V2-7B took 13 838 MB
of the 15 845 a 16 GB card gives and was refused whole. A captured run costs memory too, and spares launches only: the
plan gives the prefill's up, then the decode step's, before it streams a weight.

What this test does if the code is wrong: the capacity cells fail when the cache is sized against another figure than
the one a component held whole was accepted against, or when the Triton branch grants the memory its deferred drain
keeps back; the held cells when a run prices one component of the several it holds, counts the decoder's cache twice, or
leaves out what its captured runs hold; the 7B cells when its plan is not whole, or its cache leaves the capacity (plan
and cache equal to the whole 15 845 MB budget ran out of memory on 2026-11-15); the ladder cells when a capture is given
up that did not have to be, in another order, or for a plan that stays off the card, or when the plan stops saying what
it keeps.
"""
from types import SimpleNamespace as NS

import pytest

from neurobrix.pytorch.core.runtime.graph.sequence_graph import DECODE, DISABLE_SWITCH, PREFILL
from neurobrix.pytorch.prism import PrismSolver
from neurobrix.pytorch.prism.sequence_graph_reserve import solve_keeping_captures
from neurobrix.pytorch.prism.solver import ComponentMemory
from neurobrix.triton.prism import PrismSolver as TritonPrismSolver
from neurobrix.triton.prism.solver import ComponentMemory as TritonComponentMemory
from tests.unit.prism._pinned_machine import (V100_16GB, container_root, no_door, pin_dedicated_card, pin_host,
                                              pin_no_calibration, profile)

MIB = 1024 * 1024
RUNG = 15845.0
CARD = NS(device_string="cuda:0", spec=NS())
WHOLE = ("single_gpu", "single_gpu_lifecycle")
MODEL = "Qwen2.5-Coder-7B-Instruct"


# --- the capacity -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("growth,part", [((300.0, "measured"), 1.0), (None, 0.92)])
def test_the_cache_is_sized_against_what_a_whole_component_was_accepted_against(growth, part):
    s = PrismSolver()
    s._effective_capacity_mb, s._runtime_growth_fact = (lambda d: RUNG), (lambda spec: growth)
    assert s._kv_capacity_bytes(CARD) == int(s._usable_mb(CARD) * MIB) == int(RUNG * part * MIB)


@pytest.mark.parametrize("cls", [PrismSolver, TritonPrismSolver])
def test_a_plan_states_the_band_it_kept(cls):
    s, spec = cls(), NS(memory_mb=10000, has_unified_memory=False)
    s._runtime_growth_fact = lambda spec: None
    band, why = s._stated_margin("single_gpu", spec)
    assert band in (799, 800) and "not measured" in why
    s._runtime_growth_fact = lambda spec: (300.0, "measured")
    assert s._stated_margin("single_gpu", spec) == (None, ""), "the measured growth is off the budget already"
    assert s._stated_margin("operation_split", spec)[0] == s._margin_mb(10000)


@pytest.mark.parametrize("cls", [PrismSolver, TritonPrismSolver])
@pytest.mark.parametrize("growth,room,held,want,given", [
    (None, 100, 14700, 500, True),            # refused by the share alone: the asked positions, no more
    (None, 900, 13000, 900, False),           # the room holds the request already
    (None, 0, 15700, 0, False),               # the card itself does not hold it
    ((242.0, "measured"), 100, 14700, 100, False),   # a measured growth yields nothing
])
def test_a_share_that_stands_for_an_unmeasured_growth_refuses_no_model_the_card_holds(cls, growth, room, held, want, given):
    s, spec = cls(), NS(memory_mb=RUNG, has_unified_memory=False)
    dev = NS(device_string="cuda:0", spec=spec)
    s._effective_capacity_mb, s._runtime_growth_fact = (lambda d: RUNG), (lambda spec: growth)
    s._kv_min_bytes = lambda c: 500 * MIB
    if cls is TritonPrismSolver:
        s._deferred_drain_floor_mb, s._mode = (lambda d: 0.0), "triton"
    kept = s._stated_margin("single_gpu", spec)[0]
    assert s._kv_room_past_the_margin("single_gpu", None, dev, room * MIB, held * MIB) == want * MIB
    left, why = s._stated_margin("single_gpu", spec)
    assert ("went to the decode cache" in why) is given
    if given:
        assert abs(left - (RUNG - held - want)) <= 1, "what is left of the card, said"
    else:
        assert left == kept


@pytest.mark.parametrize("floor,want", [(645, 500), (646, 100)])     # 15 845 - 14 700 held = 1 145 for floor and cache
def test_what_the_deferred_drain_keeps_back_is_never_granted_to_the_cache(floor, want):
    s, spec = TritonPrismSolver(), NS(memory_mb=RUNG, has_unified_memory=False)
    dev = NS(device_string="cuda:0", spec=spec)
    s._effective_capacity_mb, s._runtime_growth_fact, s._mode = (lambda d: RUNG), (lambda spec: None), "triton"
    s._kv_min_bytes, s._deferred_drain_floor_mb = (lambda c: 500 * MIB), (lambda d: float(floor))
    assert s._kv_room_past_the_margin("single_gpu", None, dev, 100 * MIB, 14700 * MIB) == want * MIB


# --- what a whole plan holds ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls,mem", [(PrismSolver, ComponentMemory), (TritonPrismSolver, TritonComponentMemory)])
def test_a_whole_plan_holds_every_component_and_the_dearest_activation(cls, mem):
    s = cls()
    s._lm_component_name = "model"
    s._live_activation_mb = lambda m, *dev: m.activation_bytes / MIB
    parts = {"model": mem("model", 10 * MIB, 5 * MIB, 1 * MIB), "head": mem("head", 3 * MIB, 4 * MIB, 0),
             "vae": mem("vae", 2 * MIB, 9 * MIB, 0)}
    s._classify_lifecycle = lambda c: (["model", "head"], ["vae"])
    assert s._whole_held_bytes("single_gpu", parts, 2 * MIB, None, CARD) == (16 + 9) * MIB
    # the decoder's cache estimate (2) comes out before the dearest is chosen: the head's 4 is dearer than its 3
    assert s._whole_held_bytes("single_gpu_lifecycle", parts, 2 * MIB, None, CARD) == (14 + max(4, 11)) * MIB
    assert parts["model"].activation_bytes == 5 * MIB, "the loop's figures stay whole"


@pytest.mark.parametrize("strategy", WHOLE)
@pytest.mark.parametrize("holder", ["model", "vae"])                  # kept for the whole run; loaded for its phase
def test_a_whole_plan_holds_what_its_captured_runs_hold(strategy, holder):
    s = PrismSolver()
    s._lm_component_name = "model"
    s._live_activation_mb = lambda m, *dev: m.activation_bytes / MIB
    s._classify_lifecycle = lambda c: (["model"], ["vae"])

    def held(captured):
        parts = {"model": ComponentMemory("model", 10 * MIB, 5 * MIB, 1 * MIB),
                 "vae": ComponentMemory("vae", 2 * MIB, 9 * MIB, 0)}
        parts[holder].sequence_graph_bytes = captured
        return s._whole_held_bytes(strategy, parts, 2 * MIB, None, CARD)
    assert held(3 * MIB) - held(0) == 3 * MIB


# --- the 7B on the rack's 16 GB card ------------------------------------------------------------------------------------

def _plan(monkeypatch, mode, asked, card=V100_16GB):
    """The 7B decoder's run plan on the rack's 16 GB card, idle, through the CLI's own request; the room its cache
    was sized in."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.nbx import NBXContainer
    no_door(monkeypatch)
    pin_no_calibration(monkeypatch)
    pin_dedicated_card(monkeypatch, 16151, 306, "the rack's V100-16GB, nothing else on it")
    pin_host(monkeypatch, 257530, 230000, "the rack")
    monkeypatch.delenv(DISABLE_SWITCH, raising=False)
    c = NBXContainer.load(str(container_root(MODEL)))
    man = c.get_manifest() or {}
    argv = ["run", "--model", MODEL, "--prompt", "Write a Python function that returns the n-th Fibonacci number.",
            "--max-tokens", str(asked)] + (["--triton"] if mode == "triton" else [])
    if mode == "triton":
        from neurobrix.triton.prism import loader as triton_loader
        s, hw = TritonPrismSolver(), profile(card, loader=triton_loader)
    else:
        s, hw = PrismSolver(), profile(card)
    rooms, sized = [], s._compute_kv_cache_plan

    def _sized(container, remaining, **kw):
        rooms.append((remaining, sized(container, remaining, **kw)))
        return rooms[-1][1]
    monkeypatch.setattr(s, "_compute_kv_cache_plan", _sized)
    plan = s.solve(c, hw, request_input_config(create_parser().parse_args(argv), man, man.get("family"), c.cache_path),
                   mode=mode)
    return s, plan, next(room for room, cache in rooms if cache is plan.kv_cache_plan), c


@pytest.mark.parametrize("asked", [120, 4096, 4300])
@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_the_7b_is_held_whole_exactly_where_it_fits_with_its_cache(monkeypatch, mode, asked):
    """Whole where what it holds and the cache of the asked length stay inside the capacity, and only there: the plan
    whose cache filled the budget on 2026-11-15 is one the capacity refuses."""
    s, plan, room, container = _plan(monkeypatch, mode, asked)
    cache, mem = plan.kv_cache_plan, plan.component_memory
    assert cache.max_cache_len >= asked and cache.memory_bytes <= room
    card = NS(device_string="cuda:0", spec=profile(V100_16GB).devices[0])
    s._effective_capacity_mb = lambda d: RUNG - s._runtime_growth_fact(card.spec)[0]
    usable = (s._usable_mb if mode == "compiled" else s._whole_usable_mb)(card)
    s._lm_component_name = "model"
    held = s._whole_held_bytes("single_gpu", mem, s._estimate_kv_cache_bytes(container), None, card)
    whole = plan.components["model"].strategy in WHOLE
    assert whole == (held + asked * cache.per_token_bytes <= usable * MIB), (held / MIB, usable, s._rejected)
    if whole:
        assert held + cache.memory_bytes <= (usable + 1) * MIB, "never a cache past the capacity"


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_the_7b_is_held_whole_on_a_card_nobody_measured(monkeypatch, mode):
    """The same 16 GB on an architecture whose growth no run has recorded: whole, and the plan says what it kept."""
    card = {**V100_16GB, "id": "scenario-unmeasured-16gb",
            "devices": [{**V100_16GB["devices"][0], "model": "an unmeasured 16 GB card", "architecture": "turing"}]}
    s, plan, *_ = _plan(monkeypatch, mode, 4096, card)
    assert plan.components["model"].strategy in WHOLE, s._rejected
    assert plan.kv_cache_plan.max_cache_len >= 4096 and plan.margin_mb > 0 and "not measured" in plan.margin_reason


@pytest.mark.parametrize("cls", [PrismSolver, TritonPrismSolver])
@pytest.mark.parametrize("growth", [(242.0, "measured"), None])
def test_a_plan_that_would_fill_the_budget_with_its_cache_is_refused(cls, growth):
    """The run of 2026-11-15: 13 838 MB held and 2 007 of cache, the 15 845 of the budget to the megabyte, and out of
    memory on a 260 MB product. Neither a measured growth nor the share that stands for it leaves that room."""
    s, spec = cls(), NS(memory_mb=RUNG, has_unified_memory=False)
    dev = NS(device_string="cuda:0", spec=spec)
    s._runtime_growth_fact = lambda spec: growth
    s._effective_capacity_mb = lambda d: RUNG - (growth[0] if growth else 0)
    s._kv_min_bytes = lambda c: 64 * MIB
    if cls is TritonPrismSolver:
        s._deferred_drain_floor_mb, s._mode = (lambda d: 0.0), "triton"
    held = 13838 * MIB
    capacity = s._kv_capacity_bytes(dev, set()) if cls is TritonPrismSolver else s._kv_capacity_bytes(dev)
    room = s._kv_room_past_the_margin("single_gpu", None, dev, max(capacity - held, 0), held)
    assert held + room <= (RUNG - 242) * MIB, "the cache of that day, 2 007 MB, is not granted"


@pytest.mark.parametrize("cls", [PrismSolver, TritonPrismSolver])
@pytest.mark.parametrize("chosen,mine,others,said", [
    ("single_gpu", 845, {"lazy_sequential": 851}, "845 positions, where lazy_sequential leaves 851"),
    ("single_gpu", 543, {"lazy_sequential": 474}, ""),                       # more positions: nothing to say
    ("single_gpu", 845, {"lazy_sequential": None, "zero3": 900}, "where zero3 leaves 900"),   # the first with room
    ("single_gpu", 845, {"cpu_execution": 9000}, ""),                       # the host is not the plan it replaces
    ("lazy_sequential", 845, {"zero3": 900}, ""),                            # not held whole
])
def test_a_whole_plan_says_when_it_leaves_fewer_positions(cls, chosen, mine, others, said):
    s = cls()
    s._declined_why = lambda name: None
    s._candidate_cache = lambda name, *a: (others[name] and NS(max_cache_len=others[name]), None, None)
    ranked = [(0.0, n, {}, []) for n in (chosen, *others)]
    words = s._fewer_positions(ranked[0], ranked, NS(max_cache_len=mine), None, {}, None)
    assert said in words and bool(words) is bool(said)


# --- the captures a plan gives up ------------------------------------------------------------------------------------------

class _Solver:
    """A solver whose decoder is priced with the runs asked of it and placed by `places[phases kept]`."""
    _lm_component_name = "model"

    def __init__(self, places, priced=(DECODE, PREFILL), stream_plan=None):
        self.places, self.priced, self.asked, self.stream_plan = places, priced, [], stream_plan or {}

    def solve(self):
        kept = tuple(p for p in self.priced if self.captures.phases is None or p in self.captures.phases)
        self.asked.append(kept)
        if kept:
            self.captures.priced["model"] = kept
        where = self.places[kept]
        if where is None:
            raise RuntimeError(f"No plan with {kept}")
        return NS(components={"model": NS(strategy=where, is_cpu=where == "cpu", captured_phases=None)}, kept=kept,
                  layer_stream_plan=self.stream_plan)

    def plan(self):
        return solve_keeping_captures(self, self.solve)


BOTH, STEP, NONE = (DECODE, PREFILL), (DECODE,), ()


@pytest.mark.parametrize("places,kept,asked", [
    ({BOTH: "single"}, BOTH, [BOTH]),                                                # it fits: nothing given up
    ({BOTH: "zero3", STEP: "single"}, STEP, [BOTH, STEP]),                             # the prefill's first
    ({BOTH: "zero3", STEP: "zero3", NONE: "single"}, NONE, [BOTH, STEP, NONE]),          # then the step's
    ({BOTH: None, STEP: "single"}, STEP, [BOTH, STEP]),                                # a refusal is no plan either
    ({BOTH: "zero3", STEP: "zero3", NONE: "zero3"}, NONE, [BOTH, STEP, NONE]),           # streamed: it replays none
    ({BOTH: "cpu", STEP: "cpu", NONE: "cpu"}, BOTH, [BOTH, STEP, NONE]),                 # nowhere: as first asked
    ({BOTH: "expert_store", STEP: "expert_store", NONE: "expert_store"}, BOTH, [BOTH, STEP, NONE]),
])
def test_a_capture_is_given_up_only_to_hold_the_decoder_whole(places, kept, asked):
    s = _Solver(places)
    plan = s.plan()
    assert (plan.kept, plan.components["model"].captured_phases, s.asked) == (kept, kept, asked)


def test_a_model_that_captures_nothing_is_solved_once_and_states_nothing():
    s = _Solver({NONE: "zero3"}, priced=())
    assert s.plan().components["model"].captured_phases is None and s.asked == [NONE]


def test_a_refusal_at_every_step_is_the_solver_s_own():
    with pytest.raises(RuntimeError, match="No plan with"):
        _Solver({BOTH: None, STEP: None, NONE: None}).plan()


def test_a_decoder_cut_in_segments_is_streamed():
    s = _Solver({BOTH: "single", STEP: "single", NONE: "single"}, stream_plan={"model": [["a"]]})
    assert s.plan().kept == NONE and s.asked == [BOTH, STEP, NONE]
