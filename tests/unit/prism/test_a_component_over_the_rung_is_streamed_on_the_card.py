"""A component larger than the rung is streamed ON THE CARD, never refused, never sent to the host.

`_try_layer_streaming` decided which component to stream, and cut its segments, against the raw
`capacity_mb`. Every rung above it is judged against the RUNG - `_effective_capacity_mb`, the
free reading rounded down onto the ladder on a shared pool. A component landing between the two
was served by nothing. The Mac hit it on PixArt at 2048x1024 (e904da83):

    mps:0: unified memory - planning against 10638 MB actually free (machine: 11198 of 24576)
    ... ALL FAILED. The last rung needs only the largest single component to fit, and it does not:
      largest component: text_encoder at 9630MB

    text_encoder   9 630 MB
    rung           8 192 MB     rung_down(10 638)
    capacity      10 638 MB     11 198 x 0.95

and this rack hit it on granite-speech-3.3-8b under the same profile (16 769.6 MB against a
16 384 rung and a 17 277 capacity), which fell to `cpu_streaming`.

THESE CELLS CONSTRUCT THEIR SCENARIO
------------------------------------
The first version of this file FOUND its scenario: it planned against whatever rung the ladder
gave this rack's reading, and when the ladder was re-spaced the rung moved above the component,
the overhang vanished, and three cells went red for a reason that had nothing to do with
streaming. A gate for "a component over the rung streams" must not depend on which rungs the
ladder happens to have, nor on what this rack holds in RAM at the moment it runs (register 99).

So each cell pins the machine it plans for: the host reading is injected (the Mac's own measured
figures), the rung is imposed through the `NBX_PRISM_BUDGET_MB` door, and a precondition cell
proves from the solver's own component estimate that the largest component really does sit
strictly between the rung and the capacity. If a rebuild ever moves a component out of that
window, the precondition says so instead of the verdict cells passing or failing for the wrong
reason.

Since 2026-10-25 (the owner, 15:16) the budget is the pool's DECLARED figure and the moment's reading is the
execution door: each cell pins the machine by the pool it declares (the device's `memory_mb` set to the figure the
case was measured at), not by a free reading.
"""
from __future__ import annotations

import pytest

from neurobrix.pytorch.prism import InputConfig, PrismSolver
from neurobrix.nbx import NBXContainer
from tests.unit.prism._pinned_machine import (APPLE_M4_PRO, V100_16GB, container_root, impose_rung,
                                              no_door, pin_dedicated_card, pin_host, pin_no_calibration, profile)

# The machine each cell plans for is BUILT here (register 102): the Mac's profile and reading, a
# dedicated V100-16GB - never a profile id or a cache path this machine happens to have.
APPLE = APPLE_M4_PRO
MB = 1024 * 1024

# (model, height, width, host MB free, imposed rung MB) - the machine each case was measured on.
# PixArt-XL-1024 is the Mac's OWN refusal, its container at its reading (refused at 14 420 MB
# before the fix; after it, 6 segments peaking at 8 129.3 MB - the figures the Mac's render
# reports); PixArt-XL-2-1024-MS is the same class on the sibling container (transformer 1 642.8 MB
# against 1 464.5, the whole 178.3 MB between the two refusals); granite-speech and Flex are the two instances
# this rack's census found, at the rung the Mac's profile reads when its host is idle. The request
# is stated: Flex at 1024 x 1024 (neither Flex nor granite-speech declares a resolution, and an
# audio model has none).
OVER = [
    ("PixArt-XL-2-1024-MS", 1024, 2048, 11198, 8192),
    ("PixArt-XL-2-1024-MS", 1024, 2048, 11198, 8192),
    ("granite-speech-3.3-8b", None, None, 18186, 16384),
    ("Flex.1-alpha", 1024, 1024, 18186, 16384),
]
IDS = [c[0] for c in OVER]

# The engine whose graph a case's window is constructed on. Flex.1-alpha's compiled transformer sits OVER the capacity
# since the Mac's compiled attention writes its scores and Prism prices them (2026-10-15: 16 740.2 -> 18 466.8 MB, one
# chunk of 22 heads x 4 608 x 4 608 fp32 scores within a tenth of the 18 186 MB device); its Triton graph, which writes
# none, still sits in the window (16 944.5 MB). Both are streamed on the card (the law cells, both engines).
# PixArt-XL-2-1024-MS and granite-speech-3.3-8b moved the same way when the compiled capacity began subtracting the vendor
# file's `compiled_private_reserve_mb` on unified memory (Apple: 3 900 MB, MPS's private reserve): PixArt's compiled
# capacity is 11 198 - 3 900 = 7 298 MB under its 9 634.6 MB text encoder, granite's 18 186 x 0.95 - 3 900 = 13 376.7
# under 17 151.7 (Dell, 2026-10-21 16:54); their Triton graphs, which hold no private reserve, still sit in the window.
# granite-speech-3.3-8b came back into the compiled window when the 5 % buffer left the walked figures (2026-10-28,
# janus-kv-once-overhead-measured: 16 335 MB under the compiled capacity 16 384): its case is constructed on that graph.
WINDOW_MODE = {"Flex.1-alpha": "triton", "PixArt-XL-2-1024-MS": "triton"}


def _spec(pool_mb: int) -> dict:
    """The Mac's profile with the pool the case was measured at as its DECLARED figure (the budget law of 2026-10-25)."""
    return {**APPLE, "devices": [{**APPLE["devices"][0], "memory_mb": int(pool_mb)}]}


def _pin_machine(monkeypatch, host_free_mb: int, rung_mb: int) -> None:
    pin_host(monkeypatch, 24576, host_free_mb, "the Mac's reading this case was measured at")
    impose_rung(monkeypatch, rung_mb)


MODES = ["compiled", "triton"]         # segments are cut on the graph each engine will run


def _plan(model, height, width, spec=APPLE, refusal_ok=False, mode="compiled"):
    """(plan, solver, {component: memory}). With `refusal_ok`, a refusal returns plan=None and
    still hands back the component estimate - the precondition must hold whatever the solver
    decides, including before the fix, when this exact scenario refused."""
    root = container_root(model)
    kw = dict(batch_size=1)
    if height is not None:
        kw.update(height=height, width=width)
    s = PrismSolver()
    seen = {}
    real = s._compute_memory

    def spy(*a, **k):
        out = real(*a, **k)
        seen.update(out)
        return out

    s._compute_memory = spy
    try:
        p = s.solve_smart(NBXContainer.load(str(root)), profile(spec),
                          InputConfig(**kw), mode=mode)
    except RuntimeError:
        if not (refusal_ok and seen):
            raise
        p = None
    return p, s, seen


# ───────────────── the scenario, proved constructed before anything is judged ─────────────────

@pytest.mark.parametrize("model,h,w,host_free,rung", OVER, ids=IDS)
def test_the_largest_component_sits_between_the_rung_and_the_capacity(monkeypatch, model, h, w,
                                                                     host_free, rung):
    _pin_machine(monkeypatch, host_free, rung)
    mode = WINDOW_MODE.get(model, "compiled")
    _, s, seen = _plan(model, h, w, spec=_spec(host_free), refusal_ok=True, mode=mode)
    dev = s._prepare_devices(profile(_spec(host_free)))[0]
    largest = max(m.total_bytes for m in seen.values()) / MB
    assert dev.budget_mb == rung, f"the door did not impose the rung: {dev.budget_mb}"
    if mode != "compiled":
        _, s_c, seen_c = _plan(model, h, w, spec=_spec(host_free), refusal_ok=True, mode="compiled")
        over = max(m.total_bytes for m in seen_c.values()) / MB
        # The compiled window is CLOSED, whichever side moved: its component grew over the capacity (Flex: the attention
        # scores it writes are priced) or its capacity fell under the component (PixArt, granite: the compiled private
        # reserve). Judged against the COMPILED capacity, the one that engine plans against.
        cap_c = s_c._prepare_devices(profile(_spec(host_free)))[0].capacity_mb
        assert over > cap_c, (
            f"{model}: its compiled graph's largest component {over:.1f} MB is no longer over the compiled capacity "
            f"{cap_c:.1f} - the compiled window is open again; WINDOW_MODE is stale")
    # Over what a WHOLE component may occupy at the rung (`_usable_mb`, the one authority for
    # "does it fit whole") and under the capacity. The bound was the rung itself until 2026-10-04:
    # granite-speech's language model read 16 4xx MB while the transposes of its weights were
    # priced as activations (profiler.weight_transposes_read_in_place); it is 16 374.4 MB, 9.6 MB under the
    # 16 384 rung and 1 301 MB over its usable part - still a component no whole rung holds.
    # Since 2026-10-25 the device has ONE planning figure (capacity_mb == budget_mb == the rung here); the
    # device's own declared figure is `recommended_mb` - the scenario is a component the DEVICE could hold that
    # the rung cannot, streamed on the card.
    # the larger of the two figures a whole component is judged against: `_usable_mb` on both engines and, on the Triton
    # one, `_whole_usable_mb` (the rung's part less the drain floor, where a component that leaves the floor is held whole
    # and drains at the room beside it); the PyTorch Prism has no drain, so its usable part is its only figure
    usable = s._usable_mb(dev) if mode == "compiled" else max(s._usable_mb(dev), s._whole_usable_mb(dev))
    assert usable < largest < dev.recommended_mb, (
        f"{model}: largest component {largest:.1f} MB is not strictly between the usable part "
        f"{usable:.1f} of the rung {rung} and the device's figure {dev.recommended_mb:.1f} - the scenario "
        f"these cells judge is not the one planned")


# ───────────────── the law: streamed on the card ─────────────────

@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model,h,w,host_free,rung", OVER, ids=IDS)
def test_a_component_over_the_rung_is_streamed_on_the_card(monkeypatch, model, h, w, host_free, rung,
                                                            mode):
    _pin_machine(monkeypatch, host_free, rung)
    p, _, _ = _plan(model, h, w, spec=_spec(host_free), mode=mode)
    assert p.strategy == "layer_streaming", (
        f"{model} planned {p.strategy!r} with a component over the {rung} MB rung that the "
        f"device holds; that overhang is what layer_streaming is for")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model,h,w,host_free,rung", OVER, ids=IDS)
def test_and_its_segments_are_cut_against_the_usable_rung_not_the_capacity(monkeypatch, model, h, w,
                                                                    host_free, rung, mode):
    """The assertion that a strategy name cannot make. Segments cut against the capacity put the
    announced peak above the rung - a plan that is a function of the live reading again.

    Looser than the solver by design of what it can see: the solver also reserves the graph's
    constants and the KV cache beside the segments; this checks peak + resident components.

    CHANGED 2026-09-28 (e4b1370a's rule). It asserted peak + the TOTAL of every other component
    <= usable: the all-at-once reserve, every whole component's activation peak live beside the
    segments. The iterative flow unloads a pre_loop component after it runs and the loop's before
    post_loop, so PixArt's VAE decode (5 120 MB once its fp32 widths are priced) is never live
    beside the text encoder's segments. It now asserts peak + what the flow holds beside them,
    read through the SOLVER's own `_resident_beside_streamed` (nothing of other phases, totals of
    the same phase; every total for a flow declaring no phases). Seen: with the solver back on the
    old reserve, the PixArt and Flex cells go RED (the plan is refused); with no reserve at all,
    every cell goes RED (peak over the usable rung)."""
    _pin_machine(monkeypatch, host_free, rung)
    p, s, seen = _plan(model, h, w, spec=_spec(host_free), mode=mode)
    parts = getattr(s, "_layer_stream_partitions", None) or {}
    assert p.layer_stream_plan and parts, f"{model}: no streamed component in the plan"
    # What sits beside the segments is what the FLOW holds with them - the solver's own helper
    # (core/flow/base.py resident_together through PrismSolver._resident_beside_streamed), so
    # this cell cannot drift from the rule the segments are cut by.
    beside = s._resident_beside_streamed(NBXContainer.load(str(container_root(model))),
                                         list(seen.items()), set(parts))
    for name, part in parts.items():
        peak = (part.peak_resident_bytes + beside) / MB
        assert peak <= s._usable_mb(s._prepare_devices(profile(_spec(host_free)))[0]), (
            f"{model}.{name}: {len(part.segments)} segments peak at {peak:.1f} MB with what stays "
            f"resident beside them, over the usable part of the {rung} MB rung the plan is budgeted at")


# ───────────────── the controls: the same model, the same machine, a rung that holds it ─────────────────

def test_the_same_component_under_the_rung_is_not_streamed(monkeypatch):
    """PixArt at the rung the Mac read earlier the same day (11 671 free -> 11 264), where it
    planned and ran. A component under the rung stays whole."""
    _pin_machine(monkeypatch, 11671, 11264)
    p, _, _ = _plan("PixArt-XL-2-1024-MS", 1024, 2048)
    assert p.strategy != "layer_streaming" and not p.strategy.startswith("cpu_"), p.strategy


@pytest.mark.parametrize("mode", MODES)
def test_a_dedicated_card_cuts_the_boundaries_pinned_here(monkeypatch, mode):
    """No door, a DEDICATED V100-16GB reading injected (driver 16 151 MB, own context 306 MB -
    this rack's card 0 as measured). A control: it pins where DeepSeek-Coder-V2-Lite's single
    17 777 MB component is cut on that card, so any change that moves the cut is SEEN.

    It moved once, deliberately, and each move is recorded:
      69c98647  capacity -> rung: nothing moved (the rung IS the capacity on a dedicated card)
                [embedding::0, view::247] [moe_fused::block.12, view::467] [moe_fused::block.23, rms_norm::81]
      next      rung -> its usable part (0.92 x 15 564.8 = 14 319.6 MB), the whole-component
                standard (test_no_component_falls_between_placing_whole_and_streaming.py):
                still 3 segments, identical in both modes:
                [embedding::0, split_with_sizes::35] [slice::502, view::427] [moe_fused::block.21, rms_norm::81]
      a-partition-is-cut-at-the-request: activations sized at the REQUEST at the plan's compute
                width (the profiler's resolver) instead of the build's float32 widths, which doubled
                them: 2 segments, identical in both modes.
      a-model-that-fits-whole-is-planned-whole (2026-10-04), TRITON ONLY: the head kept whole
                beside the segments is priced without the transpose of its weight
                (profiler.weight_transposes_read_in_place; the arena held 593.5 MB for that head, its
                weight once), so the segments have that much more room: still 3, both seams now on
                block boundaries:
                [embedding::0, view::227] [moe_fused::block.11, view::427] [moe_fused::block.21, rms_norm::81]
                The compiled estimate keeps the transposed bytes (its fp32 operand copy is not
                measured yet) and its cut did not move: the two modes differ from here on.
      prism-prices-the-deferred-drain (2026-10-11), TRITON ONLY: the usable part is net of the
                Triton hot loop's deferred-free queue (volta's drain cliff, 1 907 MB), so the
                segments have that much less room: still 3, each seam earlier:
                [embedding::0, view::187] [moe_fused::block.9, view::367] [moe_fused::block.18, rms_norm::81]
                The compiled engine has no queue and its cut did not move.
      2026-10-25 (one figure every rung reads): the dedicated card's budget is the driver's total less the
                runtime's own context (16 151 - 306 = 15 845 MB; the 0.95 coefficient gone), 280 MB more
                than the 15 565 the coefficient left: the COMPILED cut gains a block and lands where the
                triton cut of 2026-10-04 stood, both seams on block boundaries:
                [embedding::0, view::227] [moe_fused::block.11, view::427] [moe_fused::block.21, rms_norm::81]
                The triton cut (net of the drain cliff) did not move.
      2026-10-27 (S5, a re-entered component holds the pieces the rung keeps beside the window): the model runs
                once per token, so it is cut per block (27 pieces, the plain cut's weight part halved down to
                one block) and the pieces the usable rung holds beside the streamed window stay loaded between
                tokens - compiled pieces 1-9 held (10 400 MB), triton 1-8 (9 244 MB, net of the drain cliff); 20.2 / 21.4 GB
                streamed per token instead of 30.6 GB:
                [embedding::0, view::27] [moe_fused::block.1, view::47] ... [moe_fused::block.26, rms_norm::81]

    Reaches `_try_layer_streaming` for real: the rung is attempted (its partition is left on the
    solver) and `lazy_sequential` then outscores it. A rebuild of this container moves these op
    ids (register 98): re-measure against the previous cut, do not delete the cell."""
    no_door(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "an idle rack host")
    pin_dedicated_card(monkeypatch, 16151, 306, "this rack's V100-16GB card 0 as measured")
    pin_no_calibration(monkeypatch)
    p, s, _ = _plan("DeepSeek-Coder-V2-Lite-Instruct", None, None, spec=V100_16GB, mode=mode)
    dev = s._prepare_devices(profile(V100_16GB))[0]
    assert dev.budget_mb == dev.capacity_mb, (
        f"the dedicated law no longer budgets this card at its capacity ({dev.budget_mb} vs "
        f"{dev.capacity_mb}); the premise of this control is gone, re-measure it")
    parts = getattr(s, "_layer_stream_partitions", None) or {}
    cut = {n: [[g.first_op, g.last_op] for g in part.segments] for n, part in parts.items()}
    # Three segments since the partition sizes each activation at its RUNTIME width (the estimator's
    # widths, release-candidate-1, 2026-09-28): activations the engine keeps in fp32 cost 4 bytes, the
    # segments shrink to fit the same usable rung. Two segments before, cut under the compute dtype's
    # 2 bytes; the solver's own note on this card already read three.
    # triton: eight pieces held, 0-7 since the Triton budget holds its runtime's growth (911 MB measured on V100,
    # 2026-10-28) - the piece the smaller room leaves out moved from 0 to 8; nine, 0-8, since the Triton rung part is the
    # whole rung and the overhead is priced on activations only (the 0.92 gone, its terms priced, 2026-10-28)
    held = {"compiled": list(range(1, 10)), "triton": list(range(0, 9))}
    assert list(cut) == ["model"] and len(cut["model"]) == 27, cut
    assert cut["model"][:2] == [["aten.embedding::0", "aten.view::27"], ["moe_fused::block.1", "aten.view::47"]], cut
    assert cut["model"][-1][1] == "custom.rms_norm::81", cut["model"][-1]
    assert parts["model"].resident == held[mode], parts["model"].resident
