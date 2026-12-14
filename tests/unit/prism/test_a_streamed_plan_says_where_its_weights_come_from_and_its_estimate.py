"""A layer-streaming plan's slow-plan consent says what the plan does, read from the plan: where its weights come from
(held on the accelerator, the system RAM, or the disk), how many stretches run in slices of a token axis, and the
estimate the plan priced for this very request - a one-shot run or the plan command, where an upscale has neither
tokens nor steps. A daemon's plan (priced at its session's reach) keeps no estimate without a work count. Both twins."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.core.slow_consent import SLOW_CONSENT_WARNING, build_slow_consent_message
from neurobrix.pytorch.prism import slow_plan as pt_slow
from neurobrix.triton.prism import slow_plan as tr_slow

TWINS = pytest.mark.parametrize("sp", [pt_slow, tr_slow], ids=["pytorch", "triton"])
GPU = SimpleNamespace(devices=[SimpleNamespace(measured={})], host_measured=None)


def _streamed(*, pieces=13, resident=(), host=(), chunks=6, estimated_s=3.18):
    return SimpleNamespace(
        strategy="layer_streaming", estimated_s=estimated_s, total_memory_mb=6109.0, components={},
        component_memory={}, layer_stream_plan={"model": [[f"op{i}"] for i in range(pieces)]},
        layer_stream_resident={"model": list(resident)} if resident else {},
        layer_stream_host_held={"model": {"pieces": list(host)}} if host else {},
        layer_stream_chunks={"model": [{"symbol": "s0"}] * chunks} if chunks else {})


@TWINS
def test_a_sliced_plan_streamed_from_disk_says_both_and_keeps_its_estimate(sp):
    a = sp.assess_slow_plan(_streamed(), GPU, request_priced=True)
    assert a.requires_slow_consent
    assert a.strategy_label == "Layer streaming (weights streamed from disk, 6 stretches in slices of a token axis)"
    assert a.estimate_s == pytest.approx(3.18) and a.estimate_display == "~3s"
    said = build_slow_consent_message("m", a.strategy_label, a.estimate_display)
    assert "(estimated: ~3s)" in said and "no estimate" not in said and SLOW_CONSENT_WARNING not in said


@TWINS
@pytest.mark.parametrize("resident, host, words", [
    (range(13), (), "weights held on the accelerator"),
    ((0, 1), range(2, 13), "weights streamed from system RAM"),
    ((0, 1), range(2, 12), "weights streamed from disk"),        # one piece is neither held nor on the host
])
def test_the_weights_are_said_where_the_plan_holds_them(sp, resident, host, words):
    label = sp.plan_strategy_label(_streamed(resident=resident, host=host, chunks=0), "layer_streaming")
    assert label == f"Layer streaming ({words})"


@TWINS
def test_one_sliced_stretch_is_said_in_the_singular(sp):
    assert sp.plan_strategy_label(_streamed(chunks=1), "layer_streaming").endswith("1 stretch in slices of a token axis)")


@TWINS
def test_a_plan_recording_no_pieces_keeps_the_fixed_label(sp):
    bare = SimpleNamespace(strategy="layer_streaming", estimated_s=None, components={})
    assert sp.plan_strategy_label(bare, "layer_streaming") == sp.STRATEGY_LABELS["layer_streaming"]
    assert sp.plan_strategy_label(bare, "cpu_offload") == sp.STRATEGY_LABELS["cpu_offload"]


@TWINS
def test_a_daemon_plan_without_a_work_count_still_says_no_estimate(sp):
    a = sp.assess_slow_plan(_streamed(), GPU)                     # request_priced defaults to False: the daemon's door
    assert a.estimate_s is None and a.estimate_display is None


@TWINS
def test_a_request_priced_plan_without_a_figure_says_no_estimate(sp):
    a = sp.assess_slow_plan(_streamed(estimated_s=None), GPU, request_priced=True)
    assert a.estimate_s is None and a.estimate_display is None


@TWINS
def test_stamp_plan_carries_request_priced(sp):
    plan = _streamed()
    sp.stamp_plan(plan, GPU, request_priced=True)
    assert plan.estimate_display == "~3s" and plan.strategy_label.startswith("Layer streaming (weights")


def test_a_run_s_consent_door_states_its_plan_was_priced_for_the_request(monkeypatch):
    from neurobrix.cli import slow_consent as door
    seen = {}

    def stamp(plan, hw, **kw):
        seen.update(kw)
        return SimpleNamespace(requires_slow_consent=False)
    monkeypatch.setattr(door._branch_door, "names", lambda *a: [stamp])
    door.gate_run_plan(SimpleNamespace(model="m", accept_slow=False), object(), GPU, tokens=None, steps=None)
    assert seen["request_priced"] is True
