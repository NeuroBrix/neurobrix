"""A refusal names why `layer_streaming` declined, with its numbers.

`_try_layer_streaming` returned None at eight places and said nothing, and the refusal text listed
the strategies from a hand-kept list that never named it. 62 of the Mac's 242 refusals (4a3658d7)
had weights over the rung and still could not say why streaming did not serve them - Ming,
65 271 MB of weights and 16 MB of activations, refused at every rung up to 16 384. On this rack the
same silence hid a forced plan's refusal behind "cannot fit the model" (PixArt-XL-1024, 2048x1024,
rung 8 192, batch 2: the whole components beside the streamed encoder filled the usable budget).

Constructed (register 102): the Mac's profile, its reading, the rung imposed, the strategy forced.
"""
from __future__ import annotations

import copy

import pytest

from neurobrix.pytorch.prism import InputConfig, PrismSolver
from neurobrix.nbx import NBXContainer
from tests.unit.prism._pinned_machine import (APPLE_M4_PRO, container_root, impose_rung, pin_host,
                                              profile)
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402


#: The plan these cells refuse. It was batch 2, then batch 8, at 2048x1024 on PixArt (the Mac's own
#: 14 420 MB refusal, 2026-05-20, then the rebuilt container). Since a component over the rung
#: streams inside itself (2026-10-04) PixArt plans layer_streaming at 2048x1024 at ANY batch and
#: any imposed rung down to 1 024 - its transformer, one piece, is cut in two. What still refuses is
#: a component whose ACTIVATIONS alone fill the usable rung and that no tile serves:
#: Wan2.1-I2V-14B-480P's `vae_encoder` at its derived request (17 738 MB of activations against
#: 15 073 usable at the 16 384 rung; its built time axis is frozen, so no tile maps it - a container builder
#: rebuild, test_a_component_over_the_rung_streams_inside_itself). When that encoder is rebuilt
#: these cells need another refusal, and say so by failing.
#: They did (2026-10-05): the rebuilt encoder is tiled and the model plans layer_streaming at
#: 16 384. The same request still refuses at an imposed 4 096: its `transformer`'s activations alone
#: peak at 5 215 MB against 3 768 usable, one op's working set that no cut between ops serves (probe,
#: campaigns/2026_10_05_op_tiler/refusal_probe.py). When a token split of the attention region
#: serves it, these cells need another refusal again, and say so by failing.
REFUSED_MODEL = "Wan2.1-I2V-14B-480P-Diffusers"
REFUSED_RUNG = 4096


def _refused_request():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    with the_workshop_configuration():
        import container_request as TR
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    c = NBXContainer.load(str(container_root(REFUSED_MODEL)))
    man = c.get_manifest() or {}
    args = create_parser().parse_args(["run", "--model", REFUSED_MODEL,
                                       *TR.derived_request(REFUSED_MODEL), "--triton"])
    return c, request_input_config(args, man, man.get("family"), c.cache_path)


def _refusal(monkeypatch, rung, force):
    pin_host(monkeypatch, 24576, 18186, "the Mac's idle reading")
    impose_rung(monkeypatch, rung)
    if force:
        monkeypatch.setenv("NBX_FORCE_STRATEGY", "layer_streaming")
    else:
        monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    s = PrismSolver()
    c, ic = _refused_request()
    with pytest.raises(RuntimeError) as err:
        s.solve_smart(c, profile(APPLE_M4_PRO), ic, mode="triton")
    return str(err.value)


@pytest.mark.parametrize("mode", ["compiled", "triton"])
def test_pixart_at_2048x1024_batch_2_on_the_pinned_mac_slices_its_vae_from_its_group_norms(monkeypatch, mode):
    """Until 2026-10-27 this request was refused from the single site naming the VAE: its group norms read the whole
    image, so no stretch of it could be sliced, and at batch 2 its activations peak at 5,120 MB against this pinned
    Mac's 3,768 MB rung. The exact two-pass tiled norm (step 2, the supervisor's decision 2026-10-27 11:15: statistics
    over the whole input, each slice normalised with them) makes a group norm a stretch's FIRST op: the VAE's stretches
    from its norms now run in slices along the image's axes, the mid-block attention whole. Both engines plan it; a
    stretch that started anywhere but a norm or ran through one would be a wrong cut (`layer_partition`'s grow rule)."""
    pin_host(monkeypatch, 24576, 11198, "the Mac's reading")
    impose_rung(monkeypatch, 4096)
    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    p = PrismSolver().solve_smart(NBXContainer.load(str(container_root("PixArt-XL-2-1024-MS"))),
                                  profile(APPLE_M4_PRO), InputConfig(batch_size=2, height=2048, width=1024), mode=mode)
    assert p.strategy == "layer_streaming", p.strategy
    stretches = (getattr(p, "layer_stream_chunks", None) or {}).get("vae") or []
    assert stretches, "the VAE runs whole: its activations do not fit the rung"
    assert all(str(s["first_op"]).startswith("aten.native_group_norm::") for s in stretches), stretches


def test_a_forced_streaming_refusal_says_why_it_declined(monkeypatch):
    text = _refusal(monkeypatch, REFUSED_RUNG, force=True)
    assert "layer_streaming declined:" in text, text[-600:]
    reason = text.split("layer_streaming declined:", 1)[1].splitlines()[0]
    assert "MB" in reason, f"the reason carries no figure: {reason!r}"


def test_the_cascade_refusal_names_every_strategy_it_tried_and_why_streaming_declined(monkeypatch):
    text = _refusal(monkeypatch, REFUSED_RUNG, force=False)
    assert "ALL FAILED" in text, text[:400]
    assert "layer_streaming" in text.split("ALL FAILED")[0], (
        "the refusal's list of strategies tried does not name layer_streaming")
    assert "layer_streaming declined:" in text, text[-800:]


def test_minicpm_on_the_idle_mac_is_streamed_not_refused(monkeypatch):
    """Every component fits the rung ALONE, and no plan keeps the LM whole on this machine: the
    streaming rung used to be offered nothing ("the streamed []") and the solve refused. The owner's
    rule - the engine never refuses - holds since a-streamed-plan-states-its-window: the largest
    component is streamed. (Since the vlm flow declared its phases, 2026-10-04, the whole plan passes
    the KV check at 16 384 and is turned away by its host side, the memory free; the rung below
    streams.) Since 2026-10-25 (the owner, 15:16) the plan is sized by the declared pool, not the reading: on the
    idle Mac's 18 186 MB pool the decode phase fits and the plan is whole; the streaming rule is proven at the
    12 288 rung imposed through the door, where the LM does not fit."""
    pin_host(monkeypatch, 24576, 18186, "the Mac, idle")
    impose_rung(monkeypatch, 12288)
    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    plan = PrismSolver().solve_smart(NBXContainer.load(str(container_root("MiniCPM-o-4_5"))), profile(APPLE_M4_PRO),
                                     InputConfig(batch_size=1), mode="triton")
    assert plan.strategy == "layer_streaming", plan.strategy
    assert plan.device_window_mb is not None and plan.device_window_mb < plan.total_memory_mb


def test_the_kv_refusal_names_every_rejection_after_scoring(monkeypatch):
    """The same machine, the streaming rung made to decline (a model it cannot cut): the refusal that
    follows the KV check must name every rejection it recorded and the decline - it once said only 'No
    strategy can fit', its rejections printed by a different refusal never reached after scoring.
    The rung is imposed at 15 360: since the vlm flow declared its phases (2026-10-04) MiniCPM's
    decode phase (16 247 MB with its cache estimate) passes the check at the idle Mac's 16 384, and
    15 360 is the rung where every whole candidate is scored and then rejected by it (14 336 already
    refuses them at scoring, before the check this cell reads). Since Prism prices the Triton
    engine's deferred drain (2026-10-11) every whole candidate has that much less room, so the rung
    is 15 360 plus the drain read from the device's profile (954 MB on the M4 Pro: 16 314)."""
    pin_host(monkeypatch, 24576, 18186, "the Mac, idle")
    # The pinned Apple machine carries its device's largest single allocation (13 639 MB) since 2026-11-08; at this cell's
    # rung that arena bound rejects MiniCPM's whole candidates BEFORE the KV check this cell reads (one rejection left,
    # the Dell's run of d7659e97). The cell is about how the KV refusal names its rejections, not about the arena bound
    # (test_no_arena_is_planned_above_the_devices_largest_allocation owns that): it keeps the fact present, at the
    # device's whole memory, so every whole candidate is still scored and rejected by the KV check.
    machine = copy.deepcopy(APPLE_M4_PRO)
    machine["devices"][0]["max_allocation_mb"] = machine["devices"][0]["memory_mb"]
    from neurobrix.triton.prism.solver import PrismSolver as TritonPrismSolver   # the drain is the Triton Prism's
    probe = TritonPrismSolver()
    probe._mode = "triton"
    drain = probe._deferred_drain_mb(probe._prepare_devices(profile(machine))[0])
    impose_rung(monkeypatch, 15360 + int(round(drain)))
    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)

    def declines(self, *a, **k):
        self._layer_streaming_declined = "stand-in: no cut of this model fits the rung"
        return None
    monkeypatch.setattr(PrismSolver, "_try_layer_streaming", declines)
    s = PrismSolver()
    with pytest.raises(RuntimeError) as err:
        s.solve_smart(NBXContainer.load(str(container_root("MiniCPM-o-4_5"))), profile(machine),
                      InputConfig(batch_size=1), mode="triton")
    text = str(err.value)
    assert "No strategy can fit model + KV cache" in text, text[:300]
    assert len(s._rejected) >= 2, ("precondition: several candidates were rejected", s._rejected)
    for name, _score, _why in s._rejected:
        assert f"{name} rejected:" in text, (name, text[:1200])
    assert f"layer_streaming declined: {s._layer_streaming_declined}" in text, text[:1200]


def test_a_reused_solver_does_not_carry_a_previous_solves_reason(monkeypatch):
    """Solve once so streaming declines; then force ANOTHER strategy on the same instance, which
    filters streaming out so it never runs: the second refusal must not print the first's reason."""
    pin_host(monkeypatch, 24576, 18186, "the Mac's idle reading")
    impose_rung(monkeypatch, REFUSED_RUNG)
    c, ic = _refused_request()
    s = PrismSolver()
    monkeypatch.setenv("NBX_FORCE_STRATEGY", "layer_streaming")
    with pytest.raises(RuntimeError):
        s.solve_smart(c, profile(APPLE_M4_PRO), ic, mode="triton")
    assert s._layer_streaming_declined, "precondition: the first solve recorded a decline"
    monkeypatch.setenv("NBX_FORCE_STRATEGY", "single_gpu")
    with pytest.raises(RuntimeError) as err:
        s.solve_smart(c, profile(APPLE_M4_PRO), ic, mode="triton")
    assert "layer_streaming declined" not in str(err.value), str(err.value)[-400:]
