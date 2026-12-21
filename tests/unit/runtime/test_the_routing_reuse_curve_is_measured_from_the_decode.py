"""The routing reuse curve (core/runtime/routing_reuse.py): the hit rate of a per-layer LRU of `s` slots over the
decode's routed sets, at every multiple of top_k up to the expert count, written once per model and component in the
engine store (the part of the branch whose expert store noted the decode), never overwritten; a prefill call (more than top_k routed) is not a decode token.

What this test would do if the code were wrong: an LRU miscounted (a hand-computed rate differs - red); a prefill call
noted (red); a recorded curve overwritten (red); a ladder with a hard-coded step (top_k=3 reads 3, 6, 8 - red)."""
import json

from neurobrix.core.dtype import calibration
from neurobrix.core.runtime import routing_reuse as RR


def test_the_lru_counts_hits_by_hand():
    calls = [[0, 1], [1, 2], [0, 3]]                  # 2 slots: 0,1 miss | 1 hit, 2 miss (evicts 0) | 0 miss, 3 miss
    assert RR.lru_hit_rate(calls, 2) == 1 / 6
    assert RR.lru_hit_rate(calls, 4) == 2 / 6          # nothing evicted: 1 and 0 hit


def test_the_ladder_is_the_model_s_own():
    assert RR.slot_ladder(3, 8) == [3, 6, 8]
    assert RR.slot_ladder(8, 128)[:3] == [8, 16, 24] and RR.slot_ladder(8, 128)[-1] == 128


def test_a_trace_notes_decode_calls_only_and_writes_once(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    t = RR.ExpertTrace("m", "model", "triton", top_k=2, n_experts=4)
    t.note("L0", [0, 1]); t.note("L0", [1, 2]); t.note("L0", [0, 1, 2, 3])   # the last is a prefill
    assert t.calls == {"L0": [[0, 1], [1, 2]]}
    p = t.write("test")
    data = json.loads(p.read_text())
    assert data["tokens"] == 2 and data["curve"]["2"] == 0.25 and data["curve"]["4"] == 0.25
    t2 = RR.ExpertTrace("m", "model", "triton", top_k=2, n_experts=4)
    t2.note("L0", [3, 3])
    assert t2.write("again") is None and json.loads(p.read_text())["source"] == "test"


def test_a_census_shadow_writes_no_curve(tmp_path, monkeypatch):
    """The shadow's routing is read from the values it invents: written first, it would stand for the model's for good
    (one record per component). What it would do if the code were wrong: a curve file under the shadow (red)."""
    from neurobrix.kernels import census
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    monkeypatch.setitem(census._ACTIVE, "census", True)
    assert RR.record("m", "model", "triton", {"L0": [[0, 1]]}, 2, 4, "a shadow") is None
    assert not RR.path("m", "model", "triton").exists()



def test_the_record_carries_every_call_s_routing_and_its_frequency(tmp_path, monkeypatch):
    """The record an expert cache's policy is chosen on (the supervisor 2026-11-03 12:25): every call of the run in
    order - a prompt's routed set included, which fills the slots before the decode - and each layer's routing count
    per expert; the curve stays the decode's. What it would do if the code were wrong: a sequence without the prompt
    (the policy simulated from empty slots, as the decode-only curve misled 2026-11-03 12:12), or no frequency - RED."""
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    t = RR.ExpertTrace("m", "model", "triton", top_k=2, n_experts=4)
    t.note("L0", [0, 1, 2]); t.note("L0", [0, 1]); t.note("L0", [1, 3])          # a prompt, then two decode tokens
    data = json.loads(t.write("test").read_text())
    assert data["sequence"] == {"L0": [[0, 1, 2], [0, 1], [1, 3]]}
    assert data["frequency"] == {"L0": [2, 3, 1, 1]}
    assert data["tokens"] == 2 and data["curve"]["2"] == 0.25
