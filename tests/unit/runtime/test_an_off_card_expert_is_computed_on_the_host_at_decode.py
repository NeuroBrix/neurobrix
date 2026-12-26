"""An expert store's routed experts that are not on the card are computed on the host when the call is small
(decode), and uploaded to the card when it is large (prefill), with the same output either way.

The compiled engine's fused MoE dispatch (`CompiledSequence._compile_moe_fused_op`) on a tiny synthetic MoE, the
"card" being the host itself so the comparison is exact: in fp32 the host-computed experts give the bytes of the
all-on-card path (same matmuls, same ascending expert order, same scatter-add), at one token and at a call above the
threshold, where every expert goes through the store's slots as before.

The threshold is a policy value of config/system.yml (`experts.host_compute_max_tokens`), read once by the strategy
and handed to the store; nothing in code holds the number.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from neurobrix.core.runtime.expert_residency import ExpertResidency   # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence   # noqa: E402
from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore   # noqa: E402

E, TOP_K, H, F = 6, 2, 16, 8


def _problem(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    experts = [tuple(torch.randn(s, generator=g) for s in ((F, H), (F, H), (H, F))) for _ in range(E)]
    hidden = torch.randn(tokens, H, generator=g)
    scores = torch.randn(tokens, E, generator=g).softmax(-1)
    return experts, hidden, scores


def _dispatch(store, experts):
    seq = object.__new__(CompiledSequence)
    ids = {}
    names = ["scores", "hidden"] + [f"e{e}.{p}" for e in range(E) for p in "gud"]
    for i, n in enumerate(names):
        ids[n] = i
    seq._tensor_id_to_slot = dict(ids)
    seq._slot_to_tensor_id = {v: k for k, v in ids.items()}
    seq._next_slot = len(names)
    seq._num_intermediates = 0
    seq._expert_store = store
    seq._expert_cards = None
    op = {"op_type": "custom::moe_fused", "output_tensor_ids": ["out"], "attributes": {
        "gate_scores_tid": "scores", "hidden_states_tid": "hidden", "top_k": TOP_K, "num_experts": E,
        "norm_topk_prob": True, "activation": "silu",
        "expert_gate_weight_ids": [f"e{e}.g" for e in range(E)],
        "expert_up_weight_ids": [f"e{e}.u" for e in range(E)],
        "expert_down_weight_ids": [f"e{e}.d" for e in range(E)]}}
    compiled = seq._compile_moe_fused_op("moe", op, ())

    def run(hidden, scores):
        arena = [None] * (seq._next_slot + 1)
        arena[ids["scores"]], arena[ids["hidden"]] = scores, hidden
        for e, trip in enumerate(experts):
            for p, t in zip("gud", trip):
                arena[ids[f"e{e}.{p}"]] = t
        return compiled.func(arena)
    return run


def _store(experts, max_tokens):
    return TorchExpertStore(ExpertResidency(TOP_K), torch.device("cpu"), experts[0],
                            host_compute_max_tokens=max_tokens)


class _Notes:
    """The routing record's stand-in: every (layer, routed) the store notes, in order."""
    def __init__(self):
        self.calls = []

    def note(self, layer, routed):
        self.calls.append((layer, sorted(int(e) for e in routed)))


def test_at_decode_the_experts_outside_the_slots_are_computed_on_the_host_with_the_same_bytes():
    experts, hidden, scores = _problem(tokens=1, seed=3)
    ref = _dispatch(None, experts)(hidden, scores)
    store = _store(experts, max_tokens=4)
    run = _dispatch(store, experts)
    # first call: nothing in a slot yet, every routed expert computes on the host; then the same token again
    got = [run(hidden, scores) for _ in range(2)]
    assert store.cpu_experts == 2 * TOP_K and store.bytes_in == 0, "the decode call uploaded an expert"
    for out in got:
        assert torch.equal(out, ref), "a host-computed expert changed the bytes of the all-on-card path"


def test_above_the_threshold_every_expert_is_uploaded_as_before():
    experts, hidden, scores = _problem(tokens=5, seed=7)
    ref = _dispatch(None, experts)(hidden, scores)
    store = _store(experts, max_tokens=4)
    got = _dispatch(store, experts)(hidden, scores)
    assert store.cpu_experts == 0 and store.bytes_in > 0, "a call above the threshold computed on the host"
    assert torch.equal(got, ref)


def test_a_decode_expert_already_in_a_slot_is_computed_from_the_slot():
    experts, _, _ = _problem(tokens=1, seed=5)
    store = _store(experts, max_tokens=4)
    run = _dispatch(store, experts)
    wide = torch.zeros(5, E)
    wide[:, 1], wide[:, 4] = 0.6, 0.4                       # a prefill routing every token to experts 1 and 4
    run(torch.randn(5, H), wide)
    store.cpu_experts = 0
    one = torch.zeros(1, E)
    one[0, 1], one[0, 2] = 0.7, 0.3                         # expert 1 is in a slot, expert 2 is not
    hidden = torch.randn(1, H)
    got = run(hidden, one)
    assert store.cpu_experts == 1
    assert torch.equal(got, _dispatch(None, experts)(hidden, one))


def test_the_threshold_is_the_system_policy_value():
    from neurobrix.core.workspace import expert_host_compute_max_tokens
    n = expert_host_compute_max_tokens()
    assert isinstance(n, int) and n >= 0



def test_the_routing_record_notes_every_routed_expert_once_whether_on_the_card_or_on_the_host():
    """The reuse curve Prism sizes the expert cache from (core/runtime/routing_reuse.py) is written once per model:
    it must see the call's FULL routed set, before the card/host split, once per call. What it would see if the code
    were wrong: only the experts already on the card (a decode routed wholly off the card notes nothing), or a call
    noted twice."""
    experts, hidden, scores = _problem(tokens=1, seed=3)
    store = _store(experts, max_tokens=4)
    store.trace = notes = _Notes()
    run = _dispatch(store, experts)
    routed = sorted(int(e) for e in scores.topk(TOP_K, dim=-1).indices.flatten())
    run(hidden, scores)                                     # decode: every routed expert is off the card
    assert store.cpu_experts == TOP_K
    assert notes.calls == [("e0.g", routed)]
    big_h, big_s = _problem(tokens=6, seed=9)[1:]
    run(big_h, big_s)                                       # above the threshold: uploaded, noted once
    big = sorted(set(int(e) for e in big_s.topk(TOP_K, dim=-1).indices.flatten()))
    assert notes.calls[1:] == [("e0.g", big)]
