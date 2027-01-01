"""Deterministic short-decode placement for expert_store: Prism chooses all-host or all-card
once per plan (`ComponentAllocation.expert_decode_on_host`), never mixing CPU and GPU paths
based on `slot_of`.

Covers:
1. Bit-for-bit float16 invariance between preloaded-slot and miss for both `decode_on_host=True`
   (100% host, 0 bytes H2D at decode, lookahead suppressed) and `decode_on_host=False` (100% card).
2. Deterministic Prism roofline decision from fixed hardware/container facts (host beats card vs
   card beats host), explicit missing measured fact names when a required fact is absent, and
   total invariance when `routing_reuse` changes.
3. Explicit printing of the choice and reason in `expert_store_record` (--json) and
   `explain_expert_store` (`neurobrix plan`) on both PyTorch and Triton branches (Triton twin
   runs without `torch` or `pytorch/` for Red Line 2).
"""
from __future__ import annotations

from types import SimpleNamespace
import pytest

E, TOP_K, H, F = 6, 2, 16, 8


def _torch():
    return pytest.importorskip("torch")


def _problem(tokens, seed, dtype=None):
    torch = _torch()
    dt = dtype or torch.float32
    g = torch.Generator().manual_seed(seed)
    experts = [tuple(torch.randn(s, generator=g).to(dt) for s in ((F, H), (F, H), (H, F))) for _ in range(E)]
    hidden = torch.randn(tokens, H, generator=g).to(dt)
    scores = torch.randn(tokens, E, generator=g).softmax(-1)
    return experts, hidden, scores


def _dispatch(store, experts):
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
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


def _store(experts, max_tokens, decode_on_host=True):
    torch = _torch()
    from neurobrix.core.runtime.expert_residency import ExpertResidency
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore
    return TorchExpertStore(
        ExpertResidency(TOP_K), torch.device("cpu"), experts[0],
        host_compute_max_tokens=max_tokens, decode_on_host=decode_on_host,
    )


class _Notes:
    """The routing record's stand-in: every (layer, routed) the store notes, in order."""
    def __init__(self):
        self.calls = []

    def note(self, layer, routed):
        self.calls.append((layer, sorted(int(e) for e in routed)))


def test_at_decode_the_experts_outside_the_slots_are_computed_on_the_host_with_the_same_bytes():
    torch = _torch()
    experts, hidden, scores = _problem(tokens=1, seed=3)
    ref = _dispatch(None, experts)(hidden, scores)
    store = _store(experts, max_tokens=4, decode_on_host=True)
    run = _dispatch(store, experts)
    got = [run(hidden, scores) for _ in range(2)]
    assert store.cpu_experts == 2 * TOP_K and store.bytes_in == 0, "the decode call uploaded an expert"
    for out in got:
        assert torch.equal(out, ref), "a host-computed expert changed the bytes of the all-on-card path"


def test_above_the_threshold_every_expert_is_uploaded_as_before():
    torch = _torch()
    experts, hidden, scores = _problem(tokens=5, seed=7)
    ref = _dispatch(None, experts)(hidden, scores)
    store = _store(experts, max_tokens=4, decode_on_host=True)
    got = _dispatch(store, experts)(hidden, scores)
    assert store.cpu_experts == 0 and store.bytes_in > 0, "a call above the threshold computed on the host"
    assert torch.equal(got, ref)


def test_decode_on_host_true_is_bit_identical_in_fp16_whether_slot_preloaded_or_miss():
    """(a) decode_on_host=True: prefilling expert 1 into a slot does not mix CPU and card paths;
    both experts (1, 2) compute on host (cpu_experts == 2, 0 bytes H2D at decode) and match a fresh store bit for bit."""
    torch = _torch()
    experts, _, _ = _problem(tokens=1, seed=5, dtype=torch.float16)
    warm_store = _store(experts, max_tokens=4, decode_on_host=True)
    warm_run = _dispatch(warm_store, experts)
    wide = torch.zeros(5, E)
    wide[:, 1], wide[:, 4] = 0.6, 0.4
    warm_run(torch.randn(5, H, dtype=torch.float16), wide)
    assert warm_store.residency.slot_of("e0.g", 1) is not None

    warm_store.cpu_experts = 0
    warm_store.bytes_in = 0
    one = torch.zeros(1, E)
    one[0, 1], one[0, 2] = 0.7, 0.3
    hidden = torch.randn(1, H, dtype=torch.float16)

    got_warm = warm_run(hidden, one)
    assert warm_store.cpu_experts == 2
    assert warm_store.bytes_in == 0

    fresh_store = _store(experts, max_tokens=4, decode_on_host=True)
    got_fresh = _dispatch(fresh_store, experts)(hidden, one)
    assert fresh_store.cpu_experts == 2
    assert fresh_store.bytes_in == 0
    assert got_warm.dtype == torch.float16 and got_fresh.dtype == torch.float16
    assert torch.equal(got_warm, got_fresh)


def test_decode_on_host_false_is_bit_identical_in_fp16_whether_slot_preloaded_or_miss():
    """(b) decode_on_host=False: whether expert 1 is preloaded in a slot or not, both experts
    compute on the card path (cpu_experts == 0) with identical float16 bits."""
    torch = _torch()
    experts, _, _ = _problem(tokens=1, seed=13, dtype=torch.float16)
    warm_store = _store(experts, max_tokens=4, decode_on_host=False)
    warm_run = _dispatch(warm_store, experts)
    wide = torch.zeros(5, E)
    wide[:, 1], wide[:, 4] = 0.6, 0.4
    warm_run(torch.randn(5, H, dtype=torch.float16), wide)
    assert warm_store.residency.slot_of("e0.g", 1) is not None

    warm_store.cpu_experts = 0
    one = torch.zeros(1, E)
    one[0, 1], one[0, 2] = 0.7, 0.3
    hidden = torch.randn(1, H, dtype=torch.float16)

    got_warm = warm_run(hidden, one)
    assert warm_store.cpu_experts == 0

    fresh_store = _store(experts, max_tokens=4, decode_on_host=False)
    got_fresh = _dispatch(fresh_store, experts)(hidden, one)
    assert fresh_store.cpu_experts == 0
    assert got_warm.dtype == torch.float16 and got_fresh.dtype == torch.float16
    assert torch.equal(got_warm, got_fresh)


def test_decode_on_host_suppresses_lookahead_prefetch_at_short_decode():
    torch = _torch()
    experts, _, _ = _problem(tokens=1, seed=19)
    store = _store(experts, max_tokens=4, decode_on_host=True)
    # Give a non-None dummy stream so the guard under test (not `_stream is None`) returns 0.
    store._stream = object()
    called = []
    store.prefetch_next = lambda layer, routed: (called.append((layer, routed)), 1)[1]
    out_short = torch.zeros(2, H)
    assert store.run_sequence_lookahead({}, {}, [], "e0.g", [], out_short) == 0
    assert called == []


def test_the_threshold_is_the_system_policy_value():
    from neurobrix.core.workspace import expert_host_compute_max_tokens
    n = expert_host_compute_max_tokens()
    assert isinstance(n, int) and n >= 0


def test_the_routing_record_notes_every_routed_expert_once_whether_on_the_card_or_on_the_host():
    experts, hidden, scores = _problem(tokens=1, seed=3)
    store = _store(experts, max_tokens=4, decode_on_host=True)
    store.trace = notes = _Notes()
    run = _dispatch(store, experts)
    routed = sorted(int(e) for e in scores.topk(TOP_K, dim=-1).indices.flatten())
    run(hidden, scores)
    assert store.cpu_experts == TOP_K
    assert notes.calls == [("e0.g", routed)]
    big_h, big_s = _problem(tokens=6, seed=9)[1:]
    run(big_h, big_s)
    big = sorted(set(int(e) for e in big_s.topk(TOP_K, dim=-1).indices.flatten()))
    assert notes.calls[1:] == [("e0.g", big)]


def _make_prism_fixture(
    *,
    host_matmul_gflops=400.0,
    host_memory_gbps=100.0,
    storage_read_gbps=None,
    h2d_gbps=12.0,
    card_matmul_tflops=100.0,
    card_gemv_gbps=500.0,
    expert_cache_mb=256.0,
    expert_host_pinned_mb=None,
    expert_files=False,
    expert_cards=None,
):
    from neurobrix.pytorch.prism.expert_topology import ExpertTopology, RoutedLayer
    from neurobrix.pytorch.prism.solver import ComponentAllocation

    # 8 layers x 64 experts x 8 MB/expert, top_k=4
    layers = [
        RoutedLayer(
            op_uid=f"moe_{i}", block=i, n_experts=64, top_k=4,
            norm_topk_prob=True, expert_bytes=8 * 1024 * 1024, shared_bytes=0,
            key=f"param::layers.{i}.experts.0.gate.weight",
        )
        for i in range(8)
    ]
    topo = ExpertTopology(component="lm", layers=layers)
    alloc = ComponentAllocation(
        name="lm", devices=["cuda:0"], dtype="float16", memory_mb=4096.0,
        architecture="volta", vendor="nvidia", strategy="expert_store",
        resident_weight_mb=1024.0, expert_cache_mb=expert_cache_mb,
        expert_files=expert_files, expert_host_pinned_mb=expert_host_pinned_mb,
        expert_cards=expert_cards or {},
    )
    host_measured = {}
    if host_matmul_gflops is not None:
        host_measured["host_matmul_gflops"] = host_matmul_gflops
    if host_memory_gbps is not None:
        host_measured["host_memory_gbps"] = host_memory_gbps
    if storage_read_gbps is not None:
        host_measured["storage_read_gbps"] = storage_read_gbps
    dev_measured = {"memory_gbps": 900.0}
    if h2d_gbps is not None:
        dev_measured["h2d_gbps"] = h2d_gbps
    if card_matmul_tflops is not None:
        dev_measured["matmul_tflops"] = {"float16": card_matmul_tflops}
    if card_gemv_gbps is not None:
        dev_measured["gemv_gbps"] = {"compiled": {"float16": card_gemv_gbps}}
    dev = SimpleNamespace(
        get_device_string=lambda: "cuda:0",
        measured=dev_measured,
        memory_bandwidth_gbps=900.0,
    )
    profile = SimpleNamespace(
        devices=[dev],
        host_measured=host_measured,
        host_memory_bandwidth_gbps=None,
    )
    return topo, alloc, profile


def test_prism_pytorch_roofline_chooses_host_or_card_and_prints_record_and_explain(monkeypatch):
    """(c) Prism PyTorch chooses True when measured host beats card on 1 token, False otherwise,
    and prints the choice + compared ms/tok times in expert_store_record and explain_expert_store."""
    _torch()
    from neurobrix.pytorch.prism.expert_topology import (
        decide_expert_decode_on_host, expert_store_record, explain_expert_store,
    )
    monkeypatch.setattr("neurobrix.core.workspace.expert_host_compute_max_tokens", lambda: 4)

    # Fast host memory + slow PCIe H2D -> host wins
    topo, alloc_host, profile_host = _make_prism_fixture(
        host_matmul_gflops=500.0, host_memory_gbps=120.0, h2d_gbps=8.0, expert_cache_mb=64.0,
    )
    dec, reason = decide_expert_decode_on_host(topo, alloc_host, profile_host)
    assert dec is True and alloc_host.expert_decode_on_host is True
    assert reason.startswith("on (host ") and "ms/tok vs card" in reason
    rec = expert_store_record(alloc_host)
    assert rec["expert_decode_on_host"] is True
    assert rec["expert_decode_on_host_reason"] == reason
    explained = "\n".join(explain_expert_store(alloc_host))
    assert "decode: host compute (" in explained and "ms/tok vs card" in explained

    # Slow host memory + fast PCIe H2D + large cache -> card wins
    topo2, alloc_card, profile_card = _make_prism_fixture(
        host_matmul_gflops=50.0, host_memory_gbps=10.0, h2d_gbps=32.0, expert_cache_mb=2048.0,
    )
    dec2, reason2 = decide_expert_decode_on_host(topo2, alloc_card, profile_card)
    assert dec2 is False and alloc_card.expert_decode_on_host is False
    assert reason2.startswith("off (host ") and "ms/tok vs card" in reason2
    rec2 = expert_store_record(alloc_card)
    assert rec2["expert_decode_on_host"] is False
    assert rec2["expert_decode_on_host_reason"] == reason2
    explained2 = "\n".join(explain_expert_store(alloc_card))
    assert "decode: device cache (" in explained2 and "ms/tok vs card" in explained2


def test_prism_pytorch_missing_measured_facts_named_explicitly(monkeypatch):
    """(d) Missing measured facts yield False and explicitly name each missing fact (RL7, RL23)."""
    _torch()
    from neurobrix.pytorch.prism.expert_topology import decide_expert_decode_on_host
    monkeypatch.setattr("neurobrix.core.workspace.expert_host_compute_max_tokens", lambda: 4)

    topo, alloc1, prof1 = _make_prism_fixture(host_matmul_gflops=None)
    dec1, reason1 = decide_expert_decode_on_host(topo, alloc1, prof1)
    assert dec1 is False
    assert "host_measured.host_matmul_gflops" in reason1

    topo, alloc2, prof2 = _make_prism_fixture(card_gemv_gbps=None)
    dec2, reason2 = decide_expert_decode_on_host(topo, alloc2, prof2)
    assert dec2 is False
    assert "measured.gemv_gbps.compiled.float16" in reason2

    topo, alloc3, prof3 = _make_prism_fixture(expert_host_pinned_mb=512.0, storage_read_gbps=None)
    dec3, reason3 = decide_expert_decode_on_host(topo, alloc3, prof3)
    assert dec3 is False
    assert "host_measured.storage_read_gbps" in reason3


def test_prism_pytorch_decision_is_invariant_to_routing_reuse(monkeypatch):
    """(e) Prism decision never reads routing_reuse and is completely invariant when it changes."""
    _torch()
    from neurobrix.pytorch.prism import expert_topology as et
    monkeypatch.setattr("neurobrix.core.workspace.expert_host_compute_max_tokens", lambda: 4)

    def _forbid(*_a, **_kw):
        raise AssertionError("decide_expert_decode_on_host must never read routing_reuse")

    monkeypatch.setattr(et, "routing_reuse", _forbid)
    topo, alloc, profile = _make_prism_fixture(
        host_matmul_gflops=500.0, host_memory_gbps=120.0, h2d_gbps=8.0, expert_cache_mb=64.0,
    )
    dec1, reason1 = et.decide_expert_decode_on_host(topo, alloc, profile)
    dec2, reason2 = et.decide_expert_decode_on_host(topo, alloc, profile)
    assert (dec1, reason1) == (dec2, reason2)
    assert dec1 is True


def test_prism_triton_twin_always_false_with_explicit_reason():
    """(f) Triton twin: always expert_decode_on_host=False with explicit reason in record & explain.
    Runs without `torch` and without `src/neurobrix/pytorch/` (Red Line 2)."""
    from neurobrix.triton.prism.expert_topology import (
        decide_expert_decode_on_host, expert_store_record, explain_expert_store,
    )
    from neurobrix.triton.prism.solver import ComponentAllocation

    alloc = ComponentAllocation(
        name="lm", devices=["cuda:0"], dtype="float16", memory_mb=4096.0,
        architecture="volta", vendor="nvidia", strategy="expert_store",
        resident_weight_mb=1024.0, expert_cache_mb=256.0,
    )
    dec, reason = decide_expert_decode_on_host(alloc)
    assert dec is False
    assert alloc.expert_decode_on_host is False
    assert reason == "off (Triton branch executes fused_moe on device slots only)"
    rec = expert_store_record(alloc)
    assert rec["expert_decode_on_host"] is False
    assert rec["expert_decode_on_host_reason"] == reason
    explained = "\n".join(explain_expert_store(alloc))
    assert "decode: device cache (off (Triton branch executes fused_moe on device slots only))" in explained
