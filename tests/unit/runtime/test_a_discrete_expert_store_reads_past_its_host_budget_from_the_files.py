"""The runtime half of an expert store whose host budget does not pin every routed expert (Prism
`ComponentAllocation.expert_host_pinned_mb`, discrete card): the loader loads the experts the plan pins and binds the
others to views of the container's files (`expert_files.file_held_keys`, the rule Prism priced the host by), and says
where each one lives (`_expert_homes` {layer key: {expert: "pinned" | "file"}}, read into `store.host_homes`) and which
loaded keys are never pinned (`_expert_file_keys`).

Unit scope: a four-expert synthetic shard on disk, no card.
"""
from types import SimpleNamespace

import pytest
import torch

from neurobrix.core.runtime.graph_executor import GraphExecutor
from tests.unit.runtime.stated_hardware import state_the_cards_rates
from tests.unit.runtime.test_a_unified_expert_store_maps_its_experts_from_the_files import (
    _dag, _tensors, _write_component)

N = 4
ONE_EXPERT = 3 * 12 * 2            # gate + up + down, 4 x 3 bf16 each
LAYER = "param::model.layers.0.mlp.experts.0.gate_proj.weight"


def _keys(e):
    return {f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for p in ("gate", "up", "down")}


def test_the_experts_past_the_pinned_budget_are_read_from_the_files(tmp_path):
    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    from neurobrix.core.runtime.expert_files import file_held_keys
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader
    mapped, homes = file_held_keys(_dag(N), None, tensors, root, "language_model", 2 * ONE_EXPERT + 1, compute_dtype=torch.bfloat16, dtype_reader=expert_dtype_reader())
    assert homes == {LAYER: {0: "pinned", 1: "pinned", 2: "file", 3: "file"}}
    assert mapped == _keys(2) | _keys(3)


def test_the_most_routed_experts_are_the_pinned_ones(tmp_path):
    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    from neurobrix.core.runtime.expert_files import file_held_keys
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader
    mapped, homes = file_held_keys(_dag(N), None, tensors, root, "language_model", 2 * ONE_EXPERT,
                                   {LAYER: [0, 7, 1, 9]}, compute_dtype=torch.bfloat16, dtype_reader=expert_dtype_reader())
    assert homes == {LAYER: {3: "pinned", 1: "pinned", 2: "file", 0: "file"}}
    assert mapped == _keys(0) | _keys(2)


def test_a_unified_store_reads_every_expert_from_the_files(tmp_path):
    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    from neurobrix.core.runtime.expert_files import file_held_keys
    mapped, homes = file_held_keys(_dag(N), None, tensors, root, "language_model", None)
    assert homes == {LAYER: {e: "file" for e in range(N)}}
    assert mapped == set().union(*(_keys(e) for e in range(N)))


def test_the_loader_splits_its_load_set_by_the_plans_pinned_budget(tmp_path):
    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    ex = SimpleNamespace(_dag=_dag(N), _expert_files=False, expert_host_pinned_mb=3 * ONE_EXPERT / 2 ** 20,
                         _component_name="language_model", mode="compiled", dtype="bfloat16")
    load, mapped = GraphExecutor._split_expert_files(ex, set(tensors), None, root, "language_model")
    assert mapped == _keys(3) and ex._expert_file_keys == _keys(3)
    assert load == set(tensors) - _keys(3)
    assert ex._expert_homes == {LAYER: {0: "pinned", 1: "pinned", 2: "pinned", 3: "file"}}


def _say_their_library_dtype(ex):
    """The Triton twin reads a weight's `nbx_dtype`: these stand-ins say the one they are stored in."""
    from nbxtensor import DType
    for t in [*ex._weights.values(), *(t for triple in getattr(ex, "_expert_file_hosts", {}).values() for t in triple)]:
        t.nbx_dtype = DType.bfloat16


def test_a_plan_that_pins_every_expert_splits_nothing(tmp_path):
    tensors = _tensors(torch.bfloat16, N)
    ex = SimpleNamespace(_dag=_dag(N), _expert_files=False, expert_host_pinned_mb=None)
    load, mapped = GraphExecutor._split_expert_files(ex, set(tensors), None, tmp_path, "language_model")
    assert load == set(tensors) and mapped == set() and not hasattr(ex, "_expert_homes")


def test_the_store_exposes_host_homes_primes_card_cache_and_releases_file_views_safely(tmp_path, monkeypatch):
    import json
    from neurobrix.pytorch.strategies import expert_store as pt_es
    from neurobrix.triton.strategies import expert_store as tr_es
    from neurobrix.core.runtime.expert_residency import FILE, PINNED

    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    prof = root / "components" / "language_model" / "profile.json"
    prof.parent.mkdir(parents=True, exist_ok=True)
    prof.write_text(json.dumps({"routing_reuse": {"frequency": {LAYER: [1, 8, 3, 10]}}}))

    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype = "compiled", "bfloat16"
    ex._dag, ex._pending_weight_binding = _dag(N), None
    ex._expert_files, ex.expert_host_pinned_mb = False, 2 * ONE_EXPERT / 2 ** 20
    ex._component_name, ex._cache_path = "language_model", str(root)
    load, mapped = ex._split_expert_files(set(tensors), None, root, "language_model")
    weights = {k: tensors[k] for k in load}
    views = ex._expert_file_views(root, "language_model", mapped, torch.bfloat16)
    weights.update(views)
    ex._weights = weights

    advised = []
    from neurobrix.pytorch import mapped_pages as MP
    monkeypatch.setattr(MP, "drop_pages", lambda mm, off, n: advised.append((off, n)) or (0, 0))

    class _Z3:
        exec_device = "cpu"
        context = SimpleNamespace(allocations={"language_model": {
            "strategy": "expert_store", "expert_cache_mb": 2 * ONE_EXPERT / 2 ** 20, "expert_files": False}})
        _ratchet = {}
        def _snapshot_cpu_originals(self, _ex, blks):
            w = _ex._weights
            return {t: w[t[7:] if t.startswith("param::") else t] for e in blks.values() for t in e["weight_tensor_ids"]}
        def _host_bytes(self, entry, orig):
            return sum(orig[t].numel() * orig[t].element_size() for t in entry["weight_tensor_ids"])
        def _resident_budget_mb(self, _c): return 1.0
        def _prefetch_block(self, *a): pass
        def _wait_for_block(self, *a): pass
        def _install_block_on_arena(self, *a): pass

    seq = SimpleNamespace()
    blocks = {0: {"weight_tensor_ids": ["param::model.embed_tokens.weight"]}}
    pt_es.build_expert_store_state(_Z3(), "language_model", ex, seq, False, blocks, 0, 0, None)
    store = seq._expert_store
    assert store.host_homes == {LAYER: {3: PINNED, 1: PINNED, 2: FILE, 0: FILE}}
    # Card cache of 2 slots pre-filled with the 2 most routed experts (3 and 1), stats reset for runtime
    assert store.residency.slot_of(LAYER, 3) is not None and store.residency.slot_of(LAYER, 1) is not None
    assert store.residency.slot_of(LAYER, 0) is None and store.residency.slot_of(LAYER, 2) is None
    assert store.residency.hits == 0 and store.residency.misses == 0
    # store._release drops file-held views and safely ignores pinned tensors
    store._release(weights["model.layers.0.mlp.experts.3.gate_proj.weight"])
    assert len(advised) == 0
    store._release(weights["model.layers.0.mlp.experts.0.gate_proj.weight"])
    assert len(advised) == 1

    # A setup that fails once a pinned place was recycled gives it back, and nobody keeps the half-built store
    store.release()
    pinned = {k: weights[k].clone() for k in _keys(3) | _keys(1)}
    recycled = []

    def _fails_after_recycling(_component, _executor, st, *_a):
        st.ram_pool.get(LAYER, 0, score_fn=lambda key: 0.0)
        recycled.extend(k for k, v in pinned.items() if not torch.equal(weights[k], v))
        raise OSError("the routing record cannot be read")
    monkeypatch.setattr(pt_es, "_attach_routing_record", _fails_after_recycling)
    seq_failed = SimpleNamespace()
    with pytest.raises(OSError, match="routing record"):
        pt_es.build_expert_store_state(_Z3(), "language_model", ex, seq_failed, False, blocks, 0, 0, None)
    assert len(recycled) == 3 and all(torch.equal(weights[k], v) for k, v in pinned.items())
    assert seq_failed._expert_store is None and ex._expert_store is None

    # Triton twin builds the same host_homes and pre-fills the card cache in the same order
    class _FakeNBXStore:
        def __init__(self, residency, dev_idx, like, in_place=False):
            self.residency, self.in_place, self.hosts, self.host_homes = residency, in_place, {}, {}
            self.bytes_in = 0
        def acquire(self, layer, routed, n_experts, host):
            self.residency.assign(layer, routed)
            for e in routed: host(e)
        def enable_device_decode(self, *a): pass
        def settle(self): pass
    import neurobrix.triton.expert_store as tr_mod
    monkeypatch.setattr(tr_mod, "NBXExpertStore", _FakeNBXStore)
    monkeypatch.setattr(tr_es, "card_residency_applies", lambda *a: False)
    _say_their_library_dtype(ex)
    state_the_cards_rates(monkeypatch.setattr)
    seq_tr = SimpleNamespace()
    tr_es.build_expert_store_state(_Z3(), "language_model", ex, seq_tr, True, blocks, 0, 0, None)
    assert seq_tr._expert_store.host_homes == store.host_homes
    assert seq_tr._expert_store.residency.slot_of(LAYER, 3) is not None
    assert seq_tr._expert_store.residency.slot_of(LAYER, 1) is not None

    released = []

    def _fails(*_a):
        raise OSError("the routing record cannot be read")
    monkeypatch.setattr(_FakeNBXStore, "release", lambda self: released.append(self), raising=False)
    monkeypatch.setattr(tr_es, "_attach_routing_record", _fails)
    seq_failed = SimpleNamespace()
    with pytest.raises(OSError, match="routing record"):
        tr_es.build_expert_store_state(_Z3(), "language_model", ex, seq_failed, True, blocks, 0, 0, None)
    assert len(released) == 1 and seq_failed._expert_store is None and ex._expert_store is None


def test_m2_loader_and_store_reuse_prisms_decision_without_rereading_disk(tmp_path, monkeypatch):
    """m2: when Prism hands expert_host_homes and expert_frequency on the executor, neither _split_expert_files
    nor _setup_host_and_cache re-reads recorded_frequency or L0/E0 spans from disk."""
    import json
    from neurobrix.core.runtime import expert_files, routing_reuse
    from neurobrix.core.runtime.expert_residency import FILE, PINNED
    from neurobrix.pytorch.strategies import expert_store as pt_es

    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    prof = root / "components" / "language_model" / "profile.json"
    prof.parent.mkdir(parents=True, exist_ok=True)
    prof.write_text(json.dumps({"routing_reuse": {"n_experts": N, "frequency": {LAYER: [1, 8, 3, 10]}}}))

    homes = {LAYER: {3: PINNED, 1: PINNED, 2: FILE, 0: FILE}}
    freq = {LAYER: [1, 8, 3, 10]}

    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype = "compiled", "bfloat16"
    ex._dag, ex._pending_weight_binding = _dag(N), None
    ex._expert_files = False
    ex.expert_host_pinned_mb = 2 * ONE_EXPERT / 2 ** 20
    ex.expert_host_homes = homes
    ex.expert_frequency = freq
    ex._component_name, ex._cache_path = "language_model", str(root)

    monkeypatch.setattr(routing_reuse, "recorded_frequency",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("re-read routing_reuse!")))
    monkeypatch.setattr(expert_files, "locate",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("re-read L0/E0 locate!")))

    load, mapped = ex._split_expert_files(set(tensors), None, root, "language_model")
    assert mapped == _keys(0) | _keys(2)
    assert ex._expert_homes == homes

    # Now setup store cache (using in-memory tensors for snapshot) without hitting recorded_frequency
    ex._weights = tensors
    ex._expert_file_hosts = {(LAYER, e): tuple(tensors[k] for k in sorted(_keys(e), key=lambda k: (
        "gate_proj" not in k, "up_proj" not in k))) for e in range(N)}
    class _Z3:
        exec_device = "cpu"
        context = SimpleNamespace(allocations={"language_model": {
            "strategy": "expert_store", "expert_cache_mb": 2 * ONE_EXPERT / 2 ** 20, "expert_files": False}})
        _ratchet = {}
        def _snapshot_cpu_originals(self, _ex, blks):
            w = _ex._weights
            return {t: w[t[7:] if t.startswith("param::") else t] for e in blks.values() for t in e["weight_tensor_ids"]}
        def _host_bytes(self, entry, orig):
            return sum(orig[t].numel() * orig[t].element_size() for t in entry["weight_tensor_ids"])
        def _resident_budget_mb(self, _c): return 1.0
        def _prefetch_block(self, *a): pass
        def _wait_for_block(self, *a): pass
        def _install_block_on_arena(self, *a): pass

    seq = SimpleNamespace()
    blocks = {0: {"weight_tensor_ids": ["param::model.embed_tokens.weight"]}}
    pt_es.build_expert_store_state(_Z3(), "language_model", ex, seq, False, blocks, 0, 0, None)
    assert seq._expert_store.host_homes == homes
    assert seq._expert_store.residency.slot_of(LAYER, 3) is not None
    assert seq._expert_store.residency.slot_of(LAYER, 1) is not None


def test_m9_multicard_priming_skips_layers_held_on_other_cards(monkeypatch):
    """m9: _setup_host_and_cache skips layers held whole on another card (_hold_experts_on_cards) so home
    cache slots are not wasted on multi-card plans (both twins)."""
    from neurobrix.pytorch.strategies import expert_store as pt_es
    from neurobrix.triton.strategies import expert_store as tr_es
    from neurobrix.core.runtime.expert_residency import FUSED_OP

    L0 = "param::block.0.mlp.experts.0.gate_proj.weight"
    L1 = "param::block.1.mlp.experts.0.gate_proj.weight"
    dag = {
        "execution_order": ["m0", "m1"],
        "tensors": {
            "param::model.embed_tokens.weight": {"is_parameter": True, "weight_name": "model.embed_tokens.weight"},
            L0: {"is_parameter": True, "weight_name": "block.0.mlp.experts.0.gate_proj.weight"},
            L1: {"is_parameter": True, "weight_name": "block.1.mlp.experts.0.gate_proj.weight"},
        },
        "ops": {
            f"m{i}": {
                "op_type": FUSED_OP,
                "attributes": {
                    "num_experts": 2, "top_k": 1,
                    "expert_gate_weight_ids": [f"param::block.{i}.mlp.experts.{e}.gate_proj.weight" for e in range(2)],
                    "expert_up_weight_ids": [f"param::block.{i}.mlp.experts.{e}.up_proj.weight" for e in range(2)],
                    "expert_down_weight_ids": [f"param::block.{i}.mlp.experts.{e}.down_proj.weight" for e in range(2)],
                },
            }
            for i in (0, 1)
        },
    }
    weights = {"model.embed_tokens.weight": torch.randn(4, 3, dtype=torch.bfloat16)}
    for i in (0, 1):
        for e in range(2):
            for p in ("gate", "up", "down"):
                weights[f"block.{i}.mlp.experts.{e}.{p}_proj.weight"] = torch.randn(4, 3, dtype=torch.bfloat16)

    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype = "compiled", "bfloat16"
    ex._dag, ex._weights = dag, weights
    ex._component_name = "language_model"
    ex.expert_frequency = {L0: [100, 90], L1: [10, 5]}   # L0 is hotter, but L0 is held whole on cuda:1!

    class _FakeHeld:
        def __init__(self, card, lay, held_dtype_fn):
            self.layers = {k: ([t[0] for t in ts], [t[1] for t in ts], [t[2] for t in ts]) for k, ts in lay.items()}
        bytes = 0
        def release(self): pass

    import neurobrix.pytorch.core.runtime.graph.expert_store as pt_ges
    monkeypatch.setattr(pt_ges, "TorchHeldExperts", _FakeHeld)

    class _Z3:
        exec_device = "cpu"
        context = SimpleNamespace(allocations={"language_model": {
            "strategy": "expert_store", "expert_cache_mb": 2 * ONE_EXPERT / 2 ** 20, "expert_files": False,
            "expert_cards": {"cuda:1": {"blocks": [0, 0], "cache_mb": 0.0}}}})
        _ratchet = {}
        def _snapshot_cpu_originals(self, _ex, blks):
            w = _ex._weights
            return {t: w[t[7:] if t.startswith("param::") else t] for e in blks.values() for t in e["weight_tensor_ids"]}
        def _host_bytes(self, entry, orig):
            return sum(orig[t].numel() * orig[t].element_size() for t in entry["weight_tensor_ids"])
        def _resident_budget_mb(self, _c): return 1.0
        def _prefetch_block(self, *a): pass
        def _wait_for_block(self, *a): pass
        def _install_block_on_arena(self, *a): pass

    seq = SimpleNamespace()
    blocks = {0: {"weight_tensor_ids": ["param::model.embed_tokens.weight"]}}
    pt_es.build_expert_store_state(_Z3(), "language_model", ex, seq, False, blocks, 0, 0, None)
    # Both home cache slots must be filled from L1 (the only home-card layer), NOT L0 held on cuda:1!
    assert seq._expert_store.residency.slot_of(L0, 0) is None
    assert seq._expert_store.residency.slot_of(L0, 1) is None
    assert seq._expert_store.residency.slot_of(L1, 0) is not None
    assert seq._expert_store.residency.slot_of(L1, 1) is not None

    # Triton twin
    class _FakeNBXStore:
        def __init__(self, residency, dev_idx, like, in_place=False):
            self.residency, self.in_place, self.hosts, self.host_homes = residency, in_place, {}, {}
            self.bytes_in = 0
        def acquire(self, layer, routed, n_experts, host):
            self.residency.assign(layer, routed)
            for e in routed: host(e)
        def enable_device_decode(self, *a): pass
        def settle(self): pass
    import neurobrix.triton.expert_store as tr_mod
    monkeypatch.setattr(tr_mod, "NBXExpertStore", _FakeNBXStore)
    monkeypatch.setattr(tr_es, "card_residency_applies", lambda *a: False)
    import neurobrix.triton.strategies.expert_store as tr_es_mod
    monkeypatch.setattr(tr_es_mod, "_hold_experts_on_cards",
                        lambda z3, cn, ex_, sq, it, lays: (setattr(sq, "_expert_cards", {L0: ("cuda:1", None)}) or []))
    _say_their_library_dtype(ex)
    state_the_cards_rates(monkeypatch.setattr)
    seq_tr = SimpleNamespace()
    tr_es.build_expert_store_state(_Z3(), "language_model", ex, seq_tr, True, blocks, 0, 0, None)
    assert seq_tr._expert_store.residency.slot_of(L0, 0) is None
    assert seq_tr._expert_store.residency.slot_of(L1, 0) is not None
    assert seq_tr._expert_store.residency.slot_of(L1, 1) is not None


def test_b2_host_decode_reads_file_held_views_and_releases_pages_safely(tmp_path, monkeypatch):
    """B2 / #120: at decode, off-card file-held experts compute on host via their mapped view with exact bytes
    and return each file-held view to guarded store._release (never releasing pinned experts)."""
    from neurobrix.core.runtime.expert_residency import ExpertResidency
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    from neurobrix.pytorch.core.runtime.graph.expert_store import TorchExpertStore

    E_C, K_C, H_C, F_C = 4, 2, 12, 8
    gen = torch.Generator().manual_seed(11)
    fp32_experts = [tuple(torch.randn(s, generator=gen) for s in ((F_C, H_C), (F_C, H_C), (H_C, F_C)))
                    for _ in range(E_C)]
    # Write experts to a real shard file and map experts 0 and 1 as file-held views (2 and 3 pinned)
    tensors = {}
    for e, trip in enumerate(fp32_experts):
        for p, t in zip(("gate", "up", "down"), trip):
            tensors[f"model.layers.0.mlp.experts.{e}.{p}_proj.weight"] = t
    root = _write_component(tmp_path, tensors)

    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype = "compiled", "bfloat16"
    ex.dtype = "float32"
    ex._dag, ex._pending_weight_binding = _dag(E_C), None
    ex._expert_files = False
    ex.expert_host_pinned_mb = 2 * (sum(t.numel() * t.element_size() for t in fp32_experts[0])) / 2 ** 20
    ex._component_name, ex._cache_path = "language_model", str(root)
    load, mapped = ex._split_expert_files(set(tensors), None, root, "language_model")
    views = ex._expert_file_views(root, "language_model", mapped, torch.float32)

    advised = []
    from neurobrix.pytorch import mapped_pages as MP
    monkeypatch.setattr(MP, "drop_pages", lambda mm, off, n: advised.append((off, n)) or (0, 0))

    store = TorchExpertStore(ExpertResidency(1), torch.device("cpu"), fp32_experts[0],
                             release=ex.release_mapped_expert_pages, host_compute_max_tokens=4, decode_on_host=True)
    seq = object.__new__(CompiledSequence)
    names = ["scores", "hidden"] + [f"e{e}.{p}" for e in range(E_C) for p in "gud"]
    ids = {n: i for i, n in enumerate(names)}
    seq._tensor_id_to_slot, seq._slot_to_tensor_id = dict(ids), {v: k for k, v in ids.items()}
    seq._next_slot, seq._num_intermediates, seq._expert_store, seq._expert_cards = len(names), 0, store, None
    op = {"op_type": "custom::moe_fused", "output_tensor_ids": ["out"], "attributes": {
        "gate_scores_tid": "scores", "hidden_states_tid": "hidden", "top_k": K_C, "num_experts": E_C,
        "norm_topk_prob": True, "activation": "silu",
        "expert_gate_weight_ids": [f"e{e}.g" for e in range(E_C)],
        "expert_up_weight_ids": [f"e{e}.u" for e in range(E_C)],
        "expert_down_weight_ids": [f"e{e}.d" for e in range(E_C)]}}
    compiled = seq._compile_moe_fused_op("moe", op, ())

    host_weights = {}
    for e in range(E_C):
        for p, pname in zip("gud", ("gate", "up", "down")):
            key = f"model.layers.0.mlp.experts.{e}.{pname}_proj.weight"
            host_weights[f"e{e}.{p}"] = views[key] if key in views else tensors[key]

    arena = [None] * (seq._next_slot + 1)
    hidden = torch.randn(1, H_C)
    # Route to expert 0 (pinned) and expert 3 (file-held)
    scores = torch.tensor([[0.6, 0.0, 0.0, 0.4]])
    arena[ids["scores"]], arena[ids["hidden"]] = scores, hidden
    for k, v in host_weights.items():
        arena[ids[k]] = v
    out = compiled.func(arena)

    seq._expert_store = None
    arena_ref = list(arena)
    for e, trip in enumerate(fp32_experts):
        for p, t in zip("gud", trip):
            arena_ref[ids[f"e{e}.{p}"]] = t
    ref = compiled.func(arena_ref)
    assert torch.equal(out, ref)
    # Expert 3 had 3 file-held tensors -> 3 drop_pages calls; expert 0 was pinned -> 0 drop_pages calls
    assert store.cpu_experts == 2
    assert len(advised) == 3


def test_file_held_keys_prices_experts_at_held_dtype_and_refuses_unspecified(tmp_path):
    from neurobrix.core.runtime.expert_files import file_held_keys
    from neurobrix.pytorch.strategies.expert_store import expert_dtype_reader
    # Stored F16 (24*2=48 B per expert), held as F32 (24*4=96 B per expert) under compiled F32
    tensors = _tensors(torch.float16, N)
    root = _write_component(tmp_path, tensors)
    f32_expert_bytes = 2 * ONE_EXPERT
    mapped, homes = file_held_keys(
        _dag(N), None, tensors, root, "language_model", f32_expert_bytes,
        compute_dtype=torch.float32, dtype_reader=expert_dtype_reader(),
    )
    assert homes == {LAYER: {0: "pinned", 1: "file", 2: "file", 3: "file"}}
    assert mapped == _keys(1) | _keys(2) | _keys(3)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        file_held_keys(_dag(N), None, tensors, root, "language_model", f32_expert_bytes)


def test_mixed_expert_load_uses_extracted_cache_path_from_nbx_archive(tmp_path, monkeypatch):
    import json
    tensors = _tensors(torch.bfloat16, N)
    root = _write_component(tmp_path, tensors)
    archive = tmp_path / "model.nbx"
    archive.write_bytes(b"not-a-dir")
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name, "components": {"language_model": {}}}))
    # a whole topology (contract 2.6: a decoding flow names its decoder and its head): the executor reads it for the
    # components the flow reads by name (`flow_reads.reads_beside_the_graph`)
    (root / "topology.json").write_text(json.dumps({
        "flow": {"type": "autoregressive_generation",
                 "generation": {"lm_component": "language_model", "head_component": None}},
        "components": {"language_model": {}}}))
    (root / ".cache_meta.json").write_text(json.dumps({"source": str(archive.resolve())}))

    ex = GraphExecutor.__new__(GraphExecutor)
    ex.mode, ex.dtype = "compiled", "bfloat16"
    ex.device = "cpu"
    ex.dtype = "bfloat16"
    dag = _dag(N)
    dag["tensors"] = {f"param::{k}": {"is_parameter": True, "weight_name": k} for k in tensors}
    ex._dag, ex._pending_weight_binding = dag, None
    ex._expert_files = False
    ex.expert_host_pinned_mb = 2 * ONE_EXPERT / 2 ** 20
    ex._component_name, ex._cache_path = "language_model", str(root)
    ex._component_from = None
    ex.host_held = None
    ex.consumed_weight_names = lambda: set(tensors)
    ex._borrow = lambda o: (o, {})
    ex._placement_torch_dtype = lambda: torch.bfloat16
    ex._note_loader_rate = lambda *a: None
    ex._weights = {}

    ex._load_weights_native(str(archive), "language_model", None)
    assert set(ex._weights) == set(tensors)
    assert ex._expert_file_keys == _keys(2) | _keys(3)


def test_triton_card_residency_excludes_stores_with_file_backed_experts(monkeypatch):
    from types import SimpleNamespace
    from nbxtensor import DType
    from neurobrix.core.runtime.expert_residency import FILE, PINNED
    from neurobrix.triton.strategies import expert_store as tr_es
    import nbxtensor.backend.capabilities as cap

    monkeypatch.setattr(cap, "backend_kernels_read_data_ptr", lambda: True)
    like = (SimpleNamespace(nbx_dtype=DType.float16, _dtype=DType.float16),)
    store_pinned = SimpleNamespace(in_place=False, trace=None, host_homes={"L": {0: PINNED, 1: PINNED}})
    store_mixed = SimpleNamespace(in_place=False, trace=None, host_homes={"L": {0: PINNED, 1: FILE}})
    assert tr_es.card_residency_applies(True, store_pinned, like) is True
    assert tr_es.card_residency_applies(True, store_mixed, like) is False


def test_resolved_cache_path_verifies_archive_identity_and_refuses_missing(tmp_path, monkeypatch):
    import json
    from neurobrix.core.runtime.expert_files import resolved_cache_path
    from neurobrix.nbx import cache as nbx_cache

    archive_a = tmp_path / "a" / "model.nbx"
    archive_b = tmp_path / "b" / "model.nbx"
    archive_a.parent.mkdir()
    archive_b.parent.mkdir()
    archive_a.write_bytes(b"a")
    archive_b.write_bytes(b"b")
    cache_a = tmp_path / "cache_a"
    cache_b = tmp_path / "cache_b"
    cache_a.mkdir()
    cache_b.mkdir()
    (cache_a / "manifest.json").write_text(json.dumps({"model_name": "cache_a"}))
    (cache_a / ".cache_meta.json").write_text(json.dumps({"source": str(archive_a.resolve())}))

    calls = []
    monkeypatch.setattr(nbx_cache, "ensure_extracted", lambda p: calls.append(p.resolve()) or cache_b)

    # Same-archive cache fast path skips ensure_extracted
    assert resolved_cache_path(archive_a, str(cache_a)) == str(cache_a)
    assert calls == []

    # Different archive B must NOT reuse cache_a
    assert resolved_cache_path(archive_b, str(cache_a)) == str(cache_b)
    assert calls == [archive_b.resolve()]

    # Non-existent path raises loudly rather than falling back
    with pytest.raises(FileNotFoundError):
        resolved_cache_path(tmp_path / "missing.nbx", str(cache_a))


def test_expert_files_exposes_no_backend_builders():
    from neurobrix.core.runtime import expert_files
    assert not hasattr(expert_files, "triton_view_builder")
    assert not hasattr(expert_files, "compiled_view_builder")


def test_expert_host_homes_supports_tuple_layer_keys_and_pair_maps():
    from neurobrix.core.runtime.expert_residency import FILE, PINNED, expert_host_homes

    layers = {("block", 0): 2}
    assert expert_host_homes(layers, {("block", 0): 10}, 10) == {("block", 0): {0: PINNED, 1: FILE}}
    assert expert_host_homes(layers, {(("block", 0), 0): 10, (("block", 0), 1): 20}, 10) == {
        ("block", 0): {0: PINNED, 1: FILE}
    }


def test_resolved_cache_path_rejects_stale_cache_when_archive_is_newer(tmp_path, monkeypatch):
    import json
    import os
    from neurobrix.core.runtime.expert_files import resolved_cache_path
    from neurobrix.nbx import cache as nbx_cache

    archive = tmp_path / "a" / "model.nbx"
    archive.parent.mkdir()
    archive.write_bytes(b"new-archive")
    cached = tmp_path / "cache_a"
    fresh = tmp_path / "cache_fresh"
    cached.mkdir()
    fresh.mkdir()
    manifest = cached / "manifest.json"
    manifest.write_text(json.dumps({"model_name": "model"}))
    (cached / ".cache_meta.json").write_text(json.dumps({"source": str(archive.resolve())}))
    # Make archive strictly newer than cached manifest
    os.utime(manifest, (1000.0, 1000.0))
    os.utime(archive, (2000.0, 2000.0))

    calls = []
    monkeypatch.setattr(nbx_cache, "ensure_extracted", lambda p: calls.append(p.resolve()) or fresh)
    assert resolved_cache_path(archive, str(cached)) == str(fresh)
    assert calls == [archive.resolve()]


def test_split_expert_files_uses_branch_door_and_refuses_unknown_mode(tmp_path):
    from neurobrix import branch_door
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag, ex._pending_weight_binding, ex._expert_files = _dag(N), None, False
    ex.expert_host_pinned_mb = None
    ex.mode = "tritn"
    with pytest.raises(ValueError, match="unknown engine mode"):
        ex._split_expert_files({"w"}, None, tmp_path, "language_model")
    assert branch_door.engine_of("triton") == "triton"
    assert branch_door.engine_of("triton_sequential") == "triton"
    assert branch_door.engine_of("compiled") == "compiled"
    assert branch_door.engine_of("sequential") == "compiled"
    ex.mode = ""
    assert ex._split_expert_files({"w"}, None, tmp_path, "language_model") == ({"w"}, set())
    ex.mode = None
    assert ex._split_expert_files({"w"}, None, tmp_path, "language_model") == ({"w"}, set())
    with pytest.raises(ValueError, match="unknown engine mode"):
        branch_door.engine_of("")


def test_branch_door_mode_lookup_and_held_bytes_uses_held_dtype(tmp_path, monkeypatch):
    """branch_door.names honours mode=, and _expert_held_bytes prices both engines via held_dtype."""
    from neurobrix import branch_door
    from neurobrix.core.runtime import expert_files

    pt_builder, = branch_door.names("strategies", "expert_store", "expert_file_view_builder", mode="compiled")
    tr_builder, = branch_door.names("strategies", "expert_store", "expert_file_view_builder", mode="triton")
    assert pt_builder.__module__ == "neurobrix.pytorch.strategies.expert_store"
    assert tr_builder.__module__ == "neurobrix.triton.strategies.expert_store"

    pt_reader_fn, = branch_door.names("strategies", "expert_store", "expert_dtype_reader", mode="compiled")
    tr_reader_fn, = branch_door.names("strategies", "expert_store", "expert_dtype_reader", mode="triton")
    pt_reader, tr_reader = pt_reader_fn(), tr_reader_fn()

    seen_calls = []
    real_held_dtype = expert_files.held_dtype

    def _spy_held_dtype(stored, compute, dtype_reader):
        seen_calls.append((stored, compute, dtype_reader))
        return real_held_dtype(stored, compute, dtype_reader)

    monkeypatch.setattr(expert_files, "held_dtype", _spy_held_dtype)
    tensors = _tensors(torch.float16, N)
    root = _write_component(tmp_path, tensors)
    f32_expert_bytes = 2 * ONE_EXPERT
    mapped_c, homes_c = expert_files.file_held_keys(
        _dag(N), None, tensors, root, "language_model", f32_expert_bytes,
        compute_dtype=torch.float32, dtype_reader=pt_reader,
    )
    assert homes_c == {LAYER: {0: "pinned", 1: "file", 2: "file", 3: "file"}}
    assert mapped_c == _keys(1) | _keys(2) | _keys(3)
    # Triton engine holds fp16 stored under fp32 compute as fp16 (half the compiled fp32 bytes) -> 2 experts fit
    mapped_t, homes_t = expert_files.file_held_keys(
        _dag(N), None, tensors, root, "language_model", f32_expert_bytes,
        compute_dtype="float32", dtype_reader=tr_reader,
    )
    assert homes_t == {LAYER: {0: "pinned", 1: "pinned", 2: "file", 3: "file"}}
    assert mapped_t == _keys(2) | _keys(3)
    assert any(r is pt_reader for _, _, r in seen_calls)
    assert any(r is tr_reader for _, _, r in seen_calls)
