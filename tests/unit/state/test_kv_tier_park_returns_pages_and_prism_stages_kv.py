"""The KV host tier's copies are bounded on both branches, Prism reserves their staging buffer for a served plan only,
and `KVTier` gives back every host page and never announces a position it did not write when a step fails.

Sub-engines: Prism (`pytorch/prism`, `triton/prism`: `per_card_kv.served_stage_reserve`, `kv_stage_reserve`) and the state
engine (`core/state/kv_tier.py`, `pytorch/core/runtime/graph/paged_kv_cache.py`, `pytorch/kv_pages.py`).
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from neurobrix.core.state import kv_tier as KT
from neurobrix.core.state.kv_tier import KVTier
from neurobrix.pytorch import kv_pages


def _branch(name):
    try:
        return importlib.import_module(name)
    except ImportError as exc:                       # the Triton branch needs its library installed
        pytest.skip(f"{name}: {exc}")


BRANCHES = ("pytorch", "triton")


# -- 1. the staging rule, one on both branches, and the PyTorch copies bounded by it ------------------------------------

def test_the_pytorch_staging_rule_is_the_librarys():
    nbx_memory = _branch("nbxtensor.memory")
    triton_tier = _branch("neurobrix.triton.kv_host_tier")
    assert kv_pages.KV_STAGE_BYTES == nbx_memory.KV_STAGE_BYTES == 128 << 20
    assert triton_tier.kv_stage_bytes is nbx_memory.kv_stage_bytes
    for layers, kb, vb, pages, bound in ((1, 4096, 4096, 0, None), (32, 65536, 65536, 1, None),
                                         (32, 65536, 65536, 10_000, None), (80, 1 << 20, 1 << 20, 3, None),
                                         (4, 512, 512, 100, 4096), (4, 512, 512, 100, 1000)):
        assert kv_pages.kv_stage_bytes(layers, kb, vb, pages, bound) == \
            nbx_memory.kv_stage_bytes(layers, kb, vb, pages, bound)
    for bad in ((0, 1, 1, 1, None), (1, 1, 1, -1, None), (1, 1, 1, 1, 0)):
        with pytest.raises(ValueError):
            kv_pages.kv_stage_bytes(*bad)


def _torch_cache(layers=2, num_pages=10, heads=2, tpp=4, dim=8):
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    cfg = SimpleNamespace(num_layers=layers, dtype="float32", kv_quant="none", max_decode_rows=0,
                          initial_cache_len=0, max_cache_len=num_pages * tpp)
    cache = PagedKVCache(cfg, page_tokens=tpp, async_release=False)
    g = torch.Generator().manual_seed(0)
    for i in range(layers):
        cache.k_pools[i] = torch.randn(num_pages, heads, tpp, dim, generator=g)
        cache.v_pools[i] = torch.randn(num_pages, heads, tpp, dim, generator=g)
    return cache


def test_pytorch_tier_offload_and_restore_go_group_by_group(monkeypatch):
    from neurobrix.pytorch import kv_host_tier as B
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    cache = _torch_cache()
    layers, kb, vb = cache.tier_layout()
    host = B.HostPages(8, 8, layers, kb, vb, pinned=False)
    host.grow()
    monkeypatch.setattr(kv_pages, "KV_STAGE_BYTES", 2 * host.page_bytes)      # two pages a group
    groups = {"off": [], "res": []}
    off, res = PagedKVCache._offload_group, PagedKVCache._restore_group
    monkeypatch.setattr(PagedKVCache, "_offload_group",
                        lambda self, p, h, hp: (groups["off"].append(len(p)), off(self, p, h, hp))[1])
    monkeypatch.setattr(PagedKVCache, "_restore_group",
                        lambda self, h, hp, p: (groups["res"].append(len(p)), res(self, h, hp, p))[1])
    src = [1, 3, 5, 7, 9]
    want = {i: (cache.k_pools[i][src].clone(), cache.v_pools[i][src].clone()) for i in range(layers)}
    cache.tier_offload(src, host, [0, 1, 2, 3, 4])
    dst = [0, 2, 4, 6, 8]
    for i in range(layers):
        cache.k_pools[i].zero_(); cache.v_pools[i].zero_()
    cache.tier_restore(host, [0, 1, 2, 3, 4], dst)
    assert groups == {"off": [2, 2, 1], "res": [2, 2, 1]}
    for i in range(layers):
        assert torch.equal(cache.k_pools[i][dst], want[i][0]) and torch.equal(cache.v_pools[i][dst], want[i][1])
    monkeypatch.setattr(kv_pages, "KV_STAGE_BYTES", 128 << 20)                # the library's bound: one group
    groups["off"].clear()
    cache.tier_offload(src, host, [0, 1, 2, 3, 4])
    assert groups["off"] == [5]
    with pytest.raises(ValueError):
        cache.tier_offload([1, 2], host, [0])


# -- 2 and 3. Prism reserves the staging buffer for a served plan, per card, in one point --------------------------------

def _solver(branch, monkeypatch, serve=True, page=1 << 20):
    S = _branch(f"neurobrix.{branch}.prism.solver")
    P = _branch(f"neurobrix.{branch}.prism.per_card_kv")
    s = S.PrismSolver.__new__(S.PrismSolver)
    s._serve_mode = serve
    s._kv_declared = lambda container: ("lm", {"layers": 8, "kv_heads": 2, "k_dim": 64, "v_dim": 64})
    s._kv_dtype = lambda declared: "float16"
    monkeypatch.setattr(P, "kv_page_bytes", lambda entry, dtype, dev, cache_bytes, kv_quant: (page, page))   # a layer's K, V page
    return S, P, s


def _reserve(P, s, *rest):
    """`served_stage_reserve` as the solver calls it (its serve mode, declared cache and width)."""
    return P.served_stage_reserve(s._serve_mode, lambda: s._kv_declared(None), s._kv_dtype, *rest)


def _card(name):
    return SimpleNamespace(device_string=name, spec=None)


def _stage_fn(branch):
    return kv_pages.kv_stage_bytes if branch == "pytorch" else _branch("nbxtensor.memory").kv_stage_bytes


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_served_plan_reserves_the_buffer_and_a_run_never(branch, monkeypatch):
    monkeypatch.setattr(KT, "host_tier_cap_mb", lambda: None)
    S, P, s = _solver(branch, monkeypatch)
    room = 10 << 30
    left, stage = _reserve(P, s, "single_gpu", [_card("cuda:0")], None, None, room)
    pages = room // (8 * (2 << 20))
    assert stage == {"cuda:0": _stage_fn(branch)(8, 1 << 20, 1 << 20, pages)} == {"cuda:0": 128 << 20}
    assert left == room - (128 << 20)
    # a small room: the buffer is the pages it holds, never more
    left, stage = _reserve(P, s, "single_gpu", [_card("cuda:0")], None, None, 3 * (16 << 20) + 5)
    assert stage == {"cuda:0": 3 * (16 << 20)} and left == 5
    # `neurobrix run`, a host strategy, or the tier turned off: nothing is reserved
    _S, _P, run = _solver(branch, monkeypatch, serve=False)
    assert _reserve(P, run, "single_gpu", [_card("cuda:0")], None, None, room) == (room, {})
    assert _reserve(P, s, "cpu_execution", [_card("cuda:0")], None, None, room) == (room, {})
    monkeypatch.setattr(KT, "host_tier_cap_mb", lambda: 0)
    assert _reserve(P, s, "single_gpu", [_card("cuda:0")], None, None, room) == (room, {})
    monkeypatch.setattr(KT, "host_tier_cap_mb", lambda: 512)
    assert _reserve(P, s, "single_gpu", [_card("cuda:0")], None, None, room)[1] == {"cuda:0": 128 << 20}


@pytest.mark.parametrize("branch", BRANCHES)
def test_each_card_reserves_for_its_own_layers(branch, monkeypatch):
    monkeypatch.setattr(KT, "host_tier_cap_mb", lambda: None)
    S, P, s = _solver(branch, monkeypatch, page=8 << 20)                               # 16 MiB a layer's page
    c0, c1 = _card("cuda:0"), _card("cuda:1")
    share = {"cuda:0": 0.75, "cuda:1": 0.25}                                           # 6 and 2 of the 8 layers
    rooms = {"cuda:0": 6 << 30, "cuda:1": 2 << 30}
    room = 8 << 30
    left, stage = _reserve(P, s, "pipeline_parallel", [c0, c1], ({}, share),
                                      lambda d: rooms[d.device_string], room)
    page0, page1 = 6 * (16 << 20), 2 * (16 << 20)
    assert stage == {"cuda:0": (128 << 20) // page0 * page0, "cuda:1": (128 << 20) // page1 * page1}
    assert left == min(room - sum(stage.values()),
                       int(((6 << 30) - stage["cuda:0"]) / 0.75), int(((2 << 30) - stage["cuda:1"]) / 0.25))
    # never the model's total on each card: 8 layers on card 0 would stage one 128 MiB page
    assert stage["cuda:0"] != 8 * (16 << 20)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_page_is_read_from_the_cards_vendor_file(branch, monkeypatch):
    P = _branch(f"neurobrix.{branch}.prism.per_card_kv")
    PC = _branch(f"neurobrix.{branch}.prism.prefill_chunk")
    import neurobrix.core.config.loader as L
    entry = {"layers": 8, "kv_heads": 2, "k_dim": 64, "v_dim": 32}
    with pytest.raises(RuntimeError, match="names no vendor file"):
        P.kv_page_bytes(entry, "float16", _card("cuda:0"), 1 << 30)
    monkeypatch.setattr(PC, "card_tables", lambda spec: ("nvidia", "volta", 16))
    monkeypatch.setattr(L, "get_vendor_config", lambda vendor, arch: {
        "memory": {"state_page_granule_bytes": 1 << 16, "async_release": False}})
    kb, vb = P.kv_page_bytes(entry, "float16", SimpleNamespace(device_string="cuda:0", spec=object()), 1 << 30)
    page = kb // (2 * 64 * 2)
    assert kb == page * 2 * 64 * 2 and vb == page * 2 * 32 * 2 and page * 2 * 96 * 2 >= 1 << 16


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_floor_is_never_lowered_and_the_refusal_names_the_buffer(branch, monkeypatch):
    S, P, s = _solver(branch, monkeypatch)
    floor = 1000

    def size(container, room, profile=None, kv_devices=None):
        if room < floor:
            raise RuntimeError(f"ZERO FALLBACK: KV cache budget too small: {room} left")
        return S.KVCachePlan(max_cache_len=room, num_layers=8, num_kv_heads=2, k_head_dim=64, v_head_dim=64,
                             dtype="float16", memory_bytes=room, per_token_bytes=1)
    stage = {"cuda:0": 100}
    with pytest.raises(RuntimeError, match=r"staging buffer takes the rest: 0 MB on cuda:0 .*kv_host_tier_mb: 0"):
        P.plan_beside_the_stage(lambda room: size(None, room), floor - 10, stage)
    with pytest.raises(RuntimeError) as exc:                    # short even without the buffer: the cache's own words
        P.plan_beside_the_stage(lambda room: size(None, room), floor - 200, stage)
    assert "staging buffer" not in str(exc.value)
    plan = P.plan_beside_the_stage(lambda room: size(None, room), floor, stage)
    assert plan.stage_reserve == stage
    assert P.kv_plan_record(plan)["stage_reserve"] == stage
    assert any(line.startswith("kv stage        0 MB on cuda:0 reserved") for line in P.kv_plan_lines(plan))
    bare = S.KVCachePlan(max_cache_len=1, num_layers=1, num_kv_heads=1, k_head_dim=1, v_head_dim=1, dtype="float16",
                         memory_bytes=1, per_token_bytes=1)
    assert bare.stage_reserve == {} and not any(line.startswith("kv stage") for line in P.kv_plan_lines(bare))


@pytest.mark.parametrize("branch", BRANCHES)
def test_candidate_cache_takes_the_buffer_off_before_sizing(branch, monkeypatch):
    """`_candidate_cache` reserves the buffer of each card from its `kv_share`, once, before the cache is sized."""
    monkeypatch.setattr(KT, "host_tier_cap_mb", lambda: None)
    S, P, s = _solver(branch, monkeypatch)
    s._mode = "compiled"
    c0, c1 = _card("cuda:0"), _card("cuda:1")
    gib = 1 << 30
    s._estimate_kv_cache_bytes = lambda container: 0
    s._kv_devices = lambda allocs, profile=None: {"cuda:0", "cuda:1"}
    s._kv_capacity_bytes = lambda d, *bounded: 10 * gib
    s._cache_capacity_bytes = lambda *a: 20 * gib
    s._held_beside_cache_bytes = lambda *a: 4 * gib
    s._served_residency_bytes = lambda *a: 0
    s._unified_store_mb = lambda *a: None
    share = {"cuda:0": 0.5, "cuda:1": 0.5}
    s._per_card_kv_accounting = lambda *a, **k: ({"cuda:0": 2 * gib, "cuda:1": 2 * gib}, share)
    seen = []

    def size(container, room, profile=None, kv_devices=None):
        seen.append(room)
        return S.KVCachePlan(max_cache_len=room, num_layers=8, num_kv_heads=2, k_head_dim=64, v_head_dim=64,
                             dtype="float16", memory_bytes=room, per_token_bytes=1)
    s._compute_kv_cache_plan = size
    out = s._candidate_cache("pipeline_parallel", {}, [c0, c1], None, {}, SimpleNamespace(devices=[]))
    kv = out[0]
    page4 = 4 * (2 << 20)                                     # 4 layers a card x (1 + 1) MiB
    want = {"cuda:0": (128 << 20) // page4 * page4, "cuda:1": (128 << 20) // page4 * page4}
    assert kv.stage_reserve == want
    assert seen == [min(16 * gib - sum(want.values()), int((8 * gib - want["cuda:0"]) / 0.5))]


def test_the_tier_says_the_buffer_stays_when_it_holds_back(monkeypatch, tmp_path):
    sysyml = tmp_path / "system.yml"
    sysyml.write_text("serving:\n  kv_host_tier_mb: 0\n", encoding="utf-8")
    import neurobrix.core.workspace as W
    monkeypatch.setattr(W, "SYSTEM_YML", sysyml)
    assert KT.host_tier_cap_mb() == 0
    sysyml.write_text("serving:\n  kv_host_tier_mb: -1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="kv_host_tier_mb"):
        KT.host_tier_cap_mb()
    sysyml.write_text("serving:\n  kv_host_tier_mb: null\n", encoding="utf-8")
    assert KT.host_tier_cap_mb() is None
    plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(stage_reserve={"cuda:0": 96 << 20, "cuda:1": 32 << 20}))
    assert "128 MB staging buffer for its copies stays reserved on the card" in KT._stage_kept(plan)
    assert KT._stage_kept(SimpleNamespace(kv_cache_plan=SimpleNamespace())) == ""


# -- 4. KVTier gives back every host page and every position it did not write ------------------------------------------

class _Cache:
    """A serving cache as the tier sees it (`tier_layout`, `tier_offload`, ...): one sequence of pages."""

    def __init__(self, length, tpp=4, pages=8):
        self.page_tokens, self.spilled, self.batch, self.length = tpp, 0, 1, length
        self.tables = [SimpleNamespace(pages=list(range(pages)))]
        self.fail_offload = self.fail_restore = False

    def tier_layout(self):
        return 2, 16, 16

    def tier_length(self):
        return self.length

    def truncate(self, n):
        assert 0 <= n <= self.length
        self.length = n

    def tier_resume(self, n):
        self.length = n

    def tier_offload(self, pages, host, host_pages):
        if self.fail_offload:
            raise RuntimeError("the device copy failed")
        for p, hp in zip(pages, host_pages):
            host.page_view(hp)[:] = p

    def tier_restore(self, host, host_pages, pages):
        if self.fail_restore:
            raise RuntimeError("the host copy failed")


def _backend(name):
    return _branch(f"neurobrix.{name}.kv_host_tier")


def _tier(backend, l3=None):
    return KVTier(1, False, "test", 4, backend=backend, l3_store=l3)


def _all_free(tier):
    return tier.pool.free_pages == tier.pool.capacity


@pytest.mark.parametrize("branch", BRANCHES)
def test_park_gives_back_the_pages_a_third_host_page_left(branch):
    tier, cache = _tier(_backend(branch)), _Cache(length=16)
    ids = list(range(100, 116))
    tier._ready(cache)
    real, calls = tier._host_page, []

    def third_fails(keep):
        calls.append(1)
        if len(calls) == 3:
            raise MemoryError("the host could not grow a slice")
        return real(keep)
    tier._host_page = third_fails
    with pytest.raises(MemoryError):
        tier.park(ids, cache)
    assert tier.pool.capacity == 2 and _all_free(tier) and tier.parked_pages == 0
    tier._host_page = real
    assert tier.park(ids, cache) == 4 and tier.pool.free_pages == 0       # the pages serve the next park


@pytest.mark.parametrize("branch", BRANCHES)
def test_park_gives_back_every_page_when_the_copy_fails(branch):
    tier, cache = _tier(_backend(branch)), _Cache(length=12)
    cache.fail_offload = True
    with pytest.raises(RuntimeError, match="device copy"):
        tier.park(list(range(12)), cache)
    assert tier.pool.capacity == 3 and _all_free(tier)
    assert tier.index.match(list(range(12))) == []                       # nothing indexed for pages never copied


class _L3:
    def __init__(self, fail):
        self.fail = fail

    def has(self, prefix, rope_regime=None):
        return True

    def get(self, prefix, nbytes, rope_regime=None):
        if self.fail:
            raise ValueError(f"an L3 page of the wrong size, {nbytes} B asked")
        return None

    def put(self, *a, **k):
        pass


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_failed_l3_read_gives_its_host_page_back(branch):
    tier, cache = _tier(_backend(branch), l3=_L3(fail=True)), _Cache(length=0)
    tier._ready(cache)
    with pytest.raises(ValueError, match="wrong size"):
        tier.restore_into(cache, list(range(9)))
    assert tier.pool.capacity == 1 and _all_free(tier) and cache.length == 0
    tier.l3_store = _L3(fail=False)                                      # the `None` answer, as before
    assert tier.restore_into(cache, list(range(9))) == 0 and _all_free(tier)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_failed_restore_leaves_no_position_announced(branch):
    tier, cache = _tier(_backend(branch)), _Cache(length=8)
    parked = list(range(200, 208))
    assert tier.park(parked, cache) == 2
    # a stateless request: its cache back to 0 positions, never the 8 `tier_resume` announced
    cache.fail_restore = True
    with pytest.raises(RuntimeError, match="host copy"):
        tier.restore_into(cache, parked + [1])
    assert cache.length == 0
    # a session holding another conversation: its ids follow its cache, so the next match is what is really held
    cache.length = 8
    held = list(range(300, 308))
    session = SimpleNamespace(token_ids=list(held))
    with pytest.raises(RuntimeError, match="host copy"):
        tier.prepare(session, cache, parked + [1])
    assert cache.length == 0 and session.token_ids == []
    # the same with a shared prefix: the cache keeps it and the session its ids
    cache.length, cache.fail_restore = 8, False
    tier.park(held, cache)
    cache.fail_restore = True
    session = SimpleNamespace(token_ids=list(parked[:4]) + [7, 7, 7, 7])
    with pytest.raises(RuntimeError, match="host copy"):
        tier.prepare(session, cache, parked + [1])
    assert cache.length == 4 and session.token_ids == parked[:4]


# ── ORCH QA dues from #3974 (line 3505) ──────────────────────────────────────

@pytest.mark.parametrize("branch", BRANCHES)
def test_park_on_exception_does_not_return_page_already_inserted(branch):
    """When park raises after inserting page 0 into the index, page 0 stays owned by the index
    (not returned to pool) while pages not yet inserted are returned."""
    tier, cache = _tier(_backend(branch)), _Cache(length=12)  # 3 pages of 4 tokens
    tier._ready(cache)
    idx = tier._index_for(tier._rope_regime)
    real_offloaded = idx.offloaded
    calls = []

    def fail_on_second(node, hp):
        calls.append(hp)
        if len(calls) == 2:
            raise RuntimeError("index failure on 2nd page")
        return real_offloaded(node, hp)

    idx.offloaded = fail_on_second
    with pytest.raises(RuntimeError, match="index failure"):
        tier.park(list(range(12)), cache)
    # 3 pages were taken: page 0 was inserted (held=1 -> NOT returned), pages 1 and 2 were returned
    assert tier.pool.capacity == 3
    assert tier.pool.free_pages == 2, f"expected 2 free pages (1 held by index), got {tier.pool.free_pages}"


@pytest.mark.parametrize("branch", BRANCHES)
def test_kv_stage_reserve_rounds_layers_up_and_uses_first_card_when_share_none(branch):
    """kv_stage_reserve rounds fractional card layers UP (math.ceil) and attributes all layers
    only to cards[0] when kv_share is None."""
    pkv = _branch(f"neurobrix.{branch}.prism.per_card_kv")
    seen_layers = {}

    def rec_stage(n_layers, kb, vb, pages):
        seen_layers.setdefault("calls", []).append(n_layers)
        return n_layers * (kb + vb)

    c0 = SimpleNamespace(device_string="cuda:0")
    c1 = SimpleNamespace(device_string="cuda:1")
    # 1) Fractional share: 1/3 of 4 layers = 1.333 -> ceil = 2; 2/3 of 4 = 2.666 -> ceil = 3
    seen_layers.clear()
    after, by_card = pkv.kv_stage_reserve(
        remaining=100 * 1024 * 1024,
        cards=[c0, c1],
        kv_share={"cuda:0": 1.0 / 3.0, "cuda:1": 2.0 / 3.0},
        room_of=lambda d: 100 * 1024 * 1024,
        layers=4,
        page_bytes_of=lambda d: (1024, 1024),
        stage_fn=rec_stage,
    )
    assert seen_layers["calls"] == [2, 3]
    assert by_card["cuda:0"] == 2 * 2048 and by_card["cuda:1"] == 3 * 2048

    # 2) kv_share is None with 2 cards: only cards[0] gets the reserve (all 4 layers)
    seen_layers.clear()
    after_none, by_card_none = pkv.kv_stage_reserve(
        remaining=100 * 1024 * 1024,
        cards=[c0, c1],
        kv_share=None,
        room_of=lambda d: 100 * 1024 * 1024,
        layers=4,
        page_bytes_of=lambda d: (1024, 1024),
        stage_fn=rec_stage,
    )
    assert set(by_card_none.keys()) == {"cuda:0"}
    assert seen_layers["calls"] == [4]
    assert after_none == 100 * 1024 * 1024 - 4 * 2048


def test_triton_kv_card_room_map_single_card_subtracts_stage_reserve():
    """Triton kv_card_room_map on a single card subtracts stage_reserve."""
    from neurobrix.triton.prism.per_card_kv import kv_card_room_map
    c0 = SimpleNamespace(device_string="cuda:0")
    kv_plan = SimpleNamespace(memory_bytes=200 * 1024 * 1024, stage_reserve={"cuda:0": 32 * 1024 * 1024})
    room = kv_card_room_map(
        cards=[c0],
        held=100 * 1024 * 1024,
        kv_plan=kv_plan,
        per_card=None,
        mode="triton",
        engine_of_fn=lambda m: "triton",
        rung_part_mb_fn=lambda d: 1000.0,
    )
    expected = int(1000.0 * 1024 * 1024) - 100 * 1024 * 1024 - 200 * 1024 * 1024 - 32 * 1024 * 1024
    assert room == {"cuda:0": expected}


@pytest.mark.parametrize("branch", BRANCHES)
def test_kv_page_bytes_before_and_after_stage_reserve_match_exactly(branch):
    """kv_page_bytes reads remaining BEFORE reserve and the cache sizes pages AFTER reserve;
    both give the exact same page size because page_tokens depends only on tile_candidates,
    token_bytes_per_layer, and granule_bytes (cache_bytes is only an upper bound check)."""
    pkv = _branch(f"neurobrix.{branch}.prism.per_card_kv")
    spec = _branch(f"neurobrix.{branch}.prism.loader").load_profile("v100-16g").devices[0]
    card = SimpleNamespace(device_string="cuda:0", spec=spec)
    entry = {"layers": 32, "kv_heads": 8, "k_dim": 128, "v_dim": 128}
    remaining_before = 4 * 1024 ** 3
    kb_before, vb_before = pkv.kv_page_bytes(entry, "float16", card, remaining_before)
    remaining_after = remaining_before - 128 * 1024 * 1024
    kb_after, vb_after = pkv.kv_page_bytes(entry, "float16", card, remaining_after)
    assert (kb_before, vb_before) == (kb_after, vb_after)
