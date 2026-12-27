"""The KV host tier hands one session's prompt prefix to the next session byte for byte, and counts the reuse.

A serving daemon's cache holds one conversation at a time. When a request leaves the held conversation, its whole pages
are parked in host memory (`KVTier.park`); when a later request's ids continue a parked prefix, `KVTier.prepare` copies
the pages back and the flow prefills only what follows. `note_request` then counts the positions that were not prefilled.

What this test does if the code is wrong:
1. a restored page that differs from the page parked (wrong page order, a stale host page, a block matched on the wrong
   ids): the bytes read back from the cache differ from the bytes the first session computed: red;
2. a prefix restored for ids that do not start with it: the restored length is more than the ids' common prefix: red;
3. the counters count a request twice, or not at all, or divide by the wrong total: red.
No device and no model: the cache is a stand-in that keeps each page's bytes in a numpy array; the host tier is the
Triton branch's own (torch-free) page pool, index and host pages.
Run: python -m pytest tests/unit/serving/test_a_prefix_parked_by_one_session_is_restored_to_the_next.py
"""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.state.kv_tier import KVTier
from nbxtensor.memory.kv_session import KVSession

from neurobrix.triton import kv_host_tier as backend      # an import failure is a collection failure, never a skip
from tests.unit.decoder_facts import decoding

#: the package of a text model whose decoder is `model`
PACKAGE = SimpleNamespace(defaults={}, topology=decoding("autoregressive_generation", "model",
                                                         generation={"type": "autoregressive_text"}))
TPP, LAYERS, KB, VB = 4, 2, 16, 16          # positions a page, layers, K bytes and V bytes a page of one layer


def page_bytes(block):
    """The bytes a page computed for these ids holds: a function of the ids alone, as a real page's are of its prefix."""
    seed = int(np.sum(np.array(block, dtype=np.int64) * np.arange(1, len(block) + 1)))
    return np.random.default_rng(seed).integers(0, 255, LAYERS * (KB + VB), dtype=np.uint8)


class FakeCache:
    """The tier's cache contract (`tier_layout`, `tier_length`, `tier_offload`, `tier_restore`, `truncate`,
    `tier_resume`, `tables`, `batch`, `spilled`, `page_tokens`) over numpy pages."""
    page_tokens, batch, spilled = TPP, 1, False

    def __init__(self, n_pages=16):
        self.store = np.zeros((n_pages, LAYERS * (KB + VB)), dtype=np.uint8)
        self.tables = [SimpleNamespace(pages=list(range(n_pages)))]
        self.length = 0

    def tier_layout(self):
        return LAYERS, KB, VB

    def tier_length(self):
        return self.length

    def truncate(self, n):
        self.length = min(self.length, n)

    def tier_resume(self, n):
        self.length = n

    def tier_offload(self, device_pages, host, host_pages):
        for dp, hp in zip(device_pages, host_pages):
            host.page_view(hp)[:] = self.store[dp]

    def tier_restore(self, host, host_pages, device_pages):
        for hp, dp in zip(host_pages, device_pages):
            self.store[dp] = host.page_view(hp)

    def prefill(self, ids, start):
        """A session computed `ids` from position `start` (the reused prefix is not computed again): every whole page
        from there holds its block's bytes."""
        for i in range(start // TPP, len(ids) // TPP):
            self.store[i] = page_bytes(ids[i * TPP:(i + 1) * TPP])
        self.length = len(ids)


def tier():
    return KVTier(1, False, "test", 64, backend=backend)


def serve(t, cache, session, ids):
    """What a flow does for one request: `prepare` (which counts it), then the cache holds the ids' reused prefix; the
    rest is prefilled. Returns (positions not prefilled, positions restored from the host)."""
    before = t.reused_positions
    restored = t.prepare(session, cache, ids)
    reused = t.reused_positions - before
    cache.prefill(ids, reused)
    session.token_ids = list(ids)
    return reused, restored


SYSTEM = list(range(100, 100 + 4 * TPP))          # a prompt shared by every session: 4 whole pages


def test_a_prefix_parked_by_one_session_is_restored_to_the_next_byte_for_byte():
    t, cache, session = tier(), FakeCache(), KVSession(1 << 20, 'test')
    first = SYSTEM + [1, 2, 3, 4, 5]
    other = list(range(500, 500 + 8 * TPP + 1))
    third = SYSTEM + [9, 8, 7, 6, 5]

    assert serve(t, cache, session, first) == (0, 0)                     # nothing held, nothing parked
    reused, restored = serve(t, cache, session, other)                   # another session takes the cache
    assert (reused, restored) == (0, 0)
    cache.store[:] = 0                                                   # the cache's own pages are gone
    reused, restored = serve(t, cache, session, third)                   # the system prompt comes back from the host
    assert reused == restored == len(SYSTEM)
    want = np.stack([page_bytes(SYSTEM[i * TPP:(i + 1) * TPP]) for i in range(len(SYSTEM) // TPP)])
    # the prefill after `prepare` computed only the pages past the reused prefix: these bytes are the tier's
    assert t.restored_pages == len(SYSTEM) // TPP and t.parked_pages >= len(SYSTEM) // TPP
    assert np.array_equal(cache.store[:len(SYSTEM) // TPP], want)


def test_a_prefix_is_never_restored_past_the_ids_that_match_it():
    t, cache, session = tier(), FakeCache(), KVSession(1 << 20, 'test')
    serve(t, cache, session, SYSTEM + [1, 2, 3, 4, 5])
    serve(t, cache, session, list(range(900, 900 + 3 * TPP + 1)))
    diverging = SYSTEM[:2 * TPP] + [7777] * (2 * TPP) + [1]              # the first 2 pages match, the 3rd does not
    reused, restored = serve(t, cache, session, diverging)
    assert reused == restored == 2 * TPP


def test_the_counters_say_what_each_request_reused():
    t, cache, session = tier(), FakeCache(), KVSession(1 << 20, 'test')
    assert t.prefix_status()["reuse_rate"] == 0.0
    a = SYSTEM + [1, 2, 3, 4, 5]
    serve(t, cache, session, a)
    serve(t, cache, session, SYSTEM + [9, 8, 7, 6, 5])                   # the held conversation shares the system prompt
    s = t.status()
    assert (s["requests"], s["hit_requests"]) == (2, 1)
    assert s["prompt_positions"] == len(a) * 2 and s["reused_positions"] == len(SYSTEM)
    assert s["reuse_rate"] == round(len(SYSTEM) / (len(a) * 2), 4)


# ---- a hybrid model's recurrent state, the daemon's status, and the flows' call sites -------------------------------

class State:
    """A hybrid model's recurrent state as `reusable_prefix` reads it: the number of tokens it holds."""
    def __init__(self, seq_len):
        self.seq_len = seq_len


def test_a_recurrent_state_that_cannot_rewind_reuses_nothing_and_restores_nothing_it_may_use():
    t, cache, session = tier(), FakeCache(), KVSession(1 << 20, 'test')
    first = SYSTEM + [1, 2, 3, 4, 5]
    serve(t, cache, session, first)
    # the held conversation matches the whole system prompt, but the state holds another number of tokens: no rewind
    t.prepare(session, cache, SYSTEM + [9, 8, 7, 6, 5], State(len(first)))
    assert t.reused_positions == 0 and t.hit_requests == 0 and t.restored_positions == 0
    # a state that holds exactly the matched prefix rewinds to it: the match counts
    session.token_ids = list(first)
    t.prepare(session, cache, SYSTEM + [9, 8, 7, 6, 5], State(len(SYSTEM)))
    assert t.reused_positions == len(SYSTEM) and t.hit_requests == 1


def test_the_restored_positions_are_clipped_to_the_reused_ones():
    t, cache, session = tier(), FakeCache(), KVSession(1 << 20, 'test')
    serve(t, cache, session, SYSTEM + [1, 2, 3, 4, 5])
    serve(t, cache, session, list(range(900, 900 + 3 * TPP + 1)))        # the system prompt is parked
    t.prepare(session, cache, SYSTEM + [9, 8, 7, 6, 5], State(1))        # restored from the host, but the state cannot follow
    assert t.restored_pages == len(SYSTEM) // TPP
    assert t.reused_positions == 0 and t.restored_positions == 0


def test_the_status_without_host_pages_still_carries_the_prefix_counters():
    t = tier()
    assert t.host is None                                                # nothing parked yet: the no-host branch
    t.note_request(10, 4, 2)
    s = t.status()
    assert s["pages"] == 0 and s["requests"] == 1 and s["reused_positions"] == 4 and s["restored_positions"] == 2
    assert s["reuse_rate"] == 0.4


def test_the_daemon_status_returns_the_tier_s_prefix_counters_as_kv_prefix():
    from neurobrix.serving.engine import InferenceEngine
    t = tier()
    t.note_request(10, 4, 0)
    e = InferenceEngine.__new__(InferenceEngine)
    e.model_name, e.mode, e.hardware_id, e._family, e._is_loaded = "fake", "triton", "hw", "llm", False
    e.max_context, e._warm_serving, e._plan, e._device, e._session = 0, False, None, None, None
    e._executor = SimpleNamespace(kv_tier=t)
    e.one_name = lambda: "fake"
    assert e.get_status()["kv_prefix"]["requests"] == 1
    e._executor = SimpleNamespace(kv_tier=None)                          # tier off: nothing counted, nothing reported
    assert "kv_prefix" not in e.get_status()


@pytest.mark.parametrize("flow", ["triton/flow/autoregressive.py", "pytorch/core/flow/autoregressive.py"])
def test_each_flow_hands_its_recurrent_state_to_prepare(flow):
    """Both flows call `kv_tier.prepare(kv_session, cache, prompt_ids, session.recurrent_state)`: without the state the
    count would credit a hybrid model with a prefix its state cannot rewind to."""
    import ast
    from pathlib import Path
    import neurobrix
    tree = ast.parse((Path(neurobrix.__file__).parent / flow).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "prepare" and ast.unparse(n.func.value) == "self.ctx.kv_tier"]
    assert len(calls) == 1
    assert [ast.unparse(a) for a in calls[0].args][3:] == ["session.recurrent_state"]


def test_batched_stateless_requests_share_parked_prefixes_across_private_caches():
    """G02: under --max-concurrent > 1, batched requests own no KVSession and run on separate paged caches.
    Request 1 prefills and parks its prompt pages; concurrent Request 2 restores the shared prefix byte for byte
    through KVTier.restore_into and updates the prefix-reuse counters."""
    t = tier()
    cache1, cache2 = FakeCache(), FakeCache()
    r1 = SYSTEM + [11, 12, 13, 14, 15]
    r2 = SYSTEM + [21, 22, 23, 24, 25]

    assert t.restore_into(cache1, r1) == 0
    cache1.prefill(r1, 0)
    parked = t.park(r1, cache1)
    assert parked == len(r1) // TPP

    start2 = t.restore_into(cache2, r2)
    assert start2 == len(SYSTEM)
    want = np.stack([page_bytes(SYSTEM[i * TPP:(i + 1) * TPP]) for i in range(len(SYSTEM) // TPP)])
    assert np.array_equal(cache2.store[:len(SYSTEM) // TPP], want)
    assert cache2.tier_length() == len(SYSTEM)
    st = t.prefix_status()
    assert st["requests"] == 2 and st["hit_requests"] == 1
    assert st["reused_positions"] == len(SYSTEM) and st["restored_positions"] == len(SYSTEM)


def test_batched_restore_into_skips_copy_when_recurrent_state_cannot_rewind():
    """A hybrid model whose recurrent state cannot rewind gets 0 reused and triggers no host restore copy."""
    t = tier()
    cache1, cache2 = FakeCache(), FakeCache()
    r1 = SYSTEM + [1, 2, 3, 4, 5]
    r2 = SYSTEM + [6, 7, 8, 9, 10]
    cache1.prefill(r1, 0)
    t.park(r1, cache1)
    non_rewindable = SimpleNamespace(seq_len=0)
    before_restored = t.restored_pages
    assert t.restore_into(cache2, r2, recurrent_state=non_rewindable) == 0
    assert t.restored_pages == before_restored
    assert cache2.tier_length() == 0
    st = t.prefix_status()
    assert st["reused_positions"] == 0
    assert st["requests"] == 1
    assert st["hit_requests"] == 0
    assert st["prompt_positions"] == len(r2)


def test_fresh_pytorch_paged_kv_cache_restores_parked_prefix_before_first_prefill():
    """Regression (t3337g02): a fresh PyTorch PagedKVCache (pool=None, k_pools={}) created for a concurrent batched
    request must allocate its pool and per-layer pools inside tier_resume so restore_into copies the parked prefix
    without KeyError/AttributeError."""
    import torch
    from neurobrix.pytorch import kv_host_tier as pt_backend
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=64, dtype="float32")
    t = KVTier(4, False, "test", 64, backend=pt_backend)
    c1 = PagedKVCache(cfg, page_tokens=4, async_release=False)
    c1.default_device = torch.device("cpu")
    k0 = torch.arange(1 * 2 * 8 * 4, dtype=torch.float32).reshape(1, 2, 8, 4)
    v0 = k0 + 100.0
    for layer in range(2):
        c1.update(layer, k0 + layer, v0 + layer)
    r1 = list(range(10, 19))
    assert t.park(r1[:8], c1) == 2

    # Fresh cache: pool is None, k_pools is empty
    c2 = PagedKVCache(cfg, page_tokens=4, async_release=False)
    c2.default_device = torch.device("cpu")
    assert c2.pool is None and not c2.k_pools
    assert t.restore_into(c2, r1) == 8
    assert c2.tier_length() == 8
    for layer in range(2):
        k_got, v_got = c2.get_cache(layer)
        assert torch.equal(k_got, k0 + layer) and torch.equal(v_got, v0 + layer)


def test_operation_run_failure_prints_real_exception_outside_except_block(capsys):
    from types import SimpleNamespace
    from neurobrix.serving.operation_run import OperationRun

    seams = SimpleNamespace(
        check_sticky_fault=lambda e: None,
        reload_after_refusal=lambda e: None,
    )
    run = object.__new__(OperationRun)
    run.seams = seams
    try:
        raise RuntimeError("boom_from_worker")
    except RuntimeError as caught:
        err_obj = caught
    # Call _failure OUTSIDE the except block (simulating worker handoff): must print the real traceback, not NoneType: None
    msg, code, fail = run._failure(err_obj)
    captured = capsys.readouterr()
    assert "boom_from_worker" in captured.err
    assert "NoneType: None" not in captured.err
    assert msg == "boom_from_worker"
    assert fail is err_obj


def test_triton_place_private_cache_uses_primary_device_and_leaves_cache_empty(monkeypatch):
    from types import SimpleNamespace
    import nbxtensor as nbx
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    seen_devices, seen_widths = [], []

    def _fake_zeros(shape, dtype=None, device=None):
        seen_devices.append(device)
        seen_widths.append(shape[-1])
        return SimpleNamespace(shape=shape, dtype=dtype, device=device)

    monkeypatch.setattr(nbx, "zeros", _fake_zeros)

    class _PrivateCacheStub:
        def __init__(self):
            self.num_layers = 2
            self.num_kv_heads = 4
            self.k_head_dim = 64
            self.v_head_dim = 64
            self.dtype = "float16"
            self.k_pools = [None, None]
            self.length = 0
            self.cleared = False

        def prefill(self, li, zk, zv, real=1):
            self.k_pools[li] = zk
            self.length += int(real)

        def clear(self):
            self.length = 0
            self.cleared = True

        def tier_length(self):
            return self.length

    def pool(width, device):
        return SimpleNamespace(shape=(1, 4, 8, width), device=device)

    # each layer's own key and value widths, neither the cache's: the pools are cut to the primary's
    primary = SimpleNamespace(k_pools=[pool(64, "mps:0"), pool(32, "hip:1")], v_pools=[pool(48, "mps:0"), pool(16, "hip:1")])
    priv = _PrivateCacheStub()
    handler = object.__new__(TritonAutoregressiveHandler)
    handler._private_kv = priv
    handler._primary_kv_cache = primary

    handler._place_private_cache_for_restore(priv, SimpleNamespace(device="cuda:0"))
    assert seen_devices == ["mps:0", "mps:0", "hip:1", "hip:1"]
    assert seen_widths == [64, 48, 32, 16]
    assert all(p is not None for p in priv.k_pools)
    assert priv.cleared is True
    assert priv.tier_length() == 0
    assert handler._primary_kv_cache is None


def test_real_nbxtensor_paged_kv_cache_clear_keeps_pools_and_frees_pages():
    """Library contract check: nbxtensor.memory.PagedKVCache.clear() frees pages while keeping pool buffers."""
    import nbxtensor
    from nbxtensor.memory import PagedKVCache

    cache = PagedKVCache(
        num_layers=2,
        num_kv_heads=2,
        k_head_dim=8,
        v_head_dim=8,
        max_cache_len=32,
        dtype=nbxtensor.DType.float16,
        page_tokens=16,
        async_release=False,
    )
    sentinel_k = [object(), object()]
    sentinel_v = [object(), object()]
    cache.k_pools = list(sentinel_k)
    cache.v_pools = list(sentinel_v)
    freed = []

    class _TableSpy:
        def free(self):
            freed.append(True)

    cache.tables = [_TableSpy(), _TableSpy()]
    cache.length = 1
    cache.spilled = 1
    cache.clear()
    assert cache.length == 0
    assert cache.spilled == 0
    assert cache.k_pools == sentinel_k
    assert cache.v_pools == sentinel_v
    assert len(freed) == 2


def test_triton_handler_init_sets_primary_kv_cache_none():
    from types import SimpleNamespace
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    h = TritonAutoregressiveHandler(SimpleNamespace(), None, None, None)
    assert h._primary_kv_cache is None
    assert h._private_kv is None


def test_triton_execute_steps_restore_branch_uses_real_triton_lm_session(monkeypatch):
    """Drive TritonAutoregressiveHandler.execute_steps through the real TritonLMSession up to KVTier.restore_into."""
    from types import SimpleNamespace
    import nbxtensor as nbx
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    from neurobrix.triton.session import TritonLMSession

    class _SentinelStop(Exception):
        pass

    seen = {}

    class _PrivCache:
        paged = True
        spilled = False
        page_tokens = 4
        num_layers = 1
        num_kv_heads = 2
        k_head_dim = 4
        v_head_dim = 4
        dtype = "float16"

        def __init__(self):
            self.k_pools = [None]
            self.length = 0

        def prefill(self, li, zk, zv, real=1):
            self.k_pools[li] = zk
            self.length += int(real)

        def clear(self):
            self.length = 0

        def tier_length(self):
            return self.length

        def tier_resume(self, *a, **kw):
            return 0

    class _KVTierSpy:
        def has_match(self, *a, **kw):
            return True

        def note_request(self, *a):
            pass

        def restore_into(self, cache, prompt_ids, recurrent_state):
            seen["restored_cache"] = cache
            seen["restored_prompt_ids"] = list(prompt_ids)
            raise _SentinelStop()

    monkeypatch.setattr(nbx, "zeros", lambda shape, dtype=None, device=None: SimpleNamespace(shape=shape, device=device))

    exec_obj = SimpleNamespace(device="cuda:0", cleanup=lambda: None)
    priv_cache = _PrivCache()
    real_session = TritonLMSession(
        executor=exec_obj,
        kv_wrapper=SimpleNamespace(cache=priv_cache, reset=priv_cache.clear),
        hidden_dim=8,
        graph_inputs=["input_ids"],
        uses_embeds=False,
    )

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            topology=PACKAGE.topology,
            defaults={},
        ),
        kv_session=None,
        kv_tier=_KVTierSpy(),
        plan=SimpleNamespace(kv_cache_plan=None),
        primary_device="cuda:0",
        variable_resolver=SimpleNamespace(resolved={}),
        constraint=None,
        modules={},
    )
    handler = TritonAutoregressiveHandler(ctx, None, None, None)

    def _fake_create_session():
        handler._private_kv = priv_cache
        handler._primary_kv_cache = None
        return real_session

    class _FakeGen:
        constraint = None
        def set_generation_params(self, **kw): pass
        def set_prompt_ids(self, ids): pass

    monkeypatch.setattr(handler, "_create_session", _fake_create_session)
    monkeypatch.setattr(handler, "_create_strategy", lambda g, s: SimpleNamespace(create_generator=lambda d, v, t: _FakeGen()))
    monkeypatch.setattr(handler, "_tokenize", lambda g, d: SimpleNamespace(shape=(1, 3)))
    monkeypatch.setattr(handler, "_read_ids_to_list", lambda ids: [11, 22, 33])
    monkeypatch.setattr(handler, "_refuse_oversized_reservation", lambda n: None)
    monkeypatch.setattr("neurobrix.triton.flow.autoregressive.claim_the_executor", lambda *a, **kw: None)

    gen = handler.execute_steps()
    with pytest.raises(_SentinelStop):
        next(gen)
    assert seen["restored_cache"] is priv_cache
    assert seen["restored_prompt_ids"] == [11, 22, 33]
    assert priv_cache.k_pools[0] is not None
    assert priv_cache.k_pools[0].device == "cuda:0"
    assert priv_cache.tier_length() == 0


def test_released_kept_pytorch_cache_placed_restores_parked_prefix_and_unplaced_refuses():
    """Kills M6: a released kept PyTorch cache placed via cache.place() restores a parked prefix; unplaced refuses."""
    import torch
    from neurobrix.core.state.kv_tier import KVTier
    from neurobrix.pytorch import kv_host_tier as pt_backend
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=16, dtype="float32")
    tier = KVTier(4, False, "test", 64, backend=pt_backend)
    src = PagedKVCache(cfg, page_tokens=4, async_release=False)
    src.place(torch.device("cpu"))
    k0 = torch.arange(1 * 2 * 8 * 4, dtype=torch.float32).reshape(1, 2, 8, 4)
    v0 = k0 + 50.0
    for layer in range(2):
        src.update(layer, k0 + layer, v0 + layer)
    r1 = list(range(100, 109))
    assert tier.park(r1[:8], src) == 2

    kept = PagedKVCache(cfg, page_tokens=4, async_release=False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        tier.restore_into(kept, r1)
    kept.place(torch.device("cpu"), {0: torch.device("cpu")})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        tier.restore_into(kept, r1)
    kept.place(torch.device("cpu"))
    assert tier.restore_into(kept, r1) == 8
    assert kept.tier_length() == 8


def test_triton_batch2_skips_restore_and_park_and_resets_primary_kv_cache():
    """Kills M7 and M2b: batch_size > 1 never calls restore_into/park; _primary_kv_cache resets on new request."""
    from types import SimpleNamespace
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    from neurobrix.triton.session import TritonLMSession

    calls = []

    class _TierSpy:
        def restore_into(self, *a, **kw):
            calls.append("restore")
            return 4

        def park(self, *a, **kw):
            calls.append("park")
            return 1

    priv = SimpleNamespace(paged=True, tier_resume=lambda *a: 0, tier_offload=lambda *a: None)
    sess = TritonLMSession(
        executor=SimpleNamespace(device="cuda:0"),
        kv_wrapper=SimpleNamespace(cache=priv),
        hidden_dim=8,
        graph_inputs=["input_ids"],
        uses_embeds=False,
    )
    ctx = SimpleNamespace(kv_tier=_TierSpy(), kv_session=None)
    h = TritonAutoregressiveHandler(ctx, None, None, None)
    assert h._restore_prefix(None, sess, [1, 2, 3, 4], batch_size=2) == 0
    h._park_prefix_after_prefill(None, sess, [1, 2, 3, 4], batch_size=2)
    assert calls == []

    h._primary_kv_cache = SimpleNamespace(k_pools=[])
    h.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=PACKAGE.topology, defaults={}),
        kv_session=None,
        kv_tier=None,
        plan=SimpleNamespace(kv_cache_plan=None),
        primary_device="cuda:0",
        variable_resolver=SimpleNamespace(resolved={}),
        constraint=None,
        modules={},
    )

    class _StopAfterReset(Exception):
        pass

    h._tokenize = lambda gen_info, device: SimpleNamespace(shape=(1, 3))
    h._read_ids_to_list = lambda ids: [1, 2, 3]
    h._create_session = lambda: (_ for _ in ()).throw(_StopAfterReset())
    with pytest.raises(_StopAfterReset):
        next(h.execute_steps())
    assert h._primary_kv_cache is None


def test_pytorch_execute_steps_passes_restore_into_start_to_request_steps(monkeypatch):
    """Kills M5: PyTorch AutoregressiveHandler.execute_steps passes restore_into start to _request_steps."""
    import torch
    from types import SimpleNamespace
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler

    seen = {}

    class _TierSpy:
        def restore_into(self, cache, prompt_ids, recurrent_state):
            seen["restored"] = (cache, list(prompt_ids))
            return 8

    kv_cache = SimpleNamespace(paged=True, default_device=torch.device("cpu"), tier_resume=lambda *a: 0, placement_known=lambda split=False: not split)
    sess = SimpleNamespace(kv_wrapper=SimpleNamespace(cache=kv_cache), recurrent_state=None, cleanup=lambda keep_cache=False: None)
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            topology=PACKAGE.topology,
            defaults={},
        ),
        kv_session=None,
        kv_tier=_TierSpy(),
        plan=SimpleNamespace(kv_cache_plan=None),
        primary_device="cpu",
        variable_resolver=SimpleNamespace(resolved={}),
        constraint=None,
        modules={},
    )
    h = AutoregressiveHandler(ctx, None, None, None)

    class _Stop(Exception):
        pass

    def _fake_req_steps(session, strategy, generator, input_ids, batch_size, start, chunk, dev_sync, mem_note):
        seen["start"] = start
        raise _Stop()
        yield  # pragma: no cover

    class _FakeGen:
        constraint = None
        def set_generation_params(self, **kw): pass
        def set_prompt_ids(self, ids): pass

    monkeypatch.setattr(h, "_create_session", lambda: sess)
    monkeypatch.setattr(h, "_create_strategy", lambda _g, _s: SimpleNamespace(create_generator=lambda d, v, t: _FakeGen()))
    monkeypatch.setattr(h, "_tokenize", lambda _g, _d: torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80, 90]], dtype=torch.long))
    monkeypatch.setattr(h, "_request_steps", _fake_req_steps)
    monkeypatch.setattr("neurobrix.pytorch.core.flow.autoregressive.claim_the_executor", lambda *a, **kw: None)

    with pytest.raises(_Stop):
        next(h.execute_steps())
    assert seen["start"] == 8
    assert seen["restored"][0] is kv_cache


def test_pytorch_place_kv_cache_reads_kept_two_device_map_and_sets_default_device():
    """Kills M6 & M8: _place_kv_cache reads kept cache's public get_layer_devices() and calls cache.place()."""
    import torch
    from types import SimpleNamespace
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.pytorch.core.runtime.executor import KV_MEMO
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    cfg = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=16, dtype="float32")
    two_dev_map = {0: torch.device("cpu"), 1: torch.device("meta")}
    kept_cache = SimpleNamespace(get_layer_devices=lambda: two_dev_map)
    executor = SimpleNamespace()
    executor.__dict__[KV_MEMO] = {("k",): SimpleNamespace(cache=kept_cache)}

    fresh_cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    fresh_wrapper = SimpleNamespace(cache=fresh_cache)
    h = object.__new__(AutoregressiveHandler)
    h._place_kv_cache(executor, fresh_wrapper, "cpu")
    assert fresh_cache.default_device == torch.device("cpu")
    assert fresh_cache._layer_devices == two_dev_map


def test_pytorch_finalize_skips_stateless_park_for_batch2_and_session():
    """Kills M10: _finalize_execute skips stateless park when batch_size > 1 or kv_session is set."""
    import torch
    from types import SimpleNamespace
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler

    for is_session, batch, gen_type in [(False, 2, "autoregressive_text"), (True, 1, "autoregressive_text"), (False, 1, "autoregressive_image")]:
        parked = []
        kv_cache = SimpleNamespace(paged=True, tier_offload=lambda *a: None, placement_known=lambda split=False: not split)
        sess = SimpleNamespace(
            kv_wrapper=SimpleNamespace(cache=kv_cache, get_cache_len=lambda: 5),
            prefilled_rows=4,
            padded_rows=0,
            cleanup=lambda **kw: None,
        )
        kv_sess = SimpleNamespace(record=lambda *a: None) if is_session else None
        ctx = SimpleNamespace(
            pkg=SimpleNamespace(defaults={}, topology={}, manifest={}),
            persistent_mode=True,
            kv_tier=SimpleNamespace(park=lambda *a: parked.append(a)),
            executors={},
            variable_resolver=SimpleNamespace(resolved={}),
        )
        h = AutoregressiveHandler(ctx, None, None, None)
        h._unload_non_lm_weights = lambda _g: None
        h._resolved_with_the_prefilled_ids = lambda _ids: {}
        gen = SimpleNamespace(get_generated_tokens=lambda: [99])
        strat = SimpleNamespace(process_output=lambda *a, **kw: None)
        h._finalize_execute({"type": gen_type}, sess, strat, gen, torch.ones((batch, 4), dtype=torch.long), [1, 2, 3, 4], kv_sess, 0)
        assert parked == [], f"expected no stateless park for session={is_session} batch={batch}"


def test_split_cache_without_primary_layer_map_skips_restore_with_log_on_both_branches(caplog):
    """3337-6: on a split model with no primary/kept pools, both branches skip restore (start=0) with 1 log line."""
    import logging
    import torch
    from types import SimpleNamespace
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    from neurobrix.triton.session import TritonLMSession

    # Triton split without primary pools
    called = []
    priv = SimpleNamespace(paged=True, spilled=False, page_tokens=4, num_layers=2, k_pools=[None, None], tier_resume=lambda *a: 0)
    sess = TritonLMSession(
        executor=SimpleNamespace(device="cuda:0"),
        kv_wrapper=SimpleNamespace(cache=priv),
        hidden_dim=8,
        graph_inputs=["input_ids"],
        uses_embeds=False,
    )
    th = TritonAutoregressiveHandler(
        SimpleNamespace(
            kv_tier=SimpleNamespace(restore_into=lambda *a: called.append("triton") or 8, has_match=lambda *a, **kw: True, note_request=lambda *a: None),
            kv_session=None,
            primary_device="cuda:0", pkg=PACKAGE,
            plan=SimpleNamespace(components={"model": SimpleNamespace(device="cuda:0", devices=["cuda:0", "cuda:1"])}),
        ),
        None, None, None,
    )
    th._private_kv = priv
    th._primary_kv_cache = None
    with caplog.at_level(logging.INFO):
        assert th._restore_prefix(None, sess, [1, 2, 3, 4], batch_size=1) == 0
    assert called == []
    assert "prefix reuse off: no layer map on a split cache" in caplog.text

    # PyTorch split without kept pools (and partial layer map)
    caplog.clear()
    cfg = KVCacheConfig(num_layers=2, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=16, dtype="float32")
    pt_cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    pt_cache.place(torch.device("cpu"), None)
    ph = AutoregressiveHandler(SimpleNamespace(
        primary_device="cuda:0", pkg=PACKAGE,
        plan=SimpleNamespace(components={"model": SimpleNamespace(device="cuda:0", devices=["cuda:0", "cuda:1"])}),
    ), None, None, None)
    with caplog.at_level(logging.INFO):
        assert ph._can_restore_prefix(pt_cache) is False
    assert "prefix reuse off: no layer map on a split cache" in caplog.text

def test_split_plan_allocation_skips_prefix_reuse_on_both_twins(caplog):
    """3337-6 (M11a/M11b/M12): real split allocation shaped as ExecutorFactory receives it (fgp:cuda:0,cuda:1)
    with no complete layer map skips restore cleanly with one named log line on both PyTorch and Triton."""
    import logging
    from types import SimpleNamespace
    from neurobrix.core.state.kv_tier import is_split_lm_plan
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    import torch
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    split_plan = SimpleNamespace(components={"model": SimpleNamespace(device="cuda:0", devices=["cuda:0", "cuda:1"])})
    single_plan = SimpleNamespace(components={"model": SimpleNamespace(device="cuda:0", devices=["cuda:0"])})
    assert is_split_lm_plan(split_plan, "model") is True
    assert is_split_lm_plan(single_plan, "model") is False

    # PyTorch: fresh cache with default_device=cpu, no layer map, split plan -> skipped!
    cfg = KVCacheConfig(num_layers=4, num_kv_heads=2, k_head_dim=8, v_head_dim=8, max_cache_len=64, dtype="float32")
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    cache.place(torch.device("cpu"), None)
    assert cache.placement_known(split=False) is True
    assert cache.placement_known(split=True) is False
    # Partial layer map (only 2 of 4 layers) -> placement_known is False even without split (kills M11a!)
    cache.place(torch.device("cpu"), {0: torch.device("cpu"), 1: torch.device("cpu")})
    assert cache.placement_known(split=False) is False
    assert cache.placement_known(split=True) is False
    # Complete layer map -> True even on split plan
    cache.place(torch.device("cpu"), {i: torch.device("cpu") for i in range(4)})
    assert cache.placement_known(split=True) is True

    # Handler _can_restore_prefix with real split plan and no layer map -> returns False + named log line
    cache_empty = PagedKVCache(cfg, page_tokens=4, async_release=False)
    cache_empty.place(torch.device("cpu"), None)
    pt_h = object.__new__(AutoregressiveHandler)
    pt_h.ctx = SimpleNamespace(plan=split_plan, pkg=PACKAGE, executors={"model": SimpleNamespace()})
    with caplog.at_level(logging.INFO):
        assert pt_h._can_restore_prefix(cache_empty) is False
    assert any("prefix reuse off: no layer map on a split cache" in r.message for r in caplog.records)

    # Triton: _place_private_cache_for_restore with real split plan and no/partial primary pools -> returns False + named log line
    caplog.clear()
    tr_h = object.__new__(TritonAutoregressiveHandler)
    tr_h.ctx = SimpleNamespace(plan=split_plan, pkg=PACKAGE, executors={"model": SimpleNamespace()})
    tr_cache = SimpleNamespace(k_pools=[None, None, None, None], num_layers=4)
    tr_h._private_kv = tr_cache
    tr_h._primary_kv_cache = SimpleNamespace(k_pools=[SimpleNamespace(device="cuda:0"), None])  # partial map
    with caplog.at_level(logging.INFO):
        assert tr_h._place_private_cache_for_restore(tr_cache, SimpleNamespace(device="cuda:0")) is False
    assert any("prefix reuse off: no layer map on a split cache" in r.message for r in caplog.records)


def test_autoregressive_image_skips_restore_and_park_on_both_twins():
    import numpy as np
    import torch
    """3337-11 (kills G1, G2, G3): batch-1 autoregressive_image requests never restore_into or park on either twin."""
    from types import SimpleNamespace
    from neurobrix.core.state.kv_tier import stateless_text_prefix_allowed
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    assert stateless_text_prefix_allowed("autoregressive_text", 1) is True
    assert stateless_text_prefix_allowed("autoregressive_text", 2) is False
    assert stateless_text_prefix_allowed("autoregressive_image", 1) is False

    calls = []
    fake_tier = SimpleNamespace(
        restore_into=lambda *a, **kw: calls.append("restore") or 16,
        park=lambda *a, **kw: calls.append("park") or 1,
    )
    fake_cache = SimpleNamespace(paged=True, placement_known=lambda **kw: True)
    fake_session = SimpleNamespace(
        kv_wrapper=SimpleNamespace(cache=fake_cache, get_cache_len=lambda: 32),
        recurrent_state=None,
        executor=SimpleNamespace(device="cuda:0"),
        cleanup=lambda keep_cache=False: None,
        get_cache_len=lambda: 32,
        prefilled_rows=0,
        padded_rows=0,
    )

    # Triton: _restore_prefix + _park_prefix_after_prefill + _finalize_execute all skip autoregressive_image (kills G3!)
    tr_h = object.__new__(TritonAutoregressiveHandler)
    tr_h.ctx = SimpleNamespace(kv_tier=fake_tier, persistent_mode=True, plan=None, executors={})
    tr_h._unload_non_lm_weights = lambda *a, **kw: None
    tr_h._decode_audio_tokens = lambda *a, **kw: None
    tr_h._resolved_with_the_prefilled_ids = lambda ids: {}
    assert tr_h._restore_prefix(None, fake_session, [1, 2, 3], 1, "autoregressive_image") == 0
    tr_h._park_prefix_after_prefill(None, fake_session, [1, 2, 3], 1, "autoregressive_image")
    tr_h._finalize_execute(
        {"type": "autoregressive_image"},
        fake_session,
        SimpleNamespace(process_output=lambda *a, **kw: None),
        SimpleNamespace(get_generated_tokens=lambda: [4, 5], max_tokens=10),
        np.array([[1, 2, 3]]),
        [1, 2, 3],
        None,
        0,
    )
    assert calls == []

    # PyTorch: execute_steps restore (kills G1!) AND _finalize_execute park (kills G2!) skip autoregressive_image
    pt_h = object.__new__(AutoregressiveHandler)
    pt_h.ctx = SimpleNamespace(
        kv_tier=fake_tier, persistent_mode=True, plan=None, executors={},
        kv_session=None, primary_device="cpu", constraint=None, modules={},
        pkg=SimpleNamespace(topology={"flow": {"type": "autoregressive_image", "generation": {"type": "autoregressive_image"}}}, defaults={}),
        variable_resolver=SimpleNamespace(get=lambda k, default=None: default, resolved={}),
    )
    pt_h._decode_audio_tokens = lambda *a, **kw: None
    pt_h._unload_non_lm_weights = lambda *a, **kw: None
    pt_h._resolved_with_the_prefilled_ids = lambda ids: {}
    class _FG:
        constraint = None
        def set_generation_params(self, **kw): pass
        def set_prompt_ids(self, ids): pass
        def get_generated_tokens(self): return torch.tensor([[4, 5]])
    pt_h._create_session = lambda: fake_session
    pt_h._create_strategy = lambda _g, _s: SimpleNamespace(create_generator=lambda d, v, t: _FG(), process_output=lambda *a, **kw: None)
    pt_h._tokenize = lambda _g, _d: torch.tensor([[1, 2, 3]], dtype=torch.long)
    seen_starts = []
    def _fake_steps(sess, strat, gen, ids, bs, start, chunk, sync, note):
        seen_starts.append(start)
        if False:
            yield
    pt_h._request_steps = _fake_steps
    from neurobrix.core.runtime.steps import drain
    import sys
    _ar_mod = sys.modules[AutoregressiveHandler.__module__]
    _orig_claim = _ar_mod.claim_the_executor
    _ar_mod.claim_the_executor = lambda *a, **kw: None
    try:
        drain(pt_h.execute_steps())
    finally:
        _ar_mod.claim_the_executor = _orig_claim
    assert seen_starts == [0]
    assert calls == []


def test_prefill_sequence_graph_does_not_evict_larger_chunk_for_short_suffix():
    import torch
    """3337-3: a short prefix-hit suffix (e.g. 39 rows) must not evict a captured larger prefill chunk (e.g. 512)."""
    from types import SimpleNamespace
    from neurobrix.pytorch.core.runtime.graph.sequence_graph import PREFILL, SequenceGraph, _Step

    seq = SimpleNamespace(
        device=torch.device("cpu"),
        dag={"component_name": "model"},
        eager_reason=lambda *a, **kw: "",
        binding_key=tuple,
        ops=[],
        intercepted=lambda op: False,
        protected_slots=frozenset,
        dispatch=lambda: None,
    )
    sg = SequenceGraph(seq, PREFILL, backend_of=lambda dev: (SimpleNamespace(), ""))
    sg._steps[("big",)] = _Step(512, None)
    # Short 39-token prefill with a 612-len mask input in slot 1: must read 39 (not 612), keep 512, and log once
    arena_short = SimpleNamespace(
        num_weights=0, num_inputs=2,
        memory=[torch.empty((1, 39), dtype=torch.long), torch.empty((1, 612), dtype=torch.float32)],
    )
    assert sg.step(arena_short, rows=1, served=True) is False
    assert sg.step(arena_short, rows=1, served=True) is False
    assert ("big",) in sg._steps
    assert sg.captures == 0
    assert any("shorter prefill (39 rows) runs eagerly while a larger one (512 rows) is kept" in m for m in sg._said)
    # Larger 600-token prefill with rows=1 (production dispatch): warms up then captures, replacing 512 (kills SG2!)
    sg._backend = SimpleNamespace(new_pool=lambda: None)
    arena_big = SimpleNamespace(num_weights=0, num_inputs=1, memory=[torch.empty((1, 600), dtype=torch.long)])
    assert sg.step(arena_big, rows=1, served=True) is False   # warmup
    assert sg.step(arena_big, rows=1, served=True) is True    # capture replaces 512
    assert ("big",) not in sg._steps
    assert sg.captures == 1
    assert next(iter(sg._steps.values())).rows == 600
