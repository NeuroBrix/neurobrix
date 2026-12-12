"""CPU unit tests for ChunkedPrefillPlanner, KVTier L2/L3 spill-restore, and GraphLMSession chunked prefill."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from neurobrix.core.state.chunked_prefill import ChunkedPrefillPlanner, PrefillDecodeRequest
from neurobrix.core.state.kv_tier import KVTier
from neurobrix.pytorch import kv_host_tier
from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache


def test_chunked_prefill_planner_splits_prompts_and_respects_budget():
    planner = ChunkedPrefillPlanner(max_num_batched_tokens=6)
    r1 = PrefillDecodeRequest("r1", total_prompt_tokens=10)
    r2 = PrefillDecodeRequest("r2", total_prompt_tokens=3, prefilled_tokens=3, pending_decode_tokens=1)
    step = planner.schedule_step([r1, r2])
    assert [s.request_id for s in step.slices if s.kind == "decode"] == ["r2"]
    pf = [s for s in step.slices if s.kind == "prefill"]
    assert pf and pf[0].request_id == "r1" and pf[0].num_tokens == 5


def test_kv_tier_l2_cap_and_l3_spill_restore_and_close(tmp_path):
    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=2, k_head_dim=8, v_head_dim=8,
        max_cache_len=32, dtype="float16", initial_cache_len=16, page_tokens=4, kv_quant="int8",
    )
    cache = PagedKVCache(cfg, page_tokens=4, async_release=False)
    for layer in range(2):
        cache.update(layer, torch.randn(1, 2, 5, 8, dtype=torch.float16), torch.randn(1, 2, 5, 8, dtype=torch.float16))

    layers, kb, vb = cache.tier_layout()
    one_page_mb = (layers * (kb + vb)) / (1024 * 1024)
    l3_dir = tmp_path / "l3"
    l3_store = kv_host_tier.L3PageStore(str(l3_dir))
    # Budget holds strictly 1 host page -> second conversation evicts first to L3!
    tier = KVTier(budget_mb=one_page_mb * 1.1, pinned=False, source="test", slice_positions=4,
                  backend=kv_host_tier, l3_store=l3_store)

    # Conversation A parks page [1,2,3,4] into L2
    sess_a = SimpleNamespace(token_ids=[1, 2, 3, 4, 5])
    assert tier.park(sess_a.token_ids, cache) == 1
    assert tier.l3_spilled_pages == 0

    # Conversation B fills cache and parks [101,102,103,104] -> evicts A to L3
    cache.clear()
    for layer in range(2):
        cache.update(layer, torch.randn(1, 2, 5, 8, dtype=torch.float16), torch.randn(1, 2, 5, 8, dtype=torch.float16))
    sess_b = SimpleNamespace(token_ids=[101, 102, 103, 104, 105])
    assert tier.park(sess_b.token_ids, cache) == 1
    assert tier.l3_spilled_pages == 1
    assert list(l3_dir.glob("*.kvpage"))

    # Conversation A returns -> L3 restores [1,2,3,4] back into L2 & GPU!
    restored = tier.prepare(SimpleNamespace(token_ids=list(sess_b.token_ids)), cache, [1, 2, 3, 4, 9])
    assert restored == 4
    assert tier.l3_restored_pages >= 1
    assert tier.status()["l3_restored"] >= 1

    tier.close()
    assert not list(l3_dir.glob("*.kvpage"))


def test_graph_lm_session_prefill_enters_chunks_when_start_zero():
    sess = GraphLMSession.__new__(GraphLMSession)
    sess.executor = SimpleNamespace(chunked_prefill_tokens=8)
    sess.kv_wrapper = SimpleNamespace(cache=SimpleNamespace(page_tokens=4, host_spill=None, card_pages=0))
    called = []
    sess._prefill_chunks = lambda ids, bs, start, chunk: called.append((ids, bs, start, chunk)) or torch.zeros(1, 1, 8)
    out = sess.prefill(torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18]]), batch_size=1, start=0, chunk=None)
    assert out.shape == (1, 1, 8)
    assert called == [([10, 11, 12, 13, 14, 15, 16, 17, 18], 1, 0, 8)]


def test_flow_context_propagates_chunked_prefill_tokens_to_graph_lm_session():
    from neurobrix.core.flow.base import FlowContext
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler

    h = AutoregressiveHandler.__new__(AutoregressiveHandler)
    h.ctx = FlowContext(
        pkg=SimpleNamespace(), plan=SimpleNamespace(), variable_resolver=SimpleNamespace(),
        executors={}, modules={}, strategy=SimpleNamespace(),
        connections_index={}, loop_id="l", nbx_path_str=".", chunked_prefill_tokens=8,
    )
    sess = h._finalize_session(
        SimpleNamespace(_dag={}), {}, None,
        SimpleNamespace(cache=SimpleNamespace(page_tokens=4, host_spill=None, card_pages=0)),
        8, ["input_ids"], False, False, 2, {}, lambda *_a: None, None,
    )
    called = []
    sess._prefill_chunks = lambda ids, bs, start, chunk: called.append((ids, bs, start, chunk)) or torch.zeros(1, 1, 8)
    out = sess.prefill(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]]), batch_size=1, start=0, chunk=None)
    assert out.shape == (1, 1, 8)
    assert called == [([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 0, 8)]
