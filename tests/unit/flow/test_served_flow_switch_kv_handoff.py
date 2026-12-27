"""Warm-serve KV handoff, op_uid > op_type hot-swap priority, owner-scoped drops,
KV_TAKEN/hold() safety, layer_streaming/ChunkedPiece drop propagation, and recompilation
counting across both PyTorch and Triton branches (#4037)."""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest


def _two_sdpa_dag() -> Dict[str, Any]:
    """Minimal DAG with two SDPA ops (to test op_uid vs op_type priority)."""
    return {
        "input_tensor_ids": ["q", "k", "v"],
        "output_tensor_ids": ["o2"],
        "execution_order": ["aten.scaled_dot_product_attention::0", "aten.scaled_dot_product_attention::1"],
        "tensors": {
            "q": {"shape": [1, 2, 4, 4], "dtype": "float32", "is_input": True, "input_name": "q"},
            "k": {"shape": [1, 2, 4, 4], "dtype": "float32", "is_input": True, "input_name": "k"},
            "v": {"shape": [1, 2, 4, 4], "dtype": "float32", "is_input": True, "input_name": "v"},
            "o1": {"shape": [1, 2, 4, 4], "dtype": "float32"},
            "o2": {"shape": [1, 2, 4, 4], "dtype": "float32", "is_output": True, "output_name": "out"},
        },
        "ops": {
            "aten.scaled_dot_product_attention::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["o1"],
                "attributes": {
                    "args": [
                        {"type": "tensor", "tensor_id": "q"},
                        {"type": "tensor", "tensor_id": "k"},
                        {"type": "tensor", "tensor_id": "v"},
                    ],
                    "kwargs": {"is_causal": False},
                },
            },
            "aten.scaled_dot_product_attention::1": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["o1", "k", "v"],
                "output_tensor_ids": ["o2"],
                "attributes": {
                    "args": [
                        {"type": "tensor", "tensor_id": "o1"},
                        {"type": "tensor", "tensor_id": "k"},
                        {"type": "tensor", "tensor_id": "v"},
                    ],
                    "kwargs": {"is_causal": False},
                },
            },
        },
    }


def _lm_switch_dag() -> Dict[str, Any]:
    """Toy LM DAG with:
    - inputs: input::x [1, 2, T, 4] (used as Q/K/V), input::position_ids [1, T]
    - a causal-mask aten::arange(0, 4) NOT in arange_uids (models Gemma-4's internal arange)
    - one self-attention aten::scaled_dot_product_attention::0
    - output: sum of attention output and arange-derived bias so any stray arange shift is visible."""
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "input_tensor_ids": ["input::x", "input::position_ids"],
        "output_tensor_ids": ["out"],
        "execution_order": [
            "aten.arange::mask",
            "aten.scaled_dot_product_attention::0",
            "aten.add::0",
        ],
        "tensors": {
            "input::x": {"shape": [1, 2, 8, 4], "symbolic_shape": {"dims": [1, 2, "seq_len", 4]}, "dtype": "float32", "is_input": True, "input_name": "x"},
            "input::position_ids": {"shape": [1, 8], "symbolic_shape": {"dims": [1, "seq_len"]}, "dtype": "int64", "is_input": True, "input_name": "position_ids"},
            "ar": {"shape": [4], "dtype": "float32", "producer_op_uid": "aten.arange::mask"},
            "attn_out": {"shape": [1, 2, 8, 4], "dtype": "float32", "producer_op_uid": "aten.scaled_dot_product_attention::0"},
            "out": {"shape": [1, 2, 8, 4], "dtype": "float32", "is_output": True, "output_name": "logits", "producer_op_uid": "aten.add::0"},
        },
        "ops": {
            "aten.arange::mask": {
                "op_type": "aten::arange",
                "input_tensor_ids": [],
                "output_tensor_ids": ["ar"],
                "attributes": {
                    "args": [
                        {"type": "scalar", "value": 4},
                    ],
                    "kwargs": {"dtype": {"type": "dtype", "value": "float32"}},
                },
            },
            "aten.scaled_dot_product_attention::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["input::x", "input::x", "input::x"],
                "output_tensor_ids": ["attn_out"],
                "attributes": {
                    "args": [
                        {"type": "tensor", "tensor_id": "input::x"},
                        {"type": "tensor", "tensor_id": "input::x"},
                        {"type": "tensor", "tensor_id": "input::x"},
                    ],
                    "kwargs": {"is_causal": {"type": "scalar", "value": True}},
                },
            },
            "aten.add::0": {
                "op_type": "aten::add",
                "input_tensor_ids": ["attn_out", "ar"],
                "output_tensor_ids": ["out"],
                "attributes": {
                    "args": [
                        {"type": "tensor", "tensor_id": "attn_out"},
                        {"type": "tensor", "tensor_id": "ar"},
                    ],
                    "kwargs": {"alpha": {"type": "scalar", "value": 1}},
                },
            },
        },
    }


def _setup_triton_cpu_env(monkeypatch):
    from neurobrix import branch_door
    from neurobrix.core.runtime import precision_contract as pc
    monkeypatch.setattr(branch_door, "chosen", lambda: "triton")
    from neurobrix.triton import deferred_drain
    from neurobrix.triton.core.runtime import graph_executor_triton as g

    monkeypatch.setattr(g._nbx_device, "select", lambda idx: None)
    monkeypatch.setattr(g._nbx_device, "select_for_launch", lambda idx: None)
    monkeypatch.setattr(g._nbx_memory, "release_store", lambda *a, **k: None)
    monkeypatch.setattr(pc, "resolve", lambda *a, **k: (True, frozenset(), frozenset()))
    from neurobrix.triton import sequence as _tseq
    monkeypatch.setattr(deferred_drain, "resolve_drain_policy", lambda _cliff=None: (1 << 30, 0, 0, 1000, 1000))
    monkeypatch.setattr(_tseq, "resolve_drain_policy", lambda _cliff=None: (1 << 30, 0, 0, 1000, 1000))


# ── 1. Priority op_uid > op_type at hot update ────────────────────────────────────────────────────────

def test_pytorch_update_op_interceptors_preserves_op_uid_priority():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    dag = _two_sdpa_dag()
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)

    calls: List[str] = []

    def uid_hook(q, k, v, *a, **kw):
        calls.append("uid_hook")
        return q

    def type_hook(q, k, v, *a, **kw):
        calls.append("type_hook")
        return q + 1.0

    seq.register_op_uid_interceptor("aten.scaled_dot_product_attention::0", uid_hook)
    seq.compile()

    # Hot-swap op_type interceptor AFTER compile: op::0 (held by op_uid) MUST stay uid_hook,
    # while sibling op::1 MUST switch to type_hook.
    seq.update_op_interceptors({"aten::scaled_dot_product_attention": type_hook})

    x = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
    seq.bind_inputs({"q": x, "k": x, "v": x})
    seq.run()
    out = seq.gather_outputs(["o2"])["o2"]
    assert calls == ["uid_hook", "type_hook"]
    torch.testing.assert_close(out, torch.ones_like(x))


def test_triton_register_op_interceptor_preserves_op_uid_priority(monkeypatch):
    _setup_triton_cpu_env(monkeypatch)
    from nbxtensor import Tensor
    from neurobrix.triton.sequence import TritonSequence

    dag = _two_sdpa_dag()
    seq = TritonSequence(dag, device_idx=0, stores_fp64=False)

    calls: List[str] = []

    def uid_hook(q, k, v, *a, **kw):
        calls.append("uid_hook")
        return q

    def type_hook(q, k, v, *a, **kw):
        calls.append("type_hook")
        return Tensor.from_numpy(q.numpy() + 1.0, device="cpu")

    seq.register_op_uid_interceptor("aten.scaled_dot_product_attention::0", uid_hook)
    seq.compile()

    # Hot-swap op_type interceptor AFTER compile: op::0 MUST stay uid_hook, op::1 switches to type_hook.
    seq.register_op_interceptor("aten::scaled_dot_product_attention", type_hook)

    x = Tensor.from_numpy(np.zeros((1, 2, 4, 4), dtype=np.float32), device="cpu")
    seq.bind_inputs({"q": x, "k": x, "v": x})
    seq.run()
    out = seq.gather_outputs(["o2"])["o2"]
    assert calls == ["uid_hook", "type_hook"]
    np.testing.assert_allclose(out.numpy(), np.ones((1, 2, 4, 4), dtype=np.float32))


# ── 2. Owner-scoped drop (ORCH 2) + KV_TAKEN cleared & hold() blocked (ORCH 3) ───────────────────────

def test_owner_scoped_drop_and_kv_taken_and_hold_blocking_pytorch():
    pytest.importorskip("torch")
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN, held, hold
    from neurobrix.pytorch.core.runtime.executor import (
        KV_MEMO,
        release_autoregressive_kv_on_executor,
    )

    class _FakeCache:
        def __init__(self):
            self.released = 0
            self.holder = None
        def release(self):
            self.released += 1
            return 1024

    class _FakeWrapper:
        def __init__(self):
            self.cache = _FakeCache()
        def sdpa(self, *a, **kw):
            return None
        def arange(self, *a, **kw):
            return None

    class _OtherOwner:
        def arange(self, *a, **kw):
            return None

    ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="compiled")
    w_ar = _FakeWrapper()
    other = _OtherOwner()

    # Register AR wrapper on SDPA, and a DIFFERENT owner on aten::arange
    ex.register_op_interceptors({
        "aten::scaled_dot_product_attention": w_ar.sdpa,
        "aten::arange": other.arange,
    })
    ex._kv_served_wrapper = w_ar
    ex.__dict__[KV_MEMO] = {("k",): w_ar}
    ex.__dict__[KV_TAKEN] = w_ar

    # Snapshot held interceptors BEFORE release (simulating an interleaved request_scope)
    stale_snapshot = held(ex)

    released = release_autoregressive_kv_on_executor(ex)
    assert released == 1024
    assert w_ar.cache.released == 1
    # ORCH (2): w_ar's SDPA dropped, but other's aten::arange MUST remain!
    assert "aten::scaled_dot_product_attention" not in ex._op_interceptors
    assert ex._op_interceptors.get("aten::arange") == other.arange
    # ORCH (3a): KV_TAKEN must no longer point to the released wrapper
    assert KV_TAKEN not in ex.__dict__

    # ORCH (3b): hold() with the stale snapshot MUST NOT re-install w_ar.sdpa,
    # while still allowing live interceptors (other.arange).
    ex._op_interceptors.clear()
    hold(ex, stale_snapshot)
    assert "aten::scaled_dot_product_attention" not in ex._op_interceptors
    assert ex._op_interceptors.get("aten::arange") == other.arange


def test_owner_scoped_drop_and_kv_taken_and_hold_blocking_triton(monkeypatch):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.core.runtime.held_interceptors import KV_TAKEN, held, hold
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.core.runtime.executor import (
        KV_MEMO,
        release_autoregressive_kv_on_executor,
    )

    dropped_uids: List[Any] = []
    monkeypatch.setattr(_replay, "drop_plans_by_contribution", lambda pred: dropped_uids.append(pred))

    class _FakeTritonCache:
        def __init__(self):
            self.uid = 777
            self.holder = None
            self.k_pools = []
            self.v_pools = []
            self.released = 0
        def release(self):
            self.released += 1
            return 0

    class _FakeTritonItc:
        def __init__(self, cache):
            self.cache = cache
        def intercept(self, *a, **kw):
            return None

    class _OtherOwner:
        def arange(self, *a, **kw):
            return None

    ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
    cache = _FakeTritonCache()
    itc = _FakeTritonItc(cache)
    other = _OtherOwner()

    ex.register_triton_interceptors({
        "aten::scaled_dot_product_attention": itc.intercept,
        "aten::arange": other.arange,
    })
    ex.__dict__[KV_MEMO] = {("k",): cache}
    ex.__dict__[KV_TAKEN] = cache

    stale_snapshot = held(ex)

    release_autoregressive_kv_on_executor(ex)
    assert cache.released == 1
    assert len(dropped_uids) == 1
    # ORCH (2): cache's SDPA dropped, other's aten::arange stays
    assert "aten::scaled_dot_product_attention" not in ex._pending_triton_interceptors
    assert ex._pending_triton_interceptors.get("aten::arange") == other.arange
    # ORCH (3a): KV_TAKEN cleared
    assert KV_TAKEN not in ex.__dict__

    # ORCH (3b): hold() must not re-install itc.intercept (its cache was marked released)
    ex._pending_triton_interceptors.clear()
    hold(ex, stale_snapshot)
    assert "aten::scaled_dot_product_attention" not in ex._pending_triton_interceptors
    assert ex._pending_triton_interceptors.get("aten::arange") == other.arange


# ── 3. LayerStreamingStrategy & ChunkedPiece drop propagation ─────────────────────────────────────────

def test_drop_op_and_triton_interceptors_propagate_to_segments_and_chunked_piece():
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton.strategies.chunked_piece import ChunkedPiece as TritonChunkedPiece

    class _Owner:
        def fn(self, *a, **kw):
            return None

    owner = _Owner()
    base = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
    seg_holder = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
    seg_pass = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")

    # Minimal Triton ChunkedPiece wrapping seg_holder and one built pass
    cp = object.__new__(TritonChunkedPiece)
    cp._holder = seg_holder
    cp._passes = [seg_pass]
    cp._interceptors = {}
    cp._axis = SimpleNamespace(ops={}, order=[])
    cp._first = 0
    cp._last = -1
    cp._chunk = {"first_op": "a", "last_op": "b"}
    cp._sym = "T"

    # Subscribe cp as a LayerStreamingStrategy-style follower on base
    base.follow_interceptor_registrations(
        "layer_streaming:lm",
        op=lambda itc: cp.register_op_interceptors(itc),
        op_drop=lambda types, owner=None: cp.drop_op_interceptors(types, owner=owner),
        triton=lambda itc: cp.register_triton_interceptors(itc),
        triton_drop=lambda types, owner=None: cp.drop_triton_interceptors(types, owner=owner),
    )

    base.register_op_interceptors({"aten::scaled_dot_product_attention": owner.fn})
    base.register_triton_interceptors({"aten::scaled_dot_product_attention": owner.fn})
    assert "aten::scaled_dot_product_attention" in seg_holder._op_interceptors
    assert "aten::scaled_dot_product_attention" in seg_holder._pending_triton_interceptors
    assert "aten::scaled_dot_product_attention" in seg_pass._pending_triton_interceptors
    assert "aten::scaled_dot_product_attention" in cp._interceptors

    # Drop via base -> must propagate to cp, seg_holder, and seg_pass
    base.drop_op_interceptors(["aten::scaled_dot_product_attention"], owner=owner)
    base.drop_triton_interceptors(["aten::scaled_dot_product_attention"], owner=owner)
    assert "aten::scaled_dot_product_attention" not in seg_holder._op_interceptors
    assert "aten::scaled_dot_product_attention" not in seg_holder._pending_triton_interceptors
    assert "aten::scaled_dot_product_attention" not in seg_pass._pending_triton_interceptors
    assert "aten::scaled_dot_product_attention" not in cp._interceptors


# ── 4. Full warm-serve switch sequence: single KV cache, kv_tier.park, oracle parity, recompile count ─

def _oracle_lm_step(seq_x_np: np.ndarray) -> np.ndarray:
    """Exact recompute oracle for _lm_switch_dag: causal SDPA(x, x, x) + arange(4)."""
    # seq_x_np: [1, 2, T, 4]
    T = seq_x_np.shape[2]
    scale = 1.0 / np.sqrt(4.0)
    scores = np.matmul(seq_x_np, np.swapaxes(seq_x_np, -2, -1)) * scale
    mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scores = scores + mask
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    attn = np.matmul(probs, seq_x_np)
    return attn + np.arange(4, dtype=np.float32)


def test_pytorch_served_flow_switch_kv_handoff_parity_and_recompile_count(monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.core.flow import decoder_cache as dc
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.core.runtime.executor import KV_MEMO, release_decoder_kv_on_executor

    class _ToyPtCache:
        def __init__(self, tag: str):
            self.tag = tag
            self.k = None
            self.v = None
            self.holder = None
            self.spilled = False
            self.released = False
        def reset(self):
            self.k = None
            self.v = None
        def tier_length(self):
            return 0 if self.k is None else int(self.k.shape[2])
        def release(self):
            self.released = True
            self.k = None
            self.v = None
            return 0
            return 4096

    class _ToyPtWrapper:
        def __init__(self, tag: str):
            self.tag = tag
            self.cache = _ToyPtCache(tag)
            self.is_prefill = True
            self.pos_offset = 0
        def reset_for_new_sequence(self):
            self.cache.reset()
            self.is_prefill = True
            self.pos_offset = 0
        def set_decode_mode(self, actual_seq_len=1):
            self.is_prefill = False
        def update_position_offset(self):
            self.pos_offset = self.cache.tier_length()
        def intercept_sdpa(self, q, k, v, *a, **kw):
            if self.is_prefill:
                self.cache.k = k.clone()
                self.cache.v = v.clone()
                return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            self.cache.k = torch.cat([self.cache.k, k], dim=2)
            self.cache.v = torch.cat([self.cache.v, v], dim=2)
            return torch.nn.functional.scaled_dot_product_attention(q, self.cache.k, self.cache.v, is_causal=False)
        def intercept_arange(self, *a, **kw):
            # Shifts arange by pos_offset when decoding: if left active during VLM, corrupts causal mask!
            out = torch.arange(4, dtype=torch.float32)
            return out + (100.0 if not self.is_prefill else 0.0)
        def intercept_position_slice(self, *a, **kw):
            return a[0]
        def intercept_position_cumsum(self, *a, **kw):
            return a[0]
        def get_interceptors(self):
            return {"aten::scaled_dot_product_attention": self.intercept_sdpa}

    dag = _lm_switch_dag()
    ex = GraphExecutor(family="vlm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="compiled")
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "lm"

    # Count compilations on ex
    compile_count = [0]
    orig_compile = ex._compile_execution_sequence
    def counting_compile():
        compile_count[0] += 1
        return orig_compile()
    monkeypatch.setattr(ex, "_compile_execution_sequence", counting_compile)

    # Patch open_decoder_cache's plan + wrapper factory to use _ToyPtWrapper
    monkeypatch.setattr("neurobrix.core.flow.decoder_kv.positions_are_offset_by", lambda _p: True)
    monkeypatch.setattr(
        "neurobrix.core.flow.decoder_kv.decoder_self_attention_plan",
        lambda _d: {
            "self_attn_uids": ["aten.scaled_dot_product_attention::0"],
            "cross_attn_uids": [],
            "arange_uids": [],
            "position_slice_uids": [],
            "position_cumsum_uids": [],
            "positions_input": "position_ids",
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
        },
    )
    monkeypatch.setattr(dc, "_reset_recurrent_state", lambda _ex, _dag: None)
    monkeypatch.setattr(dc, "_bind_compiled_spill", lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_cache_reach", lambda _ctx: (0, None))
    monkeypatch.setattr(
        "neurobrix.core.runtime.lm_facts.decoder_cache_from_plan",
        lambda *a, **k: SimpleNamespace(max_cache_len=64, initial_cache_len=0, num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4),
    )
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_cache_facts", lambda _d: {})
    monkeypatch.setattr("neurobrix.core.state.kv_tier.spill_binding_key", lambda *a, **k: ("k",))
    monkeypatch.setattr(dc, "_make_compiled_wrapper", lambda *a, **k: _ToyPtWrapper("decoder"))

    parked: List[tuple] = []
    kv_tier = SimpleNamespace(park=lambda tids, cache: parked.append((tuple(tids), cache.tier_length())))
    ctx = SimpleNamespace(executors={"lm": ex}, scope=None, plan=SimpleNamespace(kv_cache_plan=None), kv_tier=kv_tier)

    rng = np.random.default_rng(42)
    seq_np = rng.standard_normal((1, 2, 10, 4)).astype(np.float32)

    def _run_vlm_request(prefill_len: int, decode_steps: int) -> np.ndarray:
        w = dc.open_decoder_cache(ctx, "lm", max_tokens=16)
        assert w is not None
        # Only decoder cache alive, AR caches absent
        assert ex.__dict__.get("_kv_served_wrapper") is None
        assert not (ex.__dict__.get(KV_MEMO) or {})
        steps = dc.DecodeSteps(w)
        with steps:
            out = ex.run({
                "x": torch.from_numpy(seq_np[:, :, :prefill_len, :]),
                "position_ids": torch.arange(prefill_len, dtype=torch.int64).unsqueeze(0),
            })["logits"].numpy()
        last = out[:, :, -1:, :]
        for d in range(decode_steps):
            pos = prefill_len + d
            with steps:
                last = ex.run({
                    "x": torch.from_numpy(seq_np[:, :, pos:pos + 1, :]),
                    "position_ids": torch.tensor([[pos]], dtype=torch.int64),
                })["logits"].numpy()
        return last

    def _run_ar_request(prefill_len: int, decode_steps: int, with_holder: bool = False) -> np.ndarray:
        # Mirror AutoregressiveHandler._acquire_kv_wrapper handoff
        if ex.__dict__.get("_decoder_kv_wrapper") is not None:
            release_decoder_kv_on_executor(ex)
        assert ex.__dict__.get("_decoder_kv_wrapper") is None
        w = ex.__dict__.get("_kv_served_wrapper")
        if w is None:
            w = _ToyPtWrapper("ar")
            ex._kv_served_wrapper = w
            ex.__dict__.setdefault(KV_MEMO, {})[("ar",)] = w
        w.reset_for_new_sequence()
        ex.register_op_interceptors({
            "aten::scaled_dot_product_attention": w.intercept_sdpa,
            "aten::arange": w.intercept_arange,
        })
        out = ex.run({
            "x": torch.from_numpy(seq_np[:, :, :prefill_len, :]),
            "position_ids": torch.arange(prefill_len, dtype=torch.int64).unsqueeze(0),
        })["logits"].numpy()
        w.set_decode_mode()
        last = out[:, :, -1:, :]
        for d in range(decode_steps):
            pos = prefill_len + d
            last = ex.run({
                "x": torch.from_numpy(seq_np[:, :, pos:pos + 1, :]),
                "position_ids": torch.tensor([[pos]], dtype=torch.int64),
            })["logits"].numpy()
        if with_holder:
            w.cache.holder = SimpleNamespace(token_ids=[10, 20, 30])
        return last

    # 1. VLM request 1 -> 1 compile
    v1 = _run_vlm_request(4, 2)
    assert compile_count[0] == 1
    np.testing.assert_allclose(v1, _oracle_lm_step(seq_np[:, :, :6, :])[:, :, -1:, :], rtol=1e-5, atol=1e-5)

    # 2. VLM request 2 (same flow) -> 0 recompiles!
    v2 = _run_vlm_request(4, 2)
    assert compile_count[0] == 1
    np.testing.assert_allclose(v2, _oracle_lm_step(seq_np[:, :, :6, :])[:, :, -1:, :], rtol=1e-5, atol=1e-5)

    # 3. Switch VLM -> AR -> 1 recompile (total 2)
    _run_ar_request(4, 1)
    assert compile_count[0] == 2

    # 4. AR request 2 (same flow, with live holder for kv_tier) -> 0 recompiles (still 2)!
    _run_ar_request(4, 1, with_holder=True)
    assert compile_count[0] == 2

    # 5. Switch AR -> VLM (prefill 8 + 2 decode steps, matching 7422!) -> 1 recompile (total 3)
    #    AR session MUST be parked in kv_tier, aten::arange MUST be dropped (no +100 corruption),
    #    and output MUST match oracle!
    v3 = _run_vlm_request(8, 2)
    assert compile_count[0] == 3
    assert parked == [((10, 20, 30), 5)]
    assert "aten::arange" not in ex._op_interceptors
    np.testing.assert_allclose(v3, _oracle_lm_step(seq_np[:, :, :10, :])[:, :, -1:, :], rtol=1e-5, atol=1e-5)

    # 6. Switch VLM -> AR again -> 1 recompile (total 4)
    _run_ar_request(4, 1)
    assert compile_count[0] == 4


def test_triton_served_flow_switch_kv_handoff_parity_and_recompile_count(monkeypatch):
    _setup_triton_cpu_env(monkeypatch)
    from nbxtensor import Tensor
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.core.runtime import graph_executor_triton as g
    from neurobrix.triton.core.runtime.executor import KV_MEMO, release_decoder_kv_on_executor
    from neurobrix.triton.flow import decoder_cache as tdc

    monkeypatch.setattr(_replay, "drop_plans_by_contribution", lambda pred: None)

    def _host_add(a, b, *args, **kwargs):
        return Tensor.from_numpy(a.numpy() + b.numpy(), device="cpu")

    def _host_arange(*args, **kwargs):
        return Tensor.from_numpy(np.arange(4, dtype=np.float32), device="cpu")

    class _ToyTritonCache:
        def __init__(self, uid: int):
            self.uid = uid
            self.k = None
            self.v = None
            self.holder = None
            self.spilled = False
            self.k_pools = []
            self.v_pools = []
            self.released = False
        def reset(self):
            self.k = None
            self.v = None
        def tier_length(self):
            return 0 if self.k is None else int(self.k.shape[2])
        def release(self):
            self.released = True
            self.k = None
            self.v = None
            return 0

    class _ToyTritonItc:
        def __init__(self, uid: int):
            self.cache = _ToyTritonCache(uid)
            self.is_prefill = True
            self.pos_offset = 0
        def reset(self):
            self.cache.reset()
            self.is_prefill = True
            self.pos_offset = 0
        def set_decode_mode(self):
            self.is_prefill = False
        def update_position_offset(self):
            self.pos_offset = self.cache.tier_length()
        def intercept(self, q, k, v, *a, **kw):
            q_np, k_np, v_np = q.numpy(), k.numpy(), v.numpy()
            if self.is_prefill:
                self.cache.k = k_np.copy()
                self.cache.v = v_np.copy()
                T = q_np.shape[2]
                scores = np.matmul(q_np, np.swapaxes(k_np, -2, -1)) / np.sqrt(4.0)
                scores = scores + np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
            else:
                self.cache.k = np.concatenate([self.cache.k, k_np], axis=2)
                self.cache.v = np.concatenate([self.cache.v, v_np], axis=2)
                scores = np.matmul(q_np, np.swapaxes(self.cache.k, -2, -1)) / np.sqrt(4.0)
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            out = np.matmul(probs, self.cache.v).astype(np.float32)
            return Tensor.from_numpy(out, device="cpu")
        def intercept_arange(self, *a, **kw):
            base = np.arange(4, dtype=np.float32)
            return Tensor.from_numpy(base + (100.0 if not self.is_prefill else 0.0), device="cpu")
        def intercept_position_slice(self, *a, **kw):
            return a[0]
        def intercept_position_cumsum(self, *a, **kw):
            return a[0]
        def intercept_efficient(self, q, k, v, *a, **kw):
            return self.intercept(q, k, v, *a, **kw)
        def intercept_flash(self, q, k, v, *a, **kw):
            return self.intercept(q, k, v, *a, **kw)

    dag = _lm_switch_dag()
    ex = GraphExecutor(family="vlm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._weights = {}
    ex._component_name = "lm"
    # Base non-KV ops on CPU (different owner -> must NOT be dropped by KV handoff!)
    ex.register_triton_interceptors({"aten::add": _host_add, "aten::arange": _host_arange})

    compile_count = [0]
    orig_ensure = ex._ensure_triton_compiled
    def counting_ensure(device_idx):
        had = getattr(ex, "_triton_seq", None) is not None
        orig_ensure(device_idx)
        if not had and getattr(ex, "_triton_seq", None) is not None:
            compile_count[0] += 1
    monkeypatch.setattr(ex, "_ensure_triton_compiled", counting_ensure)

    monkeypatch.setattr("neurobrix.core.flow.decoder_kv.positions_are_offset_by", lambda _p: True)
    monkeypatch.setattr(
        "neurobrix.core.flow.decoder_kv.decoder_self_attention_plan",
        lambda _d: {
            "self_attn_uids": ["aten.scaled_dot_product_attention::0"],
            "cross_attn_uids": [],
            "arange_uids": [],
            "position_slice_uids": [],
            "position_cumsum_uids": [],
            "positions_input": "position_ids",
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
        },
    )
    monkeypatch.setattr("neurobrix.triton.recurrent_state.attach_triton_recurrent_state", lambda _ex, _dag: None)
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_cache_reach", lambda _ctx: (0, None))
    monkeypatch.setattr(
        "neurobrix.core.runtime.lm_facts.decoder_cache_from_plan",
        lambda *a, **k: SimpleNamespace(max_cache_len=64, initial_cache_len=0, num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4),
    )
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_cache_facts", lambda _d: {})
    monkeypatch.setattr("neurobrix.core.state.kv_tier.spill_binding_key", lambda *a, **k: ("k",))
    uid_seq = [100]
    def _make_dec(*a, **k):
        uid_seq[0] += 1
        return _ToyTritonItc(uid_seq[0])
    monkeypatch.setattr(tdc, "_make_triton_interceptor", _make_dec)

    parked: List[tuple] = []
    kv_tier = SimpleNamespace(park=lambda tids, cache: parked.append((tuple(tids), cache.tier_length())))
    ctx = SimpleNamespace(executors={"lm": ex}, scope=None, plan=SimpleNamespace(kv_cache_plan=None), kv_tier=kv_tier)

    rng = np.random.default_rng(42)
    seq_np = rng.standard_normal((1, 2, 10, 4)).astype(np.float32)

    def _run_vlm_request(prefill_len: int, decode_steps: int) -> np.ndarray:
        itc = tdc.open_decoder_cache(ctx, "lm", max_tokens=16)
        assert itc is not None
        assert not (ex.__dict__.get(KV_MEMO) or {})
        # Restore host arange (CPU test harness has no CUDA arange kernel)
        if "aten::arange" not in ex._pending_triton_interceptors:
            ex.register_triton_interceptors({"aten::arange": _host_arange})
        steps = tdc.DecodeSteps(itc)
        with steps:
            out = ex._run_triton({
                "x": Tensor.from_numpy(seq_np[:, :, :prefill_len, :], device="cpu"),
                "position_ids": Tensor.from_numpy(np.arange(prefill_len, dtype=np.int64)[None, :], device="cpu"),
            })["logits"].numpy()
        last = out[:, :, -1:, :]
        for d in range(decode_steps):
            pos = prefill_len + d
            with steps:
                last = ex._run_triton({
                    "x": Tensor.from_numpy(seq_np[:, :, pos:pos + 1, :], device="cpu"),
                    "position_ids": Tensor.from_numpy(np.array([[pos]], dtype=np.int64), device="cpu"),
                })["logits"].numpy()
        return last

    def _run_ar_request(prefill_len: int, decode_steps: int, with_holder: bool = False) -> np.ndarray:
        if ex.__dict__.get("_decoder_kv_interceptor") is not None:
            release_decoder_kv_on_executor(ex)
        assert ex.__dict__.get("_decoder_kv_interceptor") is None
        memo = ex.__dict__.setdefault(KV_MEMO, {})
        cache = memo.get(("ar",))
        if cache is None:
            uid_seq[0] += 1
            itc = _ToyTritonItc(uid_seq[0])
            memo[("ar",)] = itc.cache
            itc_holder = itc
        else:
            itc_holder = _ToyTritonItc(cache.uid)
            itc_holder.cache = cache
        itc_holder.reset()
        ex.register_triton_interceptors({
            "aten::scaled_dot_product_attention": itc_holder.intercept,
            "aten::arange": itc_holder.intercept_arange,
        })
        out = ex._run_triton({
            "x": Tensor.from_numpy(seq_np[:, :, :prefill_len, :], device="cpu"),
            "position_ids": Tensor.from_numpy(np.arange(prefill_len, dtype=np.int64)[None, :], device="cpu"),
        })["logits"].numpy()
        itc_holder.set_decode_mode()
        last = out[:, :, -1:, :]
        for d in range(decode_steps):
            pos = prefill_len + d
            last = ex._run_triton({
                "x": Tensor.from_numpy(seq_np[:, :, pos:pos + 1, :], device="cpu"),
                "position_ids": Tensor.from_numpy(np.array([[pos]], dtype=np.int64), device="cpu"),
            })["logits"].numpy()
        if with_holder:
            itc_holder.cache.holder = SimpleNamespace(token_ids=[1, 2, 3])
        return last

    # 1. VLM request 1 -> 1 compile
    v1 = _run_vlm_request(4, 2)
    assert compile_count[0] == 1
    np.testing.assert_allclose(v1, _oracle_lm_step(seq_np[:, :, :6, :])[:, :, -1:, :], rtol=1e-5, atol=1e-5)

    # 2. VLM request 2 (same flow) -> 0 recompiles!
    v2 = _run_vlm_request(4, 2)
    assert compile_count[0] == 1
    np.testing.assert_allclose(v2, _oracle_lm_step(seq_np[:, :, :6, :])[:, :, -1:, :], rtol=1e-5, atol=1e-5)

    # 3. Switch VLM -> AR -> 1 recompile (total 2)
    _run_ar_request(4, 1)
    assert compile_count[0] == 2

    # 4. AR request 2 (same flow, with live holder) -> 0 recompiles (still 2)!
    _run_ar_request(4, 1, with_holder=True)
    assert compile_count[0] == 2

    # 5. Switch AR -> VLM (prefill 8 + 2 decode steps) -> 1 recompile (total 3)
    #    AR session parked in kv_tier, AR aten::arange dropped, output matches oracle!
    v3 = _run_vlm_request(8, 2)
    assert compile_count[0] == 3
    assert parked == [((1, 2, 3), 5)]
    np.testing.assert_allclose(v3, _oracle_lm_step(seq_np[:, :, :10, :])[:, :, -1:, :], rtol=1e-5, atol=1e-5)

    # 6. Switch VLM -> AR again -> 1 recompile (total 4)
    _run_ar_request(4, 1)
    assert compile_count[0] == 4


# ── 5. Real AR handlers + QA regression guards (KV_MEMO key, _cache_devices order, holder clear) ─────

def test_real_pytorch_acquire_kv_wrapper_releases_decoder_kv_and_stale_memo(monkeypatch):
    """Calls the REAL AutoregressiveHandler._acquire_kv_wrapper (kills mutant removing
    release_decoder_kv_on_executor on PyTorch AR side) and verifies stale KV_MEMO entries go
    through release_kv_wrapper_on_executor (marking them released for hold())."""
    torch = pytest.importorskip("torch")
    from dataclasses import dataclass
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.core.runtime.held_interceptors import held, hold
    from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    from neurobrix.pytorch.core.module.cache.factory import StateCacheFactory
    from neurobrix.pytorch.core.runtime.executor import KV_MEMO

    @dataclass
    class _Cfg:
        tag: str

    class _Cache:
        def __init__(self, tag):
            self.tag = tag
            self.holder = None
            self.spilled = False
            self.released = 0
            self.k_pools = {0: torch.zeros(2)}
            self.v_pools = {0: torch.zeros(2)}
        def release(self):
            self.released += 1
            return 0
            self.k_pools.clear()
            self.v_pools.clear()
            return 2048

    class _Wrap:
        def __init__(self, tag):
            self.tag = tag
            self.cache = _Cache(tag)
        def reset_for_new_sequence(self):
            pass
        def hook(self, *a, **kw):
            return None

    ex = GraphExecutor(family="vlm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="compiled")
    dec_w = _Wrap("decoder")
    stale_w = _Wrap("stale_memo")
    ex._decoder_kv_wrapper = dec_w
    ex.register_op_uid_interceptors({"aten.scaled_dot_product_attention::0": dec_w.hook})
    ex.register_op_interceptors({"aten::scaled_dot_product_attention": stale_w.hook})
    ex.__dict__[KV_MEMO] = {("other",): stale_w}
    stale_snap = held(ex)

    monkeypatch.setattr(StateCacheFactory, "config", staticmethod(lambda *a, **k: _Cfg("cur")))
    monkeypatch.setattr(StateCacheFactory, "create", staticmethod(lambda *a, **k: _Wrap("new_ar")))

    handler = object.__new__(AutoregressiveHandler)
    handler.ctx = SimpleNamespace(scope=None, kv_tier=None, plan=SimpleNamespace(kv_cache_plan=None))
    monkeypatch.setattr(handler, "_bind_served_wrapper", lambda ex_, w_, cfg_: setattr(ex_, "_kv_served_wrapper", w_))

    got = handler._acquire_kv_wrapper(ex, kv_session=SimpleNamespace(), kv_wrapper=None, lm_config={}, device="cpu", dtype=torch.float32, hardware=None)
    assert got.tag == "new_ar"
    # Decoder KV MUST have been released by the real _acquire_kv_wrapper
    assert ex.__dict__.get("_decoder_kv_wrapper") is None
    assert dec_w.cache.released == 1
    assert "aten.scaled_dot_product_attention::0" not in ex._op_uid_interceptors
    # Stale memo MUST have been released through the single path (hold() cannot restore it)
    assert stale_w.cache.released == 1
    assert not ex.__dict__.get(KV_MEMO)
    ex._op_interceptors.clear()
    hold(ex, stale_snap)
    assert "aten::scaled_dot_product_attention" not in ex._op_interceptors


def test_real_triton_get_or_create_kv_cache_releases_decoder_kv(monkeypatch):
    """Calls the REAL TritonAutoregressiveHandler._get_or_create_kv_cache (kills mutant
    removing release_decoder_kv_on_executor on Triton AR side)."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler

    monkeypatch.setattr(_replay, "drop_plans_by_contribution", lambda pred: None)

    class _Cache:
        def __init__(self):
            self.uid = 505
            self.holder = None
            self.k_pools = []
            self.v_pools = []
            self.released = 0
        def release(self):
            self.released += 1
            return 0

    class _Itc:
        def __init__(self):
            self.cache = _Cache()
        def intercept(self, *a, **kw):
            return None

    ex = GraphExecutor(family="vlm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
    dec_itc = _Itc()
    ex._decoder_kv_interceptor = dec_itc
    ex.register_op_uid_interceptors({"aten.scaled_dot_product_attention::0": dec_itc.intercept})

    # Pre-seed a matching AR memo cache so _get_or_create_kv_cache returns without GPU allocation
    from neurobrix.triton.flow import autoregressive as t_ar
    ar_cache = SimpleNamespace(uid=606, holder=None, decode_budget=0, window_ceiling=0, reset=lambda: None, clear=lambda: None, ensure_capacity=lambda n: None)
    kv_params = {"num_layers": 1, "num_kv_heads": 2, "head_dim": 4, "max_cache_len": 16, "window_ceiling": 0, "decode_budget": 16, "kv_quant": "none"}
    monkeypatch.setattr(t_ar, "session_kv_params", lambda *a, **k: dict(kv_params))
    key = tuple(sorted((k, str(v)) for k, v in kv_params.items() if k not in ("window_ceiling", "decode_budget")))
    from neurobrix.triton.core.runtime.executor import KV_MEMO
    ex.__dict__[KV_MEMO] = {key: ar_cache}

    handler = object.__new__(TritonAutoregressiveHandler)
    handler.ctx = SimpleNamespace(scope=None, kv_tier=None, plan=SimpleNamespace(kv_cache_plan=None))

    got = handler._get_or_create_kv_cache(ex, {}, "none", None, decode_budget=16)
    assert got is ar_cache
    assert ex.__dict__.get("_decoder_kv_interceptor") is None
    assert dec_itc.cache.released == 1
    assert "aten.scaled_dot_product_attention::0" not in ex._op_uid_interceptors


def test_pytorch_open_decoder_cache_releases_stateless_kv_memo_and_clears_holder_without_tier(monkeypatch):
    """QA bugs 1 & 3:
    - Stateless PyTorch text request leaves ONLY KV_MEMO ('_kv_wrapper_memo', no _kv_served_wrapper):
      open_decoder_cache MUST release it (reads KV_MEMO from PyTorch executor, not Triton's string).
    - Session without kv_tier OR with spilled=True MUST still have cache.holder cleared to None on handoff."""
    torch = pytest.importorskip("torch")
    from neurobrix.core.flow import decoder_cache as dc
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.core.runtime.executor import KV_MEMO

    class _Cache:
        def __init__(self, spilled=False):
            self.holder = SimpleNamespace(token_ids=[1, 2, 3, 4])
            self.spilled = spilled
            self.released = 0
        def tier_length(self):
            return 4
        def release(self):
            self.released += 1
            return 0
            return 2048

    class _Wrap:
        def __init__(self, spilled=False):
            self.cache = _Cache(spilled=spilled)
            self.holder = self.cache.holder
        def reset_for_new_sequence(self):
            pass
        def get_interceptors(self):
            return {"aten::scaled_dot_product_attention": self.hook}
        def hook(self, *a, **kw):
            return None
        def intercept_arange(self, *a, **kw):
            return None
        def intercept_position_slice(self, *a, **kw):
            return None
        def intercept_position_cumsum(self, *a, **kw):
            return None

    monkeypatch.setattr("neurobrix.core.flow.decoder_kv.positions_are_offset_by", lambda _p: True)
    monkeypatch.setattr(
        "neurobrix.core.flow.decoder_kv.decoder_self_attention_plan",
        lambda _d: {
            "self_attn_uids": ["aten.scaled_dot_product_attention::0"],
            "cross_attn_uids": [],
            "arange_uids": [],
            "position_slice_uids": [],
            "position_cumsum_uids": [],
            "positions_input": "position_ids",
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
        },
    )
    monkeypatch.setattr(dc, "_reset_recurrent_state", lambda _ex, _dag: None)
    monkeypatch.setattr(dc, "_bind_compiled_spill", lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_cache_reach", lambda _ctx: (0, None))
    monkeypatch.setattr(
        "neurobrix.core.runtime.lm_facts.decoder_cache_from_plan",
        lambda *a, **k: SimpleNamespace(max_cache_len=64, initial_cache_len=0, num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4),
    )
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_cache_facts", lambda _d: {})
    monkeypatch.setattr("neurobrix.core.state.kv_tier.spill_binding_key", lambda *a, **k: ("k",))
    monkeypatch.setattr(dc, "_make_compiled_wrapper", lambda *a, **k: _Wrap())

    for spilled, kv_tier in ((False, None), (True, SimpleNamespace(park=lambda *a: None))):
        ex = GraphExecutor(family="vlm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="compiled")
        ex.load_graph_from_dict(copy.deepcopy(_lm_switch_dag()))
        stateless_w = _Wrap(spilled=spilled)
        # ONLY KV_MEMO populated (no _kv_served_wrapper!)
        ex.__dict__[KV_MEMO] = {("stateless",): stateless_w}
        ex.register_op_interceptors({"aten::scaled_dot_product_attention": stateless_w.hook})
        ctx = SimpleNamespace(executors={"lm": ex}, scope=None, plan=SimpleNamespace(kv_cache_plan=None), kv_tier=kv_tier)

        dc.open_decoder_cache(ctx, "lm", max_tokens=16)
        assert stateless_w.cache.released == 1
        assert not ex.__dict__.get(KV_MEMO)
        assert stateless_w.cache.holder is None
        assert stateless_w.holder is None


def test_pytorch_release_kept_kv_caches_reads_devices_before_release(monkeypatch):
    """QA bug 2: _cache_devices(cache) MUST be read BEFORE cache.release() clears k_pools/v_pools
    so _release_device_memory is called with the cache's actual device(s)."""
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.core.runtime import executor as pt_exec

    class _PoolCache:
        def __init__(self):
            self.holder = None
            self.k_pools = {0: torch.zeros(4, device="cpu")}
            self.v_pools = {0: torch.zeros(4, device="cpu")}
        def release(self):
            self.k_pools.clear()
            self.v_pools.clear()
            return 32

    released_devs: List[str] = []
    monkeypatch.setattr(pt_exec, "_release_device_memory", lambda dev: released_devs.append(dev))

    ex = GraphExecutor(family="llm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="compiled")
    w = SimpleNamespace(cache=_PoolCache(), holder=None)
    ex._kv_served_wrapper = w
    rt = SimpleNamespace(executors={"lm": ex})

    assert pt_exec._release_kept_kv_caches_of(rt) == 32
    assert released_devs == ["cpu"]


def test_triton_release_clears_holder_when_no_kv_tier_or_spilled(monkeypatch):
    """QA bug 3 (Triton mirror): holder is unconditionally cleared on handoff even when kv_tier is
    None or cache.spilled is True."""
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.core.runtime.executor import KV_MEMO, release_autoregressive_kv_on_executor

    monkeypatch.setattr(_replay, "drop_plans_by_contribution", lambda pred: None)

    for spilled, kv_tier in ((False, None), (True, SimpleNamespace(park=lambda *a: None))):
        ex = GraphExecutor(family="vlm", vendor="nvidia", arch="volta", device="cpu", dtype="float32", mode="triton")
        c = SimpleNamespace(uid=888, holder=SimpleNamespace(token_ids=[1, 2]), spilled=spilled, k_pools=[], v_pools=[], tier_length=lambda: 2, release=lambda: 0)
        ex.__dict__[KV_MEMO] = {("k",): c}
        release_autoregressive_kv_on_executor(ex, kv_tier=kv_tier)
        assert c.holder is None
