"""Served KV host-spill and served_reach wiring in open_decoder_cache and KVBranch (#4007).

Covers both branches (PyTorch compiled and Triton zero-torch) and runs in both nbx_t214 and nbx_notorch.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np
import pytest

from neurobrix.core.runtime.lm_facts import decoder_cache_from_plan, decoder_cache_reach
from neurobrix.core.state.kv_tier import KVTier, attach_spill, session_chunk_reserve


def _minimal_dag(num_layers: int = 2, num_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 16):
    ops = {}
    order = []
    tensors = {
        "input::input_ids": {"shape": [1, 4]},
        "input::position_ids": {"shape": [1, 4]},
    }
    for i in range(num_layers):
        proj_uid = f"aten.linear::proj_{i}"
        uid = f"aten.scaled_dot_product_attention::{i}"
        order.extend([proj_uid, uid])
        tensors[f"q_{i}"] = {"shape": [1, num_heads, 4, head_dim]}
        tensors[f"k_{i}"] = {"shape": [1, num_kv_heads, 4, head_dim]}
        tensors[f"v_{i}"] = {"shape": [1, num_kv_heads, 4, head_dim]}
        ops[proj_uid] = {
            "op_type": "aten::linear",
            "input_tensor_ids": ["input::input_ids"],
            "output_tensor_ids": [f"q_{i}", f"k_{i}", f"v_{i}"],
            "attributes": {},
        }
        ops[uid] = {
            "op_type": "aten::scaled_dot_product_attention",
            "input_tensor_ids": [f"q_{i}", f"k_{i}", f"v_{i}"],
            "input_shapes": [[1, num_heads, 4, head_dim], [1, num_kv_heads, 4, head_dim], [1, num_kv_heads, 4, head_dim]],
            "output_tensor_ids": [f"out_{i}"],
            "attributes": {},
        }
    return {
        "input_tensor_ids": ["input::input_ids", "input::position_ids"],
        "execution_order": order,
        "tensors": tensors,
        "ops": ops,
    }


def _kv_plan(
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    k_head_dim: int = 16,
    v_head_dim: int = 16,
    max_cache_len: int = 3456,
    initial_cache_len: int = 0,
    session_reach: int = 0,
    max_context: Optional[int] = None,
    dtype: str = "float32",
    kv_quant: str = "none",
    memory_bytes: int = 64 * 1024 * 1024,
    prefill_chunk: Optional[int] = 256,
    served: bool = True,
):
    return SimpleNamespace(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        k_head_dim=k_head_dim,
        v_head_dim=v_head_dim,
        max_cache_len=max_cache_len,
        initial_cache_len=initial_cache_len,
        session_reach=session_reach,
        max_context=max_context,
        dtype=dtype,
        kv_quant=kv_quant,
        memory_bytes=memory_bytes,
        prefill_chunk=prefill_chunk,
        served=served,
    )


class _FakeExecutor:
    def __init__(self, dag, *, vendor: str = "nvidia", arch: str = "volta"):
        self._dag = dag
        self.decode_step = False
        self.vendor = vendor
        self.arch = arch
        self._op_uid_interceptors = {}

    def register_op_uid_interceptors(self, mapping):
        self._op_uid_interceptors.update(mapping)


def _make_ctx(
    executor,
    kv_plan,
    *,
    defaults: Optional[dict] = None,
    kv_tier: Optional[KVTier] = None,
    compute_dtype: Any = "float16",
    dec_name: str = "language_model",
    rope_factor: Optional[float] = None,
    flow_type: str = "audio_llm",
):
    vr = SimpleNamespace(resolved={"global.rope_factor": rope_factor} if rope_factor is not None else {})
    if flow_type == "encoder_decoder":
        topo = {
            "components": {dec_name: {}},
            "flow": {"type": "encoder_decoder", "encoder": "encoder", "decoder": dec_name},
        }
    else:
        topo = {
            "components": {dec_name: {}},
            "flow": {"type": flow_type, "generation": {"lm_component": dec_name, "head_component": None}},
        }
    pkg = SimpleNamespace(
        defaults=defaults if defaults is not None else {},
        topology=topo,
    )
    return SimpleNamespace(
        executors={dec_name: executor},
        plan=SimpleNamespace(kv_cache_plan=kv_plan),
        pkg=pkg,
        kv_tier=kv_tier,
        kv_quant="none",
        scope=None,
        variable_resolver=vr,
        compute_dtype=lambda _name: compute_dtype,
    )


def _triton_tier(budget_mb: float, slice_positions: int = 64) -> KVTier:
    from neurobrix.triton import kv_host_tier as triton_backend
    return KVTier(budget_mb, False, "test", slice_positions, backend=triton_backend)


def _pytorch_tier(budget_mb: float, slice_positions: int = 64) -> KVTier:
    from neurobrix.pytorch import kv_host_tier as pt_backend
    return KVTier(budget_mb, False, "test", slice_positions, backend=pt_backend)


# ---------------------------------------------------------------------------
# 1. Pure-Python common reader: decoder_cache_reach & decoder_cache_from_plan
# ---------------------------------------------------------------------------

def test_decoder_cache_reach_served_with_tier_without_tier_and_run_mode():
    dag = _minimal_dag()
    ex = _FakeExecutor(dag)
    tier = _triton_tier(budget_mb=4096.0, slice_positions=3456)
    defaults_128k = {"lm_config": {"max_position_embeddings": 131072}}

    # Served with host tier: granite-speech-3.3-8b scenario (3456 card + host -> 131072)
    kv_served = _kv_plan(max_cache_len=3456, served=True)
    ctx_served = _make_ctx(ex, kv_served, defaults=defaults_128k, kv_tier=tier)
    win, reach = decoder_cache_reach(ctx_served)
    assert win == 131072
    assert reach == 131072

    # Served WITHOUT host tier: uses session_reach (not max_cache_len)
    kv_no_tier = _kv_plan(max_cache_len=2048, session_reach=4096, served=True)
    ctx_no_tier = _make_ctx(ex, kv_no_tier, defaults={}, kv_tier=None)
    win2, reach2 = decoder_cache_reach(ctx_no_tier)
    assert win2 == 0
    assert reach2 == 4096

    # Run mode (served=False): NEVER uses session_reach or kv_tier
    kv_run = _kv_plan(max_cache_len=2048, session_reach=4096, served=False)
    ctx_run = _make_ctx(ex, kv_run, defaults=defaults_128k, kv_tier=tier)
    win3, reach3 = decoder_cache_reach(ctx_run)
    assert win3 == 131072
    assert reach3 == 2048

    # encoder_decoder without lm_config in run mode: window=0, reach=max_cache_len
    ctx_encdec = _make_ctx(ex, kv_run, defaults={}, kv_tier=None)
    win4, reach4 = decoder_cache_reach(ctx_encdec)
    assert win4 == 0
    assert reach4 == 2048

    # decoder_cache_from_plan respects reach and refuses above it
    facts = {"num_layers": 2, "num_heads": 4, "kv_heads_at_op": 2, "head_dim": 16, "v_head_dim": 16}
    assert decoder_cache_from_plan(kv_served, facts, 130893, "language_model", reach=131072) is kv_served
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        decoder_cache_from_plan(kv_served, facts, 131073, "language_model", reach=131072)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        decoder_cache_from_plan(kv_run, facts, 2049, "language_model", reach=2048)


# ---------------------------------------------------------------------------
# 2. Triton branch open_decoder_cache (zero Torch, runs in nbx_notorch & nbx_t214)
# ---------------------------------------------------------------------------

def test_open_decoder_cache_triton_served_spill_cold_warm_replan_and_refusals(monkeypatch):
    from nbxtensor import DType
    from neurobrix.triton.flow.decoder_cache import open_decoder_cache

    monkeypatch.setattr("neurobrix.branch_door.chosen", lambda: "triton")
    monkeypatch.setattr("neurobrix.triton.recurrent_state.attach_triton_recurrent_state", lambda _ex, _dag: None)

    dag = _minimal_dag()
    ex = _FakeExecutor(dag)
    tier = _triton_tier(budget_mb=4096.0, slice_positions=3456)
    defaults_128k = {"lm_config": {"max_position_embeddings": 131072}}
    kv = _kv_plan(max_cache_len=3456, prefill_chunk=256, served=True)
    ctx = _make_ctx(ex, kv, defaults=defaults_128k, kv_tier=tier, compute_dtype=DType.float16)

    # Cold open at warmup max_tokens=1, then warm hit at 130893
    inter = open_decoder_cache(ctx, "language_model", max_tokens=1)
    assert inter is not None
    assert inter.cache.initial_cache_len == 3456
    assert inter.cache.window_ceiling == 131072
    assert inter.cache.decode_budget == 1
    assert inter.cache.card_pages == math.ceil(3456 / inter.cache.page_tokens)
    assert inter.cache.host_spill is not None
    assert inter.planned_chunk == 256, "a question past the card is read in the plan's chunks"

    inter_warm = open_decoder_cache(ctx, "language_model", max_tokens=130893)
    assert inter_warm is inter
    assert inter.cache.decode_budget == 130893
    assert inter.cache.window_ceiling == 131072
    assert inter.cache.host_spill is not None

    # Past reach still refused on warm hit
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        open_decoder_cache(ctx, "language_model", max_tokens=131073)

    # Re-plan with smaller card budget refreshes card_pages and host_spill
    kv_replan = _kv_plan(max_cache_len=1024, prefill_chunk=128, served=True)
    ctx.plan = SimpleNamespace(kv_cache_plan=kv_replan)
    old_spill = inter.cache.host_spill
    open_decoder_cache(ctx, "language_model", max_tokens=130893)
    assert inter.cache.card_pages == math.ceil(1024 / inter.cache.page_tokens)
    assert inter.cache.host_spill is not None
    assert inter.cache.host_spill is not old_spill
    assert inter.planned_chunk == 128

    # Served WITHOUT kv_tier: session_reach=4096 honoured, ceiling raised, no host_spill
    ex_no_tier = _FakeExecutor(dag)
    kv_no_tier = _kv_plan(max_cache_len=2048, session_reach=4096, served=True)
    ctx_no_tier = _make_ctx(ex_no_tier, kv_no_tier, defaults={}, kv_tier=None, compute_dtype=DType.float16, flow_type="encoder_decoder")
    inter_nt = open_decoder_cache(ctx_no_tier, "language_model", max_tokens=4096)
    assert inter_nt.cache.max_cache_len >= 4096
    assert inter_nt.cache.initial_cache_len == 2048
    assert inter_nt.cache.host_spill is None
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        open_decoder_cache(ctx_no_tier, "language_model", max_tokens=4097)

    # Run mode + encoder_decoder without lm_config: refuses > max_cache_len even if session_reach is higher
    ex_run = _FakeExecutor(dag)
    kv_run = _kv_plan(max_cache_len=2048, session_reach=4096, served=False)
    ctx_run = _make_ctx(ex_run, kv_run, defaults={}, kv_tier=None, compute_dtype=DType.float16, flow_type="encoder_decoder")
    inter_run = open_decoder_cache(ctx_run, "language_model", max_tokens=2048)
    assert inter_run.cache.host_spill is None
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        open_decoder_cache(ctx_run, "language_model", max_tokens=2049)


# ---------------------------------------------------------------------------
# 3. Triton branch KVBranch (new_branch + clone_branch) past card bound (CPU, zero Torch)
# ---------------------------------------------------------------------------

class _CpuArray:
    """Minimal tensor wrapper matching nbxtensor Tensor's slicing/contiguous API for CPU unit tests."""

    def __init__(self, arr: np.ndarray):
        self.arr = np.ascontiguousarray(arr)

    @property
    def shape(self):
        return self.arr.shape

    def __getitem__(self, item):
        return _CpuArray(self.arr[item])

    def contiguous(self):
        return _CpuArray(np.ascontiguousarray(self.arr))


class _CpuTritonPagedCache:
    """CPU stand-in for nbxtensor.memory.PagedKVCache exercising the exact public contract of TritonAttentionInterceptor."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        k_head_dim: int,
        v_head_dim: int,
        page_tokens: int,
        *,
        card_pages: int = 0,
        host_spill=None,
        dtype: str = "float32",
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.k_head_dim = k_head_dim
        self.v_head_dim = v_head_dim
        self.page_tokens = page_tokens
        self.card_pages = card_pages
        self.host_spill = host_spill
        self.dtype = dtype
        self.spilled = 0
        self.length = 0
        self._k: List[Optional[np.ndarray]] = [None] * num_layers
        self._v: List[Optional[np.ndarray]] = [None] * num_layers

    def clone_empty(self):
        return _CpuTritonPagedCache(
            self.num_layers, self.num_kv_heads, self.k_head_dim, self.v_head_dim,
            self.page_tokens, card_pages=self.card_pages, host_spill=None, dtype=self.dtype,
        )

    def get_cache_len(self) -> int:
        return self.length

    def clear(self) -> None:
        self.spilled = 0
        self.length = 0
        self._k = [None] * self.num_layers
        self._v = [None] * self.num_layers
        if self.host_spill is not None:
            self.host_spill.clear()

    def _maybe_spill(self, next_len: int) -> None:
        card = next_len - self.spilled
        if self.card_pages and math.ceil(card / self.page_tokens) > self.card_pages:
            written_pages = (self.length - self.spilled) // self.page_tokens
            movable = min(math.ceil(card / self.page_tokens) - self.card_pages, written_pages)
            if movable > 0:
                if self.host_spill is None:
                    raise RuntimeError(
                        f"ZERO FALLBACK: needs more than card_pages={self.card_pages} and host_spill is None"
                    )
                n = movable * self.page_tokens
                for layer_idx in range(self.num_layers):
                    kp = self._k[layer_idx][0, :, :n, :].reshape(
                        self.num_kv_heads, movable, self.page_tokens, self.k_head_dim
                    ).transpose(1, 0, 2, 3)
                    vp = self._v[layer_idx][0, :, :n, :].reshape(
                        self.num_kv_heads, movable, self.page_tokens, self.v_head_dim
                    ).transpose(1, 0, 2, 3)
                    self.host_spill.append(layer_idx, kp, vp)
                    self._k[layer_idx] = self._k[layer_idx][:, :, n:, :]
                    self._v[layer_idx] = self._v[layer_idx][:, :, n:, :]
                self.spilled += n

    def prefill(self, layer_idx: int, k: _CpuArray, v: _CpuArray) -> None:
        ka, va = np.asarray(k.arr, dtype=np.float32), np.asarray(v.arr, dtype=np.float32)
        t = ka.shape[2]
        if layer_idx == 0:
            self._maybe_spill(self.length + t)
            if self.card_pages and (self.length + t - self.spilled) > self.card_pages * self.page_tokens:
                raise RuntimeError("ZERO FALLBACK: exceeds card_pages")
        if self._k[layer_idx] is None or self._k[layer_idx].shape[2] == 0:
            self._k[layer_idx] = ka.copy()
            self._v[layer_idx] = va.copy()
        else:
            self._k[layer_idx] = np.concatenate([self._k[layer_idx], ka], axis=2)
            self._v[layer_idx] = np.concatenate([self._v[layer_idx], va], axis=2)
        if layer_idx == self.num_layers - 1:
            self.length += t

    def gather_card_pages(self, layer_idx: int, which: str, positions: int, heads: int, dtype) -> _CpuArray:
        arr = self._k[layer_idx] if which == "k" else self._v[layer_idx]
        cur = arr.shape[2]
        if positions > cur:
            pad = np.zeros((arr.shape[0], arr.shape[1], positions - cur, arr.shape[3]), dtype=arr.dtype)
            arr = np.concatenate([arr, pad], axis=2)
        return _CpuArray(arr[:, :, :positions, :])

    def decode(self, layer_idx: int, q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
        self.prefill(layer_idx, _CpuArray(k), _CpuArray(v))
        q_2d = q[0, :, 0, :].astype(np.float32)  # [H, D]
        heads = q_2d.shape[0]
        groups = heads // self.num_kv_heads
        kc = np.repeat(self._k[layer_idx][0], groups, axis=0)  # [H, Tc, D]
        vc = np.repeat(self._v[layer_idx][0], groups, axis=0)
        sc = np.einsum("hd,htd->ht", q_2d, kc) * scale
        mc = sc.max(axis=1)
        pc = np.exp(sc - mc[:, None])
        lc = pc.sum(axis=1)
        ac = np.einsum("ht,htd->hd", pc, vc)
        if self.spilled > 0:
            ha, hm, hl = self.host_spill.partial(layer_idx, q_2d, groups, scale, first=0)
            mn = np.maximum(mc, hm)
            c1 = np.exp(mc - mn)
            c2 = np.where(np.isneginf(hm), 0.0, np.exp(hm - mn))
            out = (ac * c1[:, None] + ha * c2[:, None]) / (lc * c1 + hl * c2)[:, None]
        else:
            out = ac / lc[:, None]
        return out[None, :, None, :]


def test_triton_guided_branches_and_beam_clone_past_card_bound():
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor

    # 2 layers, 4 kv_heads, dim 32 -> spill_bytes_per_position = 4 * 4 * (32 + 32) * 2 = 2048 B/pos
    # page_tokens = 4, card_pages = 2 -> 8 positions on card; host budget = 10 positions = 20480 B
    kv = _kv_plan(num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32, max_cache_len=8, served=True)
    tier = _triton_tier(budget_mb=20480 / (2 ** 20), slice_positions=8)
    base_cache = _CpuTritonPagedCache(2, 4, 32, 32, page_tokens=4)
    attach_spill(base_cache, tier, kv, window=64)
    assert base_cache.card_pages == 2
    assert base_cache.host_spill is not None

    inter = TritonAttentionInterceptor(cache=base_cache, num_heads=4)
    rng = np.random.default_rng(42)

    # Guided branches (tts_llm style): both branches stay bounded on card and share ONE host budget
    c_branch = inter.branch_state()
    u_branch = inter.new_branch()
    assert u_branch.cache.card_pages == 2
    assert u_branch.cache.host_spill is not None
    assert u_branch.cache.host_spill is not c_branch.cache.host_spill

    ks = [rng.standard_normal((1, 4, 13, 32)).astype(np.float32) for _ in range(2)]
    vs = [rng.standard_normal((1, 4, 13, 32)).astype(np.float32) for _ in range(2)]
    q_step = rng.standard_normal((1, 4, 1, 32)).astype(np.float32)
    scale = 1.0 / math.sqrt(32.0)

    # Prefill 8 positions + decode 3 steps -> 11 positions (4 spilled to host, 7 on card) on BOTH c and u
    for br in (c_branch, u_branch):
        for l in range(2):
            br.cache.prefill(l, _CpuArray(ks[l][:, :, :8, :]), _CpuArray(vs[l][:, :, :8, :]))
        for step in range(8, 11):
            for l in range(2):
                br.cache.decode(l, q_step, ks[l][:, :, step:step + 1, :], vs[l][:, :, step:step + 1, :], scale)
        assert br.cache.spilled == 4
        assert br.cache.get_cache_len() == 11
        assert br.cache._k[0].shape[2] == 7

    # Sum of both branches host spill fits in the single 20480 B budget (8 * 2048 = 16384 B <= 20480 B)
    assert c_branch.cache.host_spill.nbytes() + u_branch.cache.host_spill.nbytes() <= tier.budget_bytes

    # Decode step 11 (pos 12, fills card to 8) then step 12 (pos 13, tries to spill 4 more -> total 12 > 10) MUST fail
    for l in range(2):
        u_branch.cache.decode(l, q_step, ks[l][:, :, 11:12, :], vs[l][:, :, 11:12, :], scale)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        for l in range(2):
            u_branch.cache.decode(l, q_step, ks[l][:, :, 12:13, :], vs[l][:, :, 12:13, :], scale)

    # Free u_branch so beam clone has room in the shared budget, then clone c_branch AFTER spill
    u_branch.cache.clear()
    cloned = inter.clone_branch(c_branch)
    assert cloned.cache.card_pages == 2
    assert cloned.cache.spilled == 4
    assert cloned.cache.get_cache_len() == 11
    assert cloned.cache.host_spill is not None
    assert cloned.cache.host_spill is not c_branch.cache.host_spill

    # Compare cloned branch decode step 12 (attending over 4 spilled + 8 card positions) against unspilled reference
    ref = _CpuTritonPagedCache(2, 4, 32, 32, page_tokens=4, card_pages=0, host_spill=None)
    for l in range(2):
        ref.prefill(l, _CpuArray(ks[l][:, :, :11, :]), _CpuArray(vs[l][:, :, :11, :]))
    for l in range(2):
        ref_out = ref.decode(l, q_step, ks[l][:, :, 11:12, :], vs[l][:, :, 11:12, :], scale)
        clone_out = cloned.cache.decode(l, q_step, ks[l][:, :, 11:12, :], vs[l][:, :, 11:12, :], scale)
        np.testing.assert_allclose(clone_out, ref_out, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. PyTorch compiled branch tests (run in nbx_t214, skipped in nbx_notorch)
# ---------------------------------------------------------------------------

def test_open_decoder_cache_pytorch_served_spill_cold_warm_replan_and_refusals(monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.core.flow.decoder_cache import open_decoder_cache
    from neurobrix.pytorch.torch_dtypes import itemsize as pt_itemsize

    monkeypatch.setattr("neurobrix.branch_door.chosen", lambda: "pytorch")
    monkeypatch.setattr(
        "neurobrix.pytorch.core.runtime.graph.recurrent_state_torch.attach_torch_recurrent_state",
        lambda _ex, _dag: None,
    )

    dag = _minimal_dag()
    ex = _FakeExecutor(dag)
    tier = _pytorch_tier(budget_mb=4096.0, slice_positions=3456)
    defaults_128k = {"lm_config": {"max_position_embeddings": 131072}}
    kv = _kv_plan(max_cache_len=3456, prefill_chunk=256, served=True)
    ctx = _make_ctx(ex, kv, defaults=defaults_128k, kv_tier=tier, compute_dtype=torch.float16)

    # Cold open at warmup max_tokens=1, then warm hit at 130893
    wrapper = open_decoder_cache(ctx, "language_model", max_tokens=1)
    assert wrapper is not None
    assert wrapper.config.initial_cache_len == 3456
    assert wrapper.config.max_cache_len == 131072
    assert wrapper.config.ceiling_is_window is True
    assert wrapper.cache.card_pages == math.ceil(3456 / wrapper.cache.page_tokens)
    assert wrapper.cache.host_spill is not None
    assert wrapper.spill_scores_bytes == session_chunk_reserve(kv, pt_itemsize)
    assert wrapper.planned_chunk == 256, "a question past the card is read in the plan's chunks"

    wrapper_warm = open_decoder_cache(ctx, "language_model", max_tokens=130893)
    assert wrapper_warm is wrapper
    assert wrapper.cache.host_spill is not None

    # Past reach refused on warm hit
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        open_decoder_cache(ctx, "language_model", max_tokens=131073)

    # Re-plan refreshes card_pages and host_spill
    kv_replan = _kv_plan(max_cache_len=1024, prefill_chunk=128, served=True)
    ctx.plan = SimpleNamespace(kv_cache_plan=kv_replan)
    old_spill = wrapper.cache.host_spill
    open_decoder_cache(ctx, "language_model", max_tokens=130893)
    assert wrapper.cache.card_pages == math.ceil(1024 / wrapper.cache.page_tokens)
    assert wrapper.cache.host_spill is not None
    assert wrapper.cache.host_spill is not old_spill
    assert wrapper.spill_scores_bytes == session_chunk_reserve(kv_replan, pt_itemsize)
    assert wrapper.planned_chunk == 128

    # Served WITHOUT kv_tier: session_reach=4096 honoured, ceiling raised, no host_spill
    ex_no_tier = _FakeExecutor(dag)
    kv_no_tier = _kv_plan(max_cache_len=2048, session_reach=4096, served=True)
    ctx_no_tier = _make_ctx(ex_no_tier, kv_no_tier, defaults={}, kv_tier=None, compute_dtype=torch.float16, flow_type="encoder_decoder")
    w_nt = open_decoder_cache(ctx_no_tier, "language_model", max_tokens=4096)
    assert w_nt.config.max_cache_len >= 4096
    assert w_nt.config.initial_cache_len == 2048
    assert w_nt.cache.host_spill is None
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        open_decoder_cache(ctx_no_tier, "language_model", max_tokens=4097)

    # Run mode + encoder_decoder without lm_config: refuses > max_cache_len even if session_reach is higher
    ex_run = _FakeExecutor(dag)
    kv_run = _kv_plan(max_cache_len=2048, session_reach=4096, served=False)
    ctx_run = _make_ctx(ex_run, kv_run, defaults={}, kv_tier=None, compute_dtype=torch.float16, flow_type="encoder_decoder")
    w_run = open_decoder_cache(ctx_run, "language_model", max_tokens=2048)
    assert w_run.cache.host_spill is None
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        open_decoder_cache(ctx_run, "language_model", max_tokens=2049)


def test_pytorch_guided_branches_and_beam_clone_past_card_bound():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig
    from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache

    # 2 layers, 4 kv_heads, dim 32 -> spill_bytes_per_position = 2048 B/pos
    # page_tokens = 4, card_pages = 2 -> 8 positions on card; host budget = 10 positions = 20480 B
    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32,
        max_cache_len=64, initial_cache_len=8, ceiling_is_window=True,
        dtype="float32", page_tokens=4, async_release=False,
    )
    kv = _kv_plan(num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32, max_cache_len=8, dtype="float32", served=True)
    tier = _pytorch_tier(budget_mb=20480 / (2 ** 20), slice_positions=8)
    wrapper = KVCacheAttentionWrapper(cfg, num_heads=4)
    attach_spill(wrapper.cache, tier, kv, window=64)
    assert wrapper.cache.card_pages == 2
    assert wrapper.cache.host_spill is not None

    gen = torch.Generator().manual_seed(123)
    ks = [torch.randn(1, 4, 13, 32, generator=gen, dtype=torch.float32) for _ in range(2)]
    vs = [torch.randn(1, 4, 13, 32, generator=gen, dtype=torch.float32) for _ in range(2)]
    q_step = torch.randn(1, 4, 1, 32, generator=gen, dtype=torch.float32)
    scale = 1.0 / math.sqrt(32.0)

    # Guided branches (tts_llm style): new_branch carries card_pages and sibling HostSpill on the ONE host budget
    c_branch = wrapper.branch_state()
    u_branch = wrapper.new_branch()
    assert u_branch.cache.card_pages == 2
    assert u_branch.cache.host_spill is not None
    assert u_branch.cache.host_spill is not c_branch.cache.host_spill

    for br in (c_branch, u_branch):
        for l in range(2):
            br.cache.update(l, ks[l][:, :, :8, :], vs[l][:, :, :8, :])
        for step in range(8, 11):
            for l in range(2):
                br.cache.decode(l, q_step, ks[l][:, :, step:step + 1, :], vs[l][:, :, step:step + 1, :], scale)
        assert br.cache.spilled == 4
        assert br.cache.get_seq_len() == 11
        assert len(br.cache.tables[0].pages) <= 2

    assert c_branch.cache.host_spill.nbytes() + u_branch.cache.host_spill.nbytes() <= tier.budget_bytes

    # Step 11 fills card to 8; step 12 tries to spill 4 more (total 12 > 10) and MUST raise ZERO FALLBACK
    for l in range(2):
        u_branch.cache.decode(l, q_step, ks[l][:, :, 11:12, :], vs[l][:, :, 11:12, :], scale)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        for l in range(2):
            u_branch.cache.decode(l, q_step, ks[l][:, :, 12:13, :], vs[l][:, :, 12:13, :], scale)

    # Free u_branch, then clone c_branch AFTER spill and compare against an unspilled reference cache
    u_branch.cache.clear()
    cloned = wrapper.clone_branch(c_branch)
    assert cloned.cache.card_pages == 2
    assert cloned.cache.spilled == 4
    assert cloned.cache.get_seq_len() == 11
    assert cloned.cache.host_spill is not None
    assert cloned.cache.host_spill is not c_branch.cache.host_spill

    ref_cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32,
        max_cache_len=64, dtype="float32", page_tokens=4, async_release=False,
    )
    ref_cache = PagedKVCache(ref_cfg, page_tokens=4, async_release=False)
    for l in range(2):
        ref_cache.update(l, ks[l][:, :, :11, :], vs[l][:, :, :11, :])
    for l in range(2):
        ref_out = ref_cache.decode(l, q_step, ks[l][:, :, 11:12, :], vs[l][:, :, 11:12, :], scale)
        clone_out = cloned.cache.decode(l, q_step, ks[l][:, :, 11:12, :], vs[l][:, :, 11:12, :], scale)
        assert torch.allclose(clone_out, ref_out, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. QA #3551 regressions: zero reference cycle on dropped branches (no gc.collect)
#    + encoder_decoder decode_budget=0 on Triton + value-based spill_binding
# ---------------------------------------------------------------------------

def test_triton_consecutive_spills_and_guided_branches_release_budget_without_gc():
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor
    from neurobrix.triton import kv_host_tier as triton_backend

    # Budget for 40 spilled positions; each branch spills 12 (2 branches = 24 <= 40).
    # Without weakref in _SpillGroup.new_spill, dropped branches leak into the budget and request 2 fails.
    bpp = triton_backend.spill_bytes_per_position(2, 4, 32, 32, dtype="float32")
    tier = _triton_tier(budget_mb=40 * bpp / (2 ** 20), slice_positions=8)
    kv = _kv_plan(num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32, max_cache_len=8, served=True)

    # Direct consecutive HostSpill allocations dropped without gc.collect()
    pages = np.ones((4, 4, 4, 32), dtype=np.float32)  # 16 positions per spill
    for _ in range(5):
        sp = tier.new_spill(2, 4, 32, 32)
        for l in range(2):
            sp.append(l, pages, pages)
        del sp

    # Consecutive guided requests + beam reorders on TritonAttentionInterceptor without gc.collect()
    base = _CpuTritonPagedCache(2, 4, 32, 32, page_tokens=4)
    attach_spill(base, tier, kv, window=64)
    inter = TritonAttentionInterceptor(cache=base, num_heads=4)
    rng = np.random.default_rng(7)
    ks = [rng.standard_normal((1, 4, 20, 32)).astype(np.float32) for _ in range(2)]
    vs = [rng.standard_normal((1, 4, 20, 32)).astype(np.float32) for _ in range(2)]
    q = rng.standard_normal((1, 4, 1, 32)).astype(np.float32)
    scale = 1.0 / math.sqrt(32.0)

    for _ in range(4):
        inter.reset()
        c = inter.branch_state()
        u = inter.new_branch()
        for br in (c, u):
            for l in range(2):
                br.cache.prefill(l, _CpuArray(ks[l][:, :, :8, :]), _CpuArray(vs[l][:, :, :8, :]))
            for s in range(8, 20):
                for l in range(2):
                    br.cache.decode(l, q, ks[l][:, :, s:s + 1, :], vs[l][:, :, s:s + 1, :], scale)
        inter.use_branch(c)
        del u

    # Beam search reorders (12 rounds, budget=140: without weakref, leaks past 140 on round 5) without gc.collect()
    tier_beam = _triton_tier(budget_mb=140 * bpp / (2 ** 20), slice_positions=8)
    base_beam = _CpuTritonPagedCache(2, 4, 32, 32, page_tokens=4)
    attach_spill(base_beam, tier_beam, kv, window=64)
    inter = TritonAttentionInterceptor(cache=base_beam, num_heads=4)
    src = inter.branch_state()
    for l in range(2):
        src.cache.prefill(l, _CpuArray(ks[l][:, :, :8, :]), _CpuArray(vs[l][:, :, :8, :]))
    for s in range(8, 18):
        for l in range(2):
            src.cache.decode(l, q, ks[l][:, :, s:s + 1, :], vs[l][:, :, s:s + 1, :], scale)
    beams = [src]
    for _ in range(12):
        beams = [inter.clone_branch(beams[0]), inter.clone_branch(beams[-1])]


def test_triton_encoder_decoder_without_window_sets_decode_budget_zero(monkeypatch):
    from nbxtensor import DType
    from neurobrix.triton.flow.decoder_cache import open_decoder_cache

    monkeypatch.setattr("neurobrix.branch_door.chosen", lambda: "triton")
    monkeypatch.setattr("neurobrix.triton.recurrent_state.attach_triton_recurrent_state", lambda _ex, _dag: None)

    dag = _minimal_dag()
    ex = _FakeExecutor(dag)
    kv = _kv_plan(max_cache_len=448, served=True)
    ctx = _make_ctx(ex, kv, defaults={}, kv_tier=None, compute_dtype=DType.float16, flow_type="encoder_decoder")
    inter = open_decoder_cache(ctx, "language_model", max_tokens=448)
    assert inter.cache.window_ceiling == 0
    assert inter.cache.decode_budget == 0

    # Warm refresh (_refresh_triton_interceptor): eff_window == 0 must keep decode_budget == 0 (kills QA #4007 budwarm)
    inter2 = open_decoder_cache(ctx, "language_model", max_tokens=256)
    assert inter2 is inter
    assert inter2.cache.window_ceiling == 0
    assert inter2.cache.decode_budget == 0


def test_pytorch_consecutive_guided_requests_and_beam_reorders_without_gc():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig
    from neurobrix.pytorch import kv_host_tier as pt_backend

    # Budget for 40 spilled positions; each guided request spills 12 per branch (24 <= 40).
    bpp = pt_backend.spill_bytes_per_position(2, 4, 32, 32, dtype="float32")
    tier = _pytorch_tier(budget_mb=40 * bpp / (2 ** 20), slice_positions=8)
    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32,
        max_cache_len=64, initial_cache_len=8, ceiling_is_window=True,
        dtype="float32", page_tokens=4, async_release=False,
    )
    kv = _kv_plan(num_layers=2, num_kv_heads=4, k_head_dim=32, v_head_dim=32, max_cache_len=8, dtype="float32", served=True)
    w = KVCacheAttentionWrapper(cfg, num_heads=4)
    attach_spill(w.cache, tier, kv, window=64)

    gen = torch.Generator().manual_seed(99)
    ks = [torch.randn(1, 4, 20, 32, generator=gen, dtype=torch.float32) for _ in range(2)]
    vs = [torch.randn(1, 4, 20, 32, generator=gen, dtype=torch.float32) for _ in range(2)]
    q = torch.randn(1, 4, 1, 32, generator=gen, dtype=torch.float32)
    scale = 1.0 / math.sqrt(32.0)

    # 4 consecutive guided requests without gc.collect()
    for _ in range(4):
        w.reset_for_new_sequence()
        c = w.branch_state()
        u = w.new_branch()
        for br in (c, u):
            for l in range(2):
                br.cache.update(l, ks[l][:, :, :8, :], vs[l][:, :, :8, :])
            for s in range(8, 20):
                for l in range(2):
                    br.cache.decode(l, q, ks[l][:, :, s:s + 1, :], vs[l][:, :, s:s + 1, :], scale)
        w.use_branch(c)
        del u

    # 12 beam reorders (budget=140: without weakref, leaks past 140 on round 5) without gc.collect()
    tier_beam = _pytorch_tier(budget_mb=140 * bpp / (2 ** 20), slice_positions=8)
    w = KVCacheAttentionWrapper(cfg, num_heads=4)
    attach_spill(w.cache, tier_beam, kv, window=64)
    src = w.branch_state()
    for l in range(2):
        src.cache.update(l, ks[l][:, :, :8, :], vs[l][:, :, :8, :])
    for s in range(8, 18):
        for l in range(2):
            src.cache.decode(l, q, ks[l][:, :, s:s + 1, :], vs[l][:, :, s:s + 1, :], scale)
    beams = [src]
    for _ in range(12):
        beams = [w.clone_branch(beams[0]), w.clone_branch(beams[-1])]
