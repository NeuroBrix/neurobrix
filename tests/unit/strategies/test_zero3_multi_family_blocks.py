"""Zero3 and Prism never merge two block families that share a number, and never overwrite
interleaved or revisiting ops with a first_op..last_op span (#4123).

Covers both branches (PyTorch and Triton) plus torch-free execution:
1. `block_key_of` / `is_block_key` single definition in `nbx.weight_presence`.
2. `block_parser` (both branches, shards and index) keeps `resblock.1` and `source_resblock.1`
   separate so `zero3_window_mb` prices the true two largest individual blocks.
3. `get_op_blocks` in `TritonSequence`, `TritonSequentialDispatcher` (`SequentialWeightView`),
   and `CompiledSequence` assigns execution-order ordinals with exact `op_indices` and keeps
   single-family models identical.
4. `AsyncLayerPrefetcher.next_keys` / `next_keys_after` and both `Zero3Strategy` ratchets
   prefetch strictly in execution order across interleaved and revisiting blocks, keeping
   peak streamed bytes within `_two_largest_streamed_bytes` == `zero3_window_mb`.
5. `materialize_slots_depending_on` preserves a weight view (`unsqueeze` then `add`) when
   the owning block is evicted, in both PyTorch and Triton.
"""
from __future__ import annotations

import importlib
import json
import struct
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from neurobrix.nbx.weight_presence import block_key_of, is_block_key
from neurobrix.triton.sequential import SequentialWeightView
from neurobrix.triton.strategies.async_prefetch import AsyncLayerPrefetcher
from neurobrix.triton.strategies.base import StrategyContext as TritonStrategyContext
from neurobrix.triton.strategies.zero3 import Zero3Strategy as TritonZero3Strategy


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _make_container(tmp_path, header: Dict[str, Any], index: Dict[str, Any]):
    wdir = tmp_path / "components" / "hift" / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(header).encode("utf-8")
    (wdir / "shard_000.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    comp = SimpleNamespace(weights_index=index)
    return SimpleNamespace(cache_path=tmp_path, get_component=lambda _n: comp)


def _ref(tid: str) -> Dict[str, Any]:
    return {"type": "tensor", "tensor_id": tid}


def _interleaved_graph():
    """Two families (`source_resblock.0..1` and `resblock.0..2`) plus a revisit of `resblock.0`."""
    order = [
        "op_emb",
        "op_sr0_w",
        "op_sr0_act",
        "op_rb0_w",
        "op_rb0_act",
        "op_rb1_w",
        "op_sr1_w",
        "op_sr1_act",
        "op_rb2_w",
        "op_rb0_revisit",
        "op_sr1_revisit",
        "op_head",
    ]
    ops = {
        "op_emb": {"attributes": {"args": [_ref("param::conv_pre.weight")]}},
        "op_sr0_w": {"attributes": {"args": [_ref("param::source_resblock.0.convs1.0.weight")]}},
        "op_sr0_act": {"attributes": {"args": [_ref("t1")]}},
        "op_rb0_w": {"attributes": {"args": [_ref("param::resblock.0.convs1.0.weight")]}},
        "op_rb0_act": {"attributes": {"args": [_ref("t2")]}},
        "op_rb1_w": {"attributes": {"args": [_ref("param::resblock.1.convs1.0.weight")]}},
        "op_sr1_w": {"attributes": {"args": [_ref("param::source_resblock.1.convs1.0.weight")]}},
        "op_sr1_act": {"attributes": {"args": [_ref("t3")]}},
        "op_rb2_w": {"attributes": {"args": [_ref("param::resblock.2.convs1.0.weight")]}},
        "op_rb0_revisit": {"attributes": {"args": [_ref("param::resblock.0.convs2.0.weight")]}},
        "op_sr1_revisit": {"attributes": {"args": [_ref("param::source_resblock.1.convs2.0.weight")]}},
        "op_head": {"attributes": {"args": [_ref("param::conv_post.weight")]}},
    }
    return order, ops


def test_block_key_of_separates_families_sharing_a_number():
    assert block_key_of("resblock.1.convs1.0.weight") == ("resblock.", 1)
    assert block_key_of("source_resblock.1.convs1.0.weight") == ("source_resblock.", 1)
    assert block_key_of("param::resblock.1.convs1.0.weight") == ("resblock.", 1)
    assert block_key_of("buffer::source_resblock.1.bias") == ("source_resblock.", 1)
    assert block_key_of("blocks.1.attn.q.weight") == ("blocks.", 1)
    assert block_key_of("vace_blocks.1.attn.q.weight") == ("vace_blocks.", 1)
    assert block_key_of("double_blocks.0.w") == ("double_blocks.", 0)
    assert block_key_of("single_blocks.0.w") == ("single_blocks.", 0)
    assert block_key_of("model.layers.12.self_attn.q_proj.weight") == ("model.layers.", 12)
    assert block_key_of("embed_tokens.weight") is None
    assert block_key_of("param::lm_head.weight") is None
    assert is_block_key("resblock.0.w") is True
    assert is_block_key("source_resblock.0.w") is True
    assert is_block_key("conv_pre.weight") is False


def test_block_parser_and_zero3_window_keep_resblock_and_source_resblock_separate(tmp_path):
    from nbxtensor.dtype import itemsize as nbx_dtypes

    # 3 resblocks (4 MiB each) + 2 source_resblocks (2 MiB each) + 1 non-block (1 MiB)
    mib = 1024 * 1024
    header = {
        "__metadata__": {"format": "pt"},
        "resblock.0.w": {"dtype": "F32", "shape": [mib], "data_offsets": [0, 4 * mib]},
        "resblock.1.w": {"dtype": "F32", "shape": [mib], "data_offsets": [0, 4 * mib]},
        "resblock.2.w": {"dtype": "F32", "shape": [mib], "data_offsets": [0, 4 * mib]},
        "source_resblock.0.w": {"dtype": "F32", "shape": [mib // 2], "data_offsets": [0, 2 * mib]},
        "source_resblock.1.w": {"dtype": "F32", "shape": [mib // 2], "data_offsets": [0, 2 * mib]},
        "conv_pre.weight": {"dtype": "F32", "shape": [mib // 4], "data_offsets": [0, mib]},
    }
    index = {
        "dtype": "float32",
        "tensors": {k: {"dtype": "float32", "shape": v["shape"]} for k, v in header.items() if k != "__metadata__"},
    }
    container = _make_container(tmp_path, header, index)

    branches = [("triton", nbx_dtypes)]
    if _has_torch():
        from neurobrix.pytorch import torch_dtypes
        branches.append(("pytorch", torch_dtypes))

    for branch, dtypes in branches:
        bp = importlib.import_module(f"neurobrix.{branch}.prism.block_parser")
        z3w = importlib.import_module(f"neurobrix.{branch}.prism.zero3_window")
        shards = bp.parse_blocks(container, "hift", dtypes)
        idx = bp.parse_blocks_from_index(container, "hift", dtypes)
        assert shards == idx
        assert set(shards["blocks"].keys()) == {
            ("resblock.", 0), ("resblock.", 1), ("resblock.", 2),
            ("source_resblock.", 0), ("source_resblock.", 1),
        }
        assert shards["non_block_keys"] == ["conv_pre.weight"]
        # Window = 2 largest individual blocks = 4 + 4 = 8 MiB (never 6 + 6 = 12 MiB merged!)
        assert z3w.zero3_window_mb(shards, resident_mb=None) == pytest.approx(8.0)


def test_sequential_view_and_compiled_sequences_assign_exact_op_indices():
    order, ops = _interleaved_graph()
    view = SequentialWeightView(order, ops)
    blocks = view.get_op_blocks()

    # Execution order of first appearance:
    # 0: source_resblock.0 (ops 1, 2)
    # 1: resblock.0        (ops 3, 4, 9)  <-- revisited at op 9!
    # 2: resblock.1        (op 5)
    # 3: source_resblock.1 (ops 6, 7)
    # 4: resblock.2        (op 8)
    # -1: non-block        (ops 0, 10)
    assert blocks[0]["block_key"] == ("source_resblock.", 0)
    assert blocks[0]["op_indices"] == [1, 2]
    assert blocks[1]["block_key"] == ("resblock.", 0)
    assert blocks[1]["op_indices"] == [3, 4, 9]
    assert blocks[2]["block_key"] == ("resblock.", 1)
    assert blocks[2]["op_indices"] == [5]
    assert blocks[3]["block_key"] == ("source_resblock.", 1)
    assert blocks[3]["op_indices"] == [6, 7, 10]
    assert blocks[4]["block_key"] == ("resblock.", 2)
    assert blocks[4]["op_indices"] == [8]
    assert blocks[-1]["op_indices"] == [0, 11]

    # Building op_to_block from real_blocks must NOT let block 1's revisit at op 9
    # overwrite ops 5, 6, 7, 8!
    real_blocks = {b: e for b, e in blocks.items() if b >= 0}
    strat = TritonZero3Strategy(TritonStrategyContext(strategy_name="zero3", allocations={}))
    op_to_block = strat._build_op_to_block(real_blocks)
    assert op_to_block == {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 3, 7: 3, 8: 4, 9: 1, 10: 3}
    assert 0 not in op_to_block and 11 not in op_to_block

    # Verify TritonSequence.get_op_blocks() directly on minimal compiled ops
    from neurobrix.triton.sequence import TritonSequence

    tseq = TritonSequence.__new__(TritonSequence)
    tseq._op_blocks_cache = None
    tid_to_slot = {}
    t_ops = []
    for uid in order:
        w_slots = []
        for arg in ops[uid]["attributes"]["args"]:
            tid = arg["tensor_id"]
            if tid.startswith(("param::", "buffer::")):
                slot = tid_to_slot.setdefault(tid, len(tid_to_slot))
                w_slots.append(slot)
        t_ops.append(SimpleNamespace(weight_input_slots=w_slots))
    tseq._tid_to_slot = tid_to_slot
    tseq._ops = t_ops
    assert tseq.get_op_blocks() == blocks

    if _has_torch():
        from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

        cseq = CompiledSequence.__new__(CompiledSequence)
        cseq._op_blocks_cache = None
        cseq._slot_to_tensor_id = {s: t for t, s in tid_to_slot.items()}
        cseq._ops = t_ops
        assert cseq.get_op_blocks() == blocks


def test_single_family_model_keeps_identical_block_ordinals():
    order = ["emb", "l0_q", "l0_o", "l1_q", "l2_q", "head"]
    ops = {
        "emb": {"attributes": {"args": [_ref("param::model.embed_tokens.weight")]}},
        "l0_q": {"attributes": {"args": [_ref("param::model.layers.0.self_attn.q_proj.weight")]}},
        "l0_o": {"attributes": {"args": [_ref("t0")]}},
        "l1_q": {"attributes": {"args": [_ref("param::model.layers.1.self_attn.q_proj.weight")]}},
        "l2_q": {"attributes": {"args": [_ref("param::model.layers.2.self_attn.q_proj.weight")]}},
        "head": {"attributes": {"args": [_ref("param::lm_head.weight")]}},
    }
    blocks = SequentialWeightView(order, ops).get_op_blocks()
    assert sorted(b for b in blocks if b >= 0) == [0, 1, 2]
    assert blocks[0]["op_indices"] == [1, 2]
    assert blocks[1]["op_indices"] == [3]
    assert blocks[2]["op_indices"] == [4]
    assert blocks[-1]["op_indices"] == [0, 5]


def test_async_prefetcher_handles_non_monotonic_and_revisiting_transitions():
    p = AsyncLayerPrefetcher(prefetch_depth=2, device="cpu")
    # Tuple keys in non-sorted execution order
    keys = [("source_resblock.", 0), ("resblock.", 0), ("resblock.", 1), ("source_resblock.", 1)]
    assert p.next_keys(keys, ("source_resblock.", 0)) == [("resblock.", 0), ("resblock.", 1)]
    assert p.next_keys(keys, ("resblock.", 1)) == [("source_resblock.", 1)]
    assert p.next_keys(keys, ("source_resblock.", 1)) == []

    # Execution-order transitions with revisit of block 0 after resident block 1
    transitions = [(1, 0), (5, 2), (6, 3), (8, 4), (9, 0)]
    p1 = AsyncLayerPrefetcher(prefetch_depth=1, device="cpu")
    assert p1.next_keys_after(transitions, 1) == [2]
    assert p1.next_keys_after(transitions, 5) == [3]
    assert p1.next_keys_after(transitions, 6) == [4]
    assert p1.next_keys_after(transitions, 8) == [0]
    assert p1.next_keys_after(transitions, 9) == []


class _FakeTritonTensor:
    def __init__(self, nbytes: int, kind: str = "cpu", name: str = ""):
        self._nbytes = nbytes
        self.device = SimpleNamespace(kind=kind)
        self.name = name
        self.is_cpu = (kind == "cpu")
        self.is_pinned = False

    def nbytes(self) -> int:
        return self._nbytes

    def to_device(self, dev_idx: int):
        return _FakeTritonTensor(self._nbytes, kind="cuda", name=self.name)

    def to(self, dev: str, **kwargs):
        return _FakeTritonTensor(self._nbytes, kind="cpu" if dev == "cpu" else "cuda", name=self.name)


def test_triton_zero3_ratchet_interleaved_and_revisiting_bounds_window(monkeypatch):
    order, ops = _interleaved_graph()
    view = SequentialWeightView(order, ops)
    # 4 MiB for resblock.*, 2 MiB for source_resblock.*, 1 MiB for non-block
    mib = 1024 * 1024
    weights = {
        "conv_pre.weight": _FakeTritonTensor(mib, "cpu", "conv_pre.weight"),
        "conv_post.weight": _FakeTritonTensor(mib, "cpu", "conv_post.weight"),
        "source_resblock.0.convs1.0.weight": _FakeTritonTensor(2 * mib, "cpu", "sr0"),
        "resblock.0.convs1.0.weight": _FakeTritonTensor(4 * mib, "cpu", "rb0a"),
        "resblock.0.convs2.0.weight": _FakeTritonTensor(4 * mib, "cpu", "rb0b"),
        "resblock.1.convs1.0.weight": _FakeTritonTensor(4 * mib, "cpu", "rb1"),
        "source_resblock.1.convs1.0.weight": _FakeTritonTensor(2 * mib, "cpu", "sr1a"),
        "source_resblock.1.convs2.0.weight": _FakeTritonTensor(2 * mib, "cpu", "sr1b"),
        "resblock.2.convs1.0.weight": _FakeTritonTensor(4 * mib, "cpu", "rb2"),
    }
    store = {f"param::{k}": v for k, v in weights.items()}
    view.bind_store(store)

    executor = SimpleNamespace(_weights=weights, _triton_seq=view, _compiled_seq=None)
    ctx = TritonStrategyContext(
        strategy_name="zero3",
        allocations={"hift": {"device": "zero3:cuda:0", "resident_weight_mb": 0.0}},
        residency_plan={"prefetch_depth": 1},
    )
    strat = TritonZero3Strategy(ctx)
    from nbxtensor.memory import block_upload
    monkeypatch.setattr(block_upload, "wait_device", lambda: None)
    monkeypatch.setattr(block_upload, "drop_upload_events", lambda _evs: None)
    view.materialize_slots_depending_on = lambda _slots: 0

    peak_streamed_bytes = 0
    for op_idx, uid in enumerate(order):
        strat.step_ratchet_op("hift", executor, op_idx)
        state = strat._ratchet["hift"]
        # Every weighted op belonging to a real block must find its weights on GPU right now!
        for arg in ops[uid]["attributes"]["args"]:
            tid = arg["tensor_id"]
            if tid.startswith("param::") and block_key_of(tid) is not None:
                assert store[tid].device.kind == "cuda", f"op {op_idx} ({uid}) weight {tid} still on CPU!"
        live_bytes = sum(
            t.nbytes()
            for b, moved in state["gpu_cache"].items()
            if b >= 0 and b not in state["resident"]
            for t in moved.values()
        )
        peak_streamed_bytes = max(peak_streamed_bytes, live_bytes)

    # Window = 2 largest blocks: resblock.0 (8 MiB: 2 weights) + resblock.1 (4 MiB) = 12 MiB
    assert state["window_bytes"] == 12 * mib
    assert peak_streamed_bytes <= state["window_bytes"]


@pytest.mark.skipif(not _has_torch(), reason="torch not installed")
def test_pytorch_zero3_ratchet_interleaved_and_revisiting_bounds_window(monkeypatch):
    import torch
    from neurobrix.pytorch.strategies.base import StrategyContext as PtStrategyContext
    from neurobrix.pytorch.strategies.zero3 import Zero3Strategy as PtZero3Strategy

    order, ops = _interleaved_graph()
    view = SequentialWeightView(order, ops)
    weights = {
        "conv_pre.weight": torch.zeros(16, dtype=torch.float32),
        "conv_post.weight": torch.zeros(16, dtype=torch.float32),
        "source_resblock.0.convs1.0.weight": torch.zeros(32, dtype=torch.float32),
        "resblock.0.convs1.0.weight": torch.zeros(64, dtype=torch.float32),
        "resblock.0.convs2.0.weight": torch.zeros(64, dtype=torch.float32),
        "resblock.1.convs1.0.weight": torch.zeros(64, dtype=torch.float32),
        "source_resblock.1.convs1.0.weight": torch.zeros(32, dtype=torch.float32),
        "source_resblock.1.convs2.0.weight": torch.zeros(32, dtype=torch.float32),
        "resblock.2.convs1.0.weight": torch.zeros(64, dtype=torch.float32),
    }
    store = {f"param::{k}": v for k, v in weights.items()}
    view.bind_store(store)
    view.materialize_slots_depending_on = lambda _slots: 0

    executor = SimpleNamespace(_weights=weights, _compiled_seq=view, _triton_seq=None)
    ctx = PtStrategyContext(
        strategy_name="zero3",
        allocations={"hift": {"device": "zero3:cuda:0", "resident_weight_mb": 0.0}},
    )
    strat = PtZero3Strategy(ctx)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _idx=None: None)

    promoted_ids = set()

    def _track_prefetch(state, bidx, is_triton):
        if bidx in state["gpu_cache"]:
            return
        entry = state["blocks"].get(bidx)
        if entry:
            moved = {
                tid: state["cpu_originals"][tid].clone()
                for tid in entry["weight_tensor_ids"]
                if tid in state["cpu_originals"]
            }
            state["gpu_cache"][bidx] = moved
            promoted_ids.update(id(t) for t in moved.values())

    strat._prefetch_block = _track_prefetch

    peak_streamed_bytes = 0
    for op_idx, uid in enumerate(order):
        strat.step_ratchet_op("hift", executor, op_idx)
        state = strat._ratchet["hift"]
        for arg in ops[uid]["attributes"]["args"]:
            tid = arg["tensor_id"]
            if tid.startswith("param::") and block_key_of(tid) is not None:
                assert id(store[tid]) in promoted_ids, f"op {op_idx} ({uid}) weight {tid} not promoted!"
        live_bytes = sum(
            t.numel() * t.element_size()
            for b, moved in state["gpu_cache"].items()
            if b >= 0 and b not in state["resident"]
            for t in moved.values()
        )
        peak_streamed_bytes = max(peak_streamed_bytes, live_bytes)

    assert peak_streamed_bytes <= state["window_bytes"]


@pytest.mark.skipif(not _has_torch(), reason="torch not installed")
def test_pytorch_unsqueeze_view_then_add_survives_weight_eviction():
    import torch
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence

    cseq = CompiledSequence.__new__(CompiledSequence)
    w = torch.arange(128, dtype=torch.float32)
    view = w.unsqueeze(0).unsqueeze(-1)  # shape (1, 128, 1), shares storage with w
    act = torch.ones((1, 128, 1), dtype=torch.float32)
    cseq._arena = [w, view, act]

    assert cseq.materialize_slots_depending_on([0]) == 1
    assert cseq._arena[1] is not view
    assert cseq._arena[1].untyped_storage().data_ptr() != w.untyped_storage().data_ptr()
    # Evict weight slot and overwrite original storage to prove independence
    w.zero_()
    cseq._arena[0] = None
    out = torch.add(cseq._arena[2], cseq._arena[1])
    expected = torch.arange(128, dtype=torch.float32).reshape(1, 128, 1) + 1.0
    assert torch.equal(out, expected)


def test_triton_unsqueeze_view_then_add_survives_weight_eviction(needs_device):
    from nbxtensor import Tensor
    from neurobrix.triton.sequence import TritonSequence

    w_np = np.arange(128, dtype=np.float32)
    w = Tensor.from_numpy(w_np)
    view = w.unsqueeze(0).unsqueeze(-1)  # shape (1, 128, 1), aliases w
    act = Tensor.from_numpy(np.ones((1, 128, 1), dtype=np.float32))

    tseq = TritonSequence.__new__(TritonSequence)
    tseq._arena = [w, view, act]
    assert tseq.materialize_slots_depending_on([0]) == 1
    assert tseq._arena[1] is not view
    assert tseq._arena[1].storage_root() is tseq._arena[1]
    tseq._arena[0] = None
    out = tseq._arena[2] + tseq._arena[1]
    np.testing.assert_allclose(out.numpy(), w_np.reshape(1, 128, 1) + 1.0)
