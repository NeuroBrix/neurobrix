"""Cardless CPU unit tests for Lot C1 (#4256):
1. `SSDReadaheadRing` (both PyTorch and Triton twins): bounded ring, `posix_fadvise`,
   NeuroTax `order_keys_for_first_read`, zero dead weights, BF16->FP16 host conversion,
   `pinned_cap_mb` budget, Metal/MPS unified-memory inertness, clean close.
2. NeuroTax `weight_residency_tier` priority in `Zero3Strategy._select_resident_weights`
   (non-block -> Tier 0 -> Tier 1 -> Tier 2 -> Tier 3, Sana budget cap, partial-block
   residency across multi-pass decode).
3. `pytorch/strategies/async_prefetch.py` parity with `triton/strategies/async_prefetch.py`.
4. Full 3-tier dense cascade (`SSD -> RAM ring (L+1, L+2) -> VRAM (L)`) in `Zero3Strategy`
   for both branches producing bit-identical output bytes vs synchronous execution.
"""
from __future__ import annotations

import importlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from neurobrix.triton.sequential import SequentialWeightView
from neurobrix.triton.strategies.base import StrategyContext as TritonStrategyContext
from neurobrix.triton.strategies.zero3 import Zero3Strategy as TritonZero3Strategy


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _write_safetensors(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> Path:
    """Write a minimal valid safetensors shard from `{name: (sf_dtype, shape, raw_bytes)}`."""
    header: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    payloads: List[bytes] = []
    for name, (sf_dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": sf_dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in payloads:
            f.write(chunk)
    return path


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype(np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16).tobytes()


def _branches() -> List[str]:
    return ["triton", "pytorch"] if _has_torch() else ["triton"]


# ---------------------------------------------------------------------------
# 1. SSDReadaheadRing: NeuroTax ordering, zero dead weights, BF16->FP16,
#    bounded ring, pinned cap, Metal/MPS inertness, advise helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", _branches())
def test_ssd_readahead_scan_orders_by_neurotax_and_skips_dead_weights(tmp_path, branch):
    mod = importlib.import_module(f"neurobrix.{branch}.strategies.ssd_readahead")
    rng = np.random.default_rng(42)
    w_f32 = lambda n: rng.standard_normal(n).astype(np.float32).tobytes()

    # Written in scrambled order + includes a dead weight not consumed by any graph op.
    shard = _write_safetensors(
        tmp_path / "shard_000.safetensors",
        {
            "head.weight": ("F32", (4,), w_f32(4)),
            "model.block.1.ffn.ffn_gate.weight": ("F32", (4,), w_f32(4)),
            "dead_unused_shard_weight.weight": ("F32", (16,), w_f32(16)),
            "model.block.0.attn.query.weight": ("F32", (4,), w_f32(4)),
            "model.block.0.input_norm.weight": ("F32", (4,), w_f32(4)),
            "token_embed.weight": ("F32", (4,), w_f32(4)),
            "model.block.1.input_norm.weight": ("F32", (4,), w_f32(4)),
        },
    )

    consumed = [
        "param::head.weight",
        "param::model.block.1.ffn.ffn_gate.weight",
        "param::model.block.0.attn.query.weight",
        "param::model.block.0.input_norm.weight",
        "param::token_embed.weight",
        "param::model.block.1.input_norm.weight",
    ]
    spans = mod.scan_shard_spans([str(shard)], keys=consumed, order_by_neurotax=True)
    assert "dead_unused_shard_weight.weight" not in spans
    assert "param::dead_unused_shard_weight.weight" not in spans
    keys_order = list(spans.keys())
    assert keys_order == [
        "param::token_embed.weight",
        "param::model.block.0.input_norm.weight",
        "param::model.block.0.attn.query.weight",
        "param::model.block.1.input_norm.weight",
        "param::model.block.1.ffn.ffn_gate.weight",
        "param::head.weight",
    ]


@pytest.mark.parametrize("branch", _branches())
def test_ssd_readahead_ring_prefetch_acquire_bf16_to_fp16_and_ring_bound(tmp_path, branch):
    mod = importlib.import_module(f"neurobrix.{branch}.strategies.ssd_readahead")
    vals = {
        b: np.array([[1.0 + b, -2.5], [3.25, 0.5 + b]], dtype=np.float32)
        for b in range(4)
    }
    shard = _write_safetensors(
        tmp_path / "bf16.safetensors",
        {
            f"model.block.{b}.ffn.ffn_gate.weight": ("BF16", (2, 2), _f32_to_bf16_bytes(vals[b]))
            for b in range(4)
        },
    )
    target_dtypes = {f"model.block.{b}.ffn.ffn_gate.weight": "float16" for b in range(4)}
    spans = mod.scan_shard_spans([str(shard)], target_dtypes=target_dtypes, order_by_neurotax=True)

    assert mod.advise_willneed(str(shard), 0, 0) is False
    assert mod.advise_dontneed(str(shard), 0, 0) is False
    first_sp = next(iter(spans.values()))
    assert isinstance(mod.advise_willneed(first_sp.shard_path, first_sp.offset, first_sp.nbytes), bool)
    assert isinstance(mod.advise_dontneed(first_sp.shard_path, first_sp.offset, first_sp.nbytes), bool)

    with mod.SSDReadaheadRing(max_slots=2, pinned_cap_mb=0.0, device="cuda:0", unified_memory=False) as ring:
        assert ring.active is True
        for b in range(4):
            sp = spans[f"model.block.{b}.ffn.ffn_gate.weight"]
            if b + 1 < 4:
                nxt_sp = spans[f"model.block.{b + 1}.ffn.ffn_gate.weight"]
                ring.prefetch(b + 1, [nxt_sp])
            loaded = ring.acquire(b, [sp])
            t = loaded[sp.key]
            arr = t.numpy() if branch == "triton" else t.cpu().numpy()
            assert arr.dtype == np.float16
            expected = vals[b].astype(np.float16)
            np.testing.assert_array_equal(arr, expected)
            assert len(ring) <= ring.max_slots
            ring.release(b)
        st = ring.stats()
        assert st["prefetched"] == 3
        assert st["sync_reads"] == 1
        assert st["slots_used"] == 0


@pytest.mark.parametrize("branch", _branches())
def test_ssd_readahead_ring_is_inert_on_metal_unified_and_zero_slots(tmp_path, branch):
    mod = importlib.import_module(f"neurobrix.{branch}.strategies.ssd_readahead")
    shard = _write_safetensors(
        tmp_path / "m.safetensors",
        {"model.block.0.ffn.ffn_gate.weight": ("F32", (4,), np.ones(4, dtype=np.float32).tobytes())},
    )
    sp = mod.scan_shard_spans([str(shard)])["model.block.0.ffn.ffn_gate.weight"]

    with pytest.raises(ValueError):
        mod.SSDReadaheadRing(max_slots=-1)
    with pytest.raises(ValueError):
        mod.SSDReadaheadRing(pinned_cap_mb=-0.5)

    for kwargs in (
        {"max_slots": 2, "device": "mps:0"},
        {"max_slots": 2, "device": "metal:0"},
        {"max_slots": 2, "device": "cuda:0", "backend_name": "metal"},
        {"max_slots": 2, "device": "cuda:0", "unified_memory": True},
        {"max_slots": 0, "device": "cuda:0", "unified_memory": False},
    ):
        ring = mod.SSDReadaheadRing(**kwargs)
        assert ring.active is False
        assert ring.prefetch(0, [sp]) is False
        assert ring._executor is None
        assert len(ring) == 0
        loaded = ring.acquire(0, [sp])
        assert sp.key in loaded
        assert len(ring) == 0
        ring.close()


# ---------------------------------------------------------------------------
# 2. NeuroTax Tier 0 / Tier 1 priority in Zero3Strategy._select_resident_weights
# ---------------------------------------------------------------------------

class _FakeWeight:
    def __init__(self, nbytes: int, kind: str = "cpu"):
        self._nbytes = nbytes
        self.device = SimpleNamespace(kind=kind, type=kind)

    def nbytes(self) -> int:
        return self._nbytes

    def numel(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return 1


@pytest.mark.parametrize("branch", _branches())
def test_zero3_neurotax_tier_0_and_1_priority_across_all_blocks(branch):
    z3_mod = importlib.import_module(f"neurobrix.{branch}.strategies.zero3")
    Z3 = z3_mod.Zero3Strategy

    # 3 blocks; each block has:
    # - Tier 0: input_norm (100B), router (100B), e_score_correction_bias (100B) = 300B
    # - Tier 1: attn.query (500B), shared_expert.up (500B) = 1000B
    # - Tier 2: ffn.ffn_gate (4000B)
    # Non-block: token_embed (200B), time_embed (200B) = 400B
    nonblock = {
        "weight_tensor_ids": ["param::token_embed.weight", "param::time_embed.weight"],
    }
    real_blocks: Dict[int, Dict[str, Any]] = {}
    cpu_originals: Dict[str, Any] = {
        "param::token_embed.weight": _FakeWeight(200),
        "param::time_embed.weight": _FakeWeight(200),
    }
    for b in range(3):
        tids = [
            f"param::model.block.{b}.input_norm.weight",
            f"param::model.block.{b}.ffn.router.weight",
            f"param::model.block.{b}.ffn.e_score_correction_bias",
            f"param::model.block.{b}.attn.query.weight",
            f"param::model.block.{b}.ffn.shared_expert.up.weight",
            f"param::model.block.{b}.ffn.ffn_gate.weight",
        ]
        real_blocks[b] = {"weight_tensor_ids": tids}
        cpu_originals[tids[0]] = _FakeWeight(100)
        cpu_originals[tids[1]] = _FakeWeight(100)
        cpu_originals[tids[2]] = _FakeWeight(100)
        cpu_originals[tids[3]] = _FakeWeight(500)
        cpu_originals[tids[4]] = _FakeWeight(500)
        cpu_originals[tids[5]] = _FakeWeight(4000)

    # Budget = 400 (nonblock) + 3*300 (all Tier 0 = 900) + 2*1000 (Tier 1 for blocks 0 and 1 = 2000) = 3300B
    whole, partial_tids, spent = Z3._select_resident_weights(nonblock, real_blocks, cpu_originals, budget=3300)
    assert whole == {-1}
    assert spent == 3300
    for b in range(3):
        assert f"param::model.block.{b}.input_norm.weight" in partial_tids
        assert f"param::model.block.{b}.ffn.router.weight" in partial_tids
        assert f"param::model.block.{b}.ffn.e_score_correction_bias" in partial_tids
        assert f"param::model.block.{b}.ffn.ffn_gate.weight" not in partial_tids
    for b in (0, 1):
        assert f"param::model.block.{b}.attn.query.weight" in partial_tids
        assert f"param::model.block.{b}.ffn.shared_expert.up.weight" in partial_tids
    assert "param::model.block.2.attn.query.weight" not in partial_tids

    # _two_largest_streamed_bytes excludes resident Tier 0/1 weights
    win = z3_mod._two_largest_streamed_bytes(real_blocks, whole, cpu_originals, partial_tids)
    assert win == 9000

    # Budget = 400 + 900 + 3000 + 4000 = 8300B -> block 0 becomes whole resident!
    whole2, partial2, spent2 = Z3._select_resident_weights(nonblock, real_blocks, cpu_originals, budget=8300)
    assert whole2 == {-1, 0}
    assert spent2 == 8300
    assert "param::model.block.0.ffn.ffn_gate.weight" not in partial2
    assert "param::model.block.1.input_norm.weight" in partial2
    assert "param::model.block.2.attn.query.weight" in partial2


# ---------------------------------------------------------------------------
# 3. PyTorch AsyncLayerPrefetcher parity with Triton AsyncLayerPrefetcher
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="torch not installed")
def test_pytorch_async_layer_prefetcher_parity():
    from neurobrix.pytorch.strategies.async_prefetch import (
        AsyncLayerPrefetcher as PtPrefetcher,
        resolve_prefetch_depth as pt_resolve,
    )

    assert pt_resolve(None) == 0
    assert pt_resolve(None, default=1) == 1
    assert pt_resolve({"prefetch_depth": 2}) == 2
    with pytest.raises(ValueError):
        PtPrefetcher(prefetch_depth=-1)

    events_log: List[Tuple[Any, ...]] = []

    class _FakeEvent:
        def __init__(self, eid: int):
            self.eid = eid

        def wait(self):
            events_log.append(("wait", self.eid))

        def close(self):
            events_log.append(("close_ev", self.eid))

    class _FakeStream:
        def __init__(self, dev_idx: int):
            self.cuda_stream = 700 + dev_idx
            self._next_ev = 1

        def __enter__(self):
            events_log.append(("enter_stream", self.cuda_stream))
            return self

        def __exit__(self, *a):
            events_log.append(("exit_stream", self.cuda_stream))
            return False

        def mark(self):
            ev = _FakeEvent(self._next_ev)
            self._next_ev += 1
            events_log.append(("mark", ev.eid))
            return ev

        def close(self):
            events_log.append(("close_stream", self.cuda_stream))

    class _FakeTorchTensor:
        def __init__(self, name: str, pinned: bool = True, cpu: bool = True):
            self.name = name
            self._pinned = pinned
            self.device = SimpleNamespace(type="cpu" if cpu else "cuda")

        def is_pinned(self) -> bool:
            return self._pinned

        def to(self, target, non_blocking=False):
            events_log.append(("to", self.name, str(target), bool(non_blocking)))
            return _FakeTorchTensor(f"{self.name}@{target}", pinned=False, cpu=False)

    for dev, backend in [("mps:0", "mps"), ("metal:0", None), ("cuda:0", "metal"), ("cpu", "cuda")]:
        called = []
        p = PtPrefetcher(prefetch_depth=2, device=dev, stream_factory=lambda i: called.append(i), backend_name=backend)
        assert p.copy_stream_handle == 0
        assert called == []
        p.close()

    with PtPrefetcher(prefetch_depth=2, device="cuda:1", stream_factory=_FakeStream, backend_name="cuda") as p:
        assert p.copy_stream_handle == 701
        assert p.next_keys([0, 1, 2, 3], 0) == [1, 2]
        assert p.next_keys_after([(1, 0), (3, 1), (5, 2)], 1) == [1, 2]

        moved = p.prefetch(1, {"w": _FakeTorchTensor("l1.w", pinned=True), "none": None})
        assert moved["w"].name == "l1.w@cuda:1"
        assert ("to", "l1.w", "cuda:1", True) in events_log
        assert ("mark", 1) in events_log
        p.await_layer(1)
        assert ("wait", 1) in events_log
        assert ("close_ev", 1) in events_log
    assert ("close_stream", 701) in events_log


# ---------------------------------------------------------------------------
# 4. Full 3-tier dense cascade (SSD -> RAM ring -> VRAM) bit-identical proof
# ---------------------------------------------------------------------------

def _build_4block_graph_and_shard(tmp_path: Path):
    """4-block residual graph with Tier 0 norm, Tier 1 attn, Tier 2 ffn + 1 unused dead weight in shard."""
    rng = np.random.default_rng(1234)
    raw_weights: Dict[str, np.ndarray] = {}
    shard_entries: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {
        "dead_unused.weight": ("F32", (8, 8), rng.standard_normal((8, 8)).astype(np.float32).tobytes()),
    }
    order: List[str] = []
    ops: Dict[str, Dict[str, Any]] = {}
    for b in range(4):
        for suffix, shape in (
            ("input_norm.weight", (8,)),
            ("attn.query.weight", (8, 8)),
            ("ffn.ffn_gate.weight", (8, 8)),
        ):
            k = f"model.block.{b}.{suffix}"
            arr = rng.standard_normal(shape).astype(np.float32) * 0.25
            raw_weights[k] = arr
            shard_entries[k] = ("F32", shape, arr.tobytes())
            uid = f"op_b{b}_{suffix.split('.')[0]}"
            order.append(uid)
            ops[uid] = {"attributes": {"args": [{"type": "tensor", "tensor_id": f"param::{k}"}]}}
    shard = _write_safetensors(tmp_path / "dense_4block.safetensors", shard_entries)
    return order, ops, raw_weights, shard


def test_triton_zero3_three_tier_ssd_ring_cascade_bit_identical(tmp_path, monkeypatch):
    import nbxtensor
    from nbxtensor.memory import block_upload

    order, ops, raw_weights, shard = _build_4block_graph_and_shard(tmp_path)
    monkeypatch.setattr(block_upload, "wait_device", lambda: None)
    monkeypatch.setattr(block_upload, "drop_upload_events", lambda _evs: None)

    x_init = np.arange(16, dtype=np.float32).reshape(2, 8) * 0.1

    def _run(use_cascade: bool) -> Tuple[np.ndarray, Dict[str, Any]]:
        view = SequentialWeightView(order, ops)
        weights = {k: nbxtensor.from_numpy(v.copy(), device="cpu") for k, v in raw_weights.items()}
        store = {f"param::{k}": v for k, v in weights.items()}
        view.bind_store(store)
        view.materialize_slots_depending_on = lambda _slots: 0

        alloc: Dict[str, Any] = {
            "device": "zero3:cuda:0",
            "strategy": "zero3",
            "resident_weight_mb": (1152 / (1024 * 1024)) if use_cascade else 0.0,
        }
        if use_cascade:
            alloc["ssd_ring_slots"] = 2
            alloc["host_weight_budget_mb"] = 0.0
            alloc["shard_paths"] = [str(shard)]

        ctx = TritonStrategyContext(
            strategy_name="zero3",
            allocations={"lm": alloc},
            residency_plan={"prefetch_depth": 1 if use_cascade else 0},
        )
        strat = TritonZero3Strategy(ctx)
        monkeypatch.setattr(
            "neurobrix.triton.strategies.async_prefetch._transfer_sync",
            lambda t, _ds, _di: nbxtensor.from_numpy(t.numpy().copy(), device="cpu"),
        )
        monkeypatch.setattr(
            strat,
            "_install_resident_weights",
            lambda st: (
                st["resident_weight_gpu_cache"].update({
                    tid: nbxtensor.from_numpy(st["cpu_originals"][tid].numpy().copy(), device="cpu")
                    for tid in st["resident_weight_tids"]
                    if tid in st["cpu_originals"]
                })
                or st["seq"].rebind_partial(st["resident_weight_gpu_cache"])
            ),
        )

        executor = SimpleNamespace(_weights=weights, _triton_seq=view, _compiled_seq=None)
        outputs = []
        for _pass in range(2):
            h = x_init.copy()
            for op_idx, uid in enumerate(order):
                strat.step_ratchet_op("lm", executor, op_idx)
                tid = ops[uid]["attributes"]["args"][0]["tensor_id"]
                w_arr = store[tid].numpy()
                if w_arr.ndim == 1:
                    h = h * w_arr
                else:
                    h = h @ w_arr.T
            outputs.append(h)
            strat._reset_ratchet("lm")
        state = strat._ratchet["lm"]
        info = {
            "resident_tids": set(state.get("resident_weight_tids", ())),
            "ssd_spans_keys": {sp.key for sps in (state.get("ssd_spans_by_block") or {}).values() for sp in sps},
            "ssd_stats": state["ssd_ring"].stats() if state.get("ssd_ring") is not None else None,
            "cpu_originals_keys": set(state["cpu_originals"].keys()),
        }
        strat._uninstall("lm")
        assert np.array_equal(outputs[0], outputs[1])
        return outputs[0], info

    out_sync, _ = _run(use_cascade=False)
    out_cascade, cinfo = _run(use_cascade=True)
    np.testing.assert_array_equal(out_cascade, out_sync)
    assert "param::model.block.0.input_norm.weight" in cinfo["resident_tids"]
    assert "param::model.block.0.attn.query.weight" in cinfo["resident_tids"]
    assert "param::model.block.0.ffn.ffn_gate.weight" not in cinfo["resident_tids"]
    assert cinfo["ssd_spans_keys"] == {f"param::model.block.{b}.ffn.ffn_gate.weight" for b in range(4)}
    assert "dead_unused.weight" not in cinfo["ssd_spans_keys"]
    assert "param::model.block.0.ffn.ffn_gate.weight" not in cinfo["cpu_originals_keys"]
    assert cinfo["ssd_stats"]["prefetched"] >= 2


@pytest.mark.skipif(not _has_torch(), reason="torch not installed")
def test_pytorch_zero3_three_tier_ssd_ring_cascade_bit_identical(tmp_path, monkeypatch):
    import torch
    from neurobrix.pytorch.strategies.base import StrategyContext as PtStrategyContext
    from neurobrix.pytorch.strategies.zero3 import Zero3Strategy as PtZero3Strategy

    order, ops, raw_weights, shard = _build_4block_graph_and_shard(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _idx=None: None)
    monkeypatch.setattr(
        "neurobrix.pytorch.strategies.async_prefetch._transfer_sync",
        lambda t, _ds, _di: t.clone(),
    )

    x_init = torch.arange(16, dtype=torch.float32).reshape(2, 8) * 0.1

    def _run(use_cascade: bool) -> Tuple[torch.Tensor, Dict[str, Any]]:
        view = SequentialWeightView(order, ops)
        weights = {k: torch.from_numpy(v.copy()) for k, v in raw_weights.items()}
        store = {f"param::{k}": v for k, v in weights.items()}
        view.bind_store(store)
        view.materialize_slots_depending_on = lambda _slots: 0

        alloc: Dict[str, Any] = {
            "device": "zero3:cuda:0",
            "strategy": "zero3",
            "resident_weight_mb": (1152 / (1024 * 1024)) if use_cascade else 0.0,
        }
        if use_cascade:
            alloc["ssd_ring_slots"] = 2
            alloc["host_weight_budget_mb"] = 0.0
            alloc["shard_paths"] = [str(shard)]

        ctx = PtStrategyContext(
            strategy_name="zero3",
            allocations={"lm": alloc},
            residency_plan={"prefetch_depth": 1 if use_cascade else 0},
        )
        strat = PtZero3Strategy(ctx)
        monkeypatch.setattr(
            strat,
            "_install_resident_weights",
            lambda st: (
                st["resident_weight_gpu_cache"].update({
                    tid: st["cpu_originals"][tid].clone()
                    for tid in st["resident_weight_tids"]
                    if tid in st["cpu_originals"]
                })
                or st["seq"].rebind_partial(st["resident_weight_gpu_cache"])
            ),
        )

        executor = SimpleNamespace(_weights=weights, _compiled_seq=view, _triton_seq=None)
        outputs = []
        for _pass in range(2):
            h = x_init.clone()
            for op_idx, uid in enumerate(order):
                strat.step_ratchet_op("lm", executor, op_idx)
                tid = ops[uid]["attributes"]["args"][0]["tensor_id"]
                w_t = store[tid]
                if w_t.ndim == 1:
                    h = h * w_t
                else:
                    h = h @ w_t.T
            outputs.append(h)
            strat._reset_ratchet("lm")
        state = strat._ratchet["lm"]
        info = {
            "resident_tids": set(state.get("resident_weight_tids", ())),
            "ssd_spans_keys": {sp.key for sps in (state.get("ssd_spans_by_block") or {}).values() for sp in sps},
            "ssd_stats": state["ssd_ring"].stats() if state.get("ssd_ring") is not None else None,
            "cpu_originals_keys": set(state["cpu_originals"].keys()),
        }
        strat._uninstall("lm")
        assert torch.equal(outputs[0], outputs[1])
        return outputs[0], info

    out_sync, _ = _run(use_cascade=False)
    out_cascade, cinfo = _run(use_cascade=True)
    assert torch.equal(out_cascade, out_sync)
    assert "param::model.block.0.input_norm.weight" in cinfo["resident_tids"]
    assert "param::model.block.0.attn.query.weight" in cinfo["resident_tids"]
    assert "param::model.block.0.ffn.ffn_gate.weight" not in cinfo["resident_tids"]
    assert cinfo["ssd_spans_keys"] == {f"param::model.block.{b}.ffn.ffn_gate.weight" for b in range(4)}
    assert "dead_unused.weight" not in cinfo["ssd_spans_keys"]
    assert "param::model.block.0.ffn.ffn_gate.weight" not in cinfo["cpu_originals_keys"]
    assert cinfo["ssd_stats"]["prefetched"] >= 2


# ---------------------------------------------------------------------------
# 5. Mutant-killing tests: ring eviction without release (m4), pinned_cap_mb
#    cap & rollback & release (m5), Tier 0/1 preservation on _evict_block (m7),
#    and host_sync DMA barrier before ssd_ring.release
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", _branches())
def test_ssd_readahead_ring_evicts_oldest_when_full_without_release(tmp_path, branch):
    """Kills mutant m4: acquiring 3 slots into a max_slots=2 ring without calling release()
    must evict slot 0 and keep len(ring) == 2."""
    mod = importlib.import_module(f"neurobrix.{branch}.strategies.ssd_readahead")
    shard = _write_safetensors(
        tmp_path / "evict.safetensors",
        {
            f"model.block.{b}.ffn.ffn_gate.weight": ("F32", (4,), np.full(4, float(b), dtype=np.float32).tobytes())
            for b in range(3)
        },
    )
    spans = mod.scan_shard_spans([str(shard)], order_by_neurotax=True)
    with mod.SSDReadaheadRing(max_slots=2, pinned_cap_mb=0.0, device="cuda:0", unified_memory=False) as ring:
        for b in range(3):
            sp = spans[f"model.block.{b}.ffn.ffn_gate.weight"]
            ring.acquire(b, [sp])
            assert len(ring) <= 2
        assert len(ring) == 2
        assert 0 not in ring
        assert set(ring.cached_keys) == {1, 2}


@pytest.mark.parametrize("branch", _branches())
def test_ssd_readahead_ring_pinned_cap_enforced_released_and_exception_safe(tmp_path, monkeypatch, branch):
    """Kills mutant m5: pinned_cap_mb > 0 caps pinned bytes, returns budget on release(),
    and rolls back pinned_bytes_in_use if _pin_slot_tensors raises."""
    mod = importlib.import_module(f"neurobrix.{branch}.strategies.ssd_readahead")
    # Each tensor is 256 KiB (65536 float32) -> 0.25 MiB
    n_elems = 65536
    slot_bytes = n_elems * 4
    shard = _write_safetensors(
        tmp_path / "pin.safetensors",
        {
            f"model.block.{b}.ffn.ffn_gate.weight": ("F32", (n_elems,), np.zeros(n_elems, dtype=np.float32).tobytes())
            for b in range(3)
        },
    )
    spans = mod.scan_shard_spans([str(shard)], order_by_neurotax=True)

    pin_calls: List[int] = []

    def _fake_pin(tensors, device):
        pin_calls.append(len(tensors))
        return tensors, object(), slot_bytes

    monkeypatch.setattr(mod, "_pin_slot_tensors", _fake_pin)

    # Cap = 0.35 MiB: fits 1 slot (0.25 MiB), rejects 2nd slot (0.50 MiB > 0.35 MiB)
    with mod.SSDReadaheadRing(max_slots=3, pinned_cap_mb=0.35, device="cuda:0", unified_memory=False) as ring:
        ring.acquire(0, [spans["model.block.0.ffn.ffn_gate.weight"]])
        assert ring.stats()["pinned_bytes"] == slot_bytes
        assert len(pin_calls) == 1

        # 2nd slot exceeds cap -> stays pageable, _pin_slot_tensors not called
        ring.acquire(1, [spans["model.block.1.ffn.ffn_gate.weight"]])
        assert ring.stats()["pinned_bytes"] == slot_bytes
        assert len(pin_calls) == 1

        # Releasing slot 0 returns its pinned budget
        ring.release(0)
        assert ring.stats()["pinned_bytes"] == 0

        # Now slot 2 fits under cap and gets pinned
        ring.acquire(2, [spans["model.block.2.ffn.ffn_gate.weight"]])
        assert ring.stats()["pinned_bytes"] == slot_bytes
        assert len(pin_calls) == 2

        # Exception in _pin_slot_tensors must roll back reserved pinned_bytes
        ring.release(2)
        assert ring.stats()["pinned_bytes"] == 0
        monkeypatch.setattr(mod, "_pin_slot_tensors", lambda t, d: (_ for _ in ()).throw(RuntimeError("pin boom")))
        with pytest.raises(RuntimeError, match="pin boom"):
            ring.acquire(0, [spans["model.block.0.ffn.ffn_gate.weight"]])
        assert ring.stats()["pinned_bytes"] == 0


@pytest.mark.parametrize("branch", _branches())
def test_zero3_evict_block_preserves_tier_0_and_1_resident_weights(tmp_path, monkeypatch, branch):
    """Kills mutant m7: evicting block 0 must NOT evict or restore Tier 0/1 resident weights,
    while Tier 2 FFN is evicted and rebound to the 0-byte SSD placeholder."""
    order, ops, raw_weights, shard = _build_4block_graph_and_shard(tmp_path)
    view = SequentialWeightView(order, ops)
    view.materialize_slots_depending_on = lambda _slots: 0

    if branch == "triton":
        import nbxtensor
        from nbxtensor.memory import block_upload
        monkeypatch.setattr(block_upload, "wait_device", lambda: None)
        monkeypatch.setattr(block_upload, "drop_upload_events", lambda _evs: None)
        monkeypatch.setattr(
            "neurobrix.triton.strategies.async_prefetch._transfer_sync",
            lambda t, _ds, _di: nbxtensor.from_numpy(t.numpy().copy(), device="cpu"),
        )
        weights = {k: nbxtensor.from_numpy(v.copy(), device="cpu") for k, v in raw_weights.items()}
        ctx = TritonStrategyContext(
            strategy_name="zero3",
            allocations={"lm": {
                "device": "zero3:cuda:0",
                "strategy": "zero3",
                "resident_weight_mb": 1152 / (1024 * 1024),
                "ssd_ring_slots": 2,
                "host_weight_budget_mb": 0.0,
                "shard_paths": [str(shard)],
            }},
            residency_plan={"prefetch_depth": 1},
        )
        strat = TritonZero3Strategy(ctx)
        monkeypatch.setattr(
            strat,
            "_install_resident_weights",
            lambda st: (
                st["resident_weight_gpu_cache"].update({
                    tid: nbxtensor.from_numpy(st["cpu_originals"][tid].numpy().copy(), device="cpu")
                    for tid in st["resident_weight_tids"]
                    if tid in st["cpu_originals"]
                })
                or st["seq"].rebind_partial(st["resident_weight_gpu_cache"])
            ),
        )
        executor = SimpleNamespace(_weights=weights, _triton_seq=view, _compiled_seq=None)
    else:
        import torch
        from neurobrix.pytorch.strategies.base import StrategyContext as PtStrategyContext
        from neurobrix.pytorch.strategies.zero3 import Zero3Strategy as PtZero3Strategy
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda _idx=None: None)
        monkeypatch.setattr(
            "neurobrix.pytorch.strategies.async_prefetch._transfer_sync",
            lambda t, _ds, _di: t.clone(),
        )
        weights = {k: torch.from_numpy(v.copy()) for k, v in raw_weights.items()}
        ctx = PtStrategyContext(
            strategy_name="zero3",
            allocations={"lm": {
                "device": "zero3:cuda:0",
                "strategy": "zero3",
                "resident_weight_mb": 1152 / (1024 * 1024),
                "ssd_ring_slots": 2,
                "host_weight_budget_mb": 0.0,
                "shard_paths": [str(shard)],
            }},
            residency_plan={"prefetch_depth": 1},
        )
        strat = PtZero3Strategy(ctx)
        monkeypatch.setattr(
            strat,
            "_install_resident_weights",
            lambda st: (
                st["resident_weight_gpu_cache"].update({
                    tid: st["cpu_originals"][tid].clone()
                    for tid in st["resident_weight_tids"]
                    if tid in st["cpu_originals"]
                })
                or st["seq"].rebind_partial(st["resident_weight_gpu_cache"])
            ),
        )
        executor = SimpleNamespace(_weights=weights, _compiled_seq=view, _triton_seq=None)

    store = {f"param::{k}": v for k, v in weights.items()}
    view.bind_store(store)

    # Step through block 0 (ops 0..2) then enter block 1 (op 3) which evicts block 0
    for op_idx in range(4):
        strat.step_ratchet_op("lm", executor, op_idx)
    state = strat._ratchet["lm"]
    t0_tid = "param::model.block.0.input_norm.weight"
    t1_tid = "param::model.block.0.attn.query.weight"
    t2_tid = "param::model.block.0.ffn.ffn_gate.weight"
    # Tier 0 and Tier 1 of evicted block 0 MUST still point at resident_weight_gpu_cache (never restored to CPU)
    assert store[t0_tid] is state["resident_weight_gpu_cache"][t0_tid]
    assert store[t1_tid] is state["resident_weight_gpu_cache"][t1_tid]
    # Tier 2 FFN of evicted block 0 MUST be evicted to the 0-byte SSD placeholder
    assert store[t2_tid] is state["ssd_placeholder"]
    strat._uninstall("lm")


@pytest.mark.parametrize("branch", _branches())
def test_zero3_wait_for_block_host_syncs_before_ssd_ring_release(branch):
    """Verifies DMA safety: event.synchronize() MUST run before ssd_ring.release(bidx)
    even when compute_stream is non-None (prevents cudaHostUnregister during active H2D DMA)."""
    ap_mod = importlib.import_module(f"neurobrix.{branch}.strategies.async_prefetch")
    z3_mod = importlib.import_module(f"neurobrix.{branch}.strategies.zero3")
    log: List[str] = []

    class _Ev:
        def synchronize(self):
            log.append("event.synchronize")

        def wait(self):
            log.append("event.wait")

        def close(self):
            log.append("event.close")

    class _ComputeStream:
        def wait_event(self, ev):
            log.append("compute.wait_event")

        def after(self, ev):
            log.append("compute.after")

    class _FakeRing:
        def release(self, bidx):
            log.append(f"ring.release:{bidx}")

    p = ap_mod.AsyncLayerPrefetcher(prefetch_depth=0, device="cpu")
    p._events[0] = _Ev()
    p._buffers[0] = {}

    strat = object.__new__(z3_mod.Zero3Strategy)
    state = {
        "prefetcher": p,
        "compute_stream": _ComputeStream(),
        "ssd_ring": _FakeRing(),
        "ssd_spans_by_block": {0: [object()]},
        "block_events": {},
    }
    strat._wait_for_block(state, 0, is_triton=(branch == "triton"))
    assert "event.synchronize" in log
    assert "ring.release:0" in log
    assert log.index("event.synchronize") < log.index("ring.release:0")
