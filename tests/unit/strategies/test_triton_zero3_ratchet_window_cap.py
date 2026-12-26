"""Triton Zero3Strategy ratchet prefetch depth is capped at 1 block ahead.

Prism's `zero3_window_mb` (`triton/prism/zero3_window.py`) always prices a
2-block GPU window (1 active block + at most 1 prefetched block ahead), while
`ResidencyPlan.prefetch_depth` is computed from host RAM headroom and can be
>= 2 (e.g. 3 on a 256 GB host). Passing an uncapped depth to
`AsyncLayerPrefetcher` held up to 4 streamed blocks in VRAM at once (+2.4 GB
over budget on GLM-4.7-Flash warm_serve).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from nbxtensor.memory import block_upload as BU
from neurobrix.core.state.residency_tier import ResidencyPlan
from neurobrix.triton.strategies.zero3 import Zero3Strategy


class _FakeHostTensor:
    def __init__(self, name: str, nbytes: int = 1024):
        self.name = name
        self._nbytes = nbytes
        self.device = SimpleNamespace(kind="cpu")
        self.is_cpu = True

    def nbytes(self) -> int:
        return self._nbytes


class _FakeTritonSeq:
    def __init__(self, blocks: Dict[int, Dict[str, Any]]):
        self._blocks = blocks
        self.rebound: List[Dict[str, Any]] = []

    def get_op_blocks(self) -> Dict[int, Dict[str, Any]]:
        return self._blocks

    def rebind_partial(self, mapping: Dict[str, Any]) -> List[str]:
        self.rebound.append(dict(mapping))
        return list(mapping)

    def recompute_op_devices_for_slots(self, slots) -> None:
        pass

    def materialize_slots_depending_on(self, slots) -> None:
        pass


def _make_blocks_and_executor(n_blocks: int = 6):
    blocks: Dict[int, Dict[str, Any]] = {}
    weights: Dict[str, Any] = {}
    tensors: Dict[str, Any] = {}
    for b in range(n_blocks):
        tid = f"param::block.{b}.w"
        wname = f"block.{b}.w"
        blocks[b] = {
            "first_op": b * 2,
            "last_op": b * 2 + 1,
            "weight_tensor_ids": [tid],
        }
        tensors[tid] = {"weight_name": wname, "is_parameter": True}
        weights[wname] = _FakeHostTensor(wname, nbytes=1024 * 1024)
    seq = _FakeTritonSeq(blocks)
    executor = SimpleNamespace(
        _triton_seq=seq,
        _compiled_seq=None,
        _dag={"tensors": tensors},
        _weights=weights,
    )
    return blocks, executor


def _make_strategy(residency_plan: Any, resident_budget_mb: float = 0.0) -> Zero3Strategy:
    s = object.__new__(Zero3Strategy)
    s.exec_device = "cuda:0"
    s._ratchet = {}
    s._installed = {}
    s._loaded_components = set()
    s._pinned_components = set()
    s.context = SimpleNamespace(
        allocations={"model": {"strategy": "zero3", "resident_budget_mb": resident_budget_mb}},
        residency_plan=residency_plan,
        device_budgets={"cuda:0": 32000.0},
    )
    return s


@pytest.fixture
def patched_upload(monkeypatch):
    events: List[tuple] = []

    def upload_block(host, device, stream=0):
        events.append(("upload", sorted(host), device, stream))
        return {k: ("gpu", k) for k in host}, (77 if stream else None)

    monkeypatch.setattr(BU, "upload_block", upload_block)
    monkeypatch.setattr(BU, "wait_for_upload", lambda ev: events.append(("wait", ev)))
    monkeypatch.setattr(BU, "wait_device", lambda: events.append(("drain",)))
    monkeypatch.setattr(BU, "drop_upload_events", lambda evs: events.append(("drop", list(evs))))
    monkeypatch.setattr(BU, "close_copy_stream", lambda s, evs=(): events.append(("close", s, list(evs))))
    monkeypatch.setattr(BU, "open_copy_stream", lambda d: events.append(("open", d)) or 11)
    # Prevent AsyncLayerPrefetcher from opening a real CUDA stream on card-less CPU runs.
    from neurobrix.triton.strategies import async_prefetch as ap

    class _FakeStream:
        def __init__(self, dev_idx: int):
            self.dev_idx = dev_idx

        def __int__(self) -> int:
            return 11

        def close(self) -> None:
            pass

    monkeypatch.setattr(ap, "NBXStream", _FakeStream)
    return events


@pytest.mark.parametrize("raw_depth", [1, 2, 3, 8])
def test_triton_zero3_ratchet_caps_prefetch_depth_to_one_block_ahead(patched_upload, raw_depth):
    plan = ResidencyPlan(
        residency_tier="host_pinned",
        vram_budget_mb=32000.0,
        host_pinned_budget_mb=180000.0,
        peer_spill_allowed=False,
        interconnect_bandwidth_gbps=15.0,
        prefetch_depth=raw_depth,
    )
    _, executor = _make_blocks_and_executor(n_blocks=6)
    strategy = _make_strategy(plan, resident_budget_mb=0.0)

    state = strategy._build_ratchet_state("model", executor)
    assert state is not None
    assert state["prefetch_depth"] == 1
    assert state["prefetcher"].prefetch_depth == 1
    assert state["streamed"] == [0, 1, 2, 3, 4, 5]

    max_streamed_in_gpu_cache = 0
    for b in range(6):
        strategy._ratchet_on_op(state, b * 2)
        streamed_cached = [k for k in state["gpu_cache"] if k not in state["resident"]]
        max_streamed_in_gpu_cache = max(max_streamed_in_gpu_cache, len(streamed_cached))
        expected = [b, b + 1] if b + 1 < 6 else [b]
        assert sorted(streamed_cached) == expected

    assert max_streamed_in_gpu_cache == 2


@pytest.mark.parametrize("plan", [
    ResidencyPlan(
        residency_tier="host_pinned",
        vram_budget_mb=32000.0,
        host_pinned_budget_mb=32000.0,
        peer_spill_allowed=False,
        interconnect_bandwidth_gbps=15.0,
        prefetch_depth=0,
    ),
    None,
])
def test_triton_zero3_ratchet_keeps_zero_prefetch_depth_synchronous(patched_upload, plan):
    _, executor = _make_blocks_and_executor(n_blocks=5)
    strategy = _make_strategy(plan, resident_budget_mb=0.0)

    state = strategy._build_ratchet_state("model", executor)
    assert state is not None
    assert state["prefetch_depth"] == 0
    assert state["prefetcher"].prefetch_depth == 0
    assert state["transfer_stream"] == 0

    for b in range(5):
        strategy._ratchet_on_op(state, b * 2)
        streamed_cached = [k for k in state["gpu_cache"] if k not in state["resident"]]
        assert streamed_cached == [b]
