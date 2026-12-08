"""A Triton zero3 component released gives the card back what it took: live device memory returns to what it was
before its load.

The large class grows in an expandable range (`nbxtensor.memory`, the driver's VMM): a chunk mapped is counted live,
and a block freed into the range keeps its chunks mapped (the next request's pages). The flow release (`release_flow_
memory`: sync, collect, `empty_cache_pool`) leaves them mapped. So after a zero3 component's release, every block its
run and its ratchet took from the range (the activations, the 2-block window, the blocks kept on the card) stayed
held from the driver: Sana 1600M --triton on a V100-16GB with 3 452 MB free, cold serving, held 1 554 MB after the
text encoder (2 MB before its load), 2 454 MB after the transformer, and the VAE ran out of memory at its upsample.
The compiled engine's release returns torch's cache whole (15 MB left).

No card: the allocator's own range bookkeeping over a VMM that maps nothing (each call succeeds); the component is
an executor whose unload frees the block kept on the card, its strategy's uninstall the window block, as the zero3
ratchet's eviction does through the library. Red before the release gave the range back."""
import itertools
from types import SimpleNamespace

import pytest

import nbxtensor.backend.runtime as _rt
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.pool import LARGE, SegmentPool

from neurobrix.triton.core.runtime.executor import RuntimeExecutor

MB = 1 << 20


class _Vmm:
    """The driver's VMM calls as the range makes them, each accepted; nothing mapped."""
    chunk = 2 * MB
    range_bytes = 1024 * MB

    def __init__(self):
        self._va, self._h = itertools.count(1 << 40, 1 << 32), itertools.count(1)

    def supported(self):
        return True

    def reserve(self, nbytes):
        return 0, next(self._va)

    def create(self, nbytes):
        return 0, next(self._h)

    def map(self, va, nbytes, handle):
        return 0

    def unmap(self, va, nbytes):
        return 0

    def release(self, handle):
        return 0


class _DeviceMemory:
    """The runtime's device calls the allocator makes around the range: one card, current, no budget."""

    def supports(self, what):
        return False

    def set_device(self, idx):
        return 0

    def get_device(self):
        return 0, 0

    def free(self, ptr):
        return 0

    def mem_get_info(self):
        return 0, 0, 0


@pytest.fixture
def card(monkeypatch):
    """Card 0 with an expandable range, the allocator's counters fresh."""
    monkeypatch.setattr(_rt, "device_memory", lambda: _DeviceMemory())
    for name in ("device_synchronize", "sync_device", "restore_device"):
        monkeypatch.setattr(DA, name, staticmethod(lambda *a, **k: None))
    for name in ("_cuda_live_bytes", "_cuda_peak_bytes", "_cuda_ptr_size", "_cuda_ptr_device", "_cuda_ptr_epoch",
                 "_range_size", "_windows", "_window_starts"):
        monkeypatch.setattr(DA, name, {})
    monkeypatch.setattr(DA, "_range_bases", [])
    monkeypatch.setattr(DA, "_VMM", {0: _Vmm()})
    monkeypatch.setattr(DA, "_POOL", SegmentPool(on_block=DA._block_reported))
    monkeypatch.setattr(DA, "_pool_enabled", True, raising=False)
    monkeypatch.setattr(DA, "_pool_enabled_init", True, raising=False)
    # no hardware profile stashed (a profile an earlier test left would price a parked cap from a card this fake lacks)
    monkeypatch.setattr(DA, "_stashed_hardware_profile", staticmethod(lambda: None))
    assert DA._POOL.cls(64 * MB) == LARGE
    return 0


def _component(order):
    """A zero3 component after its run: a block kept on the card (the executor's) and the window's block (the
    strategy's), both taken from the range."""
    kept, window = DA.malloc_cuda(64 * MB, 0), DA.malloc_cuda(32 * MB, 0)
    executor = SimpleNamespace(_weights_loaded=True, device="cuda:0", _devices_computed=True,
                               unload_weights=lambda: (order.append("unload"), DA.free_cuda(kept)))
    strategy = SimpleNamespace(uninstall_for_executor=lambda name, ex: (order.append("uninstall"),
                                                                        DA.free_cuda(window)))
    return executor, strategy


def test_a_released_zero3_component_leaves_the_card_as_it_found_it(card):
    before = DA.memory_allocated(0)
    order = []
    executor, strategy = _component(order)
    assert DA.memory_allocated(0) == before + 96 * MB
    engine = SimpleNamespace(executors={"transformer": executor}, strategy=strategy, mode="triton")
    RuntimeExecutor._unload_component_weights(engine, "transformer")
    assert order == ["uninstall", "unload"]
    assert DA.memory_allocated(0) == before, f"{(DA.memory_allocated(0) - before) / MB:.0f} MB still held"


def test_a_release_between_a_streams_chunks_keeps_the_range_mapped(card):
    """The same component's next chunk reuses the pages: the release between chunks gives back the pool only."""
    from neurobrix.triton.core.runtime.executor import _release_device_memory
    before = DA.memory_allocated(0)
    DA.free_cuda(DA.malloc_cuda(64 * MB, 0))
    _release_device_memory("triton", "cuda:0")
    assert DA.memory_allocated(0) == before + 64 * MB
    _release_device_memory("triton", "cuda:0", component_released=True)
    assert DA.memory_allocated(0) == before
