"""Prism prices a Triton load's host bytes as what nbxtensor's direct reader holds (`triton/prism/host_footprint.py`,
`triton_load_transient_bytes`), read from the loader's own sources in `core.workspace`: the bound of a load
(`direct_read_bound`: `io.direct_read_chunk_bytes`, never above the largest tensor) and the ring's depth
(`pinned_uploads_in_flight`: `io.pinned_uploads_in_flight`). Onto a card with memory of its own the ring of that
many page-locked slots of the bound and one read buffer of the bound beside it, (slots + 1) x bound; onto a card that
draws on the host's memory the read buffer alone, the bound.

What each test would do if the price were wrong: a price that does not move by one bound per slot of the system file's
ring (red), a bound other than the read size capped at the largest tensor (red), a unified card priced with a ring
(red), a price under the most the real reader holds on a stand-in card (red; the two copies of the largest tensor priced
16 MB where the reader held 24 MB at the shipped ring)."""
from __future__ import annotations

import json
import os
import struct
import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from neurobrix.core import workspace
from neurobrix.triton.prism import host_footprint as H

MB = 1 << 20
DT = {"float16": 2, "bfloat16": 2, "float32": 4}


def _system_file(monkeypatch, tmp_path, slots: int, chunk: int) -> None:
    """The system file the loader and the price both read, at this ring depth and read size."""
    y = tmp_path / f"system_{slots}_{chunk}.yml"
    y.write_text(yaml.safe_dump({"io": {"pinned_uploads_in_flight": slots, "direct_read_chunk_bytes": chunk}}))
    monkeypatch.setattr(workspace, "SYSTEM_YML", y)


def _plan():
    return NS(components={"lm": NS(device="cuda:0", dtype="float16", shard_map={})},
              component_memory={"lm": NS(weight_bytes=0, activation_bytes=0, overhead_bytes=0)}, loading_mode="lazy")


def _transient(keys, unified=False) -> int:
    f = H.host_footprint(_plan(), {"lm": keys}, {"lm": {"s0": sum(keys.values())}}, "triton", None, DT,
                         lambda k: False, unified=unified)
    return f["transient_bytes"]


KEYS = {"a": 8 * MB, "b": 8 * MB, "c": 2 * MB}


def test_the_price_moves_by_one_bound_per_slot_of_the_ring(monkeypatch, tmp_path):
    prices = []
    for slots in (1, 2, 3, 4):
        _system_file(monkeypatch, tmp_path, slots, 64 * MB)
        prices.append(_transient(KEYS))
    assert prices == [(slots + 1) * 8 * MB for slots in (1, 2, 3, 4)]
    assert {b - a for a, b in zip(prices, prices[1:])} == {8 * MB}


def test_the_bound_is_the_read_size_never_above_the_largest_tensor(monkeypatch, tmp_path):
    _system_file(monkeypatch, tmp_path, 2, 4 * MB)
    assert _transient(KEYS) == 3 * 4 * MB
    _system_file(monkeypatch, tmp_path, 2, 64 * MB)
    assert _transient(KEYS) == 3 * 8 * MB
    _system_file(monkeypatch, tmp_path, 2, 5 * MB + 1)          # rounded up to the reader's alignment
    assert _transient(KEYS) == 3 * (5 * MB + workspace.DIRECT_READ_ALIGN)


def test_a_unified_card_is_priced_at_its_read_buffer_alone(monkeypatch, tmp_path):
    for slots in (1, 2, 4):
        _system_file(monkeypatch, tmp_path, slots, 64 * MB)
        assert _transient(KEYS, unified=True) == 8 * MB
    _system_file(monkeypatch, tmp_path, 4, 4 * MB)
    assert _transient(KEYS, unified=True) == 4 * MB
    assert H.triton_load_transient_bytes({"lm": KEYS}, unified=True) == 4 * MB


def test_nothing_to_read_holds_nothing(monkeypatch, tmp_path):
    _system_file(monkeypatch, tmp_path, 2, 64 * MB)
    assert H.triton_load_transient_bytes({"lm": {}}, unified=False) == 0
    assert H.triton_load_transient_bytes({}, unified=True) == 0


# ---- the price against the real reader: a stand-in card counting its page-locked bytes, a reader counting its buffers

class _Counted:
    live = peak = 0

    @classmethod
    def add(cls, n: int) -> None:
        cls.live += n
        cls.peak = max(cls.peak, cls.live)


class _CountingCard:
    """The calls the direct reader makes on a card, its page-locked slots counted as host bytes."""

    def __init__(self, unified: bool):
        self._unified, self._bufs = unified, {}

    def unified(self) -> bool:
        return self._unified

    def pinned(self, nbytes: int) -> int:
        buf = np.zeros(nbytes, np.uint8)
        self._bufs[buf.ctypes.data] = buf
        _Counted.add(nbytes)
        return buf.ctypes.data

    def free_pinned(self, ptr: int) -> None:
        _Counted.add(-self._bufs.pop(ptr).nbytes)

    def record(self) -> int:
        return 1

    def wait(self, event: int) -> None:
        pass

    def upload(self, dst: int, src: int, nbytes: int) -> None:
        pass

    def half_in_place(self, ptr: int, count: int) -> None:
        pass


class _CountingReader:
    """A positioned reader: a buffer it returns is host bytes for as long as the reader's caller holds it."""
    io = None

    def read_bytes(self, fd: int, offset: int, nbytes: int, out=None):
        data = np.frombuffer(os.pread(fd, nbytes, offset), np.uint8)
        if out is not None:
            out[:] = data
            return out
        buf = data.copy()
        _Counted.add(nbytes)
        weakref.finalize(buf, _Counted.add, -nbytes)
        return buf


def _shard(path, n: int) -> dict:
    """Three float32 tensors held as float16 (converted on the host) and one float16 one, `n` elements each."""
    hdr, off, blobs = {}, 0, []
    for k, dt, w in (("a", "F32", 4), ("b", "F32", 4), ("c", "F32", 4), ("d", "F16", 2)):
        hdr[k] = {"dtype": dt, "shape": [n], "data_offsets": [off, off + n * w]}
        off += n * w
        blobs.append(np.zeros(n * w, np.uint8).tobytes())
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    return {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items()}


@pytest.mark.parametrize("unified", [False, True], ids=["own_memory", "unified"])
@pytest.mark.parametrize("slots,chunk", [(2, 1 << 20), (4, 1 << 20), (2, 128 << 10)])
def test_the_price_is_the_most_the_direct_reader_holds(monkeypatch, tmp_path, slots, chunk, unified):
    from nbxtensor.dtype import DType
    from nbxtensor.io import direct as D
    _system_file(monkeypatch, tmp_path, slots, chunk)
    n = 64 << 10                                                    # 256 KiB per float32 tensor
    path = tmp_path / "s.safetensors"
    sizes = _shard(path, n)
    layout = D.ShardLayout(str(path))
    held = {k: DType.float16 for k in layout.entries}
    bound = D.read_bound(max(sizes.values()), workspace.direct_read_chunk_bytes())
    _Counted.live = _Counted.peak = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        ld = D._Load(fd, layout, held, bound, _CountingReader())
        device = {k: np.zeros(n * 2, np.uint8) for k in layout.entries}   # the card's bytes (host bytes when unified)
        D._to_card(ld, sorted(layout.entries), _CountingCard(unified), workspace.pinned_uploads_in_flight(),
                   lambda k: device[k].ctypes.data)
    finally:
        os.close(fd)
    assert _Counted.live == 0
    assert _Counted.peak == H.triton_load_transient_bytes({"lm": sizes}, unified=unified)
