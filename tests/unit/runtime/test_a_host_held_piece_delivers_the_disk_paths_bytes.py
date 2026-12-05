"""A streamed piece Prism holds in host RAM is read from the container once and delivers, at every load, the bytes and
dtypes the disk path delivers — both engines' real loaders on a synthetic container, no card.

PyTorch (`GraphExecutor._load_weights_native` -> `pinned_block.held_weights`): the first load lands the piece on the
host through the disk path's own loader (`WeightLoader.load_component` on "cpu", its `held_dtype` conversion), the
pinned share goes through `pin_in_one_block` (a stand-in here: no card to register with), each load uploads it
(`upload_held`, counted). A forced refusal (`NBX_FORCE_PIN_REFUSAL=1`) keeps it pageable, same bytes, no error.

Triton (`triton.weight_loader.held_component_weights`): the first load keeps each weight's bytes in the form its
placement reads (`held_form`), every later one places them (`place_held_weights`); the device is a stand-in: the
library's `place_in_arena` runs for real, its host-to-device copy and its on-device bfloat16 widening captured.

What each test would do if the code were wrong: a second container read (red), a held weight in another dtype or with
other bytes than the disk path's — a conversion made twice, or not made (red), a refusal raised (red)."""
from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from nbxtensor.dtype.convert import bf16_bits_to_f16, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import NBXDtype

from neurobrix.core.runtime.host_held import FORCE_PIN_REFUSAL, HostHeldPieces

COMP = "lm"
_VALUES = np.linspace(-3.0, 3.0, 24, dtype=np.float32).reshape(4, 6) * np.float32(1.37)
STORED = {   # one weight per stored dtype: the loaders' conversions all exercised under a half compute
    "w_bf16": (f32_to_bf16_bits(_VALUES), "BF16"),
    "w_fp16": (_VALUES.astype(np.float16), "F16"),
    "w_fp32": (_VALUES, "F32"),
}


@pytest.fixture(autouse=True)
def _reader_ceiling(monkeypatch):
    """No plan declares the weight reader's ceiling here: as a plan would."""
    from neurobrix.core import workspace
    monkeypatch.setattr(workspace, "_LOAD_CEILING", 2)
    monkeypatch.setattr(workspace, "_READER", None)
    monkeypatch.delenv(FORCE_PIN_REFUSAL, raising=False)


def _container(root: Path) -> Path:
    """One component, one shard, written byte by byte (torch-free)."""
    comp = root / "components" / COMP
    (comp / "weights").mkdir(parents=True)
    header, blobs, off = {}, [], 0
    for k, (a, sf) in STORED.items():
        b = np.ascontiguousarray(a).tobytes()
        header[k] = {"dtype": sf, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    (comp / "weights" / "shard_000.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    index = {"version": "1.0", "format": "nbx-weights-index", "component": COMP,
             "shards": {"shard_000.safetensors": {}},
             "tensors": {k: {"shard": "shard_000.safetensors", "shape": list(a.shape)} for k, (a, _) in STORED.items()}}
    (comp / "weights_index.json").write_text(json.dumps(index))
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name}))
    return root


def _piece(pinned=True):
    return HostHeldPieces(COMP, {"pieces": [0], "pinned": [0] if pinned else []}).piece(0)


# ------------------------------------------------------------------------------------------------------------------
# PyTorch engine
# ------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def native(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from neurobrix.core.io import weight_loader as wl
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.strategies import pinned_block as pb
    root = _container(tmp_path)
    led = {"reads": [], "uploads": [], "pins": 0}
    real_load, real_upload = wl.WeightLoader.load_component, pb.upload_held

    def load_component(self, component, device, dtype=None, only=None):
        led["reads"].append(device)
        return real_load(self, component, device, dtype, only)

    def upload_held(weights, device, pinned):                  # the stand-in device copy: counted, then cloned
        led["uploads"].append(pinned)
        return {k: t.clone() for k, t in real_upload(weights, device, pinned).items()}

    def pin(weights):
        led["pins"] += 1
        return "registered"
    monkeypatch.setattr(wl.WeightLoader, "load_component", load_component)
    monkeypatch.setattr(pb, "upload_held", upload_held)
    monkeypatch.setattr(pb, "pin_in_one_block", pin)

    def load(host_held, compute=torch.float16):
        ge = GraphExecutor.__new__(GraphExecutor)
        ge.device, ge.mode, ge.host_held = "cpu", "compiled", host_held
        ge._placement_torch_dtype = lambda: compute
        ge.consumed_weight_names = lambda: None
        ge._consumed_in_loader_space = lambda *a: None
        ge._borrow = lambda only: (only, {})
        ge._note_loader_rate = lambda *a: None
        ge._load_weights_native(str(root), COMP, None)
        return ge._weights
    return torch, load, led


@pytest.mark.parametrize("compute", ["float16", "bfloat16"])
def test_native_a_held_piece_is_read_once_and_delivers_the_disk_path_s_bytes(native, compute):
    torch, load, led = native
    dt = getattr(torch, compute)
    disk = load(None, dt)
    piece = _piece()
    runs = [load(piece, dt) for _ in range(2)]
    assert led["reads"] == ["cpu", "cpu"]           # the disk path's read, then the held piece's: once, to the host
    assert led["uploads"] == [True, True] and led["pins"] == 1 and piece.pinned
    for got in runs:
        assert sorted(got) == sorted(disk)
        for k in disk:
            assert got[k].dtype == disk[k].dtype, k
            assert got[k].view(torch.uint8).equal(disk[k].view(torch.uint8)), k
    assert piece.nbytes == sum(t.numel() * t.element_size() for t in disk.values())


def test_native_a_forced_pin_refusal_holds_pageable_same_bytes(native, monkeypatch):
    torch, load, led = native
    monkeypatch.setenv(FORCE_PIN_REFUSAL, "1")
    disk = load(None)
    piece = _piece()
    got = [load(piece) for _ in range(2)][-1]
    assert led["pins"] == 0 and not piece.pinned and led["uploads"] == [False, False]
    assert all(got[k].view(torch.uint8).equal(disk[k].view(torch.uint8)) for k in disk)
    piece.owner.release()
    assert piece.owner.held_bytes() == 0 and piece.host is None


# ------------------------------------------------------------------------------------------------------------------
# Triton engine
# ------------------------------------------------------------------------------------------------------------------

class _Arena:
    def __init__(self, base):
        self.base, self.off = base, 0

    def alloc(self, n):
        ptr = self.base + self.off
        self.off += -(-n // 256) * 256
        return ptr


class _Arenas:
    """The library's `weight_arenas()` without a card: device addresses handed out from a counter."""
    _next = [1 << 32]

    def __init__(self):
        self.devices, self.sized = {}, {}

    def reserve(self, dev, n):
        self.sized[dev] = self.sized.get(dev, 0) + -(-n // 256) * 256

    def reserve_host(self, n):
        raise AssertionError("a streamed piece holds no zero3 host weight")

    def allocate(self):
        for dev, n in self.sized.items():
            self.devices[dev] = _Arena(self._next[0])
            self._next[0] += n + 4096
        return self

    def pin_host(self):
        pass


@pytest.fixture
def triton(monkeypatch, tmp_path):
    from nbxtensor.io import safetensors as SF
    from neurobrix.triton import weight_loader as W
    root = _container(tmp_path)
    device, reads = {}, []

    def memcpy(dst, src, n, kind=0):                 # the card: what lands at each device address
        assert kind == 1
        device[dst] = ctypes.string_at(src, n)

    def half_in_place(ptr, count, dev):              # its bfloat16 -> float16 widening, on the bytes that landed
        device[ptr] = bf16_bits_to_f16(np.frombuffer(device[ptr], dtype=np.uint16)).tobytes()
    monkeypatch.setattr(SF.DeviceAllocator, "memcpy", staticmethod(memcpy))
    monkeypatch.setattr(SF, "half_in_place", half_in_place)
    monkeypatch.setattr(W._nbx_memory, "weight_arenas", _Arenas)
    monkeypatch.setattr(W._nbx_device, "select", lambda *a: None)
    monkeypatch.setattr(W._nbx_device, "select_for_launch", lambda *a: None)
    real_reader = W.weight_reader

    class _Counting:
        def __init__(self, path):
            self.inner = real_reader(path)
            self.io = self.inner.io

        def read_bytes(self, fd, offset, n):
            reads.append(n)
            return self.inner.read_bytes(fd, offset, n)
    monkeypatch.setattr(W, "weight_reader", _Counting)

    def landed(weights):
        return {k: (t.nbx_dtype, device[t.data_ptr()]) for k, t in weights.items() if k != "_arenas"}
    return W, str(root), landed, reads


@pytest.mark.parametrize("compute", [NBXDtype.float16, NBXDtype.bfloat16])
def test_triton_a_held_piece_is_read_once_and_lands_the_disk_path_s_bytes(triton, compute):
    W, root, landed, reads = triton
    disk = landed(W.load_component_weights(root, COMP, 0, compute))
    assert len(reads) == len(STORED)
    piece = _piece()
    runs = [landed(W.held_component_weights(piece, root, COMP, 0, compute, None, None)) for _ in range(3)]
    assert len(reads) == 2 * len(STORED)            # the held piece's one read
    for got in runs:
        assert got == disk                           # every weight: its dtype, its bytes
    # held in the form its placement reads: the compute dtype's bytes, bfloat16 under float16 as stored
    assert piece.nbytes == sum(np.asarray(a).size * 2 for a, _ in STORED.values())
    assert not piece.pinned                          # this engine places from pageable bytes, and says so


def test_triton_a_forced_pin_refusal_is_no_error(triton, monkeypatch):
    W, root, landed, reads = triton
    monkeypatch.setenv(FORCE_PIN_REFUSAL, "1")
    disk = landed(W.load_component_weights(root, COMP, 0, NBXDtype.float16))
    piece = _piece()
    assert [landed(W.held_component_weights(piece, root, COMP, 0, NBXDtype.float16, None, None))
            for _ in range(2)] == [disk, disk]
    piece.owner.release()
    assert piece.owner.held_bytes() == 0
