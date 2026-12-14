"""A streamed piece Prism holds in host RAM is read from the container once and delivers, at every load, the bytes and
dtypes the disk path delivers - both engines' real loaders on a synthetic container, no card.

PyTorch (`GraphExecutor._load_weights_native` -> `pinned_block.held_weights`): the first load lands the piece on the
host through the disk path's own loader (`WeightLoader.load_component` on "cpu", its `held_dtype` conversion), the
pinned share is gathered into one block and registered through `register_block` (a stand-in here: no card to
register with), each load uploads it (`upload_held`, counted). A registration the driver refuses keeps it pageable,
same bytes, no error; a device without page-locking (a torch built without CUDA, whose `cuda.cudart()` raises) never
asks for it.

Triton (`triton.weight_loader.held_component_weights`): the first load keeps each weight's bytes in the form its
placement reads (the library's `held_form`), every later one places them (the library's `place_held`); the disk path
reads each shard by the library's direct reader (`load_into_arenas`: runs, a staging ring on a stand-in card); the piece
meant page-locked is page-locked through the library's `pin_host_buffer`, in one buffer gathered without a second copy
of the piece, and any answer but `pinned` (refused, unsupported, unified memory, no backend) holds it pageable, said
once. The device is a stand-in: the library's `place_in_arena` runs for real, its
host-to-device copy and its on-device bfloat16 widening captured; the pin is a stand-in answering a `HostPin`.

What each test would do if the code were wrong: a second container read (red), a held weight in another dtype or with
other bytes than the disk path's - a conversion made twice, or not made (red), a refusal raised (red), a device
without page-locking asked for it (red), a unified-memory answer counted as page-locked (red), the piece held twice
while it is gathered (red), a piece meant
page-locked left pageable, pinned weight by weight, or placed from bytes outside the page-locked buffer (red), the
engine's own copy of the library's byte forms back in its loader (red)."""
from __future__ import annotations

import ast
import ctypes
import json
import logging
import struct
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor.dtype.convert import bf16_bits_to_f16, f32_to_bf16_bits
from nbxtensor import DType

from nbxtensor.memory.host_pin import NO_BACKEND, PINNED, REFUSED, UNIFIED, UNSUPPORTED, HostPin

from neurobrix.core.runtime.host_held import HostHeldPieces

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
    yield
    _TIERS.clear()               # their page-locked bytes count against the process's cap in later tests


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


_TIERS = []      # the tiers the pieces below belong to, held as a strategy holds them (a piece holds its tier weakly)


def _piece(pinned=True):
    _TIERS.append(HostHeldPieces(COMP, {"pieces": [0], "pinned": [0] if pinned else []}))
    return _TIERS[-1].pieces.get(0)


# ------------------------------------------------------------------------------------------------------------------
# PyTorch engine
# ------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def native(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.io import weight_loader as wl
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    from neurobrix.pytorch.strategies import pinned_block as pb
    root = _container(tmp_path)
    led = {"reads": [], "uploads": [], "pins": 0, "pinned": True}
    real_load, real_upload = wl.WeightLoader.load_component, pb.upload_held

    def load_component(self, component, device, dtype=None, only=None):
        led["reads"].append(device)
        return real_load(self, component, device, dtype, only)

    def upload_held(weights, device, pinned):                  # the stand-in device copy: counted, then cloned
        led["uploads"].append(pinned)
        return {k: t.clone() for k, t in real_upload(weights, device, pinned).items()}

    def register_block(block):                                 # the stand-in card's registration, as it answers
        led["pins"] += 1
        return SimpleNamespace(pinned=led["pinned"], reason="" if led["pinned"] else "cudaHostRegister refused (2)")
    monkeypatch.setattr(wl.WeightLoader, "load_component", load_component)
    monkeypatch.setattr(pb, "upload_held", upload_held)
    monkeypatch.setattr(pb, "register_block", register_block)
    monkeypatch.setattr(pb, "page_locks", lambda device: True)  # the stand-in card has page-locking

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


def test_native_a_refused_registration_holds_pageable_same_bytes(native):
    torch, load, led = native
    led["pinned"] = False
    disk = load(None)
    piece = _piece()
    got = [load(piece) for _ in range(2)][-1]
    assert led["pins"] == 1 and not piece.pinned and piece.lock is None and led["uploads"] == [False, False]
    assert all(got[k].view(torch.uint8).equal(disk[k].view(torch.uint8)) for k in disk)
    piece.owner.release()
    assert piece.nbytes == 0 and piece.host is None


@pytest.mark.parametrize("device", ["cuda:0", "xpu:0", "cpu"])
def test_native_a_torch_without_cuda_holds_pageable_and_never_asks_the_runtime(monkeypatch, device):
    """A torch built without CUDA (an Intel XPU build, a CPU-only build): `torch.cuda.cudart()` raises an
    AssertionError. Page-locking is decided from the device before any registration, so the piece is pageable."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.strategies import pinned_block as pb

    def no_cuda():
        raise AssertionError("Torch not compiled with CUDA enabled")
    monkeypatch.setattr(torch.cuda, "cudart", no_cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    uploads = []
    monkeypatch.setattr(pb, "upload_held", lambda w, d, pinned: uploads.append((d, pinned)) or dict(w))
    piece, want = _piece(), torch.arange(8, dtype=torch.float16)
    for _ in range(2):
        got = pb.held_weights(piece, lambda: {"w": want.clone()}, device)
        assert got["w"].equal(want)
    assert uploads == [(device, False)] * 2 and not piece.pinned and piece.lock is None


def test_native_a_register_call_that_reports_failure_gives_a_pageable_block(monkeypatch):
    """cudaHostRegister answering an error code is a named answer (`pinned` False, its reason), never a ZERO FALLBACK
    error and never a run stop: the weights are the block's views, the same values, pageable; nothing is unregistered
    when the block goes. A held piece meant page-locked stays pageable."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.strategies import pinned_block as pb
    calls = []

    class _Rt:
        def cudaHostRegister(self, ptr, n, flags):
            calls.append(("register", n))
            return 2                                   # cudaErrorMemoryAllocation
        def cudaHostUnregister(self, ptr):
            calls.append(("unregister", ptr))
            return 0
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _Rt())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    w = {"a": torch.arange(6, dtype=torch.float32), "b": torch.ones(3, dtype=torch.float16)}
    ref = {k: v.clone() for k, v in w.items()}
    block = pb.pin_in_one_block(w)
    assert block is not None and not block.pinned and "refused" in block.reason
    assert all(w[k].equal(ref[k]) and not w[k].is_pinned() for k in w)
    del block
    assert [c[0] for c in calls] == ["register"]
    uploads = []
    monkeypatch.setattr(pb, "upload_held", lambda w, d, pinned: uploads.append(pinned) or dict(w))
    piece = _piece()
    got = pb.held_weights(piece, lambda: {k: v.clone() for k, v in ref.items()}, "cuda:0")
    assert all(got[k].equal(ref[k]) for k in ref) and not piece.pinned and uploads == [False]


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

    sources = []

    def memcpy(dst, src, n, kind=0):                 # the card: what lands at each device address, and from where
        assert kind == 1
        sources.append((src, n))
        device[dst] = ctypes.string_at(src, n)

    def half_in_place(ptr, count, dev):              # its bfloat16 -> float16 widening, on the bytes that landed
        device[ptr] = bf16_bits_to_f16(np.frombuffer(device[ptr], dtype=np.uint16)).tobytes()
    monkeypatch.setattr(SF.DeviceAllocator, "memcpy", staticmethod(memcpy))
    monkeypatch.setattr(SF, "half_in_place", half_in_place)
    monkeypatch.setattr(W._nbx_memory, "weight_arenas", _Arenas)
    monkeypatch.setattr(SF, "WeightArenas", _Arenas)          # the library's `place_held` sizes its own arenas
    monkeypatch.setattr(W._nbx_device, "select", lambda *a: None)
    monkeypatch.setattr(W._nbx_device, "select_for_launch", lambda *a: None)
    from tests.unit.triton._direct_card_stand_in import stand_in_cards
    stand_in_cards(monkeypatch)                      # the direct reader's staging ring, its uploads the memcpy above
    real_reader = W.weight_reader

    class _Counting:
        def __init__(self, path):
            self.inner = real_reader(path)
            self.io = self.inner.io

        def read_bytes(self, fd, offset, n, out=None):
            reads.append(n)
            return self.inner.read_bytes(fd, offset, n, out)
    monkeypatch.setattr(W, "weight_reader", _Counting)

    def landed(weights):
        return {k: (t.nbx_dtype, device[t.data_ptr()]) for k, t in weights.items() if k != "_arenas"}
    pins = []

    def pin_host_buffer(buffer):                     # the library's answer, as a card that pins gives it
        view = memoryview(buffer)
        at = np.frombuffer(view.cast("B"), dtype=np.uint8).__array_interface__["data"][0] if view.nbytes else 0
        pins.append((at, view.nbytes))
        return HostPin(pin_answer[0], "cuda", at, view.nbytes, reason=f"stand-in: {pin_answer[0]}")
    pin_answer = [PINNED]
    import nbxtensor.memory.gathered_pin as _gp
    monkeypatch.setattr(_gp, "pin_host_buffer", pin_host_buffer)
    return SimpleNamespace(W=W, root=str(root), landed=landed, reads=reads, sources=sources, pins=pins,
                           answer=pin_answer)


@pytest.mark.parametrize("compute", [DType.float16, DType.bfloat16])
def test_triton_a_held_piece_is_read_once_page_locked_in_one_buffer_and_lands_the_disk_path_s_bytes(triton, compute):
    t = triton
    disk = t.landed(t.W.load_component_weights(t.root, COMP, 0, compute))
    once = len(t.reads)                              # the container's reads of one load (its runs)
    assert 1 <= once <= len(STORED)
    piece = _piece()
    del t.sources[:]
    runs = [t.landed(t.W.held_component_weights(piece, t.root, COMP, 0, compute, None, None)) for _ in range(3)]
    assert len(t.reads) == 2 * once                 # the held piece's one read
    for got in runs:
        assert got == disk                           # every weight: its dtype, its bytes
    # held in the form its placement reads: the compute dtype's bytes, bfloat16 under float16 as stored
    assert piece.nbytes == sum(np.asarray(a).size * 2 for a, _ in STORED.values())
    # page-locked through the library, once, in ONE buffer holding the whole piece
    assert piece.pinned and len(t.pins) == 1 and t.pins[0][1] >= piece.nbytes
    assert isinstance(piece.lock, HostPin) and piece.lock.pinned
    # every later load reads the page-locked bytes: each copy's source inside the one buffer
    at, n = t.pins[0]
    later = t.sources[len(STORED):]
    assert len(later) == 2 * len(STORED) and all(at <= s and s + k <= at + n for s, k in later), (t.pins, later)
    piece.owner.release()
    assert piece.lock is None and piece.owner.pinned_bytes() == 0


@pytest.mark.parametrize("answer", [REFUSED, UNSUPPORTED, NO_BACKEND, UNIFIED])
def test_triton_a_refused_pin_holds_pageable_same_bytes_said_once(triton, answer, caplog):
    t = triton
    t.answer[0] = answer
    disk = t.landed(t.W.load_component_weights(t.root, COMP, 0, DType.float16))
    once = len(t.reads)
    tier = HostHeldPieces(COMP, {"pieces": [0, 1], "pinned": [0, 1]})
    with caplog.at_level(logging.INFO, logger="neurobrix.core.runtime.host_held"):
        got = [t.landed(t.W.held_component_weights(tier.pieces.get(i), t.root, COMP, 0, DType.float16, None, None))
               for i in (0, 1, 0, 1)]
    assert got == [disk] * 4 and len(t.reads) == 3 * once
    assert len(t.pins) == 2 and not any(p.pinned for p in tier.pieces.values()) and tier.pinned_bytes() == 0
    said = [r.getMessage() for r in caplog.records if "page-locking a held piece was refused" in r.getMessage()]
    assert len(said) == 1 and f"stand-in: {answer}" in said[0], said


def test_triton_gathering_a_piece_never_holds_it_twice(monkeypatch):
    """The piece's weights are gathered into its one buffer weight by weight, each weight's own buffer dropped once
    written: the piece's own bytes (the block written so far plus the weights' buffers still alive) peak at about the
    piece plus one weight, never twice the piece (a `b"".join` of the parts held a second full copy).

    Measured on the piece itself, not on the process's resident pages (which another load on the machine moves by
    paging the inputs out and back). The weights are real arrays, each with a finalizer marking the moment its buffer
    is dropped; the piece's table samples the piece's bytes each time the gather points a weight at its slice of the
    block, the moment its own buffer is still held, so the sample is the high-water mark."""
    n, count = 1 << 20, 6
    alive, peak = set(range(count)), [0]

    class Piece(dict):                                # the held table, sampled as each weight is pointed at the block
        written = 0

        def __setitem__(self, key, value):
            Piece.written += 1
            peak[0] = max(peak[0], (Piece.written + len(alive)) * n)   # block written so far + buffers still alive
            super().__setitem__(key, value)

    held = Piece()
    for i in range(count):
        raw = np.full(n, i + 1, dtype=np.uint8)       # a weight's own buffer, as the loader holds it
        weakref.finalize(raw, alive.discard, i)
        dict.__setitem__(held, f"w{i}", (raw, (n,), DType.float16))
    del raw
    answers = []
    import nbxtensor.memory.gathered_pin as _gp
    monkeypatch.setattr(_gp, "pin_host_buffer",
                        lambda buf: answers.append(memoryview(buf).nbytes) or HostPin(PINNED, "cuda", 0, 0))
    import nbxtensor.memory as _m
    _m.gather_and_pin(held)
    assert answers and answers[0] >= n * count
    assert all(bytes(held[f"w{i}"][0][:4]) == bytes([i + 1]) * 4 for i in range(count))
    assert Piece.written == count, Piece.written
    assert alive == set(), f"weights still alive after the gather: {sorted(alive)}"
    assert peak[0] <= (count + 1) * n, (f"gathering {count} x {n >> 20} MB held {peak[0] >> 20} MB of the piece at "
                                       f"once; the piece is {count * n >> 20} MB, plus one weight at most")


def test_triton_loader_holds_no_byte_form_of_its_own():
    """The held piece's byte forms and placement are the library's (`nbxtensor.io.safetensors.held_form`,
    `place_held`); the loader imports no numpy and casts no bytes."""
    from neurobrix.triton import weight_loader as W
    tree = ast.parse(Path(W.__file__).read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "numpy" not in imported
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    defined |= {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not defined & {"held_form", "place_held_weights", "_NUMPY_OF"}
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not called & {"frombuffer", "astype", "view", "cast", "to_bf16_bits", "tobytes", "reshape"}
