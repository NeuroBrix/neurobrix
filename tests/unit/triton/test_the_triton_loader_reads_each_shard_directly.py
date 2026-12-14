"""The Triton loader (`triton.weight_loader.load_component_weights`) reads every shard by nbxtensor's direct reader
(`io.safetensors.load_into_arenas`): runs of adjacent tensors by positioned reads, never a mapping of the file, through
a ring of page-locked staging slots onto a card with memory of its own, straight into the bytes of a card that draws on
host memory, and into the one page-locked block for a weight held on the host. Card-free: the card is a stand-in
(`_direct_card_stand_in`), the arenas are host bytes.

Each placement path lands, per weight, the bytes a plain read of the file gives once converted by the engine's rule
(`stored_dtype_in_compute`), computed here by numpy alone: bfloat16 held as float16 saturates at +-65504 (an infinity
included, a NaN stays a NaN), float32 under a half compute takes the half. The read size and the ring's depth are the
system file's (`io.direct_read_chunk_bytes`, `io.pinned_uploads_in_flight`).

What each test would do if the code were wrong: a weight on the wrong card or not on the host block (red), bytes other
than the plain read's (red), a bfloat16 value past the half range landed as an infinity (red), a file mapped (red), a
ring of another depth or slot size than the system file's (red), a unified card staged through a ring (red)."""
from __future__ import annotations

import ctypes
import json
import mmap
import struct
from pathlib import Path

import numpy as np
import pytest

from nbxtensor import DType

from tests.unit.triton._direct_card_stand_in import stand_in_cards

COMP = "lm"
F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32
_RNG = np.random.default_rng(3226)
_PAST = np.array([7.0e4, -7.0e4, np.inf, -np.inf, np.nan, 65504.0, -1.5, 3.0e-6], np.float32)


def _bf16_bits(f32: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 patterns, to nearest even (a NaN kept a NaN)."""
    u = np.ascontiguousarray(f32, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(f32), np.uint16(0x7FC0), r)


# two shards; block weights (`model.layers.N.`) and the rest; one key no load asks for sits between two that it asks for
SHARDS = {
    "shard_000.safetensors": {
        "model.embed_tokens.weight": ("F16", _RNG.standard_normal((40, 24)).astype(np.float16)),
        "model.layers.0.attn.q.weight": ("BF16", _bf16_bits(np.concatenate(
            [_PAST, (_RNG.standard_normal(1192) * 9.0e4).astype(np.float32)]).reshape(40, 30))),
        "model.layers.0.unused.weight": ("F32", _RNG.standard_normal(500).astype(np.float32)),
        "model.layers.0.mlp.weight": ("F32", (_RNG.standard_normal((30, 110)) * 4).astype(np.float32)),
    },
    "shard_001.safetensors": {
        "model.layers.1.conv.weight": ("F16", _RNG.standard_normal((4, 3, 2, 2)).astype(np.float16)),
        "model.layers.1.position_ids": ("I64", np.arange(17, dtype=np.int64)),
        "model.norm.weight": ("BF16", _bf16_bits(_PAST)),
    },
}
ASKED = {k for t in SHARDS.values() for k in t} - {"model.layers.0.unused.weight"}
KRSC = {"model.layers.1.conv.weight"}


def _container(root: Path) -> Path:
    """One component, two shards written byte by byte (torch-free), a gap of zeros before one tensor."""
    comp = root / "components" / COMP
    (comp / "weights").mkdir(parents=True)
    tensors = {}
    for name, entries in SHARDS.items():
        header, blob = {}, b""
        for k, (code, a) in entries.items():
            if k == "model.layers.0.mlp.weight":
                blob += b"\0" * 5000
            b = np.ascontiguousarray(a).tobytes()
            header[k] = {"dtype": code, "shape": list(a.shape), "data_offsets": [len(blob), len(blob) + len(b)]}
            blob += b
            tensors[k] = {"shard": name, "shape": list(a.shape)}
        hb = json.dumps(header).encode()
        hb += b" " * (-len(hb) % 8)
        (comp / "weights" / name).write_bytes(struct.pack("<Q", len(hb)) + hb + blob)
    index = {"version": "1.0", "format": "nbx-weights-index", "component": COMP,
             "shards": {n: {} for n in SHARDS}, "tensors": tensors}
    (comp / "weights_index.json").write_text(json.dumps(index))
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name}))
    return root


def _plain(root: Path, key: str) -> tuple:
    """(code, stored bytes) of `key` by a plain read of its whole shard file."""
    for name in SHARDS:
        raw = (root / "components" / COMP / "weights" / name).read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + n])
        if key in header:
            a, b = header[key]["data_offsets"]
            return header[key]["dtype"], raw[8 + n + a:8 + n + b]
    raise KeyError(key)


def _expected(root: Path, key: str, compute: DType, on_host: bool = False) -> tuple:
    """(held dtype, held bytes) of `key` under `compute`, by numpy alone; a channels-innermost weight in that layout
    on a card (a weight held on the host keeps its stored order, as the loader always held it)."""
    code, raw = _plain(root, key)
    if code == "BF16" and compute == F16:
        f = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        with np.errstate(over="ignore"):
            h = f.astype(np.float16)
        h = np.where(np.isinf(h), np.copysign(np.float16(65504), h), h).astype(np.float16)
        out = F16, h
    elif code == "F16" and compute == BF16:
        out = BF16, _bf16_bits(np.frombuffer(raw, np.float16).astype(np.float32))
    elif code == "F32":
        f = np.frombuffer(raw, np.float32)
        out = (F16, f.astype(np.float16)) if compute == F16 else (BF16, _bf16_bits(f))
    else:
        dt, np_dt = {"BF16": (BF16, np.uint16), "F16": (F16, np.float16), "I64": (DType.int64, np.int64)}[code]
        out = dt, np.frombuffer(raw, np_dt)
    dtype, arr = out
    if key in KRSC and not on_host:
        shape = SHARDS["shard_001.safetensors"][key][1].shape
        arr = np.ascontiguousarray(arr.reshape(shape).transpose(0, 2, 3, 1))
    return dtype, arr.tobytes()


class _Arena:
    """A device arena or the host block, in host bytes: each slice its own buffer."""

    def __init__(self):
        self.buffers = []

    def alloc(self, nbytes):
        buf = np.zeros(max(nbytes, 1), np.uint8)
        self.buffers.append(buf)
        return buf.ctypes.data


class _Arenas:
    """The library's `weight_arenas()` in host bytes: what was reserved per device and for the host block."""

    def __init__(self):
        self.sized, self.host_sized, self.devices, self.host, self.pinned = {}, 0, {}, None, False

    def reserve(self, dev, n):
        self.sized[dev] = self.sized.get(dev, 0) + n

    def reserve_host(self, n):
        self.host_sized += n

    def device_bytes(self):
        return dict(self.sized)

    def allocate(self):
        self.devices = {d: _Arena() for d in self.sized}
        self.host = _Arena() if self.host_sized else None

    def pin_host(self):
        self.pinned = True


@pytest.fixture
def load(monkeypatch, tmp_path):
    from nbxtensor.dtype.convert import bf16_bits_to_f16
    from nbxtensor.io import safetensors as SF
    from neurobrix.core import workspace
    from neurobrix.triton import weight_loader as W
    monkeypatch.setattr(workspace, "_LOAD_CEILING", 2)
    monkeypatch.setattr(workspace, "_READER", None)
    root = _container(tmp_path)

    def memcpy(dst, src, n, kind=0):
        assert kind == 1
        ctypes.memmove(dst, src, n)

    def half_in_place(ptr, count, dev):
        bits = np.ctypeslib.as_array((ctypes.c_uint16 * count).from_address(ptr))
        bf16_bits_to_f16(bits.copy(), out=bits.view(np.float16), saturate=True)
    monkeypatch.setattr(SF.DeviceAllocator, "memcpy", staticmethod(memcpy))
    monkeypatch.setattr(SF, "half_in_place", half_in_place)
    made = []
    monkeypatch.setattr(W._nbx_memory, "weight_arenas", lambda: made.append(_Arenas()) or made[-1])
    monkeypatch.setattr(W._nbx_device, "select", lambda *a: None)
    monkeypatch.setattr(W._nbx_device, "select_for_launch", lambda *a: None)

    def run(compute, unified=False, shard_map=None, chunk=None, keep=None):
        if chunk is not None:
            monkeypatch.setattr(W, "direct_read_chunk_bytes", lambda: chunk)
        cards = stand_in_cards(monkeypatch, unified=unified)
        out = W.load_component_weights(str(root), COMP, 0, compute, shard_map=shard_map, only=ASKED, krsc=KRSC,
                                       keep=keep)
        return out, cards, made[-1]
    return root, run


def _landed(t) -> bytes:
    return ctypes.string_at(t.data_ptr(), t.nbytes()) if t.nbytes() else b""


def _host_keys(shard_map):
    if shard_map and all(v == "cpu" for v in shard_map.values()):
        return {k for k in ASKED if k.startswith("model.layers.")}
    return set()


PLACEMENTS = {
    "arena": dict(),
    "unified": dict(unified=True),
    "host_held_blocks": dict(shard_map={f"components/{COMP}/weights/{n}": "cpu" for n in SHARDS}),
    "two_cards": dict(shard_map={"model.layers.0.mlp.weight": "cuda:1", "model.norm.weight": "cuda:1",
                                 f"components/{COMP}/weights/shard_001.safetensors": "cuda:1"}),
}


@pytest.mark.parametrize("chunk", [4096, None], ids=["cut_at_4k", "system_read_size"])
@pytest.mark.parametrize("placement", sorted(PLACEMENTS))
@pytest.mark.parametrize("compute", [F16, BF16], ids=["fp16", "bf16"])
def test_every_placement_lands_the_plain_read_s_bytes(load, compute, placement, chunk):
    root, run = load
    args = PLACEMENTS[placement]
    out, cards, arenas = run(compute, chunk=chunk, **args)
    out.pop("_arenas")
    assert set(out) == ASKED
    host = _host_keys(args.get("shard_map"))
    for k, t in out.items():
        dtype, want = _expected(root, k, compute, on_host=k in host)
        assert (t.nbx_dtype, _landed(t)) == (dtype, want), k
        assert t._device == ("cpu" if k in host else "cuda"), k
    if placement == "two_cards":
        assert {k for k, t in out.items() if t._device_idx == 1} == {
            "model.layers.0.mlp.weight", "model.norm.weight", "model.layers.1.conv.weight",
            "model.layers.1.position_ids"}
    assert arenas.pinned and (arenas.host is not None) == bool(host)
    staged = [n for c in cards.values() for n in c.pinned_sizes]
    assert bool(staged) is not args.get("unified", False)      # a unified card is read into, never staged


def test_bfloat16_past_the_half_range_is_held_at_65504_on_every_path(load):
    root, run = load
    want = np.array([65504, -65504, 65504, -65504, np.nan, 65504, -1.5, 3.0e-6], np.float16)
    for args in PLACEMENTS.values():
        for key in ("model.layers.0.attn.q.weight", "model.norm.weight"):
            out, _, _ = run(F16, **args)
            got = np.frombuffer(_landed(out[key]), np.float16)
            np.testing.assert_array_equal(got[:len(_PAST)], want)      # NaN equal to NaN, every bound exact
            assert np.isfinite(got[~np.isnan(got)]).all()               # no value past the bound is an infinity


def test_a_held_piece_keeps_the_same_bytes_and_a_saturated_bfloat16(load):
    root, run = load
    keep = {}
    out, _, _ = run(F16, keep=keep)
    assert set(keep) == ASKED
    for k, t in out.items():
        if k != "_arenas":
            assert (t.nbx_dtype, _landed(t)) == _expected(root, k, F16), k
    held, _, dtype = keep["model.norm.weight"]
    assert dtype == BF16 and bytes(memoryview(held).cast("B")) == _plain(root, "model.norm.weight")[1]


def test_no_shard_is_mapped(load, monkeypatch):
    root, run = load

    def refused(*a, **k):
        raise AssertionError("a weight file was mapped")
    monkeypatch.setattr(mmap, "mmap", refused)
    monkeypatch.setattr(np, "memmap", refused)
    for args in PLACEMENTS.values():
        out, _, _ = run(F16, **args)
        assert ASKED <= set(out)


def test_the_read_size_and_the_ring_depth_are_the_system_file_s(load):
    from neurobrix.core.workspace import direct_read_bound, pinned_uploads_in_flight
    root, run = load
    _, cards, _ = run(F16)
    largest = {name: max(a.nbytes for k, (_, a) in t.items() if k in ASKED) for name, t in SHARDS.items()}
    rings = sorted(cards[0].pinned_sizes)
    want = sorted(direct_read_bound(n) for n in largest.values() for _ in range(pinned_uploads_in_flight()))
    assert rings == want                                    # one ring per shard, its depth and slot the system file's
    assert sorted(cards[0].freed) == rings                  # every slot given back
    _, cards, _ = run(F16, chunk=4096)
    assert set(cards[0].pinned_sizes) == {4096}
