"""The compiled loader reads safetensors weights through the process's weight reader, never a mapping of the file.

`safetensors.torch.load_file` and `safe_open` map the shard: its pages fault in one by one, and on Windows a
copy-on-write mapping is charged to the commit limit whole. The PyTorch branch's loader now reads through
`core/io/direct_safetensors.read_safetensors`: each shard's header once, the requested tensors in runs of adjacent byte
ranges, each run in one read of the weight reader (`core.workspace.weight_reader`, its reads split across its width)
on the host, or streamed through a pinned ring to a card, where a tensor held in another dtype is uploaded as stored
and converted on the device.

Held here, on the CPU: the bytes are those `load_file` gives (every dtype of the branch's table, a scalar, an empty
tensor, a shard whose tensors are not stored in key order, selected keys, runs split at every chunk size), through the
host path and the staged path; a held dtype converted bit-exact on both, a tensor larger than the bound converted
chunk by chunk; on the staged path a conversion that keeps the width runs ON the target device in the tensor's own
bytes (the device stood in by `meta`), one that changes it on the host into a ring slot of at most the bound, and the
device holds the tensors alone; the bound is the configured read size, never above the largest tensor read, rounded
up so every cut holds whole elements; a converted tensor's raw bytes kept by no view on the host path; tensors further
apart than the gap read apart; every read goes through the process's weight reader; a load through
`WeightLoader` (whole file, selected keys, a file-path shard_map over several shards, a key shard_map) with
`mmap.mmap`, `load_file`, `safe_open` and `UntypedStorage.from_file` all made to raise; an absent weight still refused
by name; a dtype code torch lacks, a truncated file, a range that is not its shape's size and an overlap refused by
name, a tensor nested in a larger one refused against it; a bf16 value past the fp16 range held as fp16 at +-65504 on
the staged path (in place) and the host path, a NaN kept; a tensor at an offset its width does not divide read
bit-exact. On a card (skipped without one):
the device conversion is bit-identical to the host's on every bf16 and fp8 pattern but a NaN (a NaN either
way) and on the fp32 edges. Injection:
route `_load_with_pinned_dma` back to `safe_open` -> the no-mapping tests go red; convert on the host before the
upload -> the device-conversion test goes red; convert into a temporary -> the own-bytes test goes red; drop the size
check, the overlap check, the clone of a misaligned slice, the cap at the largest tensor, the rounding to
`DIRECT_READ_ALIGN`, the gap test, the reading of `io.direct_read_chunk_bytes`, the apart reading of converted
tensors, or the fp16 clamp of a bf16 conversion (or clamp it in bf16) -> the test named for it goes red.
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from neurobrix.core import workspace
from neurobrix.nbx.weight_presence import AbsentWeightError
from neurobrix.pytorch.core.dtype.converter import safe_dtype_convert
from neurobrix.pytorch.core.io import direct_safetensors as ds
from neurobrix.pytorch.core.io.direct_safetensors import read_safetensors
from neurobrix.pytorch.core.io.weight_loader import WeightLoader

COMP = "model"


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


def _same(got: dict, ref: dict) -> None:
    """The same tensors, bit for bit (a loader's dict is in the order its parallel reads end: not compared)."""
    assert sorted(got) == sorted(ref)
    for k, r in ref.items():
        assert got[k].dtype == r.dtype and got[k].shape == r.shape, k
        assert torch.equal(_bytes(got[k]), _bytes(r)), k


def _read(monkeypatch, *args, chunk=None, **kwargs) -> dict:
    """`read_safetensors` with the configured read size (`io.direct_read_chunk_bytes`) stood at `chunk` bytes for
    this one call (None: the configured one as it stands)."""
    with monkeypatch.context() as m:
        if chunk is not None:
            m.setattr(workspace, "direct_read_chunk_bytes", lambda: chunk)
        return read_safetensors(*args, **kwargs)


def _every_dtype() -> dict:
    g = torch.Generator().manual_seed(0)
    f = torch.randn(37, 19, generator=g) * 100
    return {"bf16": f.to(torch.bfloat16), "f16": f.to(torch.float16), "f32": f, "f64": f.double()[:3],
            "f8_e4m3": (f / 100).to(torch.float8_e4m3fn), "f8_e5m2": (f / 100).to(torch.float8_e5m2),
            "i8": torch.randint(-128, 128, (513,), dtype=torch.int8, generator=g),
            "u8_packed": torch.randint(0, 256, (64, 33), dtype=torch.uint8, generator=g),
            "i32_packed": torch.randint(-2**31, 2**31 - 1, (11, 7), dtype=torch.int32, generator=g),
            "i16": torch.arange(-5, 6, dtype=torch.int16), "i64": torch.arange(9, dtype=torch.int64),
            "mask": torch.tensor([True, False, True]), "scalar": torch.tensor(3.25), "empty": torch.empty(0, 8),
            "empty_bf16": torch.empty(4, 0, dtype=torch.bfloat16)}


@pytest.fixture
def shard(tmp_path) -> Path:
    p = tmp_path / "every.safetensors"
    save_file(_every_dtype(), str(p))
    return p


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("chunk", [None, 1, 4096, 1 << 20])
def test_every_dtype_reads_bit_exact(shard, staged, chunk, monkeypatch):
    got = _read(monkeypatch, shard, staged=staged, chunk=chunk)
    _same(got, load_file(str(shard)))
    assert list(got) == sorted(got)                         # the reader's own order: sorted keys


@pytest.mark.parametrize("staged", [False, True])
def test_selected_keys_are_read_and_an_unknown_one_is_not_returned(shard, staged, monkeypatch):
    ref = load_file(str(shard))
    got = _read(monkeypatch, shard, {"bf16", "i8", "scalar", "empty", "not.in.file"}, staged=staged, chunk=1)
    _same(got, {k: ref[k] for k in ("bf16", "i8", "scalar", "empty")})


@pytest.mark.parametrize("staged", [False, True])
def test_a_held_dtype_converts_bit_exact_on_either_path(shard, staged, monkeypatch):
    ref = load_file(str(shard))

    def hold(d):
        return torch.float16 if d.is_floating_point and d.itemsize > 1 else d
    got = _read(monkeypatch, shard, staged=staged, chunk=4096, hold_as=hold, convert=safe_dtype_convert)
    _same(got, {k: (safe_dtype_convert(v, hold(v.dtype)) if hold(v.dtype) != v.dtype else v) for k, v in ref.items()})


def _floats() -> dict:
    """Floating tensors larger than a 4096-byte bound, odd element counts, values past the fp16 range."""
    g = torch.Generator().manual_seed(1)
    f = torch.randn(3001, generator=g) * 3e4
    return {"bf16": f.to(torch.bfloat16), "f32": f, "f16": (f / 4).to(torch.float16), "f64": f.double()[:1999],
            "f8_e4m3": (f / 1e5).to(torch.float8_e4m3fn), "f8_e5m2": (f / 1e3).to(torch.float8_e5m2),
            "i32": torch.arange(-2500, 2501, dtype=torch.int32)}


def _to_half(d: torch.dtype) -> torch.dtype:
    return torch.float16 if d.is_floating_point else d


@pytest.mark.parametrize("staged", [False, True])
def test_a_tensor_larger_than_the_bound_converts_chunk_by_chunk_bit_exact(tmp_path, staged, monkeypatch):
    ref = _floats()
    p = tmp_path / "big.safetensors"
    save_file(ref, str(p))
    got = _read(monkeypatch, p, staged=staged, chunk=4096, hold_as=_to_half, convert=safe_dtype_convert)
    _same(got, {k: safe_dtype_convert(v, _to_half(v.dtype)) for k, v in ref.items()})


def _recording(seen: list):
    """`safe_dtype_convert`, each call recorded: (tensor's device, out's device, out given, out's bytes, out's storage
    is the tensor's)."""
    def convert(t, d, out=None):
        seen.append((t.device.type, None if out is None else out.device.type, out is not None,
                     0 if out is None else out.numel() * out.element_size(),
                     out is not None and out.device.type != "meta"
                     and out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()))
        return safe_dtype_convert(t, d, out=out)
    return convert


def test_a_card_load_converts_a_same_width_tensor_where_it_landed_and_another_width_on_the_host(tmp_path,
                                                                                                monkeypatch):
    """The staged path (`meta` stands for the card): a tensor held in a dtype of its stored width (bf16 -> fp16) is
    converted ON the device, into its own bytes; one of another width (fp32, fp64, fp8 -> fp16) is converted on the
    host into a ring slot, never more than the bound's bytes; every conversion writes into `out` (no temporary)."""
    ref = _floats()
    p = tmp_path / "big.safetensors"
    save_file(ref, str(p))
    seen = []
    got = _read(monkeypatch, p, device="meta", staged=True, chunk=4096, hold_as=_to_half,
                convert=_recording(seen))
    assert seen and all(given for _, _, given, _, _ in seen), seen
    same = [s for s in seen if s[0] == "meta"]
    other = [s for s in seen if s[0] == "cpu"]
    assert same and all(o == "meta" for _, o, _, _, _ in same)
    assert other and all(o == "cpu" and n <= 4096 for _, o, _, n, _ in other)
    assert len(same) + len(other) == len(seen)
    assert all(got[k].device.type == "meta" and got[k].dtype == _to_half(v.dtype) and got[k].shape == v.shape
               for k, v in ref.items())


def test_a_same_width_conversion_writes_the_tensor_s_own_bytes_and_nothing_else_is_held(tmp_path, monkeypatch):
    """On the staged path (the CPU stands for the card) a bf16 weight held as fp16 is converted in the very bytes it
    was uploaded to, and every tensor's storage is its own bytes: the device holds the tensors and nothing else."""
    ref = _floats()
    p = tmp_path / "big.safetensors"
    save_file(ref, str(p))
    seen = []
    got = _read(monkeypatch, p, staged=True, chunk=4096, hold_as=_to_half, convert=_recording(seen))
    _same(got, {k: safe_dtype_convert(v, _to_half(v.dtype)) for k, v in ref.items()})
    in_place = [s for s in seen if s[4]]
    assert in_place and len(in_place) == -(-ref["bf16"].numel() * 2 // 4096)        # every chunk of bf16, in place
    for k, t in got.items():
        assert t.untyped_storage().nbytes() == t.numel() * t.element_size(), k


def test_every_read_goes_through_the_process_weight_reader(shard, monkeypatch):
    reads = []
    real = workspace.weight_reader

    class Recording:
        def __init__(self, inner):
            self.inner = inner

        def read_bytes(self, fd, offset, nbytes):
            reads.append(nbytes)
            return self.inner.read_bytes(fd, offset, nbytes)
    monkeypatch.setattr(ds, "weight_reader", lambda source=None: Recording(real(source)))
    for staged in (False, True):
        reads.clear()
        _same(read_safetensors(shard, staged=staged), load_file(str(shard)))
        layout = ds.ShardLayout(str(shard))
        assert sum(reads) >= sum(e.nbytes for e in layout.entries.values()) and reads


def test_a_bf16_weight_past_the_fp16_range_held_as_fp16_is_clamped_where_it_landed(tmp_path, monkeypatch):
    """The staged path's in-place conversion (the CPU stands for the card; every chunk converted into the tensor's own
    bytes) and the host's hold a bf16 value past the fp16 range at ±65504, never an infinity (in bf16 the bound 65504
    itself rounds to 65536); a NaN stays a NaN, a value inside the range is converted as is."""
    values = [65280.0, 65536.0, 1e5, -1e5, 3e38, -3e38, float("inf"), float("-inf"), float("nan"), 1.0, -0.5, 0.0]
    want = torch.tensor([65280.0, 65504.0, 65504.0, -65504.0, 65504.0, -65504.0, 65504.0, -65504.0, float("nan"),
                         1.0, -0.5, 0.0] * 1024, dtype=torch.float16)
    big = torch.tensor(values * 1024, dtype=torch.bfloat16)
    p = tmp_path / "past_fp16.safetensors"
    save_file({"w": big}, str(p))
    seen = []
    got = _read(monkeypatch, p, staged=True, chunk=4096, hold_as=_to_half, convert=_recording(seen))
    assert seen and all(s[4] for s in seen), seen                                      # every chunk in place
    for held in (got["w"], safe_dtype_convert(big, torch.float16), read_safetensors(p, hold_as=_to_half,
                                                                                    convert=safe_dtype_convert)["w"]):
        assert held.dtype == torch.float16 and torch.equal(held.isnan(), want.isnan())
        assert torch.equal(held[~want.isnan()], want[~want.isnan()])
    assert torch.equal(_bytes(big), _bytes(torch.tensor(values * 1024, dtype=torch.bfloat16))), "the source is left as read"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the device conversion is proved on a card")
def test_the_device_conversion_is_bit_identical_to_the_host_one(tmp_path, monkeypatch):
    bits16 = torch.arange(-2**15, 2**15, dtype=torch.int32).to(torch.int16)
    bits8 = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8)
    g = torch.Generator().manual_seed(2)
    edges = torch.tensor([0.0, -0.0, 65504.0, -65504.0, 65519.0, 65520.0, 1e5, -1e5, 6.1e-5, 5.96e-8, 2.9e-8, 1e-10,
                          float("inf"), float("-inf"), float("nan")])
    f32 = torch.cat([edges, torch.randn(1 << 20, generator=g) * 1e3, torch.randn(1 << 16, generator=g) * 1e-6])
    cases = {"bf16": bits16.view(torch.bfloat16), "f32": f32, "f8_e4m3": bits8.view(torch.float8_e4m3fn),
             "f8_e5m2": bits8.view(torch.float8_e5m2), "f16": bits16.view(torch.float16)}
    for want in (torch.float16, torch.float32, torch.bfloat16):
        for name, t in cases.items():
            if t.dtype == want:
                continue
            host = safe_dtype_convert(t, want)
            card = safe_dtype_convert(t.cuda(), want).cpu()
            # a NaN stays a NaN; its payload bits are the device's own (254 bf16 NaN patterns differ on a V100)
            nan = t.isnan()
            assert torch.equal(card.isnan(), nan) and torch.equal(host.isnan(), nan), (name, want)
            assert torch.equal(_bytes(card[~nan]), _bytes(host[~nan])), (name, want)
    p = tmp_path / "big.safetensors"
    save_file(_floats(), str(p))
    host = read_safetensors(p, hold_as=_to_half, convert=safe_dtype_convert)
    for chunk in (4096, None):
        card = _read(monkeypatch, p, device="cuda:0", chunk=chunk, hold_as=_to_half, convert=safe_dtype_convert)
        torch.cuda.synchronize()
        _same({k: v.cpu() for k, v in card.items()}, host)


def _hand_written(path: Path, order: list, tensors: dict, dtype_code=None) -> None:
    """A safetensors file whose data lies in `order`, its header listing the keys sorted (not in offset order)."""
    header, blobs, off = {}, [], 0
    codes = {torch.float32: "F32", torch.bfloat16: "BF16", torch.int32: "I32"}
    for k in order:
        b = _bytes(tensors[k].contiguous()).numpy().tobytes()
        header[k] = {"dtype": dtype_code or codes[tensors[k].dtype], "shape": list(tensors[k].shape),
                     "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(dict(sorted(header.items()))).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


@pytest.mark.parametrize("staged", [False, True])
def test_tensors_stored_out_of_key_order_read_bit_exact(tmp_path, staged, monkeypatch):
    t = {"a": torch.arange(4000, dtype=torch.float32), "b": torch.ones(3, dtype=torch.bfloat16),
         "c": torch.arange(-9, 9, dtype=torch.int32), "d": torch.full((1500,), 2.5)}
    p = tmp_path / "shuffled.safetensors"
    _hand_written(p, ["d", "b", "a", "c"], t)
    _same(_read(monkeypatch, p, staged=staged, chunk=4096), load_file(str(p)))
    _same(_read(monkeypatch, p, staged=staged, chunk=4096), t)


def test_a_dtype_code_torch_lacks_is_refused_by_name(tmp_path):
    p = tmp_path / "u32.safetensors"
    _hand_written(p, ["a"], {"a": torch.arange(4, dtype=torch.int32)}, dtype_code="U32")
    with pytest.raises(ValueError, match="'a' as 'U32'"):
        read_safetensors(p)


def test_a_truncated_file_is_refused_by_name(shard):
    shard.write_bytes(shard.read_bytes()[:-16])
    with pytest.raises(ValueError, match="file truncated"):
        read_safetensors(shard)


def test_a_held_dtype_without_its_conversion_is_refused(shard):
    with pytest.raises(ValueError, match="convert"):
        read_safetensors(shard, hold_as=lambda d: d)


def test_runs_join_adjacent_tensors_within_the_bound(shard):
    layout = ds.ShardLayout(str(shard))
    keys = [k for k, e in layout.entries.items() if e.nbytes]
    runs = ds.coalesce(layout, keys, max_run=1 << 20)
    first = min(layout.entries[k].begin for k in keys)
    assert len(runs) == 1 and sorted(runs[0].keys) == sorted(keys) and runs[0].begin == first   # at its first tensor
    single = ds.coalesce(layout, keys, max_run=1)
    assert [r.keys for r in single] == [[k] for k in sorted(keys, key=lambda k: layout.entries[k].begin)]


def _raw(path: Path, header: dict, data: bytes) -> None:
    """A safetensors file of `header` (as given: no check) over `data`."""
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def test_a_range_that_is_not_its_shape_s_size_is_refused_by_name(tmp_path):
    p = tmp_path / "short.safetensors"
    _raw(p, {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 12]}}, bytes(16))
    with pytest.raises(ValueError, match="'a'.*not its size"):
        read_safetensors(p)


def test_two_overlapping_tensors_are_refused_by_name(tmp_path):
    p = tmp_path / "overlap.safetensors"
    _raw(p, {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
             "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}}, bytes(24))
    for staged in (False, True):
        with pytest.raises(ValueError, match="'b' overlaps 'a'"):
            read_safetensors(p, staged=staged)


def test_a_tensor_nested_in_a_larger_one_is_refused_by_name_before_one_past_it(tmp_path):
    """`b` lies inside `a`, `c` overlaps `a` alone: the scan refuses `b` against `a`, the first overlap in offset order."""
    p = tmp_path / "nested.safetensors"
    _raw(p, {"a": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
             "b": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
             "c": {"dtype": "F32", "shape": [4], "data_offsets": [24, 40]}}, bytes(40))
    for staged in (False, True):
        with pytest.raises(ValueError, match="'b' overlaps 'a'"):
            read_safetensors(p, staged=staged)
    with pytest.raises(ValueError, match="'b' overlaps 'a'"):
        read_safetensors(p, keys=["c"])


@pytest.mark.parametrize("offsets", [[-4, 0], [8, 4]])
def test_a_range_before_the_payload_or_reversed_is_refused_by_name(tmp_path, offsets):
    p = tmp_path / "outside.safetensors"
    _raw(p, {"a": {"dtype": "F32", "shape": [1], "data_offsets": offsets}}, bytes(16))
    with pytest.raises(ValueError, match="'a'.*outside the payload"):
        read_safetensors(p)


def test_an_overlap_between_a_kept_and_a_converted_tensor_is_refused(tmp_path):
    # held as float32, `a` is read as stored and `b` converted: two groups, each alone in its own; the file refuses it
    p = tmp_path / "overlap_groups.safetensors"
    _raw(p, {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
             "b": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}, bytes(16))
    for staged in (False, True):
        with pytest.raises(ValueError, match="overlaps"):
            read_safetensors(p, staged=staged, hold_as=lambda d: torch.float32, convert=safe_dtype_convert)


@pytest.mark.parametrize("chunk", [0, -4096, True, 4096.0])
def test_a_read_size_given_that_is_not_a_positive_integer_is_refused(chunk):
    from neurobrix.core.workspace import direct_read_bound
    with pytest.raises(ValueError, match="direct read size"):
        direct_read_bound(1 << 20, chunk)


@pytest.mark.parametrize("slots", [0, -1, True])
def test_a_pinned_ring_of_no_slot_is_refused(slots):
    with pytest.raises(ValueError, match="pinned staging ring"):
        ds._Ring(slots, 4096, False)


def test_the_ring_depth_defaults_to_the_configured_one(tmp_path, monkeypatch):
    p = tmp_path / "w.safetensors"
    save_file({"a": torch.arange(8, dtype=torch.float32)}, str(p))
    depths = []
    real = ds._Ring

    def ring(slots, size, cuda):
        depths.append(slots)
        return real(slots, size, cuda)
    monkeypatch.setattr(ds, "_Ring", ring)
    monkeypatch.setattr(ds, "pinned_uploads_in_flight", lambda: 3)
    read_safetensors(p, staged=True)
    read_safetensors(p, staged=True, slots=1)
    assert depths == [3, 1]


def test_a_card_load_makes_its_pinned_slots_under_the_card_it_loads_onto(monkeypatch):
    from types import SimpleNamespace
    inside, seen = [], []

    class _Card:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            inside.append(self.device)

        def __exit__(self, *a):
            inside.pop()

    class _Stop(Exception):
        pass

    def staged(ld, slots, cuda):
        seen.append(list(inside))
        raise _Stop
    monkeypatch.setattr(torch.cuda, "device", _Card)
    monkeypatch.setattr(ds, "_Staged", staged)
    ld = SimpleNamespace(device="cuda:1", bound=4096, layout=SimpleNamespace(entries={}), held=lambda k: None)
    with pytest.raises(_Stop):
        ds._load_staged(ld, [], 2, True)
    assert seen == [["cuda:1"]]


def test_a_host_load_holds_one_run_s_read_at_a_time(tmp_path, monkeypatch):
    import gc
    import weakref
    p = tmp_path / "runs.safetensors"
    t = {"a": torch.arange(2048, dtype=torch.float32), "b": torch.arange(2048, dtype=torch.float32) + 1}
    _hand_written(p, ["a", "b"], t)
    live, real = [], ds._Load.read

    def read(self, lo, hi):
        gc.collect()
        live.append(sum(r() is not None for r in reads))
        buf = real(self, lo, hi)
        reads.append(weakref.ref(buf))
        return buf
    reads = []
    monkeypatch.setattr(ds._Load, "read", read)
    # both converted (no view keeps a read), read as two runs of one tensor each
    out = _read(monkeypatch, p, chunk=8192, hold_as=lambda d: torch.float16, convert=safe_dtype_convert)
    assert len(live) == 2 and live == [0, 0]
    assert torch.equal(out["b"], t["b"].half())


@pytest.mark.parametrize("staged", [False, True])
def test_a_tensor_at_an_offset_its_width_does_not_divide_reads_bit_exact(tmp_path, staged):
    """`b` starts 3 bytes into the data (not a multiple of 4): a view of the read refuses it, so it is copied first."""
    b = torch.arange(-3, 1997, dtype=torch.float32) * 0.5
    p = tmp_path / "odd.safetensors"
    data = bytes([7, 8, 9]) + _bytes(b).numpy().tobytes()
    _raw(p, {"a": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]},
             "b": {"dtype": "F32", "shape": [2000], "data_offsets": [3, 3 + 8000]}}, data)
    want = {"a": torch.tensor([7, 8, 9], dtype=torch.uint8), "b": b}
    _same(read_safetensors(p, staged=staged), want)
    half = read_safetensors(p, staged=staged, hold_as=_to_half, convert=safe_dtype_convert)
    _same(half, {"a": want["a"], "b": b.to(torch.float16)})


def _rings(monkeypatch) -> list:
    """The size of every staging ring the loader makes."""
    sizes = []
    real = ds._Ring

    class Ring(real):
        def __init__(self, slots, size, cuda):
            sizes.append(size)
            super().__init__(slots, size, cuda)
    monkeypatch.setattr(ds, "_Ring", Ring)
    return sizes


def test_the_bound_never_passes_the_largest_tensor_read(shard, monkeypatch):
    sizes = _rings(monkeypatch)
    layout = ds.ShardLayout(str(shard))
    largest = max(e.nbytes for e in layout.entries.values())
    reads = []
    real = ds.weight_reader

    class Recording:
        def __init__(self, inner):
            self.inner = inner

        def read_bytes(self, fd, offset, nbytes):
            reads.append(nbytes)
            return self.inner.read_bytes(fd, offset, nbytes)
    monkeypatch.setattr(ds, "weight_reader", lambda source=None: Recording(real(source)))
    _same(_read(monkeypatch, shard, staged=True, chunk=1 << 28), load_file(str(shard)))
    assert sizes == [-(-largest // 4096) * 4096] and largest < 4096
    for staged in (False, True):
        reads.clear()
        _read(monkeypatch, shard, staged=staged, chunk=1 << 28)
        assert reads and max(reads) <= 4096


def test_the_configured_read_size_is_the_bound(tmp_path, monkeypatch):
    """`io.direct_read_chunk_bytes` is read from the system configuration, and a load is
    bounded by it: a 64 KiB tensor read through slots of the configured 8 KiB."""
    y = tmp_path / "system.yml"
    y.write_text("io:\n  direct_read_chunk_bytes: 8192\n  pinned_uploads_in_flight: 2\n")
    monkeypatch.setattr(workspace, "SYSTEM_YML", y)
    assert workspace.direct_read_chunk_bytes() == 8192
    sizes = _rings(monkeypatch)
    p = tmp_path / "w.safetensors"
    w = torch.arange(16384, dtype=torch.float32)
    save_file({"w": w}, str(p))
    _same(read_safetensors(p, staged=True), {"w": w})
    assert sizes == [8192]


@pytest.mark.parametrize("stored,held", [(torch.bfloat16, torch.float16), (torch.float16, torch.float32),
                                         (torch.float32, torch.float16)])
def test_a_bound_its_width_does_not_divide_still_cuts_whole_elements(tmp_path, stored, held, monkeypatch):
    """A read size of 4099 bytes is rounded up to a multiple of `DIRECT_READ_ALIGN`: every cut of a converted tensor
    holds whole elements."""
    t = (torch.arange(5001, dtype=torch.float32) * 0.37).to(stored)
    p = tmp_path / "w.safetensors"
    save_file({"w": t}, str(p))
    got = _read(monkeypatch, p, staged=True, chunk=4099, hold_as=lambda d: held, convert=safe_dtype_convert)
    _same(got, {"w": safe_dtype_convert(t, held)})


def test_a_converted_tensor_s_raw_bytes_are_never_kept_by_a_kept_tensor_s_view(tmp_path, monkeypatch):
    """On a host target the tensors held as stored are views of their run's read and the converted ones are read in
    runs apart: a kept tensor's storage never holds a converted tensor's raw bytes (beyond a gap of `_MERGE_GAP`).
    `d`, the largest, sets a bound that one run of `a`, `b` and `c` would fit in."""
    t = {"a": torch.arange(1024, dtype=torch.float32), "b": torch.ones(ds._MERGE_GAP, dtype=torch.bfloat16),
         "c": torch.arange(512, dtype=torch.float32), "d": torch.zeros(1 << 18)}
    p = tmp_path / "mixed.safetensors"
    _hand_written(p, ["a", "b", "c", "d"], t)
    got = _read(monkeypatch, p, hold_as=lambda d: torch.float32, convert=safe_dtype_convert, chunk=1 << 22)
    _same(got, {**t, "b": t["b"].float()})
    for k in ("a", "c"):
        assert got[k].untyped_storage().nbytes() == t[k].numel() * 4, k


def test_tensors_further_apart_than_the_gap_are_read_apart(tmp_path):
    t = {"a": torch.ones(16), "b": torch.zeros(ds._MERGE_GAP // 4 + 1), "c": torch.ones(16)}
    p = tmp_path / "gap.safetensors"
    _hand_written(p, ["a", "b", "c"], t)
    layout = ds.ShardLayout(str(p))
    assert [r.keys for r in ds.coalesce(layout, ["a", "c"], max_run=1 << 20)] == [["a"], ["c"]]
    near = tmp_path / "near.safetensors"
    _hand_written(near, ["a", "b", "c"], {**t, "b": torch.zeros(8)})
    assert [r.keys for r in ds.coalesce(ds.ShardLayout(str(near)), ["a", "c"], max_run=1 << 20)] == [["a", "c"]]


# ---- through the loader, with every mapping made to raise ----


@pytest.fixture(autouse=True)
def _reader_ceiling(monkeypatch):
    """No plan declares the weight reader's ceiling here: as a plan would."""
    monkeypatch.setattr(workspace, "_LOAD_CEILING", 2)
    monkeypatch.setattr(workspace, "_READER", None)


@pytest.fixture
def no_mapping(monkeypatch):
    import safetensors
    import safetensors.torch

    def refuse(*a, **k):
        raise AssertionError("a weight file was mapped")
    monkeypatch.setattr(mmap, "mmap", refuse)
    monkeypatch.setattr(safetensors.torch, "load_file", refuse)
    monkeypatch.setattr(safetensors, "safe_open", refuse)
    monkeypatch.setattr(torch.UntypedStorage, "from_file", refuse)


def _container(root: Path, index_extra: dict = None) -> tuple:
    """Three shards, each holding one block's weights in several dtypes; the index, a manifest."""
    weights = root / "components" / COMP / "weights"
    weights.mkdir(parents=True)
    ref, tensors = {}, {}
    for i in range(3):
        shard = f"shard_{i:03d}.safetensors"
        part = {f"layers.{i}.w": torch.randn(64, 48).to(torch.bfloat16), f"layers.{i}.b": torch.randn(48),
                f"layers.{i}.q": torch.randint(0, 255, (96,), dtype=torch.uint8), f"layers.{i}.s": torch.tensor(1.5)}
        save_file(part, str(weights / shard))
        ref.update(part)
        tensors.update({k: {"shard": shard, "shape": list(v.shape)} for k, v in part.items()})
    tensors.update(index_extra or {})
    (weights.parent / "weights_index.json").write_text(json.dumps(
        {"version": "1.0", "component": COMP, "tensors": tensors}))
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name}))
    return root, ref


def test_a_whole_component_loads_bit_exact_without_mapping(tmp_path, no_mapping):
    root, ref = _container(tmp_path / "m")
    with WeightLoader(str(root)) as loader:
        got = loader.load_component(COMP, "cpu")
    _same(got, ref)


def test_selected_keys_load_bit_exact_without_mapping(tmp_path, no_mapping):
    root, ref = _container(tmp_path / "m")
    only = {"layers.0.w", "layers.2.s", "layers.1.q"}
    with WeightLoader(str(root)) as loader:
        got = loader.load_component(COMP, "cpu", only=only)
    _same(got, {k: ref[k] for k in only})


def test_a_held_dtype_is_applied_per_tensor_without_mapping(tmp_path, no_mapping):
    root, ref = _container(tmp_path / "m")
    with WeightLoader(str(root)) as loader:
        got = loader.load_component(COMP, "cpu", torch.float32)
    want = {k: (safe_dtype_convert(v, torch.float32)
                if WeightLoader.held_dtype(v.dtype, torch.float32) != v.dtype else v) for k, v in ref.items()}
    _same(got, want)
    assert got["layers.0.w"].dtype == torch.float32 and got["layers.0.q"].dtype == torch.uint8


@pytest.mark.parametrize("by_key", [False, True])
def test_a_shard_map_routes_every_shard_without_mapping(tmp_path, no_mapping, by_key):
    root, ref = _container(tmp_path / "m")
    shard_map = ({k: "cpu" for k in ref} if by_key else
                 {f"components/{COMP}/weights/shard_{i:03d}.safetensors": "cpu" for i in range(3)})
    with WeightLoader(str(root)) as loader:
        got = loader.load_component_with_shard_map(COMP, shard_map)
    _same(got, ref)


def test_an_absent_weight_is_still_refused_by_name(tmp_path, no_mapping):
    root, _ = _container(tmp_path / "m", {"layers.9.w": {"shard": "shard_001.safetensors", "shape": [4]}})
    with WeightLoader(str(root)) as loader, pytest.raises(AbsentWeightError, match="layers.9.w"):
        loader.load_component(COMP, "cpu")


def test_a_held_piece_holds_its_own_block(tmp_path, no_mapping):
    """The host-held tier (`pinned_block.held_weights`) gathers what the loader read into one block of its own."""
    from neurobrix.core.runtime.host_held import HostHeldPieces
    from neurobrix.pytorch.strategies.pinned_block import held_weights
    root, ref = _container(tmp_path / "m")
    tier = HostHeldPieces(COMP, {"pieces": [0], "pinned": []})
    piece = tier.pieces[0]
    only = {"layers.0.w", "layers.0.b"}

    def read():
        with WeightLoader(str(root)) as loader:
            return loader.load_component(COMP, "cpu", only=only)
    got = held_weights(piece, read, "cpu")
    _same(got, {k: ref[k] for k in only})
    storages = {piece.host[k].untyped_storage().data_ptr() for k in only}
    assert len(storages) == 1                               # both weights are views of the one block
    piece_bytes = sum(ref[k].numel() * ref[k].element_size() for k in only)
    assert piece.nbytes == piece_bytes
    tier.release()
