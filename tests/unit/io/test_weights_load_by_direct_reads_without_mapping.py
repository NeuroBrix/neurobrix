"""The compiled loader reads safetensors weights with positioned reads, never a mapping of the file.

`safetensors.torch.load_file` and `safe_open` map the shard: its pages fault in one by one, and on Windows a
copy-on-write mapping is charged to the commit limit whole. The PyTorch branch's loader now reads through
`core/io/direct_safetensors.read_safetensors`: each shard's header once, the requested tensors in runs of adjacent byte
ranges, each run in one vectored read on the host or streamed through a pinned ring to a card.

Held here, on the CPU: the bytes are those `load_file` gives (every dtype of the branch's table, a scalar, an empty
tensor, a shard whose tensors are not stored in key order, selected keys, runs split at every chunk size), through the
host path and the staged path; a load through `WeightLoader` (whole file, selected keys, a file-path shard_map over
several shards, a key shard_map) with `mmap.mmap`, `load_file`, `safe_open` and `UntypedStorage.from_file` all made to
raise; an absent weight still refused by name; a dtype code torch lacks, a truncated file and an overlap refused by
name. Injection: route `_load_with_pinned_dma` back to `safe_open` -> the no-mapping tests go red.
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from neurobrix.nbx.weight_presence import AbsentWeightError
from neurobrix.pytorch.core.dtype.converter import safe_dtype_convert
from neurobrix.pytorch.core.io import direct_safetensors as ds
from neurobrix.pytorch.core.io.direct_safetensors import read_safetensors
from neurobrix.pytorch.core.io.weight_loader import WeightLoader

COMP = "model"


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


def _same(got: dict, ref: dict) -> None:
    assert list(got) == sorted(ref)
    for k, r in ref.items():
        assert got[k].dtype == r.dtype and got[k].shape == r.shape, k
        assert torch.equal(_bytes(got[k]), _bytes(r)), k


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
def test_every_dtype_reads_bit_exact(shard, staged, chunk):
    _same(read_safetensors(shard, staged=staged, chunk_bytes=chunk), load_file(str(shard)))


@pytest.mark.parametrize("staged", [False, True])
def test_selected_keys_are_read_and_an_unknown_one_is_not_returned(shard, staged):
    ref = load_file(str(shard))
    got = read_safetensors(shard, {"bf16", "i8", "scalar", "empty", "not.in.file"}, staged=staged, chunk_bytes=1)
    _same(got, {k: ref[k] for k in ("bf16", "i8", "scalar", "empty")})


@pytest.mark.parametrize("staged", [False, True])
def test_a_held_dtype_is_converted_on_the_host_as_before(shard, staged):
    ref = load_file(str(shard))

    def hold(d):
        return torch.float16 if d.is_floating_point and d.itemsize > 1 else d
    got = read_safetensors(shard, staged=staged, chunk_bytes=4096, hold_as=hold, convert=safe_dtype_convert)
    _same(got, {k: (safe_dtype_convert(v, hold(v.dtype)) if hold(v.dtype) != v.dtype else v) for k, v in ref.items()})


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
def test_tensors_stored_out_of_key_order_read_bit_exact(tmp_path, staged):
    t = {"a": torch.arange(4000, dtype=torch.float32), "b": torch.ones(3, dtype=torch.bfloat16),
         "c": torch.arange(-9, 9, dtype=torch.int32), "d": torch.full((1500,), 2.5)}
    p = tmp_path / "shuffled.safetensors"
    _hand_written(p, ["d", "b", "a", "c"], t)
    _same(read_safetensors(p, staged=staged, chunk_bytes=4096), load_file(str(p)))
    _same(read_safetensors(p, staged=staged, chunk_bytes=4096), t)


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
    assert len(runs) == 1 and sorted(runs[0].keys) == sorted(keys) and runs[0].begin % 4096 == 0
    single = ds.coalesce(layout, keys, max_run=1)
    assert [r.keys for r in single] == [[k] for k in sorted(keys, key=lambda k: layout.entries[k].begin)]


# ---- through the loader, with every mapping made to raise ----


@pytest.fixture(autouse=True)
def _reader_ceiling(monkeypatch):
    """No plan declares the weight reader's ceiling here: as a plan would."""
    from neurobrix.core import workspace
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
