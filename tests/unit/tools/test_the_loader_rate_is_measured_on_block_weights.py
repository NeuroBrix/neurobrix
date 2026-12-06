"""tools/profile_facts.py measures the engine's own loader (`weight_load_gbps`) on a component's first BLOCK weights up
to a stored budget (the host-held path loads block weights only). What the test would do if the selection were
wrong: a non-block weight measured, the budget overshot by more than its last tensor, or a component without shards
not refused — red. The selection is each Prism's `facts_probe.block_keys` / `stored_dtype`, which the tool's
`weight_load_gbps` runs (the Triton Prism's here; the PyTorch Prism's twin selects the same)."""
import json
import struct
from pathlib import Path

import pytest

from neurobrix.triton.prism import facts_probe as PF


def _shard(path: Path, tensors):
    """A safetensors file of uint8 tensors {name: nbytes}, in the given order."""
    header, off = {}, 0
    for name, n in tensors:
        header[name] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)


def test_the_measured_set_is_block_weights_up_to_the_budget(tmp_path):
    w = tmp_path / "components" / "c" / "weights"
    w.mkdir(parents=True)
    _shard(w / "shard_000.safetensors", [("embed.weight", 4000), ("block.0.w", 3000), ("block.1.w", 3000),
                                         ("block.2.w", 3000), ("final_norm.weight", 10)])
    keys, stored, shards = PF.block_keys(tmp_path, "c", 5000 / 1e9)
    assert keys == ["block.0.w", "block.1.w"], keys
    assert stored == 6000 and [s.name for s in shards] == ["shard_000.safetensors"]


def test_a_component_without_shards_is_refused_by_name(tmp_path):
    (tmp_path / "components" / "x" / "weights").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no shard under"):
        PF.block_keys(tmp_path, "x", 1.0)


def test_the_rate_is_keyed_by_the_dtype_holding_most_of_the_bytes(tmp_path):
    w = tmp_path / "components" / "c" / "weights"
    w.mkdir(parents=True)
    header, off = {}, 0
    for name, dt, n in (("block.0.a", "F32", 4000), ("block.0.b", "BF16", 1000)):
        header[name] = {"dtype": dt, "shape": [n // (4 if dt == "F32" else 2)], "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    (w / "shard_000.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)
    assert PF.stored_dtype([w / "shard_000.safetensors"], ["block.0.a", "block.0.b"]) == "F32"
    assert PF.stored_dtype([w / "shard_000.safetensors"], ["block.0.b"]) == "BF16"
