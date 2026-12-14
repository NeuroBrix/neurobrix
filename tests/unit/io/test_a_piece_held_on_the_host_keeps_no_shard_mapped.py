"""A streamed piece held in host RAM holds its own bytes, never a view that keeps its whole shard mapped.

safetensors hands the compiled loader each tensor as a view of the WHOLE shard, mapped private (copy-on-write,
`UntypedStorage.from_file(shared=False)`). A weight kept on the host with no dtype conversion was that view, and a
pageable held piece (`pinned_block.held_weights`, the pieces past the pinned-memory cap) kept those views, so every
shard it read from stayed mapped for as long as the tier held it. Windows charges a copy-on-write view to the commit
limit whole: a 30B MoE streamed on a 12 GB card with 63 GB of RAM gained 4.5-6.5 GB of commit per ~1.2 GB pageable
piece and exhausted the commit limit at the 36th of 49 segments.

Driven through the real loader (`GraphExecutor._load_weights_native` -> `held_weights` -> `WeightLoader.load_component`
on "cpu") over a synthetic container whose shards are each much larger than the piece read from them, segment after
segment, past the tier's held pieces: after every segment no shard of the container is mapped by this process, and the
tier holds exactly its pieces' bytes with the stored values. Injection: hold the piece as read, without
`in_one_block` in `held_weights` -> red (one live mapping per held piece, each the size of its whole shard).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from neurobrix.core.runtime.host_held import HostHeldPieces  # noqa: E402

COMP = "model"
SEGMENTS, HELD = 6, 4                  # the tier holds the first four pieces; the last two stream from the disk


@pytest.fixture(autouse=True)
def _reader_ceiling(monkeypatch):
    """No plan declares the weight reader's ceiling here: as a plan would."""
    from neurobrix.core import workspace
    monkeypatch.setattr(workspace, "_LOAD_CEILING", 2)
    monkeypatch.setattr(workspace, "_READER", None)


def _container(root: Path) -> Path:
    """One shard per segment: the piece's weight beside a tensor sixteen times its size it never reads."""
    weights = root / "components" / COMP / "weights"
    weights.mkdir(parents=True)
    tensors = {}
    for i in range(SEGMENTS):
        shard = f"shard_{i:03d}.safetensors"
        save_file({f"layers.{i}.w": torch.full((256, 256), float(i + 1), dtype=torch.bfloat16),
                   f"other.{i}": torch.zeros((1024, 1024), dtype=torch.bfloat16)}, str(weights / shard))
        tensors[f"layers.{i}.w"] = {"shard": shard, "shape": [256, 256]}
        tensors[f"other.{i}"] = {"shard": shard, "shape": [1024, 1024]}
    (weights.parent / "weights_index.json").write_text(json.dumps(
        {"version": "1.0", "format": "nbx-weights-index", "component": COMP,
         "shards": {f"shard_{i:03d}.safetensors": {} for i in range(SEGMENTS)}, "tensors": tensors}))
    (root / "manifest.json").write_text(json.dumps({"model_name": root.name}))
    return root


def _mapped(root: Path) -> list:
    """This process's live mappings of the container's files."""
    return [line for line in Path("/proc/self/maps").read_text().splitlines() if str(root) in line]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads this process's mappings in /proc/self/maps")
def test_held_and_streamed_pieces_leave_no_shard_mapped(tmp_path):
    from neurobrix.core.runtime.graph_executor import GraphExecutor
    root = _container(tmp_path)
    tier = HostHeldPieces(COMP, {"pieces": list(range(HELD)), "pinned": []})    # pageable: past the pinned cap

    def run_segment(i):
        ge = GraphExecutor.__new__(GraphExecutor)
        ge.device, ge.mode, ge.host_held = "cpu", "compiled", tier.pieces.get(i)
        ge._placement_torch_dtype = lambda: torch.bfloat16                      # stored dtype: no conversion
        ge.consumed_weight_names = lambda: None
        ge._consumed_in_loader_space = lambda *a: {f"layers.{i}.w"}
        ge._borrow = lambda only: (only, {})
        ge._note_loader_rate = lambda *a: None
        ge._load_weights_native(str(root), COMP, None)
        assert ge._weights[f"layers.{i}.w"].eq(i + 1).all()
        del ge                                                                  # the piece unloads after its run

    piece_bytes = 256 * 256 * 2
    for i in range(SEGMENTS):
        run_segment(i)
        assert _mapped(root) == [], f"segment {i} left its shard mapped"
        held = [p for p in tier.pieces.values() if p.host is not None]
        assert len(held) == min(i + 1, HELD)
        assert sum(p.nbytes for p in held) == len(held) * piece_bytes
    for i, p in tier.pieces.items():
        assert p.host[f"layers.{i}.w"].eq(i + 1).all()
    tier.release()
