"""Unit tests for Triton Brick 1 SSD mmap disk streaming and slow_plan estimation."""

from __future__ import annotations

import mmap
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import nbxtensor
from neurobrix.triton.mapped_pages import ShardMaps, advise_no_cache, can_drop_pages
from neurobrix.triton.prism.solver import ComponentMemory, DeviceState, PrismSolver
from neurobrix.triton.strategies.disk_tensor_stream import stream_embedding_rows, stream_linear_chunks


def test_mapped_pages_and_bounded_chunked_vocab_streaming():
    rng = np.random.default_rng(7)
    vocab_size, hidden_dim = 64, 16
    table = rng.standard_normal((vocab_size, hidden_dim), dtype=np.float32)
    hidden_np = rng.standard_normal((2, hidden_dim), dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        shard = Path(td) / "vocab.bin"
        shard.write_bytes(table.tobytes())
        with open(shard, "rb") as fh:
            assert isinstance(advise_no_cache(fh.fileno()), bool)

        maps = ShardMaps(access=mmap.ACCESS_READ, no_cache=True)
        seen_give_back = []
        orig_note = maps.note
        orig_give_back = maps.give_back
        noted_bytes = {}

        def tracked_note(view, path, offset, nbytes):
            noted_bytes[int(view.data_ptr())] = nbytes
            return orig_note(view, path, offset, nbytes)

        def tracked_give_back(view):
            seen_give_back.append(noted_bytes[int(view.data_ptr())])
            return orig_give_back(view)

        maps.note = tracked_note
        maps.give_back = tracked_give_back

        toks = [3, 17, 63, 0]
        emb = stream_embedding_rows(maps, str(shard), 0, toks, vocab_size, hidden_dim, "float32", device="cpu")
        np.testing.assert_allclose(emb.numpy(), table[toks], atol=1e-6)
        assert len(seen_give_back) == len(toks)
        assert max(seen_give_back) == hidden_dim * 4

        seen_give_back.clear()
        logits = stream_linear_chunks(
            maps, str(shard), 0, nbxtensor.from_numpy(hidden_np, device="cpu"),
            vocab_size, hidden_dim, "float32", chunk_rows=19,
        )
        np.testing.assert_allclose(logits.numpy(), hidden_np @ table.T, atol=1e-5)
        # Bounded: 4 chunks (19, 19, 19, 7) each given back via ShardMaps.give_back
        assert len(seen_give_back) == 4
        assert max(seen_give_back) == 19 * hidden_dim * 4


def test_try_cpu_streaming_accepts_tight_ram_component_via_disk_fallback():
    with pytest.raises(ValueError, match="ssd_stream_budget_mb"):
        PrismSolver(ssd_stream_budget_mb=-1)
    solver_off = PrismSolver()
    assert solver_off.ssd_stream_budget_mb == 0
    solver_off._host_ram_ledger = lambda *a, **kw: SimpleNamespace(fits=False)
    sorted_comps = [("test_comp", ComponentMemory("test_comp", weight_bytes=16 * 1024**3, activation_bytes=512 * 1024**2, overhead_bytes=0))]
    devices = [DeviceState("cpu", capacity_mb=16384.0, budget_mb=16384.0)]
    assert solver_off._try_cpu_streaming(sorted_comps, dict(sorted_comps), devices, {"test_comp": {"s0": 16 * 1024**3}}, SimpleNamespace(), MagicMock()) is None
    solver = PrismSolver(ssd_stream_budget_mb=512)
    solver._host_ram_ledger = lambda *a, **kw: SimpleNamespace(fits=False)
    solver._size_host_placement_on_device = lambda *a, **kw: True
    solver._fresh_devices = lambda devs: devs
    res = solver._try_cpu_streaming(sorted_comps, dict(sorted_comps), devices, {"test_comp": {"s0": 16 * 1024**3}}, SimpleNamespace(), MagicMock())
    if can_drop_pages():
        assert res is not None
        allocs, _ = res
        assert allocs["test_comp"][0] == "cpu"
        assert solver._ssd_disk_stream_fallback is True
