"""Unit tests for Triton Stage 3 ExpertLookaheadCache, ExpertLoadTracker, and TwoBatchMoeRunner."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from nbxtensor import Tensor
from neurobrix.triton.flow.batch_overlap import OneBatchAheadPipeline
from neurobrix.triton.strategies.expert_lookahead import ExpertLookaheadCache
from neurobrix.triton.strategies.two_batch_moe import ExpertLoadTracker, TwoBatchMoeRunner


def test_expert_lookahead_cache_device_tiers_lifetime_and_accounting():
    loaded = []

    def loader(layer_idx, expert_id):
        loaded.append((layer_idx, expert_id))
        return np.full((2, 4), float(layer_idx * 10 + expert_id), dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        cache = ExpertLookaheadCache(
            vram_capacity=1, ram_capacity=1, device="cpu", disk_dir=td, loader_fn=loader,
        )
        try:
            a0 = np.full((2, 4), 1.0, dtype=np.float32)
            a1 = np.full((2, 4), 2.0, dtype=np.float32)
            a2 = np.full((2, 4), 3.0, dtype=np.float32)
            cache.put(0, 0, a0)  # VRAM: (0,0)
            cache.put(0, 1, a1)  # VRAM: (0,1), RAM: (0,0)
            cache.put(0, 2, a2)  # VRAM: (0,2), RAM: (0,1), DISK: (0,0)

            assert len(list(Path(td).glob("exp_*.bin"))) == 1
            # Already on DISK -> prefetch_next_layer must NOT reload it
            assert cache.prefetch_next_layer(0, [0]) == 0

            got0, tier0 = cache.get(0, 0)
            assert tier0 == "DISK"
            assert isinstance(got0, Tensor)
            np.testing.assert_array_equal(got0.to("cpu").numpy(), a0)
            # Spill file for (0,0) is removed upon promotion back to VRAM, while (0,1) was spilled on demotion
            assert cache.stats.disk_hits == 1

            scheduled = cache.prefetch_next_layer(1, [3])
            assert scheduled == 1
            got3, tier3 = cache.get(1, 3)
            assert tier3 == "PREFETCH"
            assert cache.stats.ram_hits == 0
            assert (1, 3) in loaded
            np.testing.assert_array_equal(got3.to("cpu").numpy(), np.full((2, 4), 13.0, dtype=np.float32))
        finally:
            cache.close()
        assert list(Path(td).glob("exp_*.bin")) == []


def test_expert_lookahead_and_tracker_refuse_invalid_inputs_and_missing_disk():
    with pytest.raises(ValueError):
        ExpertLookaheadCache(vram_capacity=0, ram_capacity=1, device="cpu")
    with pytest.raises(ValueError):
        ExpertLookaheadCache(vram_capacity=1, ram_capacity=0, device="cpu")
    with pytest.raises(ValueError):
        ExpertLookaheadCache(vram_capacity=1, ram_capacity=1, device="")

    cache = ExpertLookaheadCache(vram_capacity=1, ram_capacity=1, device="cpu", disk_dir=None)
    try:
        cache.put(0, 0, np.ones((2, 2), dtype=np.float32))
        cache.put(0, 1, np.ones((2, 2), dtype=np.float32))
        with pytest.raises(RuntimeError, match="no disk_dir"):
            cache.put(0, 2, np.ones((2, 2), dtype=np.float32))
    finally:
        cache.close()

    tracker = ExpertLoadTracker(num_experts=4)
    tracker.record([0, 0, 0, 2])
    assert tracker.skew_ratio() == 3.0
    assert tracker.hot_experts(2) == [0, 2]
    with pytest.raises(ValueError, match="out of range"):
        tracker.record([4])
    with pytest.raises(ValueError, match="out of range"):
        tracker.record([-1])


def test_batch_overlap_and_two_batch_moe_runner():
    pipe = OneBatchAheadPipeline(lambda x: x * 2, lambda p: p + 1)
    assert pipe.run([1, 2, 3]) == [3, 5, 7]

    runner = TwoBatchMoeRunner(lambda xs: [x * 10 for x in xs], lambda ys: sum(ys))
    assert runner.run_two_batch([1, 2, 3, 4]) == (30, 70)


def test_triton_stage3_imports_without_torch_in_subprocess():
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "src"), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import neurobrix.triton.expert_store, neurobrix.triton.moe, "
                "neurobrix.triton.strategies.expert_lookahead, neurobrix.triton.strategies.two_batch_moe; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
