"""Unit tests for Triton Stage 3 TwoBatchMoE, ExpertLookahead, and BatchOverlap (zero torch)."""
from __future__ import annotations

import sys
import tempfile

import numpy as np

from neurobrix.triton.flow.batch_overlap import OneBatchAheadPipeline
from neurobrix.triton.strategies.expert_lookahead import ExpertLookaheadCache
from neurobrix.triton.strategies.two_batch_moe import ExpertLoadTracker, TwoBatchMoeRunner


def test_expert_lookahead_cache_3_tiers_and_l1_prefetch():
    loaded = []

    def loader(layer_idx, expert_id):
        loaded.append((layer_idx, expert_id))
        return np.full((2, 4), float(layer_idx * 10 + expert_id), dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        cache = ExpertLookaheadCache(vram_capacity=1, ram_capacity=1, disk_dir=td, loader_fn=loader)
        try:
            a0 = np.full((2, 4), 1.0, dtype=np.float32)
            a1 = np.full((2, 4), 2.0, dtype=np.float32)
            a2 = np.full((2, 4), 3.0, dtype=np.float32)
            cache.put(0, 0, a0)  # VRAM: (0,0)
            cache.put(0, 1, a1)  # VRAM: (0,1), RAM: (0,0)
            cache.put(0, 2, a2)  # VRAM: (0,2), RAM: (0,1), DISK: (0,0)

            got0, tier0 = cache.get(0, 0)
            assert tier0 == "DISK"
            np.testing.assert_array_equal(got0, a0)

            scheduled = cache.prefetch_next_layer(1, [3])
            assert scheduled == 1
            got3, _tier3 = cache.get(1, 3)
            assert (1, 3) in loaded
            np.testing.assert_array_equal(got3, np.full((2, 4), 13.0, dtype=np.float32))
        finally:
            cache.close()
    assert "torch" not in sys.modules


def test_batch_overlap_and_two_batch_moe_runner():
    pipe = OneBatchAheadPipeline(lambda x: x * 2, lambda p: p + 1)
    assert pipe.run([1, 2, 3]) == [3, 5, 7]

    tracker = ExpertLoadTracker(num_experts=4)
    tracker.record([0, 0, 0, 2])
    assert tracker.skew_ratio() == 3.0
    assert tracker.hot_experts(2) == [0, 2]

    runner = TwoBatchMoeRunner(lambda xs: [x * 10 for x in xs], lambda ys: sum(ys))
    assert runner.run_two_batch([1, 2, 3, 4]) == (30, 70)
    assert "torch" not in sys.modules
