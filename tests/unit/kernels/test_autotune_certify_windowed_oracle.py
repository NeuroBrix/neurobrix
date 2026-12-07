"""The certifier's float64 oracle on windows of a large convolution's output."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.triton.kernels import autotune_certify as Z
from nbxtensor.ops.oracles import fp64 as F


@pytest.mark.parametrize("groups, stride, padding, dilation", [(1, (1, 1), (1, 1), (1, 1)), (1, (2, 2), (1, 1), (1, 1)),
                                                              (8, (1, 1), (2, 2), (2, 2)), (4, (2, 1), (0, 1), (1, 1))])
def test_a_window_of_the_oracle_is_the_full_oracles_block(groups, stride, padding, dilation):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 8, 17, 19)); w = rng.standard_normal((16, 8 // groups, 3, 3))
    full = F.conv2d_oracle(x, w, stride, padding, dilation, groups)
    n, co, oh, ow = full.shape
    for win in ((0, 0, 4, 0, 5), (1, 3, oh, 2, ow), (2, oh - 2, oh, ow - 3, ow)):
        ni, r0, r1, c0, c1 = win
        part = F.conv2d_oracle(x, w, stride, padding, dilation, groups, window=win)
        assert part.shape == (1, co, r1 - r0, c1 - c0)
        assert np.allclose(part[0], full[ni, :, r0:r1, c0:c1], rtol=0, atol=1e-12)


def test_the_depthwise_oracle_is_unchanged_by_the_blas_form():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 6, 9, 9)); w = rng.standard_normal((6, 1, 3, 3))
    out = F.conv2d_oracle(x, w, (1, 1), (1, 1), (1, 1), 6)
    ref = np.zeros_like(out)
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    for c in range(6):
        for i in range(9):
            for j in range(9):
                ref[0, c, i, j] = (xp[0, c, i:i + 3, j:j + 3] * w[c, 0]).sum()
    assert np.allclose(out, ref, atol=1e-12)


def test_small_shapes_take_the_whole_oracle_and_large_ones_three_corners_and_the_centre():
    assert F.conv_windows(1, 32, 32, 64, 64, 3, 3) is None
    wins = F.conv_windows(49, 1024, 1024, 512, 512, 3, 3)
    assert len(wins) == 3
    assert wins[0][0] == 0 and wins[0][1] == 0 and wins[0][3] == 0                       # top-left, first frame
    assert wins[-1][0] == 48 and wins[-1][2] == 1024 and wins[-1][4] == 1024               # bottom-right, last frame
    per_position = 512 * 512 * 9
    for ni, r0, r1, c0, c1 in wins:
        assert (r1 - r0) * (c1 - c0) * per_position <= F.ORACLE_MAX_MACS / 3 + per_position


def test_a_windowed_oracle_measures_its_windows_and_the_proof_names_them():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 4, 12, 12)); w = rng.standard_normal((4, 4, 3, 3))
    full = F.conv2d_oracle(x, w, (1, 1), (1, 1), (1, 1), 1)
    wins = [(0, 0, 3, 0, 3), (1, 9, 12, 9, 12)]
    wo = F.WindowedOracle([(win, F.conv2d_oracle(x, w, (1, 1), (1, 1), (1, 1), 1, window=win)) for win in wins], 12, 12, 2)
    # NOT `== 0.0`. `oracle_deviation` is a RELATIVE deviation
    # (max|out-oracle| / max|oracle|), and the two sides here are the same
    # float64 convolution accumulated by two different routes — the whole array
    # at once, and window by window. Different summation order, different last
    # bits: measured 2026-09-17, the deviation is 6.4e-17, which is 0.29 x
    # `np.finfo(float64).eps` — BELOW one unit in the last place.
    #
    # Demanding exact zero asserted something float64 arithmetic does not
    # promise, and it failed on this machine for that reason alone. The real
    # claim is "indistinguishable at float64 precision", and the bound is the
    # machine's own epsilon rather than a tuned constant. The test keeps all its
    # power: the injected fault on the next line is fifteen orders above it.
    assert F.oracle_deviation(full, wo) <= np.finfo(np.float64).eps
    bad = full.copy(); bad[1, :, 11, 11] *= 3                                            # a fault in the last corner is seen
    assert F.oracle_deviation(bad, wo) > 0.5
    assert "2 window(s)" in wo.describe and "batch 1 rows 9-12 cols 9-12" in wo.describe


def test_a_conv_oracle_fn_is_windowed_only_above_the_cap(monkeypatch):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 4, 8, 8)).astype(np.float32); w = rng.standard_normal((4, 4, 3, 3)).astype(np.float32)
    assert isinstance(F.conv_oracle(x, w, (1, 1), (1, 1), (1, 1), 1)(), np.ndarray)
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 100)
    o = F.conv_oracle(x, w, (1, 1), (1, 1), (1, 1), 1)()
    assert isinstance(o, F.WindowedOracle) and o.describe.startswith("on ")


def test_only_the_contenders_go_to_the_stopwatch():
    rows = [("a", 1e-6, 0.10), ("b", 1e-6, 0.15), ("c", 1e-6, 0.21), ("d", 1e-6, 3.0), ("e", 1e-6, 12.0)]
    kept = Z._contenders(rows)
    assert [r[0] for r in kept] == ["a", "b"]                       # within 2× of the fastest run
    assert [r[0] for r in Z._contenders(rows, factor=2.5)] == ["a", "b", "c"]
    assert [r[0] for r in Z._contenders([("x", 0, 1.0), ("y", 0, 9.0)])] == ["x", "y"]   # never fewer than two
    assert Z._contenders([]) == []
