"""A context that overflows the card keeps its format in host memory: the bytes of a position in RAM are those of the
format the user chose, scales and zero points included, and a 16-bit context stays 16 bits.

Until 2026-12-29 every spilled position was widened to float32: a context in 8 bits took four times its size in RAM,
and the reach a served session stated was cut by as much.

What this test does if the code is wrong: the store cells fail when either branch's host store keeps another format than
the one it was opened in; the reach cells fail when a served session's reach is counted in another format than the
plan's.
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest

from neurobrix.core.state.kv_tier import served_reach
from tests.unit.flow.test_decoder_cache_served_spill import _kv_plan, _pytorch_tier, _triton_tier

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
LAYERS, HEADS, K, V, PAGE = 2, 2, 16, 32, 8
#: bytes of one row of `width` values in each (dtype, kv_quant): a scale is 4 bytes, a zero point 4 more
ROW = {("float32", "none"): lambda w: 4 * w, ("float16", "none"): lambda w: 2 * w, ("bfloat16", "none"): lambda w: 2 * w,
       ("float16", "int8"): lambda w: w + 4, ("float16", "fp8"): lambda w: w + 4,
       ("float16", "int4_asymmetric"): lambda w: w // 2 + 8}
CELLS = pytest.mark.parametrize("dtype,kv_quant", list(ROW))


def _a_position(dtype, kv_quant):
    return LAYERS * HEADS * (ROW[dtype, kv_quant](K) + ROW[dtype, kv_quant](V))


@BRANCHES
@CELLS
def test_a_spilled_position_takes_the_bytes_of_its_format_in_ram(branch, dtype, kv_quant):
    store = importlib.import_module(f"neurobrix.{branch}.kv_host_tier")
    a_position = _a_position(dtype, kv_quant)
    assert store.spill_bytes_per_position(LAYERS, HEADS, K, V, dtype=dtype, kv_quant=kv_quant) == a_position
    spill = store.HostSpill(LAYERS, HEADS, K, V, 1 << 20, dtype=dtype, kv_quant=kv_quant)
    rng = np.random.default_rng(0)
    for layer in range(LAYERS):
        spill.append(layer, rng.standard_normal((3, HEADS, PAGE, K)).astype(np.float32),
                     rng.standard_normal((3, HEADS, PAGE, V)).astype(np.float32))
    assert spill.length == 3 * PAGE and spill.holds(dtype, kv_quant)
    room, rest = divmod(spill.nbytes(), a_position)
    assert rest == 0 and room >= spill.length, "every byte held is a position in the kept format"
    assert spill.reach() == (1 << 20) // a_position


@pytest.mark.parametrize("tier", [_pytorch_tier, _triton_tier])
def test_a_served_reach_grows_with_the_format_chosen(tier):
    def host(dtype, kv_quant):
        plan = _kv_plan(max_cache_len=64, session_reach=64, dtype=dtype, kv_quant=kv_quant)
        return served_reach(plan, tier(1.0), 10 ** 9)[0] - 64
    wide, half = host("float32", "none"), host("float16", "none")
    assert abs(half - 2 * wide) <= 1
    a_row = {f: 2 * 2 * 2 * ROW["float16", f](16) for f in ("none", "int8", "fp8", "int4_asymmetric")}
    for f, size in a_row.items():
        assert abs(host("float16", f) * size - half * a_row["none"]) <= max(size, a_row["none"]), f
