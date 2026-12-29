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
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.state.kv_tier import clone_spill_policy, served_reach, spill_binding_key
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


@BRANCHES
def test_a_page_on_disk_is_found_only_in_the_format_it_was_written_in(branch, tmp_path):
    store = importlib.import_module(f"neurobrix.{branch}.kv_host_tier").L3PageStore
    keys = {store(str(tmp_path / str(i)), kept)._key([1, 2, 3])
            for i, kept in enumerate(["float16/none", "float16/int8", "float16/fp8", "bfloat16/none"])}
    assert len(keys) == 4


@pytest.mark.parametrize("tier", [_pytorch_tier, _triton_tier])
def test_a_new_format_binds_a_new_spill(tier):
    held = tier(1.0)
    keys = [spill_binding_key(_kv_plan(dtype="float16", kv_quant=f), held, 4096) for f in ("none", "int8", "fp8", "int8")]
    assert len(set(keys)) == 3 and keys[1] == keys[3]


@BRANCHES
@CELLS
def test_a_decode_branch_spills_in_the_format_of_the_cache_it_is_cloned_from(branch, dtype, kv_quant):
    store = importlib.import_module(f"neurobrix.{branch}.kv_host_tier")
    source = SimpleNamespace(card_pages=2, host_spill=store.HostSpill(LAYERS, HEADS, K, V, 1 << 20, dtype=dtype, kv_quant=kv_quant))
    clone = SimpleNamespace()
    clone_spill_policy(source, clone)
    assert clone.host_spill is not source.host_spill and clone.host_spill.holds(dtype, kv_quant)
