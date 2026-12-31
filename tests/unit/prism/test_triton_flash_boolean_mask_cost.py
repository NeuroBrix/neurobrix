"""Flash attention with a boolean mask converts it to an additive bias: Prism prices it from `nbxtensor.tuning`.

Without a mask, or with a floating-point mask already at a floating dtype, the flash route allocates no bias buffer
and stays priced at 0. With a boolean mask, `nbxtensor.tuning.flash_attention_cost` prices the exact buffer the
wrapper allocates (whole up to the device scores bound, or two row-slices past it, plus log-sum-exp), at the dearest
device of the profile.

Because a boolean mask converted whole can cost more than a longer mask converted by row-slices, `keys_upto` cannot
collapse all flash key lengths to the last one when the mask is boolean; for a floating mask (such as a served
prefill chunk's `paged_kv.chunk_mask`, which is float32), the price stays monotonic and keeps one evaluation per
route step.

No card. Run: python -m pytest tests/unit/prism/test_triton_flash_boolean_mask_cost.py
"""
import pytest

from neurobrix import branch_door
from tests.unit.prism._pinned_machine import V100_16GB, V100_32GB, profile

MIB = 2 ** 20
H, HK, D = 32, 4, 128
# On V100-32GB (2 GiB scores budget): 32 * 1024 * 16384 * 4 = 2 GiB (math), 16385 takes flash.
FLASH_ROWS, FLASH_KEYS = 1024, 16385
# GLM-4.1V visual shape: 16 * 71760 * 71760 * 4 > 2 GiB (flash); bool mask (1, 1, 71760, 71760) in fp16 is 9.6 GiB
# whole, so V100 slices it by rows under the 2 GiB scores bound while an unbounded device (budget=0) converts it whole.
LONG_H, LONG_T = 16, 71760


@pytest.fixture(autouse=True)
def _triton_process():
    branch_door._CHOSEN[0] = "triton"


def _spec(shape, dt):
    from nbxtensor import shape as _shape, tuning as _tuning
    sh = tuple(shape)
    return _tuning.OperandSpec(sh, _shape.contiguous_strides(sh), dt)


def _v100_route(card_profile):
    from nbxtensor import tuning as _tuning
    from neurobrix.core.config.loader import vendor_config_for_device
    from neurobrix.triton.prism.attention_scratch import vendor_memory
    _ts = _tuning.tiling_sizes()
    routes = []
    for dev in card_profile.devices:
        mem = vendor_memory(dev)
        brand = getattr(getattr(dev, "brand", None), "value", getattr(dev, "brand", None))
        unit = _tuning.matrix_unit(vendor_config_for_device(brand, dev.architecture,
                                                            getattr(dev, "compute_capability", None),
                                                            model=getattr(dev, "name", None)))
        routes.append((_ts.sdpa_math_scores_budget(int(mem.get("sdpa_math_max_scores_bytes") or 0),
                                                   float(mem.get("sdpa_math_scores_device_fraction") or 0.0),
                                                   dev.memory_mb),
                       int(mem.get("sdpa_math_min_chunk_rows") or 0), int(mem.get("sdpa_math_max_chunks") or 0),
                       unit))
    return routes


def _scratch(card_profile=None, dtype="float16"):
    from neurobrix.triton.prism.solver import PrismSolver
    s = PrismSolver()
    s._mode = "triton"
    return s._attention_scratch(card_profile or profile(V100_32GB), dtype)


def _expected_flash(route, b, h, tq, tk, d, dv, hk, run, mask_shape, native_bf16=False):
    from nbxtensor import tuning as _tuning
    budget, min_rows, max_chunks, unit = route
    q = _spec((b, h, tq, d), run)
    k = _spec((b, hk, tk, d), run)
    v = _spec((b, hk, tk, dv), run)
    m = _spec(mask_shape, "bool")
    cost = _tuning.flash_attention_cost(
        q, k, v, budget, m, False,
        native_bf16=native_bf16, force_accum=False, contract_half=False,
        unit=unit, min_chunk_rows=min_rows, max_chunks=max_chunks,
    )
    return cost.peak_bytes - sum(x.nbytes for x in cost.outputs)


def test_flash_boolean_mask_matches_library_byte_for_byte_whole_and_sliced():
    prof = profile(V100_32GB)
    route = _v100_route(prof)[0]
    scratch = _scratch(prof, "float16")

    # 1. Whole conversion on flash route (32 MiB bias < 2 GiB bound)
    got_whole = scratch(1, H, FLASH_ROWS, FLASH_KEYS, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="bool")
    want_whole = _expected_flash(route, 1, H, FLASH_ROWS, FLASH_KEYS, D, D, HK, "float16", (1, 1, FLASH_ROWS, FLASH_KEYS))
    assert got_whole == want_whole
    assert got_whole >= FLASH_ROWS * FLASH_KEYS * 2

    # 2. Row-sliced conversion on flash route (9.6 GiB whole > 2 GiB bound -> bounded by 2 slices)
    got_sliced = scratch(1, LONG_H, LONG_T, LONG_T, D=D, Dv=D, Hk=LONG_H, mask=True, mask_dtype="bool",
                         mask_shape=(1, 1, LONG_T, LONG_T))
    want_sliced = _expected_flash(route, 1, LONG_H, LONG_T, LONG_T, D, D, LONG_H, "float16", (1, 1, LONG_T, LONG_T))
    assert got_sliced == want_sliced
    assert 0 < got_sliced < LONG_T * LONG_T * 2

    # 3. Budget=0 device (follows library sdpa_scores_bound) and large-budget device (whole bias > sliced)
    from neurobrix.triton.prism.attention_scratch import triton_scratch
    zero_route = (0, route[1], route[2], route[3])
    got_zero = triton_scratch([zero_route], [False], "float16")(
        1, LONG_H, LONG_T, LONG_T, D=D, Dv=D, Hk=LONG_H, mask=True, mask_dtype="bool",
        mask_shape=(1, 1, LONG_T, LONG_T),
    )
    assert got_zero == _expected_flash(zero_route, 1, LONG_H, LONG_T, LONG_T, D, D, LONG_H, "float16",
                                       (1, 1, LONG_T, LONG_T))
    wide_route = (12 * 1024 * MIB, route[1], route[2], route[3])
    got_wide = triton_scratch([wide_route], [False], "float16")(
        1, LONG_H, LONG_T, LONG_T, D=D, Dv=D, Hk=LONG_H, mask=True, mask_dtype="bool",
        mask_shape=(1, 1, LONG_T, LONG_T),
    )
    assert got_wide == _expected_flash(wide_route, 1, LONG_H, LONG_T, LONG_T, D, D, LONG_H, "float16",
                                       (1, 1, LONG_T, LONG_T))
    assert got_wide > got_sliced


def test_flash_without_mask_and_with_floating_mask_remain_zero():
    scratch = _scratch(profile(V100_32GB), "float16")
    assert scratch(1, H, FLASH_ROWS, FLASH_KEYS, D=D, Dv=D, Hk=HK, mask=False) == 0
    for flt in ("float16", "bfloat16", "float32", None):
        assert scratch(1, H, FLASH_ROWS, FLASH_KEYS, D=D, Dv=D, Hk=HK, mask=True, mask_dtype=flt) == 0


def test_flash_boolean_mask_accepts_dtype_spellings_and_picks_dearest_device():
    from nbxtensor import DType
    from neurobrix.triton.prism.attention_scratch import triton_scratch
    prof32, prof16 = profile(V100_32GB), profile(V100_16GB)
    r32, r16 = _v100_route(prof32)[0], _v100_route(prof16)[0]
    # Mixed devices: bounded V100-16GB vs V100-32GB on a shape sliced on 16GB (smaller bound -> smaller slices)
    # and whole or larger-sliced on 32GB -> dearest device wins.
    mixed = triton_scratch([r16, r32], [False, False], "float16")
    got = mixed(1, LONG_H, LONG_T, LONG_T, D=D, Dv=D, Hk=LONG_H, mask=True, mask_dtype="bool",
                mask_shape=(1, 1, LONG_T, LONG_T))
    c16 = _expected_flash(r16, 1, LONG_H, LONG_T, LONG_T, D, D, LONG_H, "float16", (1, 1, LONG_T, LONG_T))
    c32 = _expected_flash(r32, 1, LONG_H, LONG_T, LONG_T, D, D, LONG_H, "float16", (1, 1, LONG_T, LONG_T))
    assert c32 != c16
    assert got == max(c16, c32)

    s32 = _scratch(prof32, "float16")
    ref = s32(1, H, FLASH_ROWS, FLASH_KEYS, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="bool")
    for spelling in ("torch.bool", "bool_", DType.bool_):
        assert s32(1, H, FLASH_ROWS, FLASH_KEYS, D=D, Dv=D, Hk=HK, mask=True, mask_dtype=spelling) == ref


def _mask_graph(mask_dtype, mask_shape):
    def t(shape, dt, **more):
        return {"shape": list(shape), "dtype": dt, **more}
    qkv = [1, H, FLASH_ROWS, D]
    kv = [1, HK, FLASH_KEYS, D]
    tensors = {
        "q": t(qkv, "float16", is_input=True),
        "k": t(kv, "float16", is_input=True),
        "v": t(kv, "float16", is_input=True),
        "o": t(qkv, "float16", producer_op_uid="aten.sdpa::0"),
    }
    ins = ["q", "k", "v"]
    inputs = ["q", "k", "v"]
    if mask_dtype is not None:
        tensors["m"] = t(mask_shape, mask_dtype, is_input=True)
        ins.append("m")
        inputs.append("m")
    return {
        "tensors": tensors,
        "ops": {"aten.sdpa::0": {"op_type": "aten::scaled_dot_product_attention",
                                 "input_tensor_ids": ins, "output_tensor_ids": ["o"],
                                 "attributes": {"args": []}}},
        "execution_order": ["aten.sdpa::0"],
        "input_tensor_ids": inputs,
        "output_tensor_ids": ["o"],
    }


def test_profiler_distinguishes_boolean_from_floating_mask_and_reads_mask_shape():
    from neurobrix.triton.prism.profiler import ActivationProfiler, InputConfig
    from neurobrix.triton.prism.runtime_widths import PrecisionContract, runtime_widths

    prof = profile(V100_32GB)
    route = _v100_route(prof)[0]
    scratch = _scratch(prof, "float16")
    cfg = InputConfig(batch_size=1, seq_len=FLASH_ROWS)

    def priced(mask_dtype, mask_shape, use_widths=True):
        dag = _mask_graph(mask_dtype, mask_shape)
        widths = (runtime_widths(dag, "float16", "triton", has_native_bf16=False, attention_operands="narrowest",
                                 contract=PrecisionContract(True, frozenset(), frozenset()), stores_fp64=True)
                  if use_widths else None)
        p = ActivationProfiler(dag)
        with_s = p.estimate_peak_memory(input_config=cfg, dtype_bytes=2, attention_scratch=scratch,
                                        mode="triton", widths=widths).peak_bytes
        no_s = p.estimate_peak_memory(input_config=cfg, dtype_bytes=2, attention_scratch=None,
                                      mode="triton", widths=widths).peak_bytes
        extra = {}
        p.add_attention_scratch(extra, {}, scratch, widths=widths)
        assert with_s - no_s == extra.get("aten.sdpa::0", 0)
        return with_s - no_s

    # No mask -> 0
    assert priced(None, None) == 0
    # Floating masks -> 0 (not overcounted!)
    assert priced("float16", [1, 1, FLASH_ROWS, FLASH_KEYS]) == 0
    assert priced("bfloat16", [1, 1, FLASH_ROWS, FLASH_KEYS]) == 0
    assert priced("float32", [1, 1, FLASH_ROWS, FLASH_KEYS]) == 0

    # Boolean masks at different shapes -> exact flash_attention_cost for each shape (with and without ExecutedWidths)
    for sh in ([1, 1, FLASH_ROWS, FLASH_KEYS], [1, H, FLASH_ROWS, FLASH_KEYS], [1, 1, 1, FLASH_KEYS]):
        want = _expected_flash(route, 1, H, FLASH_ROWS, FLASH_KEYS, D, D, HK, "float16", tuple(sh))
        assert priced("bool", sh, use_widths=True) == want
        assert priced("bool", sh, use_widths=False) == want


def test_keys_upto_handles_non_monotonic_flash_boolean_mask_and_keeps_float_fast():
    from neurobrix.triton.prism.attention_scratch import triton_scratch

    # Small scores budget (1 MiB) so flash triggers early and bool mask slicing crosses its bound inside [tk, reach].
    # At Tq=1024, fp16 (2 B/elem), row_bytes = 2*tk:
    # whole bias = 1024 * 2 * tk <= bound (1 MiB) up to tk = 512 (cost = 1 MiB + LSE).
    # At tk = 513: whole bias > 1 MiB -> _bias_slice_rows switches to 2 * 384 rows = 768 * 2 * 513 = 787,968 B < 1 MiB!
    prof = profile(V100_32GB)
    _, min_rows, max_chunks, unit = _v100_route(prof)[0]
    small_budget = 4 * MIB
    route = (small_budget, min_rows, max_chunks, unit)
    scratch = triton_scratch([route], [False], "float16")

    tq, tk_start, reach = 1024, 2040, 2060
    # At Tq=1024, fp16 (2 B/elem): whole bias <= 4 MiB up to tk=2048 (4 MiB), then drops to 2*384 rows (~3 MiB) at 2049.
    at_2048 = scratch(1, H, tq, 2048, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="bool")
    at_end = scratch(1, H, tq, reach, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="bool")
    g = lambda n: 2 * HK * n * D * 2
    assert at_2048 + g(2048) > at_end + g(reach), "test setup must exhibit the whole->sliced drop"

    dearest_bool = scratch(1, H, tq, tk_start, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="bool", keys_upto=reach)
    brute = max(scratch(1, H, tq, n, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="bool") + g(n)
                for n in range(tk_start, reach + 1))
    assert dearest_bool == brute
    assert dearest_bool > at_end + g(reach)

    # Floating mask at the exact same shape & keys_upto is NOT poisoned by the bool memo entry: stays gathered-only.
    dearest_flt = scratch(1, H, tq, tk_start, D=D, Dv=D, Hk=HK, mask=True, mask_dtype="float32", keys_upto=reach)
    assert dearest_flt == g(reach)
