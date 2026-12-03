"""On the compiled engine a serving session's prefill chunk holds, at each self-attention, the cache's keys and values
gathered from the pages as buffers of their own, at the cache's dtype: Prism prices them, with the copies the gather
holds before it stacks them, at the dearest key length the chunk meets — whether or not the device writes scores.

The compiled engine's chunk (`kv_cache_wrapper._prefill_over_pages`) reads every cached key back through
`paged_kv_cache.whole_pages`, whose gather indexes each sequence's pages (a copy), lays them out as [heads, keys, dim]
(a second copy of a strided view) and stacks the sequences (a third): at the stack the per-sequence copies and the
stacked ones are held together, twice the gathered keys and values; once stacked, the attention runs beside them.
The plan priced only the scores that attention writes (`PrismSolver._attention_scratch`), and nothing at all where the
device writes none (`_attention_budget` None: a CUDA card's memory-efficient attention), so the gathered keys and values
of every layer's chunk were outside the plan. The Triton engines price theirs in their own route
(`attention_scratch.triton_scratch`, `gathered`), at the query's width, which they gather at.

Shapes, and why they have these values:
- 32 query heads, 4 key/value heads, head dim 128: a grouped-query attention of a served coder model;
- 1 024 rows: a served prefill chunk;
- 4 096 keys: the session's reach — small enough that the dearest key length is searched in no time;
- a float32 cache under a float16 run: the gathered keys are priced at the CACHE's width, never the run's.

What this file does if the code is wrong:
1. a device that writes scores (the M4 Pro) prices the chunk's scores and not the keys and values it gathers — red;
2. a device that writes none (the V100) prices nothing for the chunk — red;
3. the gathered keys and values are priced at the run's width instead of the cache's — red;
4. a served chunk that states no cache dtype is priced at a guessed one instead of refused by name — red;
5. a pass that states no cached keys moves — red.
Each cell runs on both branches' planners (R30 twins: each carries the compiled engine's pricing).

No card. Run: python -m pytest tests/unit/prism/test_a_compiled_served_chunk_prices_the_keys_and_values_it_gathers_from_the_pages.py
"""
import importlib

import pytest

from tests.unit.prism._pinned_machine import APPLE_M4_PRO, V100_32GB, profile

BRANCHES = ("triton", "pytorch")
H, HK, D, ROWS, REACH = 32, 4, 128, 1024, 4096
CACHE_DTYPE, CACHE_ITEM = "float32", 4
PER_KEY = HK * (D + D) * CACHE_ITEM          # one cached position's key and value, one sequence, at the cache's width


def _modules(branch):
    return (importlib.import_module(f"neurobrix.{branch}.prism.solver"),
            importlib.import_module(f"neurobrix.{branch}.prism.profiler"),
            importlib.import_module(f"neurobrix.{branch}.prism.attention_scratch"))


def _compiled(branch, spec):
    solver_mod, _, _ = _modules(branch)
    s = solver_mod.PrismSolver()
    s._mode = "compiled"
    prof = profile(spec)
    return s, s._attention_scratch(prof, "float16"), s._attention_budget(prof)


def _attention_graph():
    def t(heads, producer=None):
        meta = {"shape": [1, heads, ROWS, D], "dtype": "float16"}
        meta.update({"producer_op_uid": producer} if producer else {"is_input": True})
        return meta
    return {"tensors": {"q": t(H), "k": t(HK), "v": t(HK), "o": t(H, "aten.sdpa::0")},
            "ops": {"aten.sdpa::0": {"op_type": "aten::scaled_dot_product_attention",
                                     "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"],
                                     "attributes": {"args": []}}},
            "execution_order": ["aten.sdpa::0"], "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"]}


def _walk(branch, scratch, cached_keys):
    _, profiler, _ = _modules(branch)
    cfg = profiler.InputConfig(batch_size=1, seq_len=ROWS, dtype="float16", prefill_keys=cached_keys,
                               prefill_key_dtype=CACHE_DTYPE if cached_keys else None)
    kw = {} if cached_keys is None else {"cached_keys": cached_keys}
    return profiler.ActivationProfiler(_attention_graph()).estimate_peak_memory(
        input_config=cfg, dtype_bytes=2, attention_scratch=scratch, mode="compiled", **kw).peak_bytes


def _want(att, found):
    """The chunk's dearest hold: the gathered keys and values beside the scores at each key length it meets, or the
    gather's own peak — the sequences' copies and their stack — whichever is larger."""
    scores = (lambda n: 0) if found is None else (lambda n: att.scratch_bytes(found[0], found[1], 1, H, ROWS, n))
    return max(max(PER_KEY * n + scores(n) for n in range(ROWS, REACH + 1)), 2 * PER_KEY * REACH)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("spec", [APPLE_M4_PRO, V100_32GB], ids=["writes-scores", "writes-none"])
def test_the_chunk_prices_the_keys_and_values_it_gathers(branch, spec):
    _, _, att = _modules(branch)
    _, scratch, found = _compiled(branch, spec)
    assert (found is None) == (spec is V100_32GB), "the V100's compiled attention writes no scores, the M4 Pro's does"
    assert scratch is not None, "a compiled served chunk holds its gathered keys and values on every device"
    got = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=True, keys_upto=REACH, key_dtype=CACHE_DTYPE)
    assert got == _want(att, found), (got / 2**20, _want(att, found) / 2**20)
    assert got >= 2 * PER_KEY * REACH, "the gather's copies before the stack are held"


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("spec", [APPLE_M4_PRO, V100_32GB], ids=["writes-scores", "writes-none"])
def test_the_walk_holds_them_at_the_chunk_s_attention(branch, spec):
    _, _, att = _modules(branch)
    _, scratch, found = _compiled(branch, spec)
    own_rows = 0 if found is None else att.scratch_bytes(found[0], found[1], 1, H, ROWS, ROWS)
    assert _walk(branch, scratch, REACH) - _walk(branch, scratch, None) == _want(att, found) - own_rows


@pytest.mark.parametrize("branch", BRANCHES)
def test_they_are_priced_at_the_cache_s_width(branch):
    _, scratch, _ = _compiled(branch, V100_32GB)
    at_cache = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, keys_upto=REACH, key_dtype="float32")
    at_half = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, keys_upto=REACH, key_dtype="float16")
    assert at_cache == 2 * at_half == 2 * PER_KEY * REACH


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_chunk_that_states_no_cache_dtype_is_refused_by_name(branch):
    _, scratch, _ = _compiled(branch, V100_32GB)
    with pytest.raises(ValueError, match="prefill_key_dtype"):
        scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, keys_upto=REACH, key_dtype=None)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("spec", [APPLE_M4_PRO, V100_32GB], ids=["writes-scores", "writes-none"])
def test_a_pass_with_no_cached_keys_is_priced_at_its_scores_alone(branch, spec):
    _, _, att = _modules(branch)
    _, scratch, found = _compiled(branch, spec)
    own_rows = 0 if found is None else att.scratch_bytes(found[0], found[1], 1, H, ROWS, ROWS)
    assert scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=False) == own_rows
