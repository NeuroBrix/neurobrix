"""A serving session's prefill chunk attends its own rows AND the cached keys: its attention is priced at the dearest key
length it meets, from its own rows up to the cache's reach, never at its own rows alone.

The chunk reads the cache's keys gathered as whole pages under its explicit mask (`nbxtensor.memory.paged_kv.
chunk_attention`), and the Triton wrapper routes on the size of its fp32 scores (`launch_keys.sdpa_route`): under the
device's math budget it writes them whole — a buffer of heads x rows x keys x 4 bytes, several times over (the scale,
the mask made dense, the sum). The walk priced the attention at the graph's own shapes (rows x rows), so the scores of
a chunk over a longer cache were never in the plan.

Recorded: `neurobrix serve --triton` of Qwen3-Coder-30B-A3B-Instruct on two V100-SXM2-32GB, `--max-context 32768`, an
agent's seventh turn (about 2 000 cached tokens) failed at the first layer's attention: "the op asked 256 MB with the
deferred-free queue holding 23 MB of the 1,907 MB priced for it: ... the plan under-priced this op's live set".
256 MiB = 32 heads x 1 024 rows x 2 048 keys x 4 bytes: a 1 024-row chunk over 2 048 cached keys, priced at 1 024.

Shapes, and why they have these values (the model's config, the plan's figures):
- 32 query heads, 4 key/value heads, head dim 128: Qwen3-Coder-30B-A3B's attention;
- 1 024 rows: the served prefill chunk the failing turn ran (the only power-of-two chunk whose scores at a whole-page
  key length make exactly 256 MiB with a cache under its reach);
- 32 768 keys: the session's reach (`--max-context 32768`);
- 16 384 keys: the last key length the V100-32GB's math route takes at 1 024 rows (its budget, min(2 GiB, 0.066 x
  32 GB) = 2 GiB of fp32 scores, over 32 x 1 024 x 4 bytes a key); past it the matrix unit's flash writes no scores.

What this file does if the code is wrong:
1. the walk of a decoder pass with the cached keys stated does not price, at its attention, at least what that attention
   holds at the recorded 2 048 keys (the 256 MiB scores among them) — red on a tree that prices its own rows only;
2. the price is not the dearest key length (the math route's last one, its gathered keys and values beside) — red;
3. a pass that states no cached keys moves — red;
4. a component other than the flow's decoder, or a run, is given the cached keys — red;
5. the compiled engine's priced scores (a device that writes them) ignore the cached keys — red.
Each cell runs on both branches' planners (R30 twins).

No card. Run: python -m pytest tests/unit/prism/test_a_served_chunk_s_attention_is_priced_at_the_dearest_key_length_it_meets.py
"""
import importlib

import pytest

from neurobrix import branch_door
from tests.unit.prism._pinned_machine import APPLE_M4_PRO, V100_32GB, profile

BRANCHES = ("triton", "pytorch")
MIB = 2 ** 20
H, HK, D, ROWS, REACH, RECORDED_KEYS, LAST_MATH_KEYS = 32, 4, 128, 1024, 32768, 2048, 16384


def _prism(branch):
    branch_door._CHOSEN[0] = branch      # the branch's process: its vendor files read on its side (tests/conftest.py resets)
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    profiler = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    return solver, profiler


def _attention_graph():
    """One attention, Qwen3-Coder-30B-A3B's shapes at the chunk's rows, its keys and values as the graph hands them."""
    def t(heads, producer=None):
        meta = {"shape": [1, heads, ROWS, D], "dtype": "float16"}
        meta.update({"producer_op_uid": producer} if producer else {"is_input": True})
        return meta
    return {"tensors": {"q": t(H), "k": t(HK), "v": t(HK), "o": t(H, "aten.sdpa::0")},
            "ops": {"aten.sdpa::0": {"op_type": "aten::scaled_dot_product_attention",
                                     "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"],
                                     "attributes": {"args": []}}},
            "execution_order": ["aten.sdpa::0"], "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"]}


def _triton_scratch(branch):
    solver_mod, _ = _prism(branch)
    s = solver_mod.PrismSolver()
    s._mode = "triton"
    return s._attention_scratch(profile(V100_32GB), "float16")


def _walk(branch, cached_keys):
    _, profiler = _prism(branch)
    cfg = profiler.InputConfig(batch_size=1, seq_len=ROWS, dtype="float16")
    kw = {} if cached_keys is None else {"cached_keys": cached_keys}
    return profiler.ActivationProfiler(_attention_graph()).estimate_peak_memory(
        input_config=cfg, dtype_bytes=2, attention_scratch=_triton_scratch(branch), mode="triton", **kw).peak_bytes


def _gathered(keys):
    return 2 * HK * keys * D * 2           # the keys and the values gathered from the pages, fp16


@pytest.mark.parametrize("branch", ("triton",))
def test_the_recorded_turn_s_attention_is_inside_the_price(branch):
    scratch = _triton_scratch(branch)
    recorded = scratch(1, H, ROWS, RECORDED_KEYS, D=D, Dv=D, Hk=HK, mask=True)
    assert recorded >= 256 * MIB, "the 256 MiB scores the failing turn asked for are among what it holds"
    own_rows = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=False)
    base = _walk(branch, None) - own_rows                  # the walked live set at the attention, beside its scratch
    priced = _walk(branch, REACH) - base
    assert priced >= recorded + _gathered(RECORDED_KEYS), (priced / MIB, recorded / MIB)


@pytest.mark.parametrize("branch", ("triton",))
def test_the_price_is_the_dearest_key_length_up_to_the_reach(branch):
    scratch = _triton_scratch(branch)
    dearest = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=True, keys_upto=REACH)
    last_math = scratch(1, H, ROWS, LAST_MATH_KEYS, D=D, Dv=D, Hk=HK, mask=True)
    assert last_math > 0 and scratch(1, H, ROWS, LAST_MATH_KEYS + 1, D=D, Dv=D, Hk=HK, mask=True) == 0, \
        "past the math route's last key length the flash writes no scores"
    assert dearest == last_math + _gathered(LAST_MATH_KEYS), (dearest / MIB, last_math / MIB)
    for keys in range(ROWS, REACH + 1, 512):               # nothing the chunk meets is dearer
        assert scratch(1, H, ROWS, keys, D=D, Dv=D, Hk=HK, mask=True) + _gathered(keys) <= dearest, keys
    own_rows = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=False)
    assert _walk(branch, REACH) - _walk(branch, None) == dearest - own_rows


@pytest.mark.parametrize("branch", ("triton",))
def test_a_pass_that_states_no_cached_keys_is_priced_at_its_own_rows(branch):
    scratch = _triton_scratch(branch)
    own_rows = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=False)
    _, profiler = _prism(branch)
    cfg = profiler.InputConfig(batch_size=1, seq_len=ROWS, dtype="float16")
    bare = profiler.ActivationProfiler(_attention_graph()).estimate_peak_memory(
        input_config=cfg, dtype_bytes=2, mode="triton").peak_bytes
    assert _walk(branch, None) - bare == own_rows
    assert scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, mask=False, keys_upto=None) == own_rows


@pytest.mark.parametrize("branch", BRANCHES)
def test_only_the_flows_decoder_reads_the_cached_keys(branch, monkeypatch):
    solver_mod, profiler = _prism(branch)
    s = solver_mod.PrismSolver()
    monkeypatch.setattr(s, "_kv_declared", lambda container: ("model", {}))
    served = profiler.InputConfig(batch_size=1, seq_len=ROWS, prefill_keys=REACH, prefill_key_dtype="float16")
    run = profiler.InputConfig(batch_size=1, seq_len=ROWS)
    assert s._cached_keys(None, "model", served) == REACH
    assert s._cached_keys(None, "vision_tower", served) is None
    assert s._cached_keys(None, "model", run) is None
    monkeypatch.setattr(s, "_kv_declared", lambda container: None)
    assert s._cached_keys(None, "model", served) is None, "a flow that decodes nothing has no cache"


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_compiled_engine_s_written_scores_are_priced_at_the_dearest_key_length(branch):
    solver_mod, _ = _prism(branch)
    att = importlib.import_module(f"neurobrix.{branch}.prism.attention_scratch")
    s = solver_mod.PrismSolver()
    s._mode = "compiled"
    prof = profile(APPLE_M4_PRO)
    scratch = s._attention_scratch(prof, "float16")
    memory, budget = s._attention_budget(prof)
    want = max(att.scratch_bytes(memory, budget, 1, H, ROWS, n) for n in range(ROWS, 4096 + 1))
    # the gathered keys and values beside them are test_a_compiled_served_chunk_prices_the_keys_and_values_it_gathers_...
    served = scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK, keys_upto=4096, key_dtype="float16")
    assert served >= want > scratch(1, H, ROWS, ROWS, D=D, Dv=D, Hk=HK)
