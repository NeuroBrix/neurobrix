"""A serving session's prefill chunk reads the cache's keys only at its SELF-attention: a cross-attention attends the
encoder's states, whose keys are the same at every step and never enter the cache, so it is priced at its own rows and
its own key length, never at the cache's reach.

The runtime tells the two apart by dataflow (`core/flow/decoder_kv.attention_kinds`): a cross-attention's keys and values
derive from `input::encoder_hidden_states` and not from the decoder's own tokens. The walk priced every attention of the
flow's decoder at the cache's reach (`ActivationProfiler._attention_scratch_of`, `cached_keys`), so a served decoder with
cross-attention was over-priced at each of them: a plan that fits could be streamed or refused.

Shapes, and why they have these values:
- 8 query heads, 2 key/value heads, head dim 64: a grouped-query self-attention, small enough to walk in no time;
- 256 rows: the chunk's own rows (the self-attention's keys in the graph, before the cache is read);
- 1 500 keys: the encoder's states the cross-attention reads (a 30 s audio encoder's frames) — not a page multiple,
  not the rows, not the reach, so a price at any of those is seen;
- 4 096 keys: the session's reach (`InputConfig.prefill_keys`).

What this file does if the code is wrong:
1. the cross-attention is handed the cache's reach — red;
2. the self-attention is not handed the cache's reach — red;
3. the cross-attention's own key length is not the one it is priced at — red.
Each cell runs on both branches' planners (R30 twins).

No card. Run: python -m pytest tests/unit/prism/test_a_cross_attention_is_priced_at_its_own_keys_never_at_the_cache_s_reach.py
"""
import importlib

import pytest

BRANCHES = ("triton", "pytorch")
H, HK, D, ROWS, ENC, REACH, WIDTH = 8, 2, 64, 256, 1500, 4096, 512
SELF, CROSS = "aten.sdpa::self", "aten.sdpa::cross"


def _decoder_graph():
    """One self-attention over the decoder's own rows, one cross-attention over the encoder's states (its keys and
    values views of `input::encoder_hidden_states`)."""
    def t(shape, producer=None):
        meta = {"shape": list(shape), "dtype": "float16"}
        meta.update({"producer_op_uid": producer} if producer else {"is_input": True})
        return meta
    sdpa = "aten::scaled_dot_product_attention"
    return {
        "tensors": {
            "q": t([1, H, ROWS, D]), "k": t([1, HK, ROWS, D]), "v": t([1, HK, ROWS, D]),
            "input::encoder_hidden_states": t([1, ENC, HK * D]),
            "xk": t([1, HK, ENC, D], "aten.view::k"), "xv": t([1, HK, ENC, D], "aten.view::v"),
            "o": t([1, H, ROWS, D], SELF), "xo": t([1, H, ROWS, D], CROSS),
        },
        "ops": {
            "aten.view::k": {"op_type": "aten::view", "input_tensor_ids": ["input::encoder_hidden_states"],
                             "output_tensor_ids": ["xk"], "attributes": {"args": []}},
            "aten.view::v": {"op_type": "aten::view", "input_tensor_ids": ["input::encoder_hidden_states"],
                             "output_tensor_ids": ["xv"], "attributes": {"args": []}},
            SELF: {"op_type": sdpa, "input_tensor_ids": ["q", "k", "v"], "output_tensor_ids": ["o"],
                   "attributes": {"args": []}},
            CROSS: {"op_type": sdpa, "input_tensor_ids": ["o", "xk", "xv"], "output_tensor_ids": ["xo"],
                    "attributes": {"args": []}},
        },
        "execution_order": ["aten.view::k", "aten.view::v", SELF, CROSS],
        "input_tensor_ids": ["q", "k", "v", "input::encoder_hidden_states"],
        "output_tensor_ids": ["xo"],
    }


def _priced(branch, cached_keys):
    """{key length the attention was asked at: the keys_upto it was handed}, one entry per attention the walk prices."""
    profiler = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    asked = []

    def scratch(b, h, tq, tk, D=None, Dv=None, Hk=None, mask=False, keys_upto=None, **_):
        asked.append((tk, keys_upto))
        return 0
    cfg = profiler.InputConfig(batch_size=1, seq_len=ROWS, dtype="float16",
                               prefill_keys=cached_keys, prefill_key_dtype="float16" if cached_keys else None)
    kw = {} if cached_keys is None else {"cached_keys": cached_keys}
    profiler.ActivationProfiler(_decoder_graph()).estimate_peak_memory(
        input_config=cfg, dtype_bytes=2, attention_scratch=scratch, mode="triton", **kw)
    return asked


def test_the_graph_names_one_self_and_one_cross_attention():
    from neurobrix.core.flow.decoder_kv import attention_kinds
    assert attention_kinds(_decoder_graph()) == ([SELF], [CROSS])


@pytest.mark.parametrize("branch", BRANCHES)
def test_only_the_self_attention_reads_the_cache_s_reach(branch):
    asked = _priced(branch, REACH)
    assert sorted(asked) == sorted([(ROWS, REACH), (ENC, None)]), asked


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_pass_with_no_cached_keys_prices_both_at_their_own_keys(branch):
    asked = _priced(branch, None)
    assert sorted(asked) == sorted([(ROWS, None), (ENC, None)]), asked
