"""The compiled engine's prefill hands attention its causal flag instead of building the graph's causal mask.

A graph that spells the causal mask out (ones -> tril -> logical_not -> where(-inf, 0.0) -> SDPA attn_mask) used to
build an [N, N] mask at every prefill and hand SDPA an explicit mask, which keeps SDPA off its causal kernels.
`CompiledSequence.compile` now applies the dead causal-mask pass (core/optim/passes/dead_causal_mask.py, the one the
Triton sequence applies): the chain leaves the sequence and the attention runs `is_causal=True`, stamped so that queries
shorter than the keys read them bottom-right (torch's flag alone aligns top-left). The plan-time normalizer applies
the same pass for `compiled` and none for `sequential` (the op-by-op oracle).

The graphs are invented (random q / k / v), never a vendor's output.

What these tests do if the code is wrong: a sequence that keeps the chain, or a normalizer that does not mirror it, is
red on the structural cells; a rewrite that fires on a shared mask, another fill, a shifted diagonal, an
attention already causal, an extra additive term or a ones that is not square is red on the guard cells; a flag read
top-left where the queries follow cached keys is red on the numeric cells.
"""
from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from neurobrix.pytorch.core.runtime.graph import compiled_ops as CO  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig  # noqa: E402
from neurobrix.pytorch.core.optim.passes.normalize import normalize_for_branch  # noqa: E402

B, H, S, D = 1, 2, 5, 4                  # S != D: the K layout is unambiguous from the shape
CHAIN = ["aten.ones::0", "aten.tril::0", "aten.logical_not::0", "aten.scalar_tensor::0", "aten.scalar_tensor::1",
         "aten.where::0"]
SDPA = "aten.scaled_dot_product_attention::0"


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


def _op(op_type, inputs, out, args=None, kwargs=None):
    return {"op_type": op_type, "input_tensor_ids": list(inputs), "output_tensor_ids": [out],
            "attributes": {"args": args if args is not None else [_t(i) for i in inputs], "kwargs": kwargs or {}}}


def _dag(true_fill=float("-inf"), false_fill=0.0, tril_args=None, sdpa_extra_args=(), mask_reader=False,
         ones_size=(S, S), extra_term=False):
    """q, k, v inputs; the causal additive mask built by the chain; SDPA reading it as attn_mask. `extra_term`: the
    where's output plus a bias input is the mask."""
    where_out = "t::where" if extra_term else "t::mask"
    ops = {
        "aten.ones::0": _op("aten::ones", [], "t::ones", args=[{"type": "list", "value": list(ones_size)}],
                            kwargs={"dtype": {"type": "dtype", "value": "torch.bool"}}),
        "aten.tril::0": _op("aten::tril", ["t::ones"], "t::tril",
                            args=[_t("t::ones")] + (list(tril_args) if tril_args is not None else [{"type": "scalar", "value": 0}])),
        "aten.logical_not::0": _op("aten::logical_not", ["t::tril"], "t::cond"),
        "aten.scalar_tensor::0": _op("aten::scalar_tensor", [], "t::fill_t", args=[{"type": "scalar", "value": true_fill}]),
        "aten.scalar_tensor::1": _op("aten::scalar_tensor", [], "t::fill_f", args=[{"type": "scalar", "value": false_fill}]),
        "aten.where::0": _op("aten::where", ["t::cond", "t::fill_t", "t::fill_f"], where_out),
        SDPA: _op("aten::scaled_dot_product_attention", ["input::q", "input::k", "input::v", "t::mask"], "t::out",
                  args=[_t("input::q"), _t("input::k"), _t("input::v"), _t("t::mask")] + list(sdpa_extra_args),
                  kwargs={"is_causal": False}),
    }
    ops[SDPA]["attributes"]["nbx_k_pre_transposed"] = False
    if extra_term:                                     # mask = where(...) + bias, built before the attention
        ops = {**{u: o for u, o in ops.items() if u != SDPA},
               "aten.add::bias": _op("aten::add", [where_out, "input::bias"], "t::mask", kwargs={"alpha": 1}), SDPA: ops[SDPA]}
    outputs = ["t::out"]
    if mask_reader:                                    # a second consumer of the where's output
        ops["aten.neg::0"] = _op("aten::neg", ["t::mask"], "t::neg")
        outputs.append("t::neg")
    tensors = {f"input::{n}": {"shape": [B, H, S, D], "dtype": "float32"} for n in "qkv"}
    tensors["input::bias"] = {"shape": [S, S], "dtype": "float32"}
    tensors.update({"t::out": {"shape": [B, H, S, D], "dtype": "float32"}, "t::mask": {"shape": [S, S], "dtype": "float32"},
                    "t::neg": {"shape": [S, S], "dtype": "float32"}})
    return {"component_name": "toy", "torch_dtype": "float32", "input_tensor_ids": ["input::q", "input::k", "input::v"],
            "output_tensor_ids": outputs, "symbolic_context": {"symbols": {}}, "tensors": tensors,
            "ops": ops, "execution_order": list(ops)}


def _qkv(seed, sq=S, sk=S):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, H, sq, D, generator=g), torch.randn(B, H, sk, D, generator=g),
            torch.randn(B, H, sk, D, generator=g))


def _graph_mask(sq, sk):
    """The mask the chain builds: where(logical_not(tril(ones)), -inf, 0.0)."""
    return torch.where(torch.logical_not(torch.ones(sq, sk, dtype=torch.bool).tril()), float("-inf"), 0.0)


def _bottom_right(sq, sk):
    """Causal over queries that are the last `sq` of `sk` keys: key j visible to query i when j <= i + sk - sq."""
    keep = torch.ones(sq, sk, dtype=torch.bool).tril(sk - sq)
    return torch.where(keep, 0.0, float("-inf"))


def _compiled(dag):
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    return seq


# -- (1) the sequence drops the chain and hands attention its causal flag ---------------------------------------------

def test_the_compiled_sequence_drops_the_mask_chain_and_runs_attention_causal():
    dag = _dag()
    seq = _compiled(dag)
    assert [op.op_type for op in seq._ops] == ["aten::scaled_dot_product_attention"]
    sdpa = dag["ops"][SDPA]
    assert sdpa["input_tensor_ids"] == ["input::q", "input::k", "input::v"]
    assert sdpa["attributes"]["kwargs"]["is_causal"] is True
    assert [a.get("tensor_id") for a in sdpa["attributes"]["args"]] == ["input::q", "input::k", "input::v", None]
    q, k, v = _qkv(0)
    seq.bind_weights({})
    seq.bind_inputs({"input::q": q, "input::k": k, "input::v": v})
    seq.run()
    out = seq.gather_outputs(["t::out"])["t::out"]
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=_graph_mask(S, S)), atol=1e-6)


# -- (2) the guards: anything but the exact causal chain is left as built ---------------------------------------------

@pytest.mark.parametrize("variant", [
    dict(mask_reader=True),                                          # the where has a second consumer
    dict(true_fill=-1e9),                                            # a large negative bias is not -inf
    dict(false_fill=0.5),                                            # an additive bias on the kept keys
    dict(tril_args=[{"type": "scalar", "value": 1}]),                # tril shifted off the main diagonal
    dict(sdpa_extra_args=[{"type": "scalar", "value": 0.0}, {"type": "scalar", "value": True}]),   # already causal
    dict(extra_term=True),                                           # an additive term on the mask after the where
    dict(ones_size=(S, S + 1)),                                      # the ones is not square
    dict(ones_size=({"type": "symbol", "id": "s0"}, {"type": "symbol", "id": "s1"})),   # two symbols
    dict(ones_size=({"type": "symbol", "id": "s0"}, {"type": "symbol", "id": "s0", "offset": 1})),
    dict(ones_size=({"type": "symbol", "id": "s0"}, S)),             # a symbol and an integer
], ids=["second_consumer", "fill_not_neg_inf", "fill_not_zero", "tril_diagonal_1", "already_causal",
        "extra_term", "ones_not_square", "ones_two_symbols", "ones_symbol_offset", "ones_symbol_and_int"])
def test_a_chain_that_is_not_exactly_the_causal_mask_is_left_as_built(variant):
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    dag = _dag(**variant)
    before = copy.deepcopy(dag)
    assert eliminate_dead_causal_mask_ops(dag["ops"], dag["execution_order"]) == 0
    assert dag == before


@pytest.mark.parametrize("dim", [{"type": "symbol", "id": "s0"}, {"type": "scalar", "value": S}],
                         ids=["one_symbol", "wrapped_integer"])
def test_a_square_ones_of_one_symbol_or_one_integer_is_the_causal_mask(dim):
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    dag = _dag(ones_size=(dim, dim))
    assert eliminate_dead_causal_mask_ops(dag["ops"], dag["execution_order"]) == 1
    assert dag["execution_order"] == [SDPA]


def test_a_chain_op_another_op_reads_stays_in_the_sequence():
    """The tril read elsewhere too: the attention is rewritten, the tril and the ones it reads stay."""
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    dag = _dag()
    dag["ops"]["aten.logical_not::1"] = _op("aten::logical_not", ["t::tril"], "t::other")
    dag["execution_order"].append("aten.logical_not::1")
    assert eliminate_dead_causal_mask_ops(dag["ops"], dag["execution_order"]) == 1
    assert dag["execution_order"] == ["aten.ones::0", "aten.tril::0", SDPA, "aten.logical_not::1"]


# -- (3) numerics: the flag gives what the mask gave, bottom-right where the queries follow cached keys ---------------

def _stamped_attention():
    from neurobrix.core.optim.passes.dead_causal_mask import CAUSAL_FROM_MASK
    resolver = CO.CompiledOpResolver(torch.device("cpu"), torch.float32)
    return resolver.get_op_func("scaled_dot_product_attention", {
        "args": [], "kwargs": {"is_causal": True}, "nbx_k_pre_transposed": False, CAUSAL_FROM_MASK: True})


def test_the_stamped_flag_equals_the_graph_mask_at_equal_lengths():
    q, k, v = _qkv(1)
    ours = _stamped_attention()(q, k, v, is_causal=True)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, attn_mask=_graph_mask(S, S)), atol=1e-6)


def test_the_stamped_flag_reads_shorter_queries_bottom_right():
    q, k, v = _qkv(2, sq=3, sk=S + 2)
    ours = _stamped_attention()(q, k, v, is_causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=_bottom_right(3, S + 2))
    assert torch.allclose(ours, ref, atol=1e-6)
    assert not torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-3)


def _wrapper():
    cfg = KVCacheConfig(num_layers=1, num_kv_heads=H, k_head_dim=D, v_head_dim=D,
                        max_cache_len=64, dtype="float32", page_tokens=16, async_release=False)
    return KVCacheAttentionWrapper(cfg, num_heads=H)


def _intercept(w, q, k, v):
    """The rewritten attention through the KV interceptor: no mask, the causal flag."""
    return w.intercept_attention(q, k, v, attn_mask=None, is_causal=True, layer_idx=0,
                                 k_pre_transposed=False, v_pre_transposed=False)


def test_the_cached_prefill_reads_the_flag_as_the_graph_mask_then_bottom_right_after_a_prefix():
    w = _wrapper()
    q, k, v = _qkv(3)
    first = _intercept(w, q, k, v)                                   # a fresh prefill: query == key length
    assert torch.allclose(first, F.scaled_dot_product_attention(q, k, v, attn_mask=_graph_mask(S, S)), atol=1e-6)
    q2, k2, v2 = _qkv(4, sq=3, sk=3)                                 # a second prefill over the cached prefix
    ours = _intercept(w, q2, k2, v2)
    kf, vf = torch.cat([k, k2], 2), torch.cat([v, v2], 2)
    ref = F.scaled_dot_product_attention(q2, kf, vf, attn_mask=_bottom_right(3, S + 3))
    assert torch.allclose(ours, ref, atol=1e-6)


def test_the_cached_decode_step_reads_every_cached_key():
    w = _wrapper()
    q, k, v = _qkv(5)
    _intercept(w, q, k, v)
    w.set_decode_mode()
    q1, k1, v1 = _qkv(6, sq=1, sk=1)
    ours = _intercept(w, q1, k1, v1)
    kf, vf = torch.cat([k, k1], 2), torch.cat([v, v1], 2)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q1, kf, vf), atol=1e-6)


def test_more_queries_than_keys_under_the_stamped_flag_is_refused_by_name():
    q, k, v = _qkv(7, sq=S + 1, sk=S)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: a causal attention of 6 queries over 5 keys"):
        _stamped_attention()(q, k, v, is_causal=True)


# -- (4) the plan-time normalizer cuts the graph the sequence runs ----------------------------------------------------

def test_the_compiled_plan_drops_the_same_ops_the_sequence_drops():
    dag = _dag()
    planned = normalize_for_branch(dag, "compiled")
    assert planned["execution_order"] == [SDPA]
    assert planned["ops"][SDPA]["attributes"]["kwargs"]["is_causal"] is True
    assert dag["execution_order"] == CHAIN + [SDPA]                     # the caller's graph is never mutated
    seq_dag = _dag()
    _compiled(seq_dag)
    assert planned["execution_order"] == seq_dag["execution_order"]


def test_the_sequential_plan_keeps_the_graph_as_loaded():
    dag = _dag()
    planned = normalize_for_branch(dag, "sequential")
    assert planned["execution_order"] == CHAIN + [SDPA]
    assert planned["ops"] == dag["ops"]


def test_the_rewrite_runs_once():
    """A streamed piece compiles the plan's already-rewritten graph: the pass finds nothing left to do."""
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    planned = normalize_for_branch(_dag(), "compiled")
    again = copy.deepcopy(planned)
    assert eliminate_dead_causal_mask_ops(again["ops"], again["execution_order"]) == 0
    assert again == planned


# -- (4) direct positive tril / triu spellings (Qwen3 / canary-qwen-2.5b / GLM-4.7-Flash) -----------------------------

@pytest.mark.parametrize("spelling", ["direct_tril", "direct_triu", "negated_triu"])
def test_direct_tril_and_triu_causal_spellings_are_eliminated(spelling):
    from neurobrix.core.optim.passes.dead_causal_mask import CAUSAL_FROM_MASK, eliminate_dead_causal_mask_ops
    ops = {
        "aten.ones::0": _op("aten::ones", [], "t::ones",
                            args=[{"type": "list", "value": [{"type": "symbol", "id": "s1"}, {"type": "symbol", "id": "s1"}]}]),
        "aten.scalar_tensor::0": _op("aten::scalar_tensor", [], "t::neg_inf",
                                     args=[{"type": "scalar", "value": float("-inf")}]),
        "aten.scalar_tensor::1": _op("aten::scalar_tensor", [], "t::zero",
                                     args=[{"type": "scalar", "value": 0.0}]),
    }
    order = ["aten.ones::0", "aten.scalar_tensor::0", "aten.scalar_tensor::1"]
    if spelling == "direct_tril":
        ops["aten.tril::0"] = _op("aten::tril", ["t::ones"], "t::cond", kwargs={"diagonal": 0})
        ops["aten.where::0"] = _op("aten::where", ["t::cond", "t::zero", "t::neg_inf"], "t::mask")
        order += ["aten.tril::0", "aten.where::0"]
    elif spelling == "direct_triu":
        ops["aten.triu::0"] = _op("aten::triu", ["t::ones"], "t::cond",
                                  args=[{"type": "tensor", "tensor_id": "t::ones"}, {"type": "scalar", "value": 1}])
        ops["aten.where::0"] = _op("aten::where", ["t::cond", "t::neg_inf", "t::zero"], "t::mask")
        order += ["aten.triu::0", "aten.where::0"]
    else:
        ops["aten.triu::0"] = _op("aten::triu", ["t::ones"], "t::triu",
                                  args=[{"type": "tensor", "tensor_id": "t::ones"}], kwargs={"diagonal": 1})
        ops["aten.logical_not::0"] = _op("aten::logical_not", ["t::triu"], "t::cond")
        ops["aten.where::0"] = _op("aten::where", ["t::cond", "t::zero", "t::neg_inf"], "t::mask")
        order += ["aten.triu::0", "aten.logical_not::0", "aten.where::0"]
    ops[SDPA] = _op("aten::scaled_dot_product_attention",
                    ["input::q", "input::k", "input::v", "t::mask"], "t::out",
                    args=[{"type": "tensor", "tensor_id": t} for t in ("input::q", "input::k", "input::v", "t::mask")],
                    kwargs={"is_causal": False})
    order.append(SDPA)
    assert eliminate_dead_causal_mask_ops(ops, order) == 1
    assert order == [SDPA]
    assert ops[SDPA]["attributes"]["kwargs"]["is_causal"] is True
    assert ops[SDPA]["attributes"][CAUSAL_FROM_MASK] is True


@pytest.mark.parametrize("bad_case", [
    ("aten::tril", 0, float("-inf"), 0.0),   # tril without logical_not and inverted fills (masks lower triangle!)
    ("aten::tril", 1, 0.0, float("-inf")),   # tril diagonal=1 (not causal)
    ("aten::triu", 0, float("-inf"), 0.0),   # triu diagonal=0 (masks main diagonal!)
    ("aten::triu", 1, 0.0, float("-inf")),   # triu without logical_not and inverted fills
], ids=["tril_inverted_fills", "tril_diag1", "triu_diag0", "triu_inverted_fills"])
def test_non_causal_tril_and_triu_spellings_are_never_touched(bad_case):
    from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
    tri_op, diag, true_fill, false_fill = bad_case
    ops = {
        "aten.ones::0": _op("aten::ones", [], "t::ones",
                            args=[{"type": "list", "value": [S, S]}]),
        "aten.tri::0": _op(tri_op, ["t::ones"], "t::cond",
                           args=[{"type": "tensor", "tensor_id": "t::ones"}, {"type": "scalar", "value": diag}]),
        "aten.scalar_tensor::0": _op("aten::scalar_tensor", [], "t::t", args=[{"type": "scalar", "value": true_fill}]),
        "aten.scalar_tensor::1": _op("aten::scalar_tensor", [], "t::f", args=[{"type": "scalar", "value": false_fill}]),
        "aten.where::0": _op("aten::where", ["t::cond", "t::t", "t::f"], "t::mask"),
        SDPA: _op("aten::scaled_dot_product_attention",
                  ["input::q", "input::k", "input::v", "t::mask"], "t::out",
                  args=[{"type": "tensor", "tensor_id": t} for t in ("input::q", "input::k", "input::v", "t::mask")],
                  kwargs={"is_causal": False}),
    }
    order = ["aten.ones::0", "aten.tri::0", "aten.scalar_tensor::0", "aten.scalar_tensor::1", "aten.where::0", SDPA]
    before = (copy.deepcopy(ops), list(order))
    assert eliminate_dead_causal_mask_ops(ops, order) == 0
    assert (ops, order) == before


def test_audio_llm_encode_no_special_disables_default_padding():
    from neurobrix.core.flow.audio_utils import encode_no_special

    class _PadByDefaultTok:
        def encode(self, text: str, max_length=None, padding: bool = True, add_special_tokens: bool = True):
            base = [10, 20, 30]
            if add_special_tokens:
                base = [1] + base + [2]
            if padding:
                return base + [0] * (131072 - len(base))
            return base

    assert encode_no_special(_PadByDefaultTok(), "Transcribe the speech.") == [10, 20, 30]
