"""A speculative verify pass of n rows runs as a decode step of n rows (`decode_multi_step`): the session begins the
rows on the KV wrapper (`begin_rows`), marks the run a decode step of n rows (`executor.decode_step = n`) so the
compiled sequence replays it under its own step key beside the one-token key (sequence_graph.DecodeSequenceGraph keeps
one captured step per row count), and restores one row after the run, also when the run fails. A cache that cannot take
the rows is refused by name before anything runs, and the n-gram flow refuses it before it drafts. The session cells of
tests/unit/triton/test_a_verify_pass_runs_as_a_decode_step_of_several_rows.py translated to the PyTorch session.

What this file does if the code is wrong:
1. the verify pass runs as a prefill chunk (`begin_chunk`), or unmarked: its rows are not a decode step and its
   sequence graph never replays it - red at the state seen by the run;
2. a failed run leaves the wrapper at n rows or the executor marked: the next one-token step reads n rows - red;
3. a cache that cannot take the rows runs anyway, through another path, or the flow drafts first - red.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from neurobrix.pytorch.core.flow import autoregressive as ar  # noqa: E402
from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler, GraphLMSession  # noqa: E402
from neurobrix.pytorch.core.runtime.graph import sequence_graph as cg  # noqa: E402
from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig  # noqa: E402


class _Cache:
    num_kv_heads, batch, spilled, kv_quant, max_decode_rows, dtype, host_spill = 2, 1, 0, "none", 5, "float16", None

    def __init__(self):
        self.length = 10

    def get_seq_len(self):
        return self.length


def _wrapper(**facts):
    c = _Cache()
    for k, v in facts.items():
        setattr(c, k, v)
    w = object.__new__(KVCacheAttentionWrapper)
    w.config = KVCacheConfig(num_layers=1, num_kv_heads=2, k_head_dim=4, v_head_dim=4, max_cache_len=64,
                             dtype="float16", page_tokens=4)
    w.cache, w._is_prefill, w._call_count, w._num_layers = c, True, 0, 1
    w._num_kv_heads, w._num_heads, w._gqa_group_size, w._position_offset = 2, 0, 0, 0
    w._decode_actual_seq_len = None
    w._chunk_start, w._chunk_real, w._whole_pages, w._chunk_masks = 0, None, False, {}
    return w


class _Executor:
    """What the session's run is, for the verify pass: it records the wrapper's and its own state AT the run."""

    def __init__(self, kv):
        self.kv, self.seen, self.boom, self.decode_step = kv, [], False, False

    def run(self, run_inputs):
        self.seen.append((self.kv._is_prefill, self.kv._rows, self.decode_step, int(run_inputs["input_ids"].shape[1])))
        if self.boom:
            raise ValueError("the run failed")
        return {}

    def get_hidden_states(self, expected_hidden_dim=None, expected_batch_size=None):
        return torch.zeros((1, self.seen[-1][3], 4), dtype=torch.float32)


def _session(**facts):
    kv = _wrapper(**facts)
    s = object.__new__(GraphLMSession)
    s.kv_wrapper, s.recurrent_state, s.uses_absolute_position, s.uses_embeds = kv, None, False, False
    s.graph_inputs, s.hidden_dim = {"input_ids"}, 4
    s._add_visual_stubs = lambda run_inputs: None
    s.executor = _Executor(kv)
    return s, kv


def test_the_verify_pass_runs_n_rows_as_a_decode_step_then_the_next_step_is_one_row_again():
    s, kv = _session()
    hidden = s.decode_multi_step(torch.tensor([[5, 6, 7]]))
    assert s.executor.seen == [(False, 3, 3, 3)]          # not a prefill, three rows, a decode step of 3, three ids
    assert tuple(hidden.shape) == (1, 3, 4)
    assert kv._rows == 1 and kv._is_prefill is False and s.executor.decode_step is False


def test_a_failed_verify_run_still_restores_one_row_and_unmarks_the_run():
    s, kv = _session()
    s.executor.boom = True
    with pytest.raises(ValueError, match="the run failed"):
        s.decode_multi_step(torch.tensor([[5, 6]]))
    assert kv._rows == 1 and s.executor.decode_step is False


@pytest.mark.parametrize("fact,value", [("kv_quant", "int8"), ("spilled", 3), ("batch", 2), ("max_decode_rows", 1)])
def test_a_cache_that_cannot_take_rows_refuses_the_verify_pass_by_name_and_runs_nothing(fact, value):
    s, kv = _session(**{fact: value})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*verify pass of 2 rows"):
        s.decode_multi_step(torch.tensor([[5, 6]]))
    assert s.executor.seen == [] and kv._rows == 1


def test_the_flow_drafts_no_more_than_a_kept_step_key_carries():
    assert ar.MAX_DRAFT + 1 == cg.MAX_STEP_ROWS


@pytest.mark.parametrize("fact,value", [("kv_quant", "int8"), ("max_decode_rows", ar.MAX_DRAFT)])
def test_the_ngram_flow_refuses_a_cache_that_cannot_take_its_verify_rows_before_it_drafts(fact, value):
    s, _ = _session(**{fact: value})
    h = AutoregressiveHandler.__new__(AutoregressiveHandler)
    h.ctx = SimpleNamespace(speculative="ngram")
    gen = SimpleNamespace(temperature=0.0, constraint=None)
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK: --speculative ngram verifies up to {ar.MAX_DRAFT + 1} rows"):
        h._can_speculate_ngram(s, object(), gen, 1)


def test_the_ngram_flow_asks_each_draft_of_at_most_max_draft_tokens_and_verifies_what_it_drafted(monkeypatch):
    """The permitted drafting path, run: each pass asks `lookup_ngram_draft` for at most MAX_DRAFT tokens (fewer near
    the request's end, one token left for the verify's own), and verifies the draft it got as one pass of its tokens
    plus one. A flow that ignored MAX_DRAFT, or never drafted, is red here."""
    import neurobrix.core.state.ngram_speculative as ns
    asked, verified = [], []

    def _lookup(context, max_draft_tokens):
        asked.append(max_draft_tokens)
        return list(range(100, 100 + max_draft_tokens))
    monkeypatch.setattr(ns, "lookup_ngram_draft", _lookup)

    class _Gen:
        max_tokens, tokens = 10, []

        def get_generated_tokens(self):
            return self.tokens

        def step(self, logits, step_idx):
            self.tokens.append(1)
            return torch.tensor([[1]]), False
    gen = _Gen()
    gen.tokens = []
    h = AutoregressiveHandler.__new__(AutoregressiveHandler)

    def _verify(session, strategy, generator, next_token, draft, step_idx, device):
        verified.append(len(draft))
        emitted = list(draft) + [1]
        generator.tokens.extend(emitted)
        return emitted, len(draft), False, torch.tensor([[1]])
    monkeypatch.setattr(h, "_speculate_verify_step", _verify)
    strategy = SimpleNamespace(get_logits=lambda hidden, i: hidden)
    list(h._ngram_speculative_steps(object(), strategy, gen, torch.tensor([[5, 6, 7]]), torch.zeros(1, 3, 4)))
    # 1 token from the prefill; 9 left: a draft of MAX_DRAFT (4) verified as 5; 4 left: a draft of 3 verified as 4
    assert ar.MAX_DRAFT == 4
    assert asked == [ar.MAX_DRAFT, 3] and verified == [ar.MAX_DRAFT, 3], (asked, verified)
    assert len(gen.tokens) == gen.max_tokens
