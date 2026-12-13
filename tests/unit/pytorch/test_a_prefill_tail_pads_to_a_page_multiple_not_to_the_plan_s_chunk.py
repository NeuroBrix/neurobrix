"""A compiled prefill's last chunk pads to a page multiple that holds it, not to the plan's whole chunk.

The PyTorch plan keeps the largest candidate chunk (32 768 rows) because the compiled engine has no certified time to
choose among them; every last chunk was then padded to it: a 13-row tail ran a 32 768-row forward (54 s on a V100).
`price.tail_chunk_rows` picks the smallest `prefill_chunk_candidates` that holds what remains.

What this test does if the code is wrong:
1. a tail longer than the chunk is cut, or one shorter is not rounded UP to a page multiple (a row lost): red;
2. the tail pads to the plan's chunk again (the session loop ignores the helper): red;
3. a chunk that is full runs smaller than the plan's, or the chunks before the tail are resized: red;
4. with no plan chunk the one chunk of the request's own rows is resized: red.
No device, no model: the session's engine calls are stand-ins that record the rows each chunk ran.
Run: python -m pytest tests/unit/pytorch/test_a_prefill_tail_pads_to_a_page_multiple_not_to_the_plan_s_chunk.py
"""
from types import SimpleNamespace

import pytest
import torch

from neurobrix.core.state.price import tail_chunk_rows
from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession


@pytest.mark.parametrize("remaining,want", [(1, 64), (13, 64), (64, 64), (65, 128), (200, 256), (1023, 1024)])
def test_the_tail_is_the_smallest_page_multiple_that_holds_it(remaining, want):
    assert tail_chunk_rows(64, 1024, remaining) == want


@pytest.mark.parametrize("remaining", [1024, 1025, 5000])
def test_a_full_chunk_is_the_plan_s(remaining):
    assert tail_chunk_rows(64, 1024, remaining) == 1024


def test_no_positions_left_is_refused():
    with pytest.raises(ValueError):
        tail_chunk_rows(64, 1024, 0)


def _session(page=4):
    ran = []
    s = GraphLMSession.__new__(GraphLMSession)
    cache = SimpleNamespace(page_tokens=page, host_spill=None, card_pages=0, spilled=0, truncate=lambda n: None)
    s.kv_wrapper = SimpleNamespace(cache=cache, set_decode_mode=lambda actual_seq_len: None)
    s.executor = SimpleNamespace(enable_hidden_states_capture=lambda: None, get_hidden_states=lambda **k: torch.zeros(1, ran[-1], 3))
    s.hidden_dim, s.uses_embeds, s.uses_absolute_position, s.graph_inputs = 3, False, False, {"input_ids"}
    s._reset_sequence_state = lambda: None
    s._graph_device = lambda: "cpu"
    s._add_visual_stubs = lambda run_inputs: None
    s._run_prefill_chunk = lambda run_inputs, start_pos, real: ran.append(int(run_inputs["input_ids"].shape[1]))
    return s, ran


def _run(ids, chunk, start=0):
    s, ran = _session()
    steps = s.prefill_chunk_steps(ids, 1, start, chunk)
    while True:
        try:
            next(steps)
        except StopIteration:
            return ran


def test_the_last_chunk_pads_to_a_page_multiple_not_to_the_plan_s_chunk():
    assert _run(list(range(30)), 16) == [16, 16]          # 30 = 16 + 14 -> the 14 pad to 16 (a page multiple of 4)
    assert _run(list(range(21)), 16) == [16, 8]           # 5 left -> 8, not 16
    assert _run(list(range(5)), 64) == [8]                # a short prompt: one chunk of 8, not 64


def test_the_chunks_before_the_tail_keep_the_plan_s_size():
    assert _run(list(range(70)), 32) == [32, 32, 8]


def test_a_reused_prefix_tail_pads_the_same_way():
    assert _run(list(range(70)), 32, start=64) == [8]


def test_with_no_plan_chunk_the_one_chunk_is_the_requests_own_rows():
    assert _run(list(range(13)), None) == [13]
