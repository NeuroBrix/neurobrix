"""A Triton prefill's last chunk pads to a page multiple when no certified time chose the plan's chunk, to the whole
chunk when one did.

A served plan without certified times holds a chunk of the rows it prices (up to the whole session reach): a last chunk
completed to it ran thousands of masked rows for a few real ones. A certified chunk is different: only its own rows
have certified keys, so its last chunk keeps them (card 4081).

What this test does if the code is wrong:
1. the tail of an uncertified chunk pads to the plan's rows, loses a row, or resizes the chunks before it: red;
2. the tail of a certified chunk is resized: red;
3. on a card bounded to its pages, the tail exceeds what the card holds, or grows past the tail's own page multiple: red;
4. the flow does not hand the session the plan's reason: red.
No device, no model: the session's engine calls are stand-ins that record the rows each chunk ran.
Run: python -m pytest tests/unit/triton/test_a_prefill_tail_of_an_uncertified_chunk_pads_to_a_page_multiple.py
"""
from types import SimpleNamespace

import numpy as np
import pytest

import neurobrix.triton.session as module

PAGE = 4


def _run(monkeypatch, total, chunk, *, certified, start=0, card_pages=0):
    """The rows each chunk ran, on a cache of 4-position pages (`card_pages`: bounded, the rest spilled to the host)."""
    ran = []
    cache = SimpleNamespace(page_tokens=PAGE, card_pages=card_pages, host_spill=object() if card_pages else None,
                            spilled=0, truncate=lambda length: None)
    s = module.TritonLMSession.__new__(module.TritonLMSession)
    if certified is not None:
        s.certified_chunk = certified
    s.kv_wrapper = SimpleNamespace(cache=cache, masks=(), set_decode_mode=lambda: None)
    s.executor, s.graph_inputs, s.device_idx, s.position_ids_rank = object(), (), 0, 2
    s.uses_embeds, s.uses_absolute_position, s.recurrent_state = False, False, None
    s.reset_for_new_sequence = lambda: None
    s._add_visual_stubs = lambda inputs: None
    s._last_chunk_rows = lambda outputs, rows, real: (rows, real)

    def chunk_ran(inputs, at, real):
        ran.append(int(inputs["input_ids"].shape[1]))
        if card_pages:
            cache.spilled = max(0, -(-(at + ran[-1] - card_pages * PAGE) // PAGE) * PAGE)
    s._run_prefill_chunk = chunk_ran
    monkeypatch.setattr(module._nbx_device, "select", lambda index: None)
    monkeypatch.setattr(module.Tensor, "from_numpy", staticmethod(np.asarray))
    rows, real = s._prefill_chunks(list(range(total)), 1, start, chunk)
    assert rows == ran[-1] and 0 < real <= rows
    return ran


@pytest.mark.parametrize("total, chunk, start, want", [
    (30, 16, 0, [16, 16]), (21, 16, 0, [16, 8]), (5, 64, 0, [8]), (70, 32, 0, [32, 32, 8]), (70, 32, 64, [8]),
    (64, 32, 0, [32, 32])])
def test_the_tail_of_an_uncertified_chunk_is_the_page_multiple_that_holds_it(monkeypatch, total, chunk, start, want):
    assert _run(monkeypatch, total, chunk, certified=False, start=start) == want


@pytest.mark.parametrize("certified", [True, None])
def test_the_tail_of_a_certified_chunk_keeps_its_rows(monkeypatch, certified):
    assert _run(monkeypatch, 21, 16, certified=certified) == [16, 16]
    assert _run(monkeypatch, 5, 64, certified=certified) == [64]


def test_with_no_chunk_planned_the_one_pass_is_the_requests_own_rows(monkeypatch):
    assert _run(monkeypatch, 13, None, certified=False) == [13]
    # a card bounded to its pages cuts it, whatever chose the chunk: there is none
    assert _run(monkeypatch, 99, None, certified=False, card_pages=16) == _run(monkeypatch, 99, None, certified=True, card_pages=16)


def test_a_tail_over_spilled_positions_is_the_smaller_of_the_two_cuts(monkeypatch):
    """16 card pages of 4: a chunk of 32 over a spill runs 8 (a third, whole pages), and a tail of 3 runs 4, not 8."""
    ran = _run(monkeypatch, 96 + 3, 32, certified=False, card_pages=16)
    assert ran == [32, 32, 8, 8, 8, 8, 4]
    assert _run(monkeypatch, 96 + 3, 32, certified=True, card_pages=16)[-1] == 8


@pytest.mark.parametrize("reason, certified", [
    ("C=128: the cheapest certified turn of 128 rows, 3.10 ms", True),
    ("chunks of 128 rows: [...]; no certified kernel times to choose among them (...)", False)])
def test_the_flow_hands_the_session_what_chose_the_chunk(monkeypatch, reason, certified):
    from neurobrix.triton.flow import autoregressive as flow
    handler = flow.TritonAutoregressiveHandler.__new__(flow.TritonAutoregressiveHandler)
    plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(prefill_chunk=128, prefill_chunk_reason=reason))
    handler.ctx = SimpleNamespace(plan=plan, chunked_prefill_tokens=0)
    session = handler._finalize_session(object(), {}, None, None, 64, {}, False, True, 0, 2, [], lambda *a: None, "", None)
    assert session.certified_chunk is certified
