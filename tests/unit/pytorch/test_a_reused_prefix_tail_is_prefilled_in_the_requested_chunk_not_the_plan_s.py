"""A request whose prefix the cache holds prefills its tail in the requested chunk, not in the plan's whole window.

`--chunked-prefill-tokens` bounds the chunk; the PyTorch session returned the plan's chunk (raised to 32 768 rows) when
the rest of the prompt was shorter than the requested size (a reused tail, a short first turn), and the last chunk is padded to it: a 13-row tail after a
1 861-position reuse ran a 32 768-row forward, 54 s of time to first token on a V100 (Qwen2.5-Coder-7B, 2026-12-13),
while the same prompt without reuse ran in 3.3 s.

What this test does if the code is wrong:
1. a tail shorter than the requested chunk is given the plan's chunk: red;
2. a short first turn (from position 0, under the requested chunk) is given the plan's chunk: red;
3. a prompt longer than the requested chunk is not cut to it: red.
No device, no model.
Run: python -m pytest tests/unit/pytorch/test_a_reused_prefix_tail_is_prefilled_in_the_requested_chunk_not_the_plan_s.py
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from neurobrix.pytorch.core.flow.autoregressive import GraphLMSession

PLAN = 32768


def resolve(prompt, start, requested, plan=PLAN, page=64):
    s = object.__new__(GraphLMSession)
    s.chunked_prefill_tokens, s.executor = requested, SimpleNamespace()
    return s._resolve_prefill_chunk(SimpleNamespace(page_tokens=page), torch.zeros(1, prompt), start, plan)


def test_a_tail_after_a_reused_prefix_takes_the_requested_chunk():
    assert resolve(1874, 1861, 1024) == 1024


def test_a_short_first_turn_takes_the_requested_chunk_too():
    assert resolve(31, 0, 1024) == 1024


def test_a_prompt_longer_than_the_requested_chunk_is_cut_to_it():
    assert resolve(1873, 0, 1024) == 1024


def test_without_a_requested_size_the_plan_s_chunk_stays():
    assert resolve(1874, 1861, 0) == PLAN
