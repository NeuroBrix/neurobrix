"""N-gram speculative decoding on the Triton branch (lossless, greedy, one sequence).

Twin of `AutoregressiveHandler._ngram_speculative_steps` (pytorch/core/flow/autoregressive.py); the draft lookup is
the shared torch-free `core/state/ngram_speculative.lookup_ngram_draft`. One responsibility: given a prefilled session,
emit the same tokens the one-token decode loop emits, verifying up to `MAX_DRAFT` drafted tokens per forward pass.

Contract
  inputs : the session (prefilled, paged KV cache, no recurrent state), the text strategy, the generator
           (temperature 0, no grammar constraint), the prompt ids, the prefill hidden states.
  output : the generator holds the generated tokens. The KV cache holds the positions of every token whose K/V was
           verified: the one-token loop leaves the last emitted token uncached, and so does this loop, except when the
           last emitted token is a stop token that was an ACCEPTED draft row: its K/V is real and stays (only the
           rejected rows are cut), so the cache then holds that token too. `held_ids` stays consistent either way.
  refuses (by name, ZERO FALLBACK): a batch above one, a sampling temperature, a grammar constraint, a missing paged
           KV cache, a cache bounded to its card pages (host spill: a verify pass is not cut to the card), a recurrent state, a non-text strategy.
No torch import: tokens are read through numpy (in place where the host reads the tensor's memory), tensors are nbxtensor's.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from neurobrix.core.runtime.decode_bound import decode_bound   # NBX_DECODE_BOUND harness, as the one-token loop
from neurobrix.core.state.ngram_speculative import lookup_ngram_draft
from neurobrix.triton.samplers import read_host_array

_log = logging.getLogger(__name__)

MAX_DRAFT = 4   # tokens drafted per verify pass: the PyTorch branch's value, so both branches draft alike


def refuse_unsupported_flow(speculative: str, flow_type: str) -> None:
    """A speculative mode is read by the autoregressive flow alone: any other flow would finish without it, in silence."""
    if str(speculative or "none") != "none" and flow_type != "autoregressive_generation":
        raise RuntimeError(f"ZERO FALLBACK: --speculative {speculative} needs an autoregressive flow; this "
                           f"container's flow is '{flow_type}'")


def can_speculate(ctx, session, strategy, generator, batch_size: int, text_strategy_type) -> bool:
    """True when the request asked `--speculative ngram` and every condition holds; a condition that fails raises."""
    if getattr(ctx, "speculative", "none") != "ngram":
        return False
    if batch_size != 1 or float(getattr(generator, "temperature", 1.0)) != 0.0:
        raise RuntimeError("ZERO FALLBACK: --speculative ngram requires batch_size == 1 and temperature == 0.0")
    if getattr(generator, "constraint", None) is not None:
        raise RuntimeError("ZERO FALLBACK: --speculative ngram is not supported with grammar constraints")
    if session.kv_wrapper is None or getattr(session.kv_wrapper, "cache", None) is None:
        raise RuntimeError("ZERO FALLBACK: --speculative ngram requires a paged KV cache")
    if getattr(session.kv_wrapper.cache, "host_spill", None) is not None:
        raise RuntimeError("ZERO FALLBACK: --speculative ngram is not supported with a KV cache bounded to its card pages "
                           "(host spill): the verify pass is not cut to the card")
    cache = session.kv_wrapper.cache
    if cache.kv_quant != "none":
        raise RuntimeError(f"ZERO FALLBACK: --speculative ngram is not supported with a quantised KV cache "
                           f"(kv_quant={cache.kv_quant!r}): the verify pass is a decode step of several rows, which the "
                           f"quantised pools do not take")
    if cache.max_decode_rows < MAX_DRAFT + 1:
        raise RuntimeError(f"ZERO FALLBACK: --speculative ngram verifies up to {MAX_DRAFT + 1} rows a pass and this KV "
                           f"cache takes {cache.max_decode_rows} (max_decode_rows)")
    if session.recurrent_state is not None or not isinstance(strategy, text_strategy_type):
        raise RuntimeError("ZERO FALLBACK: --speculative ngram requires a non-recurrent text strategy")
    return True


def _token_id(token) -> int:
    return int(np.asarray(read_host_array(token)).reshape(-1)[0])


def _verify(session, strategy, generator, next_token, draft: List[int], step_idx: int) -> Tuple[List[int], int, bool, object]:
    """One forward pass over [next_token, *draft]; sample each row; keep the rows the draft agrees with."""
    cache = session.kv_wrapper.cache
    kv_before = cache.get_cache_len()
    hidden = session.decode_multi_step([_token_id(next_token), *draft])
    logits_all = strategy.get_logits_all(hidden)                     # [1, 1 + len(draft), vocab]
    emitted: List[int] = []
    accepted, is_done, last = 0, False, next_token
    for i in range(len(draft) + 1):
        row = logits_all.select(1, i)                                 # [1, vocab]
        if not row.is_contiguous():
            row = row.contiguous()
        last, is_done = generator.step(row, step_idx + i)
        tid = _token_id(last)
        emitted.append(tid)
        if i < len(draft) and tid == int(draft[i]):
            accepted += 1
            if is_done:
                break
            continue
        break
    if accepted < len(draft):
        cache.truncate(kv_before + 1 + accepted)                      # the rejected rows' K/V are dropped
    return emitted, accepted, is_done, last


def steps_if_asked(ctx, session, strategy, generator, text_strategy_type, prompt_ids: List[int], hidden, batch_size: int,
                   on_first_logits=None):
    """The request's decode as `steps` when `--speculative ngram` was asked (the one-token loop is then skipped), else None."""
    if not can_speculate(ctx, session, strategy, generator, batch_size, text_strategy_type):
        return None
    return steps(session, strategy, generator, prompt_ids, hidden, batch_size, on_first_logits)


def steps(session, strategy, generator, prompt_ids: List[int], hidden, batch_size: int = 1, on_first_logits=None):
    """The decode loop of one request, a generator that yields after each iteration (core/runtime/steps.drain runs it
    whole): the one-token step when nothing is drafted, a verify pass when a draft exists."""
    max_new = int(decode_bound(int(getattr(generator, "max_tokens", 0) or 0)))      # the budget the one-token loop runs
    if max_new <= 0:
        return
    generator.reset()
    logits = strategy.get_logits(hidden, 0)
    if on_first_logits is not None:
        on_first_logits(logits)
    next_token, is_done = generator.step(logits, 0)
    context = [int(t) for t in prompt_ids] + [_token_id(next_token)]
    step_idx, drafted, accepted_total = 1, 0, 0
    while not is_done and len(generator.get_generated_tokens()) < max_new:
        remaining = max_new - len(generator.get_generated_tokens())
        draft = lookup_ngram_draft(context, max_draft_tokens=min(MAX_DRAFT, remaining - 1)) if remaining > 1 else []
        if not draft:
            embed = strategy.embed_token(next_token, step_idx)
            ids, embeds = strategy.prepare_decode_input(next_token, embed, batch_size)
            h = session.decode_step(ids, inputs_embeds=embeds)
            next_token, is_done = generator.step(strategy.get_logits(h, step_idx), step_idx)
            context.append(_token_id(next_token))
            step_idx += 1
            yield step_idx
            continue
        emitted, accepted, is_done, next_token = _verify(session, strategy, generator, next_token, draft, step_idx)
        drafted += len(draft)
        accepted_total += accepted
        context.extend(emitted)
        step_idx += len(emitted)
        yield step_idx
    _log.info("[Speculative] ngram: drafted=%d accepted=%d forward_passes_saved=%d", drafted, accepted_total, accepted_total)
