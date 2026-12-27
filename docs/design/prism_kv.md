# Prism KV Cache Planning and Prefill Chunking

## Overview

Prism prices a model's KV cache alongside weights and activations so serving sessions and single-turn runs never exceed device memory. Both engine branches (`pytorch/prism/` and `triton/prism/`) share the pure-Python pricing rules in `core/state/price.py`.

## §5bis Chunk Size C Selection

A serving session prefills prompts in fixed chunks of `C` rows, padding the final chunk to a whole page multiple so every chunk attends over whole pages and meets the same certified kernel keys:

1. **Candidates**: `core/state/price.prefill_chunk_candidates(page, priced_rows)` lists whole-page multiples up to `priced_rows` (at least one page).
2. **Eligibility**: `choose` (`pytorch/prism/prefill_chunk.py` and `triton/prism/prefill_chunk.py`) reads each candidate's derived census keys (the graph at `C` rows and attention over whole-page key lengths up to the session reach). A candidate is eligible only when every one of its keys is certified on the executing device's memory class.
3. **Cost and choice**: for each eligible candidate, `chunk_cost` sums `ceil(T / C)` times the certified graph time plus the certified attention time at each chunk's key length `(j + 1) * C`. Prism selects the eligible candidate with the **lowest certified turn time** (picking the smaller `C` on a tie).
4. **Fallback when none is eligible**: if no candidate has all keys certified, the certified times choose nothing, and the reason (including the first uncertified key) is written into the plan. They choose the fastest chunk, they never decide whether a turn is cut: a **served** turn runs in chunks of the rows its plan prices (`prefill_chunk_candidates(page, rows)[-1]`), raised while the plan holds (`served_prefill`), on the compiled engine and on the Triton engine alike, also when the cache has a host tier or its cards are of several classes. A one-shot `run` prefills in one pass, priced at its own rows.
5. **Tail chunk (`tail_chunk_rows`)**: in `core/state/price.py`, while `remaining >= chunk` a turn runs `chunk` rows; for the final tail (`remaining < chunk`), `tail_chunk_rows` picks the smallest candidate in `prefill_chunk_candidates(page, chunk)` that holds `remaining`, avoiding padding a short tail to the full chunk size. On the Triton engine a chunk chosen from certified times keeps its full size to the end: its rows are the ones whose keys are certified.

## §7 Session Prefill Parity and Whole-Page Invariance

Because every chunk ends on a page boundary, a multi-turn session prefilling only its new tokens executes the same kernel shapes and produces the same KV bytes as prefilling those turns together, on both the Triton branch and the PyTorch branch.
