# Prism KV Planning and Chunked Prefill

Status: design note aligned with `src/neurobrix/core/state/price.py`,
`src/neurobrix/pytorch/prism/prefill_chunk.py`, `src/neurobrix/triton/prism/prefill_chunk.py`,
`src/neurobrix/serving/session.py`, `src/neurobrix/triton/session.py`, and
`src/neurobrix/pytorch/core/flow/autoregressive.py`.

## 5bis. Serving Session KV Ownership and Chunked Prefill

### Scope A: Session Ownership

In warm serving (`serving/session.py`, `triton/session.py`), the KV cache belongs to the session,
not to a single request. Cached positions persist between turns of a conversation so a follow-up
turn only prefills the new suffix starting at `start` positions already stored in the cache.
Before writing new positions, the KV cache wrapper (`kv_cache_wrapper.py`, `triton/kv_cache.py`)
verifies that the cache holds exactly `start` positions.

### Chunk Size C Selection

Long prompts can exceed activation memory if prefilled in one pass. Prism chooses a prefill chunk
size `C` (in token rows) from hardware facts and peak activation pricing
(`pytorch/prism/prefill_chunk.py`, `triton/prism/prefill_chunk.py`):

- Candidate chunk sizes come from `core/state/price.py` as whole multiples of the KV page size
  (`page_tokens`), so every full chunk aligns with page boundaries.
- Prism selects the largest chunk size `C` whose peak activation memory fits within the remaining
  device budget after weights and KV cache reservation.
- During execution, the autoregressive flow (`pytorch/core/flow/autoregressive.py`,
  `triton/flow/autoregressive.py`) feeds the prompt in slices of `C` rows, advancing the KV cache
  offset after each chunk until the full prompt is ingested, then switches to single-token decode.
