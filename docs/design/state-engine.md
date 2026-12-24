# State Engine Design

## §1 Scope

The state engine (`core/state/`, `pytorch/kv_pages.py`, `triton/kv_cache.py`, `triton/recurrent_state.py`) manages all memory a model retains across steps: KV caches, paged KV blocks, loop-invariant cross-attention projections (`invariant`, `cross_kv`), and recurrent state.

## §3.3 Machine Profile and State Tiers

Each executing machine profile (`structure.py`) exposes its devices, host memory, and links so Prism can place state on device memory or spill/host tiers according to the plan's memory budget.

## §4.1 Loop-Invariant State

`core/optim/passes/invariant.py` and `core/state/invariant.py` identify graph operations whose inputs are loop-invariant across autoregressive steps and keep their outputs resident between steps instead of recomputing them.

## §4.2 State Pricing

`core/state/price.py` is the single source of truth for state byte calculations, context floors, and memory budgets (`kv_cache_size`, `kv_min_tokens`). Undeclared required state parameters raise `StateUndeclared`.

## §4.3.1 Paged KV Cache Geometry

Vendor profiles (`config/vendors/<vendor>/<arch>.yml`) declare `memory.state_page_granule_bytes` and `memory.async_release`; missing keys are refused by name (`StateUndeclared`).

`page_tokens` (`core/state/price.py`) is **derived, never a hand value**:
- It starts from the largest tile in `tile_candidates` (the position tiles declared by the paged attention read, ensuring every candidate divides the page and no tile straddles two pages).
- It doubles until one layer's page (`tokens * token_bytes_per_layer`) reaches `state_page_granule_bytes`.
- If a single page exceeds the memory rung, `page_tokens` refuses by name (`StateUndeclared`).

## §4.4 Policies

`core/state/policy.py` selects state retention and placement policies by score and always records the chosen policy in the plan.

## §4.5 and §4.8 Release Lifecycle and Fences

When `memory.async_release` is true on the executing backend (for example MPS via `pytorch/core/state/mps_fence.py`), a released page waits for its release fence before being granted again, preventing reuse while asynchronous GPU reads are still in flight.
