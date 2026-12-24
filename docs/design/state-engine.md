# State Engine: Kept Memory Across Steps

Status: design note aligned with `src/neurobrix/core/state/`, `src/neurobrix/pytorch/core/state/`,
`src/neurobrix/pytorch/core/runtime/graph/paged_kv_cache.py`, `src/neurobrix/triton/kv_cache.py`,
and `src/neurobrix/core/optim/passes/invariant.py`.

## 1. Scope

The state engine owns every byte a model keeps between steps of a single run or across turns of a
serving session:

- Paged KV caches for autoregressive decoders (both self-attention and cross-attention).
- Recurrent state tensors for state-space and linear-attention layers (`core/state/recurrent_spec.py`).
- Loop-invariant frontiers produced once and reused across denoising or decoding iterations.
- Host-tiered KV pages when device memory is bounded (`kv_host_tier.py`).

## 3.3 Machine Profile (Point 6)

Prism reads the machine profile (`structure.py`) to know each device capacity, host RAM, and
interconnect bandwidth before pricing any state tier or strategy.

## 4.1 Invariant and Cross-KV Frontiers

`core/optim/passes/invariant.py` (`plan_invariant`) identifies ops in a loop component whose inputs
are all loop-invariant (constant across every iteration of the loop). `core/state/invariant.py`
(`InvariantState`) evaluates those ops once on the first step and holds their frontier tensors for
subsequent steps, avoiding redundant projections (such as cross-attention K/V projections).

## 4.2 State Pricing

`core/state/price.py` is the single place where the byte cost of kept state is computed. Both Prism
branches call it so planning and execution agree on KV page bytes, recurrent state bytes, and
invariant frontier bytes.

## 4.3 Paged KV Cache and Release Fence

### 4.3.1 Paged Allocation

KV caches are allocated in fixed-size token pages (`page_tokens` declared in the vendor profile,
e.g. `config/vendors/nvidia/volta.yml`). Each layer requests pages on demand as sequence length
grows, avoiding contiguous worst-case preallocation.

- PyTorch branch: `pytorch/core/runtime/graph/paged_kv_cache.py` and `pytorch/kv_pages.py`.
- Triton branch: `triton/kv_cache.py` (backed by `nbxtensor`).

On Apple Silicon (MPS), `pytorch/core/state/mps_fence.py` inserts a release fence before returning
freed page storage to the pool so in-flight GPU work completes before reuse.

## 4.4 Policy Selection

`core/state/policy.py` selects the state residency policy (all-device, host-tiered KV, or eviction
within budget) by explicit score and records the chosen policy on the plan.

## 4.5 Page Recycling

When a session closes or a prefix is released, freed page indices return to the page pool
(`pytorch/kv_pages.py`, `triton/kv_cache.py`) and may be granted to later turns or requests without
re-allocating device buffers.
