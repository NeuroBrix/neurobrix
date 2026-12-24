# Memory Helpers (Shared, Tensor-Free)

Sub-engine: Memory helpers - branch-neutral memory cleanup and out-of-memory demand tracking
shared across runtime and Prism components:
- `manager.py`: `MemoryManager` centralizes weight unloading, garbage collection, and device
  cache release.
- `observed_demand.py`: records per-component activation demand observed during out-of-memory
  events and feeds it back to Prism as a pricing floor.
