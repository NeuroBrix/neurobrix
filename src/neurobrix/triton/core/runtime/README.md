# Graph Executor (Triton Branch)

Sub-engine #3 (Executor, Triton zero-Torch branch): runs component graphs on `nbxtensor` buffers
without importing PyTorch.

Key files:
- `executor.py`: `TritonRuntimeExecutor` orchestrating setup, replanning, and flow dispatch.
- `graph_executor_triton.py`: Triton execution backend for `GraphExecutor`.
- `runtime_quant.py`: on-demand weight quantization for the Triton branch.
- Sibling hot-loop modules under `triton/`: `sequence.py` (`TritonSequence`), `sequential.py`
  (`TritonSequentialDispatcher`), `replay.py` (frozen-plan replay), `kv_cache.py`, `moe.py`,
  `expert_store.py`, `weight_loader.py`.
