# Graph Executor (PyTorch Branch)

Sub-engine #3 (Executor, PyTorch branch): runs component graphs on PyTorch tensors.

Key files:
- `executor.py`: `RuntimeExecutor` orchestrating setup, replanning, and flow dispatch.
- `graph_executor_torch.py`: PyTorch execution backend for `GraphExecutor`.
- `graph/compiled_sequence.py`: arena-based compiled hot loop (`CompiledSequence`).
- `graph/sequential_dispatcher.py`: op-by-op reference and debugging dispatcher.
- `graph/sequence_graph.py`: captured step replay for decode and prefill buckets.
- `graph/paged_kv_cache.py` and `graph/recurrent_state_torch.py`: PyTorch KV and recurrent state.
- `runtime_quant.py`: on-demand weight quantization for the PyTorch branch.
