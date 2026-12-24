# Prism Planner (Triton Branch)

Sub-engine: Prism (zero-Torch mirror of `pytorch/prism/`) - prices memory and work for the
Triton branch using `nbxtensor` hardware profiles, groups fitting placement strategies by
physical rank (`STRATEGY_RANK`), and selects the lowest estimated runtime within the winning
rank without importing PyTorch.

Key files: `solver.py`, `profiler.py`, `work.py`, `time_estimate.py`, `flow_bindings.py`,
`prefill_chunk.py`, `chunked_region.py`, `layer_partition.py`, `conv3d_chunks.py`.
