# Prism Planner (Triton Branch)

Sub-engine #1 (Prism, zero-Torch mirror of `pytorch/prism/`): prices memory and work for the
Triton branch using `nbxtensor` hardware profiles and chooses the fastest placement strategy that
fits without importing PyTorch.

Key files: `solver.py`, `profiler.py`, `work.py`, `time_estimate.py`, `flow_bindings.py`,
`prefill_chunk.py`, `chunked_region.py`, `layer_partition.py`, `conv3d_chunks.py`.
