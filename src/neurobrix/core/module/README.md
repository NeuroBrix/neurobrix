# Domain Modules and Tiling Specifications (Shared, Tensor-Free)

Sub-engine #4 (Tiling specs) and #14 (Domain bricks): tensor-free module helpers shared across
both compute branches.

Key files and subdirectories:
- `tiling_engine.py`, `vendor_tiling.py`, `temporal_stream_runner.py`: op-level and spatial tiling
  plan contracts and vendor tiling specifications.
- `tokenizer/`, `text/`, `audio/`, `vision/`, `scheduler/`, `autoregressive/`, `cache/`:
  domain-specific pre/post-processing and solver bricks configured by the container.
