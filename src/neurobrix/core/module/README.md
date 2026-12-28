# Domain Modules, Operation Split and Tiling Specifications (Shared, Tensor-Free)

Sub-engines: Operation split specs, Tiling specs and Domain bricks - tensor-free module helpers
shared across both compute branches.

Key files and subdirectories:
- `operation_splitter.py`: `OperationSplitPlan`, the tensor-free operation-split plan contract
  shared by both compute branches.
- `vendor_tiling.py`, `temporal_stream_runner.py`: spatial/temporal vendor tiling specifications
  and temporal stream runner.
- `tokenizer/`, `text/`, `audio/`, `vision/`, `scheduler/`, `autoregressive/`, `cache/`:
  domain-specific pre/post-processing and solver bricks configured by the container.
