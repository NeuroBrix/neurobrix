# Tiling Engine, Operation Splitter and Module Steppers (PyTorch Branch)

Sub-engines: Tiling engine, Operation splitter and Schedulers, PyTorch branch -
- `tiling_engine.py`: `TilingEngine` (overlapping spatial/video tile stitching for fixed-size
  graphs).
- `operation_splitter.py`: `OperationSplitter` (band-slicing and chunking a single large op on
  Prism order, `OperationSplitPlan`).
- `vendor_tiling.py`: PyTorch vendor-declared tiling execution.
- `scheduler/`: PyTorch tensor steppers for diffusion schedulers.
- `autoregressive/`: PyTorch autoregressive token/VQ generation helpers.
