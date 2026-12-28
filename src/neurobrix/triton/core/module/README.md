# Tiling Engine and Operation Splitter (Triton Branch)

Sub-engines: Tiling engine and Operation splitter, Triton zero-Torch mirror of `pytorch/core/module/` -
- `tiling_engine.py`: `TilingEngine` operating on `nbxtensor` buffers.
- `operation_splitter.py`: `OperationSplitter` operating on `nbxtensor` buffers.
- `vendor_tiling.py`: Triton vendor-declared tiling execution.
