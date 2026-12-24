# Tiling Engine and Module Steppers (PyTorch Branch)

Sub-engines: Tiling engine and Schedulers, PyTorch branch -
- `tiling_engine.py`: `TilingEngine` (overlapping spatial/video tile stitching for fixed-size
  graphs) and `OpLevelTilingEngine` (band-slicing a single large op on Prism order).
- `vendor_tiling.py`: PyTorch vendor-declared tiling execution.
- `scheduler/`: PyTorch tensor steppers for diffusion schedulers.
- `autoregressive/`: PyTorch autoregressive token/VQ generation helpers.
