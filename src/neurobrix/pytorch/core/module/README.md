# Tiling Engine and Module Steppers (PyTorch Branch)

Sub-engine #4 (Tiling engine) and #7 (Schedulers, PyTorch branch):
- `tiling_engine.py`: `TilingEngine` (overlapping spatial/video tile stitching for fixed-size
  graphs) and `OpLevelTilingEngine` (band-slicing a single large op on Prism order).
- `vendor_tiling.py`: PyTorch vendor-declared tiling execution.
- `scheduler/`: PyTorch tensor steppers for diffusion schedulers.
- `autoregressive/`: PyTorch autoregressive token/VQ generation helpers.
