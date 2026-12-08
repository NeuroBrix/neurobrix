"""NeuroBrix Triton Kernels — Pure @triton.jit, One File Per Op.

Each file contains the @triton.jit kernel only (pure Triton compute).
Dispatch and tensor ops live in `nbxtensor`.

NO import torch in this package.
"""
