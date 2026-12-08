"""
NeuroBrix Kernel System.

Architecture:
- dispatch.py: aten_op → Triton kernel wrapper (--triton mode)
- wrappers.py: PyTorch wrappers for Triton kernels
- ops/: Pure @triton.jit kernels (ZERO import the vendor reference)
- classification.py: Op classification (TRITON vs METADATA)

Usage:
    from nbxtensor.tuning import resolve_op
    kernel = dispatch("aten::relu")  # Returns Triton wrapper or None
"""

from neurobrix.kernels.classification import OpExecution, get_execution_type, ATEN_CLASSIFICATION

__all__ = [
    # Classification
    "OpExecution",
    "get_execution_type",
    "ATEN_CLASSIFICATION",
]

# The NeuroBrix launcher seam is installed HERE, in the package every kernel
# module imports before it can launch anything — not in dispatch.py, which a
# weight load (`bf16_to_fp16_kernel`) or a dtype cast (`copy_kernel`) reaches
# long before the first dispatch. Installed there, those launches went through
# upstream's launcher and its the vendor reference-importing driver probe (whole-zoo probe
# 2026-09-05: Sana, VibeVoice, Voxtral, canary, chatterbox).
from nbxtensor import device as _nbx_device  # noqa: E402

_nbx_device.install_launcher()

import neurobrix.triton._nbxtensor_host as _nbxtensor_host  # noqa: E402

_nbxtensor_host.install()
