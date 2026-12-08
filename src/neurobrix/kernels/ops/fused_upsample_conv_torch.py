"""Fused upsample_nearest2d + convolution and the spatially tiled convolution — the PyTorch branch's versions, and the
dispatchers both engines call, which pick a branch by tensor type (Tensor -> nbxtensor.nn.functional.tiled_upsample_conv2d).

Mode-agnostic: used by the op-level tiling engine (core/module/tiling_engine.py), which wires these as op_uid
interceptors on aten.convolution::N when the preceding aten.upsample_nearest2d::M was tagged for fusion by Prism.
Split from kernels/ops/fused_upsample_conv.py when that file entered nbxtensor (M1, 2026-10-29), unchanged.
"""


# SEP-b scaffold: the names of this file bound to a library live in its branch copies (neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch, neurobrix.triton.kernels.ops.fused_upsample_conv_torch),
# read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__)
