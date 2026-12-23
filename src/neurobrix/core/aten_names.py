"""The op names a built graph carries, as both branches read them: ATen's alias spellings brought to their canonical
name, and the ops no compute kernel runs (shape, view, creation, copy, the ops a special handler takes).

Engine-neutral data and two pure readers: no torch, no tensor library. The precision calibration (`core/dtype/
calibration.pinnable`) and the Triton branch's op classification (`kernels/classification`) both read them here.
"""
from __future__ import annotations

from typing import Dict, FrozenSet

METADATA_OPS: FrozenSet[str] = frozenset({
    # View/reshape (pointer math)
    "view", "_unsafe_view", "reshape", "flatten", "squeeze", "unsqueeze",
    "permute", "transpose", "t", "contiguous", "expand", "expand_as",
    "repeat", "narrow", "slice", "select", "split", "chunk", "unbind",
    # the functional form of an in-place write into a slice / select view (a copy of the base, written)
    "slice_scatter", "select_scatter",

    # Concatenation (memory copy)
    "cat", "stack",

    # Tensor creation
    "zeros", "ones", "empty", "full", "scalar_tensor",
    "zeros_like", "ones_like", "empty_like", "full_like",
    "arange", "linspace",

    # Type conversion
    "to", "_to_copy", "type_as", "float", "half", "bfloat16", "int", "long",

    # Clone/copy/alias
    "clone", "copy", "detach", "alias", "lift_fresh",

    # Shape queries
    "size", "dim", "numel", "stride", "is_contiguous",

    # Attention (handled by special handler in compiled_ops.py)
    "_scaled_dot_product_attention", "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_flash_attention", "_scaled_dot_product_flash_attention_for_cpu",
    "multi_head_attention_forward",

    # Padding (handled by special handler or PyTorch)
    "pad", "constant_pad_nd",
    "reflection_pad1d", "reflection_pad2d",
    "replication_pad1d", "replication_pad2d",
})


# ATen ALIAS names → canonical op names. torch exposes numpy-style
# aliases (aten::multiply == aten::mul); vendor code calling the alias
# records it verbatim in the graph (first hit: the HiFT SineGen
# harmonics `torch.multiply`, MiniCPM-o voice). ONE canonical map -
# consumed by classification, kernel dispatch AND the triton AMP
# wrap sites, so an alias behaves exactly like its canonical op.
ATEN_ALIASES: Dict[str, str] = {
    "multiply": "mul", "divide": "div", "subtract": "sub",
    "true_divide": "div", "absolute": "abs",
    "greater": "gt", "greater_equal": "ge",
    "less": "lt", "less_equal": "le", "not_equal": "ne",
}


def canonical_aten(bare_name: str) -> str:
    """Map an ATen alias to its canonical bare op name (identity otherwise)."""
    return ATEN_ALIASES.get(bare_name, bare_name)


def is_metadata_op(op_name: str) -> bool:
    """True when `op_name` (a bare ATen name or its `aten::` spelling, an alias read as its canonical op) is an op no
    compute kernel runs."""
    bare = op_name[len("aten::"):] if op_name.startswith("aten::") else op_name
    return canonical_aten(bare) in METADATA_OPS

#: ATen ops whose output is a VIEW of their first input (https://docs.pytorch.org/docs/2.14/tensor_view.html), in both
#: engines for the contiguous tensors a graph hands them: the op allocates nothing WHILE it runs, and its input's
#: storage lives as long as its output does (`core/runtime/liveness.ViewStorage`). ONE list for every walk of a graph's
#: activations, on both branches. Not `reshape` or `contiguous` (they copy a strided input), and not `expand`
#: (allocation-free for its whole life, `ZERO_ALLOC_OP_TYPES`).
VIEW_OP_TYPES = frozenset({
    "aten::view", "aten::_unsafe_view", "aten::t", "aten::transpose", "aten::permute",
    "aten::unsqueeze", "aten::squeeze", "aten::slice", "aten::select", "aten::narrow",
    "aten::as_strided", "aten::alias", "aten::split", "aten::split_with_sizes", "aten::chunk",
    "aten::unbind",
})
#: Ops whose output is a STRIDE-0 broadcast view at runtime: they allocate nothing for their whole life.
ZERO_ALLOC_OP_TYPES = ("aten::expand", "aten::broadcast_to")
#: The ops of the tensor library that read a stretched operand (`ZERO_ALLOC_OP_TYPES`) where it lies: term by term with
#: strides, or block by block (an attention's mask); the last line's make their own dense result from it, counted as
#: theirs. Any other kernel copies it whole first (measured on Metal, 2026-12-23: neg, gelu, softmax, matmul, cat, sum).
READ_STRETCHED_IN_PLACE = frozenset({
    "aten::add", "aten::sub", "aten::mul", "aten::div", "aten::scaled_dot_product_attention",
    "aten::_scaled_dot_product_efficient_attention", "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_attention_math", "aten::_scaled_dot_product_cudnn_attention",
    "aten::clone", "aten::contiguous", "aten::reshape",
})
#: The ops PyTorch runs on a dense copy of an operand that does not lie in one run, cut across the rows or stretched: its
#: kernels call `contiguous()` first (PyTorch 2.14, aten/src/ATen/native: Convolution.cpp, layer_norm.cpp, group_norm.cpp,
#: SoftMax.cpp). Every other one reads it with its strides.
TORCH_COPIES_APART = frozenset({
    "aten::convolution", "aten::conv1d", "aten::conv2d", "aten::conv3d", "aten::conv_transpose1d", "aten::layer_norm",
    "aten::native_layer_norm", "aten::group_norm", "aten::native_group_norm", "custom::rms_norm",
    "aten::softmax", "aten::_softmax", "aten::_safe_softmax",
})
#: The products take the stride of a cut operand, and copy a stretched one (cuda/Blas.cpp, prepare_batch_matrix_for_cublas).
TORCH_COPIES_STRETCHED = TORCH_COPIES_APART | {"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul", "aten::linear"}
#: the ops whose output reads its first input's storage, which lives as long as it does
STORAGE_SHARERS = VIEW_OP_TYPES | frozenset(ZERO_ALLOC_OP_TYPES)
