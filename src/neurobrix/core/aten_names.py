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
    "linalg_norm": "linalg_vector_norm",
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
