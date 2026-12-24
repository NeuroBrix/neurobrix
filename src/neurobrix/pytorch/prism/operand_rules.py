"""What PyTorch does of an operand that does not lie row-major (`core/runtime/operand_layout.LayoutRules`). How a view or a
term-by-term result lies is asked of torch itself, on tensors without memory (`device="meta"`); which kernels copy first
is read in its sources (PyTorch 2.14, aten/src/ATen/native), named beside each rule."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

from neurobrix.core.aten_names import STORAGE_SHARERS
from neurobrix.core.runtime.operand_layout import Laid, Numbers

#: the ops whose result keeps the order its operands fill memory in (TensorIterator's), casts and clones included
#: (`memory_format=preserve`)
_TERM_BY_TERM = frozenset(f"aten::{name}" for name in (
    "abs", "add", "bitwise_not", "ceil", "celu", "clamp", "clamp_max", "clamp_min", "clone", "cos", "div", "elu", "erf", "exp",
    "exp2", "floor", "gelu", "hardsigmoid", "hardswish", "leaky_relu", "log", "log10", "log2", "log_sigmoid", "maximum",
    "minimum", "mish", "mul", "neg", "pow", "reciprocal", "relu", "round", "rsqrt", "selu", "sigmoid", "silu", "sin", "softplus",
    "sqrt", "sub", "tan", "tanh", "threshold", "to", "_to_copy", "trunc"))
#: the kernels that call `contiguous()` first: Convolution.cpp, layer_norm.cpp, group_norm.cpp, SoftMax.cpp
_COPY_FIRST = frozenset({
    "aten::convolution", "aten::conv1d", "aten::conv2d", "aten::conv3d", "aten::conv_transpose1d", "aten::layer_norm",
    "aten::native_layer_norm", "aten::group_norm", "aten::native_group_norm", "custom::rms_norm",
    "aten::softmax", "aten::_softmax", "aten::_safe_softmax",
})
_PRODUCTS = frozenset({"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul", "aten::linear"})


def _laid(shape: Numbers, strides: Numbers):
    import torch
    return torch.empty_strided(shape, strides, device="meta")


@lru_cache(maxsize=None)
def _row_major(shape: Numbers) -> Numbers:
    import torch
    return tuple(torch.empty(shape, device="meta").stride())


@lru_cache(maxsize=None)
def _is_row_major(shape: Numbers, strides: Numbers) -> bool:
    return _laid(shape, strides).is_contiguous()


@lru_cache(maxsize=None)
def _viewed(shape: Numbers, strides: Numbers, to: Numbers) -> Optional[Numbers]:
    try:
        return tuple(_laid(shape, strides).view(to).stride())
    except RuntimeError:                                        # the view PyTorch refuses: a `reshape` there copies
        return None


@lru_cache(maxsize=None)
def _term_by_term(operands: Tuple[Laid, ...]) -> Optional[Numbers]:
    import torch
    one, *others = (_laid(*x) for x in operands)
    return tuple((torch.add(one, others[0]) if others else torch.neg(one)).stride())


class TorchRules:
    def row_major(self, shape: Numbers) -> Laid:
        return Laid(shape, _row_major(shape))

    def result(self, uid: str, op: Mapping[str, Any], operands: Sequence[Laid], shape: Numbers) -> Optional[Laid]:
        op_type = op["op_type"]
        if op_type in ("aten::view", "aten::_unsafe_view"):
            strides = _viewed(*operands[0], shape)
        elif op_type in STORAGE_SHARERS:
            from neurobrix.pytorch.prism.sequence_graph_reserve import view_strides
            strides = view_strides(uid, op, *operands[0], shape)
        else:
            strides = _term_by_term(tuple(operands[:2])) if op_type in _TERM_BY_TERM else None
        return None if strides is None or _is_row_major(shape, tuple(strides)) else Laid(shape, tuple(strides))

    def copies_a_row_major_one(self, op_type: str) -> bool:
        return False                                # its reductions and its softmax walk an inner axis where it lies

    def copied(self, op: Mapping[str, Any], operands: Sequence[Laid], shape: Numbers) -> Iterable[int]:
        apart = [i for i, one in enumerate(operands) if not _is_row_major(*one)]
        if op["op_type"] in _COPY_FIRST:
            return apart
        return [i for i in apart if _a_product_copies(*operands[i])] if op["op_type"] in _PRODUCTS else ()

    def writes_in_its_copy(self, op_type: str) -> bool:
        return False


def _a_product_copies(shape: Numbers, strides: Numbers) -> bool:
    """cuda/Blas.cpp, `prepare_batch_matrix_for_cublas`: a matrix is read where it lies when one of its two axes is walked
    one by one and the other steps over it whole; LinearAlgebra.cpp: the batch axes are first folded in one, by a copy
    where no view does."""
    if len(shape) > 3:
        folded = (-1, *shape[-2:])
        strides = _viewed(shape, strides, folded)
        if strides is None:
            return True
    if len(shape) < 2:
        return False
    rows, columns = shape[-2:]
    over_rows, over_columns = strides[-2:]
    return not ((over_rows == 1 and over_columns >= max(1, rows)) or (over_columns == 1 and over_rows >= max(1, columns)))
