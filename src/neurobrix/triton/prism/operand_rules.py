"""What the tensor library does of an operand that does not lie row-major (`core/runtime/operand_layout.LayoutRules`): its
own answers (`nbxtensor.tuning.copied_operands`, `result_strides`), never a list kept here."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from nbxtensor import tuning
from nbxtensor.shape import contiguous_strides, is_contiguous

from neurobrix.core.runtime.op_arguments import op_argument, optional_argument, view_arguments
from neurobrix.core.runtime.operand_layout import Laid, Numbers

#: the functions that run along axes, and where their schema writes them
_AXES = {**{f"aten::{name}": 1 for name in ("softmax", "sum", "mean", "amax", "argmax", "argmin", "all", "any", "prod", "std",
                                           "var", "cumsum", "_softmax", "_safe_softmax")}, "aten::linalg_vector_norm": 2}
#: the products by a matrix: the rows of a small one are read along the axis they sum
_PRODUCTS = frozenset({"aten::mm", "aten::addmm", "aten::matmul", "aten::linear",
                       "custom::mm_epilogue", "custom::addmm_epilogue"})
#: the layout alone is asked
_ANY_WIDTH = "float16"
#: ATen's private spellings of the one softmax
_SPELT = {"aten::_softmax": "aten::softmax", "aten::_safe_softmax": "aten::softmax"}


class LibraryRules:
    def row_major(self, shape: Numbers) -> Laid:
        return Laid(shape, contiguous_strides(shape))

    def result(self, uid: str, op: Mapping[str, Any], operands: Sequence[Laid], shape: Numbers) -> Optional[Laid]:
        asked = view_arguments(uid, op["op_type"], op.get("attributes") or {})
        strides = tuning.result_strides(op["op_type"], tuning.OperandSpec(*operands[0], _ANY_WIDTH), shape, **asked)
        return None if strides is None or is_contiguous(shape, strides) else Laid(shape, strides)

    def copies_a_row_major_one(self, op_type: str) -> bool:
        return op_type in _AXES or op_type in _PRODUCTS

    def copied(self, op: Mapping[str, Any], operands: Sequence[Laid], shape: Numbers) -> Iterable[int]:
        op_type, attrs = op["op_type"], op.get("attributes") or {}
        turned = op_type == "aten::convolution" and bool(op_argument(attrs, "transposed", 6, op=op_type, when_none=False))
        axes = optional_argument(attrs, "dim", _AXES[op_type]) if op_type in _AXES else None
        if axes is not None:
            axes = None if isinstance(axes, bool) else [int(d) for d in (axes if isinstance(axes, (list, tuple)) else (axes,))]
        return tuning.copied_operands(_SPELT.get(op_type, op_type), [tuning.OperandSpec(*one, _ANY_WIDTH) for one in operands],
                                      turned, axes, shape)

    def writes_in_its_copy(self, op_type: str) -> bool:
        return bool(tuning.writes_in_its_copy(op_type))
