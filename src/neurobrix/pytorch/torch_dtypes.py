"""The PyTorch branch's dtype reader: a weight's stored dtype named and given its width by torch (R34: no nbxtensor).

The PyTorch Prism hands it to `pytorch/prism/block_parser` (its `canonical_name`, `from_safetensors` and `itemsize`,
bound below to this module's torch readers) and reads held widths through it; the Triton Prism hands in nbxtensor's
reader. Both give a dtype the same canonical name (`key_dtypes` is read by `zero3_window.held_blocks`) and the same
width; a dtype this table does not carry is refused by name (ValueError)."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Mapping

import torch

_TORCH_PREFIX = "torch."

_SAFETENSORS_TORCH_DTYPES: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_TORCH_DTYPE_NAMES: Dict[str, torch.dtype] = {
    "float64": torch.float64,
    "double": torch.float64,
    "float32": torch.float32,
    "float": torch.float32,
    "tfloat32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "half": torch.float16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint64": torch.uint64,
    "uint32": torch.uint32,
    "uint16": torch.uint16,
    "uint8": torch.uint8,
    "byte": torch.uint8,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}


def _torch_name(dtype: torch.dtype) -> str:
    return str(dtype)[len(_TORCH_PREFIX):]


def _spelled(dtype: Any) -> str:
    """`dtype` as written: a name, a torch spelling ("torch.float16"), a torch dtype or a dtype enum member's NAME."""
    if isinstance(dtype, torch.dtype):
        return _torch_name(dtype)
    if isinstance(dtype, Enum):
        return dtype.name[:-1] if dtype.name.endswith("_") else dtype.name   # `bool_`: Python's keyword escape
    if isinstance(dtype, str):
        return dtype[len(_TORCH_PREFIX):] if dtype.startswith(_TORCH_PREFIX) else dtype
    raise ValueError(f"ZERO FALLBACK: {dtype!r} ({type(dtype).__name__}) is not a dtype name, a torch dtype or a "
                     f"dtype enum member")


def canonical_name(dtype: Any) -> str:
    """The canonical name of `dtype`: torch's own alternate spellings ("half", "long") read as the dtype's name
    ("float16", "int64"); any other name the table carries stands as written. Unknown: refused by name."""
    name = _spelled(dtype)
    torch_dtype = _TORCH_DTYPE_NAMES.get(name)
    if torch_dtype is None:
        raise ValueError(f"ZERO FALLBACK: unknown dtype {dtype!r} (known: {', '.join(sorted(_TORCH_DTYPE_NAMES))})")
    return _torch_name(torch_dtype) if getattr(torch, name, None) is torch_dtype else name


def from_safetensors(code: str) -> str:
    """The canonical name of a safetensors header code ("BF16" -> "bfloat16"), refused by name."""
    torch_dtype = _SAFETENSORS_TORCH_DTYPES.get(code)
    if torch_dtype is None:
        raise ValueError(f"ZERO FALLBACK: safetensors dtype code {code!r} is not known "
                         f"(known: {', '.join(sorted(_SAFETENSORS_TORCH_DTYPES))})")
    return _torch_name(torch_dtype)


def itemsize(dtype: Any) -> int:
    """Bytes per element of `dtype`, read from torch; refused by name when the table does not carry it."""
    return _TORCH_DTYPE_NAMES[canonical_name(dtype)].itemsize



ATTENTION_OPERAND_ALIGNMENTS = ("narrowest", "widest")


def attention_operand_alignment(vendor_profile: Mapping[str, Any]) -> str:
    """The alignment the hardware profile declares for attention operands that disagree in dtype
    (`precision.attention_operands`, one of ATTENTION_OPERAND_ALIGNMENTS). A profile that declares
    none, or another word, is refused by name."""
    said = (vendor_profile.get("precision") or {}).get("attention_operands")
    if said not in ATTENTION_OPERAND_ALIGNMENTS:
        raise ValueError(
            f"hardware profile {vendor_profile.get('architecture')!r}: "
            f"precision.attention_operands is {said!r}, not one of {ATTENTION_OPERAND_ALIGNMENTS}"
        )
    return said
