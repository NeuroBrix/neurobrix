"""The PyTorch branch's dtype rules: the ONE module its planner and its compiled / sequential runtime read a dtype's
name, width, promotion, operand rules and op classes from, each computed with torch (R34: no nbxtensor).

- names and widths: `canonical_name`, `from_safetensors`, `itemsize`, `known_dtypes`, `itemsize_table`,
  `storage_dtype` (what a store without 64-bit floats holds). The PyTorch Prism hands this module to
  `pytorch/prism/block_parser` and reads every held width through it; a dtype this table does not carry is refused by
  name (ValueError).
- promotion: `binary_result`, torch's own `promote_types`; a pair torch does not promote is refused by name.
- operand rules: `contraction_accumulator_dtype` / `_bytes`, `attention_operand_alignment`,
  `attention_operand_dtypes`.
- output rules: `built_output_dtype_name`, `built_output_is_complex`, `amp_fp32_output_dtype` (a built output's
  plain name is read here, with no import of the engine package: the drift test holds it equal to the engine's one
  graph-dtype reader, `core/dtype/config.graph_dtype_name`).
- op classes: `op_classes`, the data of `config/autocast_op_classes.yml`.

The Triton branch reads the same rules from its library; tests in tests/unit/dtype hold the two equal over every
dtype, every dtype pair and every op class."""
from __future__ import annotations

import functools
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

import torch


_TORCH_PREFIX = "torch."

#: the safetensors header codes a weight is read from; any other code of the format (the unsigned 16/32/64-bit
#: integers among them) is refused by name, on either branch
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
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_TORCH_DTYPE_NAMES: Dict[str, torch.dtype] = {
    "float64": torch.float64,
    "float32": torch.float32,
    "tfloat32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint64": torch.uint64,
    "uint32": torch.uint32,
    "uint16": torch.uint16,
    "uint8": torch.uint8,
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
    """The canonical name of `dtype`, one name per dtype (an alternate spelling such as "half" is no name, on either
    branch). Unknown: refused by name."""
    name = _spelled(dtype)
    if name not in _TORCH_DTYPE_NAMES:
        raise ValueError(f"ZERO FALLBACK: unknown dtype {dtype!r} (known: {', '.join(sorted(_TORCH_DTYPE_NAMES))})")
    return name


def from_safetensors(code: str) -> str:
    """The canonical name of a safetensors header code ("BF16" -> "bfloat16"), refused by name."""
    torch_dtype = _SAFETENSORS_TORCH_DTYPES.get(code)
    if torch_dtype is None:
        raise ValueError(f"ZERO FALLBACK: safetensors dtype code {code!r} is not known "
                         f"(known: {', '.join(sorted(_SAFETENSORS_TORCH_DTYPES))})")
    return _torch_name(torch_dtype)


def parse_dtype(dtype: Any) -> str:
    """Parse a dtype name, torch dtype, enum member, or safetensors code into its canonical name."""
    if isinstance(dtype, str) and dtype in _SAFETENSORS_TORCH_DTYPES:
        return from_safetensors(dtype)
    return canonical_name(dtype)


def itemsize(dtype: Any) -> int:
    """Bytes per element of `dtype`, read from torch; refused by name when the table does not carry it."""
    return _TORCH_DTYPE_NAMES[canonical_name(dtype)].itemsize


def known_dtypes() -> Tuple[str, ...]:
    """Every dtype the table carries, sorted."""
    return tuple(sorted(_TORCH_DTYPE_NAMES))


def itemsize_table() -> Dict[str, int]:
    """{canonical name: bytes per element} over every dtype the table carries."""
    return {name: itemsize(name) for name in known_dtypes()}


#: what a store with no 64-bit float holds in their place (the vendor's own narrowing on such a device)
_WITHOUT_FP64: Dict[torch.dtype, torch.dtype] = {torch.float64: torch.float32, torch.complex128: torch.complex64}


def storage_dtype(dtype: Any, stores_fp64: bool) -> str:
    """The dtype (a name) a tensor of `dtype` is STORED in by a store that does (`stores_fp64`) or does not hold
    64-bit floats: float64 -> float32 and complex128 -> complex64 without, unchanged with."""
    name = canonical_name(dtype)
    narrowed = _WITHOUT_FP64.get(_TORCH_DTYPE_NAMES[name])
    return name if stores_fp64 or narrowed is None else _torch_name(narrowed)


def _promotable(dtype: Any) -> torch.dtype:
    name = canonical_name(dtype)
    torch_dtype = _TORCH_DTYPE_NAMES[name]
    if name != _torch_name(torch_dtype):       # a compute format stored in another dtype's word: no torch dtype
        raise ValueError(f"ZERO FALLBACK: {name!r} is no dtype torch promotes")
    return torch_dtype


def binary_result(a: Any, b: Any) -> str:
    """The dtype (a name) an element-wise op of two tensors of dtypes `a` and `b` computes and writes in: torch's own
    type promotion (`torch.promote_types`). A pair torch does not promote is refused by name."""
    left, right = _promotable(a), _promotable(b)
    try:
        return _torch_name(torch.promote_types(left, right))
    except RuntimeError as exc:
        raise ValueError(f"ZERO FALLBACK: torch promotes no result for ({_torch_name(left)}, "
                         f"{_torch_name(right)}): {exc}") from None


_CONTRACTION_DTYPES: FrozenSet[torch.dtype] = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})


def contraction_accumulator_dtype(dtype: str) -> str:
    """The dtype (a name) the partial results of a contraction split over the axis it reduces are summed in, when a
    stretch runs in slices of that axis (`pytorch/strategies/chunked_piece`): the split contraction is the SAME
    contraction, so its partials are summed in the accumulator its kernel keeps — float32 for a half dtype, the dtype
    itself for float32 and float64 (torch's promotion of the dtype with float32). Any other dtype is refused by name."""
    torch_dtype = _TORCH_DTYPE_NAMES.get(dtype)
    if torch_dtype not in _CONTRACTION_DTYPES or dtype != _torch_name(torch_dtype):
        raise ValueError(f"contraction_accumulator_dtype: {dtype!r} is not a floating dtype a "
                         f"contraction's partials are summed in")
    return _torch_name(torch.promote_types(torch_dtype, torch.float32))


def contraction_accumulator_bytes(store_bytes: int) -> int:
    """`contraction_accumulator_dtype` read on a WIDTH (bytes per element), for Prism, which prices a plan in widths:
    a store narrower than float32 accumulates in float32's bytes, float32's and float64's widths are their own
    accumulator. A width no such floating dtype has is refused by name."""
    if store_bytes not in {d.itemsize for d in _CONTRACTION_DTYPES}:
        raise ValueError(f"contraction_accumulator_bytes: a {store_bytes}-byte store is no floating "
                         f"dtype a contraction's partials are summed in")
    return max(store_bytes, torch.float32.itemsize)


#: The ways a hardware profile may align attention operands that disagree in dtype
#: (`precision.attention_operands`): every operand takes the narrowest of the three, or the widest.
ATTENTION_OPERAND_ALIGNMENTS = ("narrowest", "widest")


def attention_operand_alignment(vendor_profile: Mapping[str, Any]) -> str:
    """The alignment a vendor profile (the card's vendor file, read) declares for attention operands that disagree
    in dtype (`precision.attention_operands`, one of ATTENTION_OPERAND_ALIGNMENTS). A profile that declares none, or
    another word, is refused by name: the choice is never guessed."""
    said = (vendor_profile.get("precision") or {}).get("attention_operands")
    if said not in ATTENTION_OPERAND_ALIGNMENTS:
        raise ValueError(f"hardware profile {vendor_profile.get('architecture')!r}: "
                         f"precision.attention_operands is {said!r}, not one of "
                         f"{ATTENTION_OPERAND_ALIGNMENTS}")
    return said


def attention_operand_dtypes(q: str, k: str, v: str, alignment: str, q_round: Optional[str] = None) -> tuple:
    """The (q, k, v, q_round) dtypes (names) an attention computes with: three that already match (Q judged at its
    KV-cache rounding `q_round` when the cache asks for one) are returned unchanged; three that disagree all take the
    narrowest or the widest of them, as the profile's `alignment` declares (`attention_operand_alignment`), the first
    in (q, k, v) order on a tie, and q_round is dropped. A non-floating operand is refused by name."""
    judged = q_round if q_round is not None else q
    for name in (judged, k, v):
        torch_dtype = _TORCH_DTYPE_NAMES.get(name)
        if torch_dtype not in _CONTRACTION_DTYPES or name != _torch_name(torch_dtype):
            raise ValueError(f"attention_operand_dtypes: {name!r} is not a floating dtype an "
                             f"attention computes in")
    if judged == k == v:
        return q, k, v, q_round
    if alignment not in ATTENTION_OPERAND_ALIGNMENTS:
        raise ValueError(f"attention_operand_dtypes: alignment {alignment!r} is not one of "
                         f"{ATTENTION_OPERAND_ALIGNMENTS}")
    pick = min if alignment == "narrowest" else max
    chosen = pick((judged, k, v), key=itemsize)
    return chosen, chosen, chosen, None


def built_output_dtype_name(record: Optional[Dict[str, Any]]) -> Optional[str]:
    """The plain name of the op's first built output dtype (`output_dtypes[0]` at the record's TOP level), or None
    when the record states none."""
    if not isinstance(record, dict):
        return None
    built = record.get("output_dtypes") or ()
    return _spelled(built[0]) if built else None


#: the complex dtypes a built graph names (torch's complex32 / 64 / 128 and their alternate spellings)
COMPLEX_DTYPE_NAMES: FrozenSet[str] = frozenset({"complex32", "complex64", "complex128", "chalf", "cfloat", "cdouble"})


def built_output_is_complex(record: Optional[Dict[str, Any]]) -> bool:
    """True when the op's built record types an output complex. The built OUTPUT dtype is the only signal: an op's
    name cannot answer, nor can its inputs. Only `output_dtypes` at the record's TOP level is read."""
    if not isinstance(record, dict):
        return False
    return any(str(d).rsplit(".", 1)[-1] in COMPLEX_DTYPE_NAMES for d in (record.get("output_dtypes") or ()))


_GRAPH_FLOAT_NAMES: FrozenSet[str] = frozenset({"float16", "bfloat16", "float32", "float64"})
_HALF_GRAPH_NAMES: FrozenSet[str] = frozenset({"float16", "bfloat16"})


def amp_fp32_output_dtype(compute_dtype: str, graph_dtype: Optional[str], safe: bool,
                          narrowed: bool, built: Optional[str] = None) -> str:
    """The OUTPUT dtype (a name) of an op computed in float32 inside under the half compute dtype `compute_dtype`.

    * bfloat16 on a bfloat16 graph (`graph_dtype`, the dtype the model was built in): bfloat16, except an op `built`
      in float32 (the model's own float32 island), which keeps float32 unless `narrowed`.
    * bfloat16 on a graph of another floating dtype: float32, the dtype the model's forward returned. A graph dtype
      that is no floating dtype is refused by name.
    * float16 on a half graph: float16 only under the precision contract — `safe` or `narrowed`; float32 otherwise.
      An op `built` in float32 inside a half graph is the model's own float32 island: only `narrowed` brings it to
      float16, never `safe`.
    * float16 on a WIDER graph (a float32 model computed in float16): float32 unless `narrowed` — `safe` is a RANGE
      fact, it says nothing of the precision a float32 model needs."""
    if compute_dtype == "bfloat16":
        if graph_dtype not in _GRAPH_FLOAT_NAMES:
            raise ValueError(
                f"amp_fp32_output_dtype: under bfloat16 compute the output follows the graph dtype, and "
                f"{graph_dtype!r} is none of {sorted(_GRAPH_FLOAT_NAMES)} — the container's graph must state it")
        if graph_dtype != "bfloat16":
            return "float32"
        return "bfloat16" if (built != "float32" or narrowed) else "float32"
    if compute_dtype == "float16":
        if built == "float32" and graph_dtype in _HALF_GRAPH_NAMES:
            return "float16" if narrowed else "float32"
        if graph_dtype in _GRAPH_FLOAT_NAMES and graph_dtype not in _HALF_GRAPH_NAMES:
            return "float16" if narrowed else "float32"
        return "float16" if (safe or narrowed) else "float32"
    raise ValueError(f"amp_fp32_output_dtype: compute dtype {compute_dtype!r} is not a half dtype — the cast-back "
                     f"rule exists for bfloat16 and float16 only")


_OP_CLASSES_FILE = Path(__file__).resolve().parents[1] / "config" / "autocast_op_classes.yml"
OP_CLASSES = ("float32", "lower", "promote", "float32_half_io", "scalar_fill", "creation_fill")


@functools.lru_cache(maxsize=1)
def _op_classes_from_file() -> Tuple[Tuple[str, FrozenSet[str]], ...]:
    import yaml
    data = (yaml.safe_load(_OP_CLASSES_FILE.read_text(encoding="utf-8")) or {}).get("classes") or {}
    unknown, missing = sorted(set(data) - set(OP_CLASSES)), sorted(set(OP_CLASSES) - set(data))
    if unknown or missing:
        raise ValueError(f"{_OP_CLASSES_FILE}: classes {unknown} unknown, {missing} missing "
                         f"(known: {', '.join(OP_CLASSES)})")
    return tuple((name, frozenset(str(op) for op in data[name])) for name in OP_CLASSES)


def op_classes() -> Dict[str, FrozenSet[str]]:
    """The op classes the PyTorch branch's DtypeEngine computes with (`config/autocast_op_classes.yml`):
    {class: frozenset of ATen base op names}."""
    return dict(_op_classes_from_file())
