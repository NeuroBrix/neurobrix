"""Where a component's graph constants are stored, and the one read of them.

A graph constant (a rotary table, a window, a frequency grid) reaches the loader in one of three forms:

- `constant_key` (a constant over 64 bytes): an entry of ONE safetensors file beside the graph,
  `components/<component>/constants.safetensors`; identical constants share one key (the container writes each content
  once). The keys a load needs are read in ONE positioned read (`StoredConstants`), made only when a constant is
  actually decoded: a streamed piece decodes at its first load and places from its kept host form after
  (`host_held.decoded_constant`), reading nothing again. The read is the branch's own, handed in by its loader: the
  library's `nbxtensor.io.read_stored_constants` on the Triton branch, `pytorch/core/io/constants_file` on the PyTorch
  one.
  A complex constant (safetensors has no complex dtype) is stored as its real view, float32/float64 `[..., 2]`,
  its record marked `constant_encoding: "view_as_real"` and keeping its complex dtype and shape: those bytes ARE the
  complex tensor's (real and imaginary parts interleaved), so it is read back at the record's dtype and shape
  (`as_recorded`, what `view_as_complex` gives), no copy.
- `constant_inline` (64 bytes or less): its raw little-endian bytes, base64, in the graph record itself, read at the
  record's dtype and shape (`inline_constant`): no file opened, nothing unpickled.
- `constant_data` (a container written before both): the base64 archive `torch.save` writes, decoded as before.

Every consumer asks one predicate (`carries_constant`); the keyed and the inline forms give the same bytes, dtype and
shape (`StoredConstant`) each branch decodes. No library of either branch is imported here (the separation rule).
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, NamedTuple, Optional, Tuple

CONSTANTS_FILE = "constants.safetensors"

__all__ = ["CONSTANTS_FILE", "StoredConstant", "StoredConstants", "as_recorded", "carries_constant", "constants_file",
           "embedded_constant",
           "inline_constant", "place_constants", "spec_constant", "spec_float32_array"]

#: the real dtype a complex constant's real view is stored in (`constant_encoding: "view_as_real"`)
_REAL_VIEW = {"complex64": "float32", "complex128": "float64"}


class StoredConstant(NamedTuple):
    """One constant's stored form: its `raw` bytes (row-major, little-endian), the `dtype` they are (`float32`,
    `bfloat16`, ...) and its `shape`."""
    raw: memoryview
    dtype: str
    shape: Tuple[int, ...]


def carries_constant(record: Optional[Dict[str, Any]]) -> bool:
    """Whether a tensor record carries its constant's bytes: a key into the component's constants file, its raw
    bytes inline, or an embedded archive (an older container's)."""
    return bool(record and (record.get("constant_key") or record.get("constant_inline") is not None
                            or record.get("constant_data")))


def embedded_constant(record: Optional[Dict[str, Any]]) -> bool:
    """Whether a tensor record is a constant the container embeds, bound by the engines' constant rule and not by
    their weight loader; a computable one is computed."""
    return bool(record and record.get("constant") and carries_constant(record) and not record.get("is_computable"))


def shared_placement(record: Dict[str, Any]) -> Optional[Tuple[str, Any, Any, str]]:
    """What one placed tensor serves: a keyed constant's key and declared form (encoding, dtype, shape), every name of
    the same form sharing one tensor (`place_constants`, and the pricing that counts it once); None for an inline or
    embedded constant, placed per name."""
    key = record.get("constant_key")
    return None if key is None else (key, record.get("constant_encoding"), record.get("dtype"),
                                     json.dumps(record.get("shape")))


def refuse_unplaceable(tid: str, record: Dict[str, Any]) -> None:
    """A constant record the load cannot place, refused by name: one carrying none of its bytes' three forms, or a
    keyed or inline one with no `weight_name` to be placed under (left out of the placement, a resolver would
    allocate it uninitialised)."""
    if not carries_constant(record):
        raise RuntimeError(f"ZERO FALLBACK: Constant tensor '{tid}' has no constant_key, constant_inline or "
                           f"constant_data.\nweight_name: {record.get('weight_name')}\nGraph may be corrupted or was "
                           f"built with an old format.")
    if record.get("constant_data"):
        raise RuntimeError(
            "ZERO FALLBACK: legacy base64 pickle constant_data is retired in v0.2 containers; "
            "rebuild the container, whose constants are in constants.safetensors"
        )
    if not record.get("weight_name"):
        raise RuntimeError(f"ZERO FALLBACK: stored constant '{tid}' has no weight_name, the name it is placed under: "
                           f"the container is malformed (rebuild it)")


def computation_specs(graph: Dict[str, Any]) -> Dict[str, Any]:
    """{weight name: computation spec} of the graph's computable buffers, recomputed at the load instead of placed; a
    constant the load cannot place is refused by name (`refuse_unplaceable`). Reads the records alone, no byte."""
    specs = {}
    for tid, record in graph.get("tensors", {}).items():
        if record.get("is_computable"):
            if record.get("weight_name") and record.get("computation_spec"):
                specs[record["weight_name"]] = record["computation_spec"]
        elif record.get("constant"):
            refuse_unplaceable(tid, record)
    return specs


def held_constants(tensors: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """The records of the constants a load HOLDS, each once: a record carrying its bytes (`carries_constant`), not a
    computable buffer (recomputed at resolution), and of the names sharing one placed tensor (`shared_placement`) the
    first only - what Prism prices (`prism/solver._graph_constant_bytes`, both branches)."""
    seen = set()
    for record in tensors.values():
        if not isinstance(record, dict) or record.get("is_computable") or not record.get("constant") \
                or not carries_constant(record):
            continue
        same = shared_placement(record)
        if same is None or same not in seen:
            seen.add(same)
            yield record


def inline_constant(record: Dict[str, Any], itemsize: Callable[[str], int]) -> StoredConstant:
    """A `constant_inline` record's bytes (base64 of the raw little-endian elements) at its own dtype and shape, the
    width of an element given by the branch's dtype table (`itemsize`); a byte count that is not the shape's, or a
    shape that is not concrete, is refused by name."""
    dtype = str(record.get("dtype", "")).replace("torch.", "")
    shape = tuple(record.get("shape") or ())
    if not all(isinstance(d, int) and d >= 0 for d in shape):
        raise ValueError(f"ZERO FALLBACK: inline constant {record.get('weight_name')!r} has no concrete shape {shape}")
    raw = base64.b64decode(record["constant_inline"])
    n = 1
    for d in shape:
        n *= d
    if len(raw) != n * itemsize(dtype):
        raise ValueError(f"ZERO FALLBACK: inline constant {record.get('weight_name')!r} holds {len(raw)} bytes, its "
                         f"{dtype} shape {shape} takes {n * itemsize(dtype)}")
    return StoredConstant(memoryview(bytearray(raw)), dtype, shape)


def as_recorded(stored: StoredConstant, record: Dict[str, Any]) -> StoredConstant:
    """A keyed constant as its record declares it: unchanged with no `constant_encoding`; with `view_as_real`, the
    stored real view (`float32`/`float64`, the record's shape plus a trailing 2) read as the record's complex dtype and
    shape, the same bytes. Any other encoding, or a stored dtype or shape that is not the record's real view, is
    refused by name."""
    encoding = record.get("constant_encoding")
    if encoding is None:
        return stored
    dtype = str(record.get("dtype", "")).replace("torch.", "")
    shape = tuple(record.get("shape") or ())
    if encoding != "view_as_real":
        raise ValueError(f"ZERO FALLBACK: constant {record.get('weight_name')!r} has constant_encoding {encoding!r}; "
                         f"the engine reads 'view_as_real'")
    if _REAL_VIEW.get(dtype) != stored.dtype or tuple(stored.shape) != shape + (2,):
        raise ValueError(f"ZERO FALLBACK: constant {record.get('weight_name')!r} is declared {dtype} {list(shape)} "
                         f"view_as_real but stored {stored.dtype} {list(stored.shape)} (its real view is "
                         f"{_REAL_VIEW.get(dtype)} {list(shape) + [2]})")
    return StoredConstant(stored.raw, dtype, shape)


def constants_file(executor: Any) -> Path:
    """The constants file of `executor`'s component: under its extracted container (`_cache_path`, as the factory and
    the streaming strategies set it before the graph loads), else beside the graph file it was loaded from."""
    component = getattr(executor, "_component_name", None)
    cache_path = getattr(executor, "_cache_path", None)
    if cache_path and component and component != "unknown":
        return Path(cache_path) / "components" / component / CONSTANTS_FILE
    graph_dir = getattr(executor, "_graph_dir", None)
    if graph_dir:
        return Path(graph_dir) / CONSTANTS_FILE
    raise RuntimeError(f"ZERO FALLBACK: graph of component {component!r} names constants by constant_key, but the "
                       f"executor knows neither its container (_cache_path) nor its graph's folder")


class StoredConstants:
    """The keyed constants one load decodes: `get(key, read)` reads every key of `records` in one positioned read of
    the branch's reader (`read(path, keys)`) the first time any is asked, and answers from that read after. A missing
    file is refused by name with the remedy (the container re-imported); a key the file lacks, by the reader."""

    def __init__(self, executor: Any, records: Iterable[Dict[str, Any]]):
        self._executor = executor
        self._keys = sorted({r["constant_key"] for r in records if r.get("constant_key")})
        self._read: Optional[Dict[str, Any]] = None

    def __bool__(self) -> bool:
        return bool(self._keys)

    def get(self, key: str, reader: Callable[[Path, Iterable[str]], Dict[str, Any]]):
        read = self._read
        if read is None:
            path = constants_file(self._executor)
            if not path.is_file():
                raise FileNotFoundError(
                    f"ZERO FALLBACK: the graph of component {getattr(self._executor, '_component_name', None)!r} names "
                    f"{len(self._keys)} constant(s) by constant_key, but {path} is absent. Re-import the container: "
                    f"neurobrix remove <model> && neurobrix import <org>/<model>")
            read = self._read = reader(path, self._keys)
        return read[key]


def place_constants(executor: Any, weights: Dict[str, Any], records: Dict[str, Dict[str, Any]], side: Any) -> None:
    """Place every constant of `records` ({weight name: tensor record}, `host_held.decoded_constants_of`) into
    `executor`'s `weights` through its branch module `side` (its loaders `load_stored_constant`, handed a fetch it
    calls with its own reader and dtype table, and `load_embedded_constant`): a keyed constant from the component's
    constants file, read once for every key of the load and placed once per key and declared form, its tensor shared
    by every name carrying both (the container gives identical STORED bytes one key, so a complex constant kept as its
    real view and a real `[..., 2]` one of the same bytes share a key but not a tensor; a constant is never written);
    an inline one from its record; an embedded one as before."""
    stored = StoredConstants(executor, records.values())
    placed: Dict[Tuple[str, Any, Any, str], str] = {}
    for name, record in records.items():
        key = record.get("constant_key")
        same = shared_placement(record)
        if key is None and record.get("constant_inline") is not None:
            side.load_stored_constant(executor, lambda read, width, r=record: inline_constant(r, width), name)
        elif key is None:
            raise RuntimeError(
                "ZERO FALLBACK: legacy base64 pickle constant_data is retired in v0.2 containers; "
                "rebuild the container, whose constants are in constants.safetensors"
            )
        elif same in placed:
            weights[name] = weights[placed[same]]
        else:   # read only if decoded
            side.load_stored_constant(executor, lambda read, width, k=key, r=record: as_recorded(stored.get(k, read), r),
                                      name)
            placed[same] = name


def spec_constant(
    spec: Dict[str, Any],
    weight_name: str,
    stored: StoredConstants,
    read: Callable[[Path, Iterable[str]], Dict[str, Any]],
    itemsize: Callable[[str], int],
    *,
    fallback_shape: Optional[Tuple[int, ...]] = None,
) -> Optional[StoredConstant]:
    """Resolve a computable buffer spec's built tensor bytes in strict priority order:
    1. `constant_key` from the component's `constants.safetensors` (batched via `stored`, ZERO FALLBACK),
    2. `constant_inline` raw little-endian base64 bytes (`inline_constant`).
    Returns None when the spec carries neither form; refuses legacy `traced_data` or missing `dtype`."""
    from neurobrix.core.config.container_contract import ContractRefusal
    declared = spec.get("shape")
    shape_hint = tuple(declared) if declared is not None else fallback_shape
    if "constant_key" in spec:
        key = spec.get("constant_key")
        if not isinstance(key, str) or not key:
            raise ContractRefusal(
                f"ZERO FALLBACK: computation_spec for {weight_name!r} has invalid constant_key {key!r}"
            )
        dtype = spec.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise ContractRefusal(
                f"ZERO FALLBACK: computation_spec for {weight_name!r} is missing required 'dtype'; "
                f"this container is from an older format - re-download it with neurobrix remove && neurobrix import."
            )
        rec = {
            **spec,
            "weight_name": weight_name,
            "dtype": dtype,
            "shape": list(shape_hint) if shape_hint is not None else spec.get("shape"),
        }
        c = as_recorded(stored.get(key, read), rec)
        if declared is not None and tuple(c.shape) != tuple(declared):
            raise ValueError(
                f"ZERO FALLBACK: stored constant {key!r} for {weight_name!r} has shape {list(c.shape)}, "
                f"expected {list(declared)}"
            )
        return c
    if spec.get("constant_inline") is not None:
        dtype = spec.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise ContractRefusal(
                f"ZERO FALLBACK: constant_inline spec for {weight_name!r} is missing required 'dtype'; "
                f"this container is from an older format - re-download it with neurobrix remove && neurobrix import."
            )
        rec = {
            "weight_name": weight_name,
            "constant_inline": spec["constant_inline"],
            "dtype": dtype,
            "shape": list(shape_hint) if shape_hint is not None else None,
        }
        return inline_constant(rec, itemsize)
    if spec.get("traced_data") is not None:
        raise ContractRefusal(
            f"ZERO FALLBACK: computation_spec for {weight_name!r} uses legacy 'traced_data' from an older "
            f"container format - re-download the container with neurobrix remove && neurobrix import."
        )
    return None


def spec_float32_array(
    side: Any,
    spec: Optional[Dict[str, Any]],
    weight_name: str,
    stored: Optional[StoredConstants] = None,
    *,
    executor: Any = None,
    fallback_shape: Optional[Tuple[int, ...]] = None,
) -> Any:
    """Decode a computation_spec constant (constant_key, constant_inline, or legacy traced_data)
    to an owned float32 numpy array through `side.read_stored_constant`."""
    if spec is None:
        return None
    import numpy as np
    eff_stored = stored if stored is not None else StoredConstants(executor, (spec,))
    c = side.read_stored_constant(
        lambda read, width: spec_constant(spec, weight_name, eff_stored, read, width, fallback_shape=fallback_shape)
    )
    if c is None:
        return None
    np_dt = {"float32": np.float32, "float16": np.float16, "float64": np.float64}.get(c.dtype)
    if np_dt is None:
        raise ValueError(
            f"ZERO FALLBACK: computation_spec for {weight_name!r} has unsupported dtype {c.dtype!r}"
        )
    return np.frombuffer(c.raw, dtype=np_dt).reshape(c.shape).astype(np.float32, copy=True)
