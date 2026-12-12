"""The workspace an op takes on a device BESIDE its input and output while it runs, as its vendor file states it.

`memory.compiled_conv3d_workspace_input_fraction`: the compiled engine's 3-D convolution, its workspace as a fraction of
its input's bytes. MPS's conv3d takes about its input's size on top (measured on an M4 Pro, 2026-10-17); cuDNN takes
what the allocator can give and no more (0). `memory.compiled_conv3d_workspace_floor_bytes`: the bytes a conv3d takes
whatever its size - MPS's heap, under which nothing runs (measured on an M4 Pro, 2026-11-05: the workspace is
max(floor, fraction x input)); 0 on cuDNN. A vendor file that does not state either is refused by name, at the first
conv3d priced on it - no default. Torch-free: Prism reads it, the Triton branch may import it (R33)."""
from __future__ import annotations

import logging
from typing import Any, Dict

_log = logging.getLogger(__name__)
_UNCERTIFIED_CONV3D_LOGGED: set = set()


def _log_uncertified_conv3d_once(profile_label: str) -> None:
    token = profile_label or "unknown"
    if token in _UNCERTIFIED_CONV3D_LOGGED:
        return
    _UNCERTIFIED_CONV3D_LOGGED.add(token)
    who = f" ({profile_label})" if profile_label else ""
    _log.warning(
        "Uncertified hardware profile%s: memory.compiled_conv3d_workspace_* is absent; returning 0 "
        "extra conv3d workspace on the uncertified path.",
        who,
    )


def _nonneg(value: Any, key: str) -> float:
    v = float(value)
    if v < 0:
        raise ValueError(f"ZERO FALLBACK: memory.{key} is {v}; a workspace is >= 0")
    return v


def conv3d_workspace_bytes(memory: Dict[str, Any], input_bytes: int, *, profile_label: str = "") -> int:
    mem = memory or {}
    floor_raw = mem.get("compiled_conv3d_workspace_floor_bytes")
    frac_raw = mem.get("compiled_conv3d_workspace_input_fraction")
    if floor_raw is None and frac_raw is None:
        _log_uncertified_conv3d_once(profile_label)
        return 0
    if floor_raw is None:
        raise KeyError("ZERO FALLBACK: the vendor file states memory.compiled_conv3d_workspace_input_fraction "
                       "without memory.compiled_conv3d_workspace_floor_bytes; a half-stated conv3d workspace "
                       "profile is refused")
    if frac_raw is None:
        raise KeyError("ZERO FALLBACK: the vendor file states memory.compiled_conv3d_workspace_floor_bytes "
                       "without memory.compiled_conv3d_workspace_input_fraction; a half-stated conv3d workspace "
                       "profile is refused")
    floor = _nonneg(floor_raw, "compiled_conv3d_workspace_floor_bytes")
    frac = _nonneg(frac_raw, "compiled_conv3d_workspace_input_fraction")
    return int(max(floor, input_bytes * frac))


def op_workspace_fractions(memory: Dict[str, Any]) -> Dict[str, Any]:
    """{op type: fraction of its first input's bytes | None} from `memory.compiled_op_workspace`; the key missing, a
    non-table, a key that is not an ATen op name or a negative fraction is refused by name. None stands for "declared,
    not measured" (`op_workspace_fraction` refuses to price that op)."""
    if "compiled_op_workspace" not in memory:
        raise KeyError("ZERO FALLBACK: the vendor file states no memory.compiled_op_workspace \u2014 the table of what its "
                       "compiled ops hold beside input, output and operand copies while they run ({} when none does); "
                       "a compiled plan cannot be priced on it")
    table = memory["compiled_op_workspace"]
    if table is None:
        table = {}
    if not isinstance(table, dict):
        raise ValueError(f"ZERO FALLBACK: memory.compiled_op_workspace is {type(table).__name__}, not a table of op types")
    out: Dict[str, Any] = {}
    for op_type, f in table.items():
        if not (isinstance(op_type, str) and "::" in op_type):
            raise ValueError(f"ZERO FALLBACK: memory.compiled_op_workspace names {op_type!r}, which is not an op type (aten::...)")
        if f is None:
            out[op_type] = None
            continue
        f = float(f)
        if f < 0:
            raise ValueError(f"ZERO FALLBACK: memory.compiled_op_workspace[{op_type}] is {f}; a workspace is >= 0")
        out[op_type] = f
    return out


def op_workspace_fraction(table: Dict[str, Any], op_type: str, device_name: str = "this device") -> float:
    """The fraction for `op_type`, 0.0 for an op the table does not name; a `null` entry refuses by name."""
    f = table.get(op_type, 0.0)
    if f is None:
        raise RuntimeError(f"ZERO FALLBACK: {device_name}'s vendor file declares that its compiled {op_type} takes a workspace "
                           f"it has not measured (memory.compiled_op_workspace[{op_type}]: null) \u2014 a plan holding it cannot be "
                           f"priced there until the value is written")
    return float(f)
