"""Unified strict symbolic shape resolution - pure Python math shared across engines.

Resolves symbolic dimensions (s0=batch, s1=seq_len, height/width, ...) from live input
tensor shapes or value-sourced tensor data (::dim_<d>, ::val_<i>, ::val_<i>_fd<k>).
Evaluates expression trees through the ONE vocabulary in neurobrix.core.runtime.symexpr.
Zero torch or nbxtensor dependency; strict ZERO FALLBACK behavior only.
"""

import logging
import os
import re
from typing import Any, Dict, Optional

from neurobrix.core.runtime import symexpr as _symexpr

logger = logging.getLogger(__name__)
_SHAPE_DEBUG = bool(os.environ.get("NEUROBRIX_SHAPE_DEBUG"))
_VAL_SOURCE_RE = re.compile(r"^val_(-?\d+)(?:_fd(\d+))?$")
_DIM_SOURCE_RE = re.compile(r"^dim_(\d+)$")


class ShapeResolutionError(RuntimeError):
    """Raised when a symbolic extent cannot be bound or violates declared container constraints."""


class UnboundSymbolError(ShapeResolutionError):
    """A symbol the container declares that the runtime did not bind - refused by name.

    The build value is a witnessed extent of one stimulus, never a fallback value.
    """


class SymbolResolver:
    """Strict runtime binder and evaluator for symbolic shape variables."""

    def __init__(self, symbolic_context: Optional[Dict[str, Any]] = None):
        ctx = symbolic_context or {}
        self._symbols: Dict[str, Dict[str, Any]] = ctx.get("symbols", {})
        self._bindings: Dict[str, int] = {}

    @property
    def symbolic_shapes_enabled(self) -> bool:
        """Return True if this graph declares symbolic shape variables."""
        return bool(self._symbols)

    def _bind(self, sym_id: str, value: int) -> None:
        """Record one symbol runtime extent, enforcing declared min/max/multiple_of bounds."""
        val = int(value)
        info = self._symbols.get(sym_id) or {}
        constraints = info.get("constraints") or {}
        lo = constraints.get("min", info.get("min", 0))
        hi = constraints.get("max", info.get("max"))
        if lo is not None and val < lo:
            raise ShapeResolutionError(
                f"Symbol {sym_id} ({info.get('name', '?')}) = {val}, below "
                f"the minimum extent the container declares ({lo}); it binds "
                f"from {info.get('source', '?')}."
            )
        if hi is not None and val > hi:
            raise ShapeResolutionError(
                f"Symbol {sym_id} ({info.get('name', '?')}) = {val}, above "
                f"the maximum extent the container declares ({hi}); it binds "
                f"from {info.get('source', '?')}."
            )
        mult = constraints.get("multiple_of", info.get("multiple_of"))
        if mult is not None and not isinstance(mult, bool) and int(mult) > 1 and val % int(mult) != 0:
            raise ShapeResolutionError(
                f"Symbol {sym_id} ({info.get('name', '?')}) = {val}, not a multiple of "
                f"{int(mult)} as the container declares; it binds from {info.get('source', '?')}."
            )
        self._bindings[sym_id] = val

    def _get_nested_input(self, inputs: Dict[str, Any], key: str) -> Any:
        """Look up an input key directly or via dotted nested dict path."""
        if key in inputs:
            return inputs[key]
        if "." in key:
            parts = key.split(".")
            value: Any = inputs
            for part in parts:
                if isinstance(value, dict) and part in value:
                    value = value[part]
                else:
                    return None
            return value
        return None

    def _lookup_input(self, inputs: Dict[str, Any], tensor_id: str, input_name: str) -> Any:
        """Resolve an input tensor by full tensor_id, bare input_name, nested dict path, or suffix."""
        if tensor_id in inputs:
            return inputs[tensor_id]
        found = self._get_nested_input(inputs, input_name)
        if found is not None:
            return found
        for name, tensor in inputs.items():
            if name == input_name or tensor_id.endswith(f"::{name}"):
                return tensor
        return None

    @staticmethod
    def _to_host_flat(tensor: Any) -> Any:
        host = getattr(tensor, "_host", tensor)
        if callable(getattr(host, "detach", None)):
            host = host.detach()
        if callable(getattr(host, "cpu", None)):
            host = host.cpu()
        if callable(getattr(host, "numpy", None)):
            return host.numpy().reshape(-1)
        if callable(getattr(host, "flatten", None)):
            return host.flatten()
        return host

    def _bind_val_source(self, sym_id: str, tensor_id: str, input_name: str,
                         flat_idx: int, fdiv: int, inputs: Dict[str, Any]) -> None:
        tensor = self._lookup_input(inputs, tensor_id, input_name)
        if tensor is None:
            logger.warning("Symbol %s: cannot find input %r for value source", sym_id, tensor_id)
            return
        flat = self._to_host_flat(tensor)
        n_elem = int(flat.shape[0]) if hasattr(flat, "shape") else (len(flat) if hasattr(flat, "__len__") else None)
        if n_elem is None:
            return
        if not (-n_elem <= flat_idx < n_elem):
            raise ShapeResolutionError(
                f"Symbol {sym_id}: val index {flat_idx} out of range "
                f"for input {tensor_id!r} with {n_elem} elements"
            )
        self._bind(sym_id, int(flat[flat_idx]) // fdiv)

    def _bind_dim_source(self, sym_id: str, tensor_id: str, input_name: str,
                         dim_idx: int, inputs: Dict[str, Any]) -> None:
        tensor = self._lookup_input(inputs, tensor_id, input_name)
        if tensor is None:
            logger.warning("Symbol %s: cannot find input %r in provided inputs: %s",
                           sym_id, input_name, list(inputs.keys()))
            return
        if isinstance(tensor, (list, tuple)):
            if not (0 <= dim_idx < len(tensor)):
                raise ShapeResolutionError(
                    f"Symbol {sym_id}: dim {dim_idx} out of range for "
                    f"sequence input {tensor_id!r} of length {len(tensor)}"
                )
            elem = tensor[dim_idx]
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise ShapeResolutionError(
                    f"Symbol {sym_id}: sequence input {tensor_id!r}[{dim_idx}] = {elem!r} is not an int"
                )
            self._bind(sym_id, elem)
            return
        if not hasattr(tensor, "shape"):
            logger.warning("Symbol %s: cannot find input %r in provided inputs: %s",
                           sym_id, input_name, list(inputs.keys()))
            return
        if dim_idx >= len(tensor.shape):
            raise ShapeResolutionError(
                f"Symbol {sym_id}: dim {dim_idx} out of range for "
                f"input {tensor_id!r} with shape {tuple(tensor.shape)}"
            )
        self._bind(sym_id, int(tensor.shape[dim_idx]))

    def _bind_one_source(self, sym_id: str, src: Any, inputs: Dict[str, Any]) -> None:
        if isinstance(src, str) and "::" in src:
            tensor_id, spec = src.rsplit("::", 1)
            input_name = tensor_id.split("::", 1)[1] if tensor_id.startswith("input::") else tensor_id
            val_match = _VAL_SOURCE_RE.match(spec)
            if val_match:
                fdiv = int(val_match.group(2)) if val_match.group(2) else 1
                self._bind_val_source(sym_id, tensor_id, input_name, int(val_match.group(1)), fdiv, inputs)
                return
            dim_match = _DIM_SOURCE_RE.match(spec)
            if dim_match:
                self._bind_dim_source(sym_id, tensor_id, input_name, int(dim_match.group(1)), inputs)
            return
        if isinstance(src, dict):
            tensor_id, dim = src.get("tensor_id"), src.get("dim")
            if tensor_id and dim is not None:
                input_name = tensor_id.split("::", 1)[1] if tensor_id.startswith("input::") else tensor_id
                self._bind_dim_source(sym_id, tensor_id, input_name, int(dim), inputs)

    def bind_from_inputs(self, inputs: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        """Bind all declared symbols from live runtime inputs.

        Clears prior bindings on every call so autoregressive loops never retain stale extents.
        """
        self._bindings.clear()
        if not self._symbols:
            return
        for sym_id, sym_info in self._symbols.items():
            self._bind_one_source(sym_id, sym_info.get("source", ""), inputs)
        if _SHAPE_DEBUG:
            _shapes = {k: tuple(v.shape) for k, v in inputs.items() if hasattr(v, "shape")}
            logger.debug("[SYMBOLS] bound=%s from inputs=%s", self._bindings, _shapes)

    def _resolve_single(self, val: Any) -> Any:
        if val is None or isinstance(val, bool):
            return val
        if isinstance(val, int):
            return val
        if isinstance(val, float):
            return int(val)
        if isinstance(val, (dict, str)):
            return _symexpr.evaluate(val, self._symbol_value, _symexpr.SHAPE)
        return int(val)

    def resolve(self, value: Any) -> Any:
        """Resolve a symbolic value or shape list/tuple in a SHAPE slot."""
        if isinstance(value, list):
            return [self._resolve_single(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self._resolve_single(v) for v in value)
        return self._resolve_single(value)

    def _resolve_symint_dict(self, data: Dict[str, Any], slot: str = _symexpr.SHAPE) -> Any:
        """Evaluate an expression tree dict in the requested slot (SHAPE or SCALAR)."""
        return _symexpr.evaluate(data, self._symbol_value, slot)

    def resolve_scalar(self, val: Any) -> Any:
        """Resolve an op SCALAR argument (symbols/expressions may evaluate to int or float)."""
        if isinstance(val, (dict, str)):
            return _symexpr.evaluate(val, self._symbol_value, _symexpr.SCALAR)
        return val

    def symbol_value(self, sym_id: str, node: Any = None) -> int:
        """Return the bound integer value of sym_id, or raise UnboundSymbolError."""
        if sym_id in self._bindings:
            return self._bindings[sym_id]
        self._refuse(sym_id, node)

    _symbol_value = symbol_value

    def is_bound(self, sym_id: str) -> bool:
        return sym_id in self._bindings

    def get(self, sym_id: str, default: int = 0) -> int:
        return self._bindings.get(sym_id, default)

    def get_bound_symbols(self) -> Dict[str, int]:
        return dict(self._bindings)

    @property
    def bindings(self) -> Dict[str, int]:
        return dict(self._bindings)

    def binding_key(self) -> tuple:
        """Hashable snapshot of the current symbol bindings."""
        return tuple(sorted(self._bindings.items()))

    def _refuse(self, sym_id: str, expr: Any) -> None:
        info = self._symbols.get(sym_id) or {}
        tv = (expr or {}).get("trace", (expr or {}).get("trace_value", info.get("trace_value"))) if isinstance(expr, dict) else info.get("trace_value")
        raise UnboundSymbolError(
            f"ZERO FALLBACK: symbol {sym_id!r} ({info.get('name')}, binds from "
            f"{info.get('source')}) is not bound at runtime; its build-time value {tv} is a "
            f"witnessed extent, not a value. Bound: {sorted(self._bindings)}."
        )

    def __repr__(self) -> str:
        return f"SymbolResolver(symbols={list(self._symbols.keys())}, bound={self._bindings})"
