"""Unified strict symbolic shape resolution - pure Python math shared across engines.

Resolves symbolic dimensions (s0=batch, s1=seq_len, height/width, ...) from live input
tensor shapes or value-sourced tensor data (::dim_<d>, ::val_<i>, ::val_<i>_fd<k>), and the
lengths only the computation gives (`<op>::out_<k>::dim_<n>`) when the op that makes them returned.
Evaluates expression trees through the ONE vocabulary in neurobrix.core.runtime.symexpr.
Zero torch or nbxtensor dependency; strict ZERO FALLBACK behavior only.
"""

import logging
import os
import re
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Set, Union

from neurobrix.core.runtime import symexpr as _symexpr

logger = logging.getLogger(__name__)
_SHAPE_DEBUG = bool(os.environ.get("NEUROBRIX_SHAPE_DEBUG"))
_INPUT_SOURCE_RE = re.compile(r"^input::(?P<name>.+)::(?:dim_(?P<dim>\d+)|val_(?P<val>-?\d+)(?:_fd(?P<fd>\d+))?)$")
_OUTPUT_SOURCE_RE = re.compile(r"^(?!input::)(?P<uid>.+)::out_(?P<out>\d+)::dim_(?P<dim>\d+)$")


class ShapeResolutionError(RuntimeError):
    """Raised when a symbolic extent cannot be bound or violates declared container constraints."""


class UnboundSymbolError(ShapeResolutionError):
    """A symbol the container declares that the runtime did not bind - refused by name.

    The build value is a witnessed extent of one stimulus, never a fallback value.
    """


class InputSource(NamedTuple):
    """An axis of a component input, or one of its values (`index`, floor-divided by `divisor`)."""
    tensor_id: str
    dim: Optional[int]
    index: Optional[int] = None
    divisor: int = 1


class OutputSource(NamedTuple):
    """An axis of an op's output: a length known when that op returned (the kept rows of a mask, a sum of durations)."""
    op_uid: str
    output: int
    dim: int


def source_of(info: Any) -> Union[InputSource, OutputSource, None]:
    """Where a symbol of a graph's table takes its value, or None when its `source` is neither form of the contract."""
    raw = info.get("source") if isinstance(info, dict) else None
    if not isinstance(raw, str):
        return None
    made = _OUTPUT_SOURCE_RE.match(raw)
    if made:
        return OutputSource(made["uid"], int(made["out"]), int(made["dim"]))
    fed = _INPUT_SOURCE_RE.match(raw)
    if fed is None:
        return None
    tensor_id = raw.rsplit("::", 1)[0]
    if fed["dim"] is not None:
        return InputSource(tensor_id, int(fed["dim"]))
    return InputSource(tensor_id, None, int(fed["val"]), int(fed["fd"] or 1))


def symbol_table(graph: Dict[str, Any]) -> Dict[str, Any]:
    """The graph's symbols, {} for one that names none."""
    return (graph.get("symbolic_context") or {}).get("symbols") or {}


def output_symbols(graph: Dict[str, Any]) -> Dict[str, OutputSource]:
    """{symbol: the op output it is an axis of}, {} for a graph whose every length is known from its inputs."""
    found = {sid: source_of(info) for sid, info in symbol_table(graph).items()}
    return {sid: src for sid, src in found.items() if isinstance(src, OutputSource)}


def mentioned_symbols(node: Any, known: Any, into: Optional[Set[str]] = None) -> Set[str]:
    """The symbols of `known` a serialized tree names, in every form the resolvers accept: a symbol node, a
    `symbol_id` key, a bare string that is the id."""
    used = set() if into is None else into
    if isinstance(node, dict):
        if node.get("type") == "symbol" and node.get("id") in known:
            used.add(node["id"])
        for v in node.values():
            mentioned_symbols(v, known, used)
    elif isinstance(node, (list, tuple)):
        for v in node:
            mentioned_symbols(v, known, used)
    elif isinstance(node, str) and node in known:
        used.add(node)
    return used


def op_symbols(graph: Dict[str, Any], op_uids: Optional[Any] = None) -> Dict[str, FrozenSet[str]]:
    """{op uid: the symbols its attributes and its tensors' symbolic shapes name}, of `op_uids` or of every op."""
    known, ops, tensors = symbol_table(graph), graph.get("ops") or {}, graph.get("tensors") or {}
    of_tensor: Dict[str, Set[str]] = {}
    out: Dict[str, FrozenSet[str]] = {}
    for uid in (ops if op_uids is None else op_uids):
        op = ops.get(uid) or {}
        used = mentioned_symbols(op.get("attributes"), known)
        for t in list(op.get("input_tensor_ids") or []) + list(op.get("output_tensor_ids") or []):
            if t not in of_tensor:
                of_tensor[t] = mentioned_symbols((tensors.get(t) or {}).get("symbolic_shape"), known)
            used |= of_tensor[t]
        out[uid] = frozenset(used)
    return out


def source_tensor(graph: Dict[str, Any], src: OutputSource) -> str:
    """The id of the tensor a length born in the graph is an axis of."""
    return graph["ops"][src.op_uid]["output_tensor_ids"][src.output]


def lengths_read(graph: Dict[str, Any]) -> Dict[str, List[str]]:
    """{op uid: the tensors whose axes give the lengths born in the graph that this op reads}: an op after the one that
    makes such a length depends on it as on a tensor it is fed, whatever carries its value."""
    born = output_symbols(graph)
    if not born:
        return {}
    out: Dict[str, List[str]] = {}
    for uid, used in op_symbols(graph, graph.get("execution_order") or []).items():
        tids = sorted({source_tensor(graph, born[s]) for s in used if s in born and born[s].op_uid != uid})
        if tids:
            out[uid] = tids
    return out


def refuse_unknown_sources(graph: Dict[str, Any], component: str = "") -> None:
    """Refuse by name, at load, a symbol whose length nothing can give (container contract, amendment 20).

    A source is an axis or a value of one of the graph's inputs, or an axis of an op's output that carries the symbol.
    The second kind is known when its op returned: it declares `constraints.min` = 0 and `constraints.max` (the greatest
    length possible, an expression of input symbols, or null), and every op that reads it runs after the one that
    makes it. A piece cut from a graph keeps the whole table: only the symbols it uses are its own."""
    table = symbol_table(graph)
    if not table:
        return
    tensors, ops, order = graph.get("tensors") or {}, graph.get("ops") or {}, graph.get("execution_order") or []
    place = {uid: i for i, uid in enumerate(order)}

    def refuse(sid: str, why: str) -> None:
        info = table[sid]
        raise ShapeResolutionError(
            f"ZERO FALLBACK: symbol {sid!r} ({info.get('name') if isinstance(info, dict) else info!r}) of "
            f"{component or graph.get('component_name') or 'this graph'} {why}")

    def carries(tid: str, dim: int, sid: str) -> bool:
        dims = ((tensors.get(tid) or {}).get("symbolic_shape") or {}).get("dims") or []
        return dim < len(dims) and sid in mentioned_symbols(dims[dim], table)

    born = output_symbols(graph)
    read = op_symbols(graph, order) if born or "segment_index" in graph else {}
    own = set(table) if "segment_index" not in graph else {s for used in read.values() for s in used}
    for sid in sorted(own):
        info, src = table[sid], source_of(table[sid])
        raw = info.get("source") if isinstance(info, dict) else None
        if src is None:
            refuse(sid, f"takes its value from {raw!r}: neither an axis or a value of an input (input::<name>::dim_<n>, "
                        f"::val_<i>) nor an axis of an op's output (<op>::out_<k>::dim_<n>).")
        if isinstance(src, InputSource):
            if src.tensor_id not in tensors:
                refuse(sid, f"takes its value from {raw!r}, and the graph has no input {src.tensor_id!r}.")
            continue
        made = (ops.get(src.op_uid) or {}).get("output_tensor_ids") or []
        if src.op_uid not in place or src.output >= len(made):
            refuse(sid, f"takes its value from {raw!r}, and the graph runs no such op with an output {src.output}.")
        if not carries(made[src.output], src.dim, sid):
            refuse(sid, f"takes its value from {raw!r}, and axis {src.dim} of {made[src.output]!r} does not carry it.")
        limits = info.get("constraints") or {}
        if limits.get("min") != 0 or "max" not in limits:
            refuse(sid, f"is made by {src.op_uid!r} and declares constraints {limits!r}: such a length declares min = 0 "
                        f"and max, the greatest length possible or null.")
        unknown = mentioned_symbols(limits["max"], table) & set(born)
        if unknown:
            refuse(sid, f"declares a greatest length read from {sorted(unknown)}, which the graph's inputs do not give.")
        for tid in graph.get("input_tensor_ids") or []:
            if sid in mentioned_symbols((tensors.get(tid) or {}).get("symbolic_shape"), table):
                refuse(sid, f"is made by {src.op_uid!r} and is an extent of the input {tid!r}, known before it.")
        early = [u for u in order[:place[src.op_uid]] if sid in read[u]]
        if sid in mentioned_symbols((ops[src.op_uid] or {}).get("attributes"), table):
            early.append(src.op_uid)
        if early:
            refuse(sid, f"is made by {src.op_uid!r} and read by {early[0]!r}, which runs before that op returned.")


def size_output_symbols(graph: Dict[str, Any], symbol_map: Dict[str, int], bounded: Mapping[str, int] = {}) -> None:
    """Set in `symbol_map` each length born in the graph at its declared greatest, evaluated on the request's own
    extents. One the container declares unbounded (null) takes the greatest the request gives it (`bounded`), else stays
    at the extent the graph was built at, and the plan says so by name (`unbounded_lengths`)."""
    for sid in output_symbols(graph):
        info = symbol_table(graph)[sid]
        most = info["constraints"]["max"]
        symbol_map[sid] = int(bounded.get(sid, info["trace_value"]) if most is None else
                              _symexpr.evaluate(most, lambda s, _node=None: symbol_map[s], _symexpr.SHAPE))


def unbounded_lengths(graphs: Dict[str, Any], bounded: Optional[Callable[[Dict[str, Any]], Mapping[str, int]]] = None) -> str:
    """What a plan says of the lengths neither the container nor the request bounds (`bounded`, of a graph), over its
    components' graphs {name: graph}; '' for none."""
    named = [f"{sid} ({symbol_table(graph)[sid].get('name')}) of {comp}, made by {src.op_uid}, planned at the "
             f"{symbol_table(graph)[sid]['trace_value']} it was built at"
             for comp, graph in graphs.items() for sid, src in output_symbols(graph or {}).items()
             if symbol_table(graph)[sid]["constraints"]["max"] is None and sid not in (bounded(graph) if bounded else ())]
    return f"no greatest length declared for {'; '.join(named)}: a longer one takes more memory than planned" if named else ""


def binding_lengths(graph: Dict[str, Any], op_uid: str, func: Callable, resolver: Callable[[], "SymbolResolver"]) -> Callable:
    """`func`, the function that runs `op_uid`, made to bind the lengths it makes when it returns; `func` itself for an
    op that makes none. Every function a compiled op is given goes through here, one swapped in after compile included.
    `resolver()`: the resolver of the run."""
    if all(src.op_uid != op_uid for src in output_symbols(graph).values()):
        return func

    def op_that_binds(*args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        resolver().bind_from_output(op_uid, result)
        return result
    op_that_binds.__dict__.update(getattr(func, "__dict__", {}))
    return op_that_binds


def refuse_a_lost_length(graph: Dict[str, Any], op_uids: Any) -> None:
    """Refuse, at compile, a sequence that no longer runs an op whose output gives a length (a fusion took it)."""
    run = set(op_uids)
    for sid, src in sorted(output_symbols(graph).items()):
        if src.op_uid not in run:
            raise ShapeResolutionError(
                f"ZERO FALLBACK: symbol {sid!r} ({symbol_table(graph)[sid].get('name')}) is an axis of what {src.op_uid!r} "
                f"returns, and the compiled sequence no longer runs that op.")


class SymbolResolver:
    """Strict runtime binder and evaluator for symbolic shape variables."""

    def __init__(self, symbolic_context: Optional[Dict[str, Any]] = None):
        ctx = symbolic_context or {}
        self._symbols: Dict[str, Dict[str, Any]] = ctx.get("symbols", {})
        self._bindings: Dict[str, int] = {}
        #: {op uid: [(symbol, its source)]} of the lengths known only when that op returned
        self._made_by: Dict[str, List[Any]] = {}
        for sid, src in output_symbols({"symbolic_context": ctx}).items():
            self._made_by.setdefault(src.op_uid, []).append((sid, src))

    @property
    def symbolic_shapes_enabled(self) -> bool:
        """Return True if this graph declares symbolic shape variables."""
        return bool(self._symbols)

    @property
    def waits_for_an_op(self) -> bool:
        """Whether a length of this graph is known only when one of its ops returned."""
        return bool(self._made_by)

    def _bind(self, sym_id: str, value: int) -> None:
        """Record one symbol runtime extent, enforcing declared min/max/multiple_of bounds. The `max` of a length born
        in the graph sizes a plan and refuses no request (contract, amendment 20)."""
        val = int(value)
        info = self._symbols.get(sym_id) or {}
        constraints = info.get("constraints") or {}
        lo = constraints.get("min", info.get("min", 0))
        hi = None if isinstance(source_of(info), OutputSource) else constraints.get("max", info.get("max"))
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

    def bind_from_inputs(self, inputs: Dict[str, Any]) -> None:
        """Bind every symbol the live runtime inputs give; one born in the graph waits for its op (`bind_from_output`).

        Clears prior bindings on every call so autoregressive loops never retain stale extents.
        """
        self._bindings.clear()
        if not self._symbols:
            return
        for sym_id, sym_info in self._symbols.items():
            src = source_of(sym_info)
            if not isinstance(src, InputSource):
                continue            # an op's output binds later; any other source was refused at load, and is at its reader
            name = src.tensor_id[len("input::"):]
            if src.dim is None:
                self._bind_val_source(sym_id, src.tensor_id, name, src.index, src.divisor, inputs)
            else:
                self._bind_dim_source(sym_id, src.tensor_id, name, src.dim, inputs)
        if _SHAPE_DEBUG:
            _shapes = {k: tuple(v.shape) for k, v in inputs.items() if hasattr(v, "shape")}
            logger.debug("[SYMBOLS] bound=%s from inputs=%s", self._bindings, _shapes)

    def bind_from_output(self, op_uid: str, result: Any) -> None:
        """Bind the lengths `op_uid` makes, from what it returned."""
        outputs = result if isinstance(result, (list, tuple)) else (result,)
        for sym_id, src in self._made_by.get(op_uid, ()):
            shape = getattr(outputs[src.output], "shape", None) if src.output < len(outputs) else None
            if shape is None or src.dim >= len(shape):
                raise ShapeResolutionError(
                    f"ZERO FALLBACK: symbol {sym_id!r} ({self._symbols[sym_id].get('name')}) is axis {src.dim} of output "
                    f"{src.output} of {op_uid!r}, which returned "
                    f"{'no tensor there' if shape is None else f'the shape {tuple(shape)}'}.")
            self._bind(sym_id, int(shape[src.dim]))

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
