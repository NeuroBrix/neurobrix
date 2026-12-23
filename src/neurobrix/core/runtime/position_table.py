"""Where a graph's float64 position table is computed on a chip that holds no float64 (Apple's GPUs).

A creator writes the angles of a rotary or sinusoidal table in float64. A chip that has float64 runs the graph as it is.
On one that has none, the creator's own code decides, and the container says which it is
(`components.<component>.config.position_table`):

- `host`: the creator computes the table on the processor, whatever the chip. Its float64 is kept: the table is evaluated
  on the host and enters the graph where the graph narrows it to float32;
- `host_at_sample_size`: the creator computes it on the processor at the size the model was built for (`sample_size`),
  and on the chip, in what the chip has, at any other;
- `host_float32_without_float64`: the creator computes it on the processor, in float32 when the machine's chip holds no
  float64, sines and cosines included. The host does the same at every size. A table the container stores already made
  leaves nothing to compute: the graph runs as it is, that table rounded to float32;
- `device`: the creator computes it on the chip, in float32 there. The graph runs as it is, each branch narrowing.

A graph is never cut on one side only: the executor calls `hosted` at its first run, after a streamed component was cut
into its pieces. The operations of the table leave the graph; the operation that narrowed the table stays, its operand
now an input this module fills (`HostTables.feed`), so nothing after it changes. The branch hands in its evaluator of ATen
operations on numpy arrays (`evaluate(name, args, kwargs)`) and what makes its tensor of an array (`place`)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.symbols import SymbolResolver, mentioned_symbols, symbol_table

_log = logging.getLogger(__name__)

KEY = "position_table"
HOST, AT_SAMPLE_SIZE, HOST_FLOAT32, DEVICE = RULES = (
    "host", "host_at_sample_size", "host_float32_without_float64", "device")
INPUT = "input::nbx_position_table."
_SINGLE = {"float64": "float32", "complex128": "complex64"}
_DOUBLE = tuple(_SINGLE)
#: a creation that reads its operand's shape and none of its values
_SHAPED_LIKE = frozenset({"ones_like", "zeros_like", "full_like"})
_NARROWS = frozenset({"_to_copy", "to"})
#: where an operation puts its result, which the host decides here
_PLACEMENT = frozenset({"device", "layout", "pin_memory", "non_blocking", "copy", "memory_format"})


def _name(op: Mapping[str, Any]) -> str:
    return str(op.get("op_type") or "").split("::")[-1].split(".")[0]


def _dtype(meta: Optional[Mapping[str, Any]]) -> str:
    return str((meta or {}).get("dtype") or "").replace("torch.", "")


def carries_double(dag: Mapping[str, Any]) -> bool:
    """Whether an operation of the graph makes a float64 or complex128 tensor."""
    tensors = dag.get("tensors") or {}
    return any(_dtype(tensors.get(t)) in _DOUBLE
               for op in (dag.get("ops") or {}).values() for t in op.get("output_tensor_ids") or ())


def rule(config: Mapping[str, Any], component: str) -> str:
    """The container's rule for the float64 table of `component`; one that does not say it is refused by name."""
    said = config.get(KEY)
    if said not in RULES:
        raise ContractRefusal(
            f"ZERO FALLBACK: component {component!r} computes a float64 table, this chip holds no float64, and the "
            f"container's components.{component}.config.{KEY} is {said!r}, not one of "
            f"{', '.join(map(repr, RULES))} (where its creator computes it). Rebuild the container with it.")
    if said == AT_SAMPLE_SIZE and not config.get("sample_size"):
        raise ContractRefusal(f"ZERO FALLBACK: components.{component}.config.{KEY} is {said!r} and the container "
                              f"states no components.{component}.config.sample_size to hold a request against.")
    return said


@dataclass
class _Table:
    input_id: str                      # the graph input its value enters by
    order: List[str]                   # the operations that make it, in the graph's order
    result: str                        # the float64 tensor they make
    sources: Tuple[str, ...]           # the inputs whose shape it reads
    values: Dict[tuple, Any] = field(default_factory=dict)


def _closure(dag, result: str, producer: Mapping[str, str]) -> Tuple[List[str], Tuple[str, ...]]:
    """(the operations that make `result`, in order; the graph inputs they read the shape of). A table made of an
    input's values, of a weight or of a stored constant is not one the host can make: refused by name."""
    ops, tensors = dag["ops"], dag["tensors"]
    uids, sources, todo = set(), set(), [(result, False)]
    seen = set()
    while todo:
        tid, shape_only = todo.pop()
        if (tid, shape_only) in seen:
            continue
        seen.add((tid, shape_only))
        uid = producer.get(tid)
        if uid is None:
            if not (shape_only and tid.startswith("input::")):
                raise ContractRefusal(f"ZERO FALLBACK: the container says its float64 table {result!r} is computed on "
                                      f"the host, and it reads the values of {tid!r}, which the host does not hold.")
            sources.add(tid)
            continue
        uids.add(uid)
        op = ops[uid]
        todo += [(t, shape_only or _name(op) in _SHAPED_LIKE) for t in op.get("input_tensor_ids") or ()]
    return [u for u in dag["execution_order"] if u in uids], tuple(sorted(sources))


def _is_handed_its_table(dag: Mapping[str, Any]) -> bool:
    """Whether the graph reads a float64 tensor none of its operations makes: a constant the container stores, or, in a
    piece of a streamed component, what the piece that holds it hands on."""
    ops, tensors = dag["ops"].values(), dag["tensors"]
    made = {t for op in ops for t in op.get("output_tensor_ids") or ()}
    return any(t not in made and _dtype(tensors.get(t)) in _DOUBLE for op in ops for t in op.get("input_tensor_ids") or ())


def _renamed(node: Any, old: str, new: str) -> Any:
    if isinstance(node, dict):
        return {k: _renamed(v, old, new) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return type(node)(_renamed(v, old, new) for v in node)
    return new if node == old else node


def hosted(dag: Dict[str, Any], said: str, config: Mapping[str, Any], evaluate: Callable,
           place: Callable) -> Tuple[Dict[str, Any], Optional["HostTables"]]:
    """(the graph to run, what fills its table inputs): `dag` itself and None where nothing is computed on the host. A copy
    otherwise; the caller's graph is left whole."""
    if said == DEVICE:
        _log.info("position table: computed in float32, as its creator computes it on a chip without float64")
        return dag, None
    if said == HOST_FLOAT32 and _is_handed_its_table(dag):
        _log.info("position table: stored already made, its float64 values are read in float32 on this chip")
        return dag, None
    ops, tensors = dag["ops"], dag["tensors"]
    producer = {t: u for u in dag["execution_order"] for t in ops[u].get("output_tensor_ids") or ()}
    kept_out = set(dag.get("output_tensor_ids") or ())
    new_ops, new_tensors, tables = dict(ops), dict(tensors), []
    by_result: Dict[str, _Table] = {}
    for uid in dag["execution_order"]:
        op = ops[uid]
        outs = [_dtype(tensors.get(t)) for t in op.get("output_tensor_ids") or ()]
        doubles = [t for t in op.get("input_tensor_ids") or () if _dtype(tensors.get(t)) in _DOUBLE]
        if not doubles or any(d in _DOUBLE for d in outs):
            continue
        if _name(op) not in _NARROWS or outs != ["float32"]:
            raise ContractRefusal(f"ZERO FALLBACK: {uid!r} ({op.get('op_type')}) reads the float64 table and does not "
                                  f"narrow it to float32: the host cannot hand it over there.")
        result = doubles[0]
        table = by_result.get(result)
        if table is None:
            order, sources = _closure(dag, result, producer)
            table = by_result[result] = _Table(f"{INPUT}{len(tables)}", order, result, sources)
            tables.append(table)
            new_tensors[table.input_id] = {
                **tensors[result], "tensor_id": table.input_id, "dtype": "float32", "producer_op_uid": None,
                "consumer_op_uids": [], "is_input": True, "input_name": table.input_id[len("input::"):],
                "seam_alias_of": result}          # it enters in the dtype it is handed in, never at the compute dtype
        new_tensors[table.input_id]["consumer_op_uids"].append(uid)
        new_ops[uid] = _renamed(op, result, table.input_id)
    made = {u for t in tables for u in t.order}
    left = [t for u in dag["execution_order"] if u not in made for t in new_ops[u].get("output_tensor_ids") or ()
            if _dtype(tensors.get(t)) in _DOUBLE] + [t for t in kept_out if _dtype(tensors.get(t)) in _DOUBLE]
    if left:
        raise ContractRefusal(f"ZERO FALLBACK: the float64 tensor {left[0]!r} reaches no narrowing to float32 in this "
                              f"graph: this chip cannot hold it, and the host cannot hand it over.")
    order = _without_the_dead(dag["execution_order"], new_ops, made, kept_out)
    gone = set(dag["execution_order"]) - set(order)
    graph = {**dag, "ops": {u: o for u, o in new_ops.items() if u not in gone}, "tensors": new_tensors,
             "execution_order": order}
    return graph, HostTables(dag, tables, said, config, evaluate, place)


def _without_the_dead(order: List[str], ops: Mapping[str, Any], made: set, kept_out: set) -> List[str]:
    """`order` without the operations of `made` nothing left in the graph reads."""
    read, alive = set(kept_out), []
    for uid in reversed(order):
        op = ops[uid]
        if uid in made and not read.intersection(op.get("output_tensor_ids") or ()):
            continue
        read.update(op.get("input_tensor_ids") or ())
        alive.append(uid)
    return alive[::-1]


class HostTables:
    """The tables of one graph, computed on the host once per size and handed to each run."""

    def __init__(self, dag, tables: List[_Table], said: str, config: Mapping[str, Any], evaluate: Callable, place: Callable):
        self._ops, self._tables, self._said = dag["ops"], tables, said
        self._sample_size, self._evaluate, self._place = config.get("sample_size"), evaluate, place
        known = symbol_table(dag)
        named = set()
        for t in tables:
            for u in t.order:
                mentioned_symbols(self._ops[u].get("attributes"), known, named)
        self._symbols = SymbolResolver({"symbols": {s: known[s] for s in named}})
        self._told = False

    def feed(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """`inputs` and the tables this request's size takes."""
        self._symbols.bind_from_inputs(inputs)
        out = dict(inputs)
        for t in self._tables:
            shapes = tuple(self._shape(inputs, s) for s in t.sources)
            double = self._in_double(shapes)
            key = (shapes, self._symbols.binding_key())
            if key not in t.values:
                if not double and not self._told:
                    self._told = True
                    _log.info("position table: computed in float32, as its creator computes it " + (
                        "for a chip without float64" if self._said == HOST_FLOAT32 else
                        "on the chip at a size that is not the one the model was built for"))
                t.values = {key: self._place(self._make(t, dict(zip(t.sources, shapes)), double).astype(np.float32))}
            out[t.input_id[len("input::"):]] = t.values[key]
        return out

    def _in_double(self, shapes) -> bool:
        if self._said in (HOST, HOST_FLOAT32):
            return self._said == HOST
        size = self._sample_size
        native = tuple(int(s) for s in size) if isinstance(size, (list, tuple)) else (int(size), int(size))
        return all(s[-2:] == native for s in shapes)

    @staticmethod
    def _shape(inputs, tid: str) -> Tuple[int, ...]:
        name = tid[len("input::"):]
        value = inputs.get(tid, inputs.get(name))
        if value is None:
            raise ContractRefusal(f"ZERO FALLBACK: the position table reads the size of {name!r}, which this run "
                                  f"does not hand.")
        return tuple(int(d) for d in value.shape)

    def _make(self, table: _Table, shapes: Mapping[str, Tuple[int, ...]], double: bool):
        values: Dict[str, Any] = {tid: np.broadcast_to(np.float32(0), s) for tid, s in shapes.items()}   # its shape alone
        for uid in table.order:
            op = self._ops[uid]
            attributes = op.get("attributes") or {}
            kwargs = {k: self._argument(v, values, double) for k, v in (attributes.get("kwargs") or {}).items()
                      if k not in _PLACEMENT}
            args = [self._argument(a, values, double) for a in attributes.get("args") or ()]
            made = self._evaluate(_name(op), args, {k: v for k, v in kwargs.items() if v is not None})
            for tid, v in zip(op["output_tensor_ids"], made if isinstance(made, (list, tuple)) else (made,)):
                values[tid] = v
        return np.asarray(values[table.result])

    def _argument(self, node: Any, values: Mapping[str, Any], double: bool) -> Any:
        if isinstance(node, (list, tuple)):
            return [self._argument(n, values, double) for n in node]
        if not isinstance(node, dict):
            return node
        kind = node.get("type")
        if kind == "tensor":
            return values[node["tensor_id"]]
        if kind == "tensor_tuple":
            return [values[t] for t in node["tensor_ids"]]
        if kind == "scalar":
            return node.get("value")
        if kind == "list":
            return self._argument(node["value"], values, double)
        if kind == "dtype":
            name = str(node["value"]).replace("torch.", "")
            return name if double else _SINGLE.get(name, name)
        return self._symbols.resolve(node)
