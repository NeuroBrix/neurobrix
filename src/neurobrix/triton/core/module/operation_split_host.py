"""A stretch of a streamed component run in slices whose whole values stay in host RAM.

Rung 3 of the memory ladder: a chain of one-pass elementwise ops whose inputs and outputs do not fit the card together
reads each input a slice at a time from the host, and writes each output back there. `plan_host_staged_stretch` cuts
the chain and prices it, `HostStagedSplitter` runs it, `HostStagedPiece` is the piece `LayerStreamingStrategy` holds.
Each slice goes through the engine's own executor on a graph of the chain (`build_segment_graph`) whose cut axis is a
length of its own, so an op computes here exactly what it computes whole. An op this file does not cut is refused by
name (`HostStagedRefusal`).

The Triton branch's, Torch-free (RED_LINES.md lines 16-22); `neurobrix.pytorch.core.module.operation_split_host` is
the PyTorch branch's."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

from nbxtensor import Tensor, device as _nbx_device
from nbxtensor.dtype import DType

from neurobrix.core.runtime.graph_executor import output_key
from neurobrix.core.runtime.op_arguments import op_argument, optional_argument
from neurobrix.core.runtime.symbols import (
    InputSource, OutputSource, lengths_read, mentioned_symbols, source_of, symbol_table)
from neurobrix.triton.prism import layer_partition as _layer_partition
from neurobrix.triton.strategies.chunked_piece import SlicedPiece
from neurobrix.triton.strategies.value_parking import is_parked, to_device

__all__ = ["HostStagedSpec", "HostStagedRefusal", "can_split_host_staged", "plan_host_staged_stretch",
           "price_host_staged_split", "HostStagedSplitter", "HostStagedPiece"]

_UNARY = (1, 1, ())
_BINARY = (1, 2, (("other", 1),))
#: op type -> (fewest tensors it reads, most, its mandatory arguments as (name, position)). Each output element of
#: these comes from the elements of the same place in its inputs, broadcast to its shape.
_ELEMENTWISE: Dict[str, Tuple[int, int, Tuple[Tuple[str, int], ...]]] = {
    **{f"aten::{n}": _UNARY for n in (
        "silu", "gelu", "leaky_relu", "relu", "sigmoid", "tanh", "sin", "cos", "neg", "abs", "exp", "rsqrt", "sqrt",
        "reciprocal", "clone", "contiguous", "to", "_to_copy")},
    **{f"aten::{n}": _BINARY for n in ("add", "sub", "rsub", "mul", "div")},
    "aten::pow": (1, 2, (("exponent", 1),)),
    "aten::clamp": (1, 3, ()),
    "aten::clamp_min": (1, 2, (("min", 1),)),
    "aten::masked_fill": (2, 3, (("mask", 1), ("value", 2))),
    "aten::where": (1, 3, (("self", 1), ("other", 2))),
}
#: the kinds of argument whose value a slice reads as the whole does
_READABLE = frozenset({"tensor", "scalar", "dtype", "device", "layout", "none", "symbol", "add", "sub", "mul", "neg",
                       "mod", "floordiv", "truediv"})
_SLICE_SYMBOL = "host_staged_slice"


@dataclass(frozen=True)
class HostStagedRefusal:
    """Why no chain staged from the host starts at an op."""
    op_uid: str
    op_type: str
    required_bytes: int
    budget_bytes: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def message(self) -> str:
        return (f"ZERO FALLBACK: host-staged split refused for {self.op_uid} ({self.op_type}): {self.reason} "
                f"(required={self.required_bytes} bytes, budget={self.budget_bytes} bytes)")


@dataclass
class HostStagedSpec:
    """One chain, the axis it is cut along and what a slice of it holds. `split_axis` is the first op's output's; every
    other value of the chain carries it at the same distance from its last axis. `dense_slices`: every slice read from
    the host or written to it is one run of bytes there."""
    first_op: str
    last_op: str
    op_uids: List[str]
    op_class: str
    split_axis: int
    num_slices: int
    slice_len: int
    total_extent: int
    pinned: bool = True
    weight_bytes: int = 0
    peak_device_bytes: int = 0
    max_slice_bytes: int = 0
    dense_slices: bool = True
    in_host_bytes: int = 0
    out_host_bytes: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    sliced_input_tids: List[str] = field(default_factory=list)
    host_output_tids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "HostStagedSpec":
        unknown = sorted(set(record) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"host-staged spec: unknown field(s) {unknown}")
        return cls(**record)


# -- which op, which axis, how long a slice ----------------------------------------------------


def _unreadable_argument(attributes: Mapping[str, Any]) -> Optional[str]:
    """The first argument no slice can be shown to read as the whole does; a memory format moves no value."""
    named = [(str(i), a) for i, a in enumerate(attributes.get("args") or ())]
    named += [(k, a) for k, a in (attributes.get("kwargs") or {}).items() if k != "memory_format"]
    for name, arg in named:
        if isinstance(arg, (list, tuple)) or (isinstance(arg, dict) and arg.get("type") not in _READABLE):
            return name
    return None


def _why_not_elementwise(op_type: str, op: Optional[Mapping[str, Any]]) -> Optional[str]:
    """None where `op` is cut in one pass, else the reason it is not."""
    if op_type not in _ELEMENTWISE:
        return "not a one-pass elementwise op"
    if op is None:
        return None
    fewest, most, mandatory = _ELEMENTWISE[op_type]
    attributes = op.get("attributes") or {}
    read, made = len(set(op.get("input_tensor_ids") or ())), len(op.get("output_tensor_ids") or ())
    if not fewest <= len(op.get("input_tensor_ids") or ()) <= most or not read or made != 1:
        return f"it reads {read} tensor(s) and makes {made}"
    unreadable = _unreadable_argument(attributes)
    if unreadable is not None:
        return f"its argument {unreadable!r} is of no kind a slice can read"
    for name, position in mandatory:
        op_argument(attributes, name, position, op=op_type)
    if op_type == "aten::div":
        mode = optional_argument(attributes, "rounding_mode", None)
        mode = mode.get("value") if isinstance(mode, dict) else mode
        if mode not in (None, "trunc", "floor"):
            return f"its rounding_mode is {mode!r}"
    return None


def can_split_host_staged(op_type: str, op_spec: Optional[Mapping[str, Any]] = None,
                          shapes: Optional[Mapping[str, Sequence[int]]] = None) -> bool:
    """Whether a slice of `op_type`'s output needs only the same slice of its inputs. `op_spec`, the graph's op: its
    arguments are read too. `shapes`: its output has an axis to cut."""
    if _why_not_elementwise(op_type, op_spec) is not None:
        return False
    if op_spec is None or shapes is None:
        return True
    return any(int(n) > 1 for n in shapes[op_spec["output_tensor_ids"][0]])


def _known(table: Mapping[str, Any], tid: str, what: str) -> Any:
    if tid not in table:
        raise RuntimeError(f"ZERO FALLBACK: host-staged split: no {what} given for tensor {tid!r}")
    return table[tid]


class _Chain:
    """The ops `order[first:end]` cut along the axis `from_end` places from the last: what is read in slices, what is
    read whole, what leaves for the host, and what the card holds during a slice."""

    def __init__(self, dag: Mapping[str, Any], shapes: Mapping[str, Sequence[int]], widths: Mapping[str, int],
                 protected: Sequence[str]):
        self.dag, self.shapes, self.widths = dag, shapes, widths
        self.tensors, self.ops = dag["tensors"], dag["ops"]
        self.order: List[str] = list(dag["execution_order"])
        self.stored = set(_layer_partition.weight_views(dag)) | {
            t for t, meta in self.tensors.items() if meta.get("is_parameter")}
        self.owed = set(dag.get("output_tensor_ids") or ()) | set(protected)
        self.last_read: Dict[str, int] = {}
        lengths = lengths_read(dag)
        for i, uid in enumerate(self.order):
            for t in (*(self.ops[uid].get("input_tensor_ids") or ()), *lengths.get(uid, ())):
                self.last_read[t] = i

    def shape(self, tid: str) -> Sequence[int]:
        if tid in self.stored and tid not in self.shapes:
            return self.tensors[tid]["shape"]
        return _known(self.shapes, tid, "shape")

    def whole_bytes(self, tid: str) -> int:
        return int(_known(self.widths, tid, "element width")) * math.prod(int(n) for n in self.shape(tid))

    def read_as(self, tid: str, from_end: int, total: int) -> Optional[str]:
        """"sliced" or "whole": how an input of the chain is read; None where it is neither."""
        shape = self.shape(tid)
        extent = int(shape[-from_end]) if len(shape) >= from_end else 1
        if extent == total:
            return "sliced"
        return "whole" if extent == 1 else None

    def refuse(self, uid: str, required: int, budget: int, reason: str) -> HostStagedRefusal:
        return HostStagedRefusal(uid, self.ops[uid]["op_type"], int(required), int(budget), reason)

    def bytes_of_op(self, uid: str) -> int:
        op = self.ops[uid]
        read = {t for t in op.get("input_tensor_ids") or () if t not in self.stored}
        return sum(self.whole_bytes(t) for t in (*read, *(op.get("output_tensor_ids") or ())))

    def inputs(self, uids: Sequence[str], from_end: int, total: int) -> Union[Tuple[List[str], List[str]], str]:
        """(read in slices, read whole) among what the chain is fed, or the reason the axis does not cut it."""
        made: Set[str] = set()
        sliced: Dict[str, None] = {}
        whole: Dict[str, None] = {}
        for uid in uids:
            out = self.ops[uid]["output_tensor_ids"][0]
            if self.read_as(out, from_end, total) != "sliced":
                return f"its output does not carry the {total} entries of the cut axis"
            for t in self.ops[uid]["input_tensor_ids"]:
                how = "sliced" if t in made else self.read_as(t, from_end, total)
                if how is None:
                    return f"its input {t} has another extent on the cut axis"
                if t in self.stored:
                    if how == "sliced":
                        return f"its stored tensor {t} varies along the cut axis"
                elif t not in made:
                    (sliced if how == "sliced" else whole)[t] = None
            made.add(out)
        bound = _axis_bound_symbol(self.dag, uids, sliced, from_end)
        if bound is not None:
            return f"the length {bound} it reads is the cut axis' own"
        return list(sliced), list(whole)

    def host_outputs(self, uids: Sequence[str], end: int) -> List[str]:
        """What the chain makes that is read after it (`end`: the index past its last op), or owed."""
        made = [self.ops[u]["output_tensor_ids"][0] for u in uids]
        return [t for t in made if t in self.owed or self.last_read.get(t, -1) >= end]

    def peak(self, uids: Sequence[str], fed: Tuple[List[str], List[str]], leaving: Sequence[str],
             total: int, first: int) -> Callable[[int], int]:
        """slice length -> bytes the card holds at the fullest op of a slice, the weights apart: every input to the end
        of the slice, an intermediate until its last reader, an output to the end."""
        sliced, whole = fed
        steps, per_row = [], sum(self.whole_bytes(t) // total for t in sliced)
        for i, uid in enumerate(uids, start=first):
            made = {self.ops[u]["output_tensor_ids"][0] for u in uids[:i - first + 1]}
            per_row += self.whole_bytes(self.ops[uid]["output_tensor_ids"][0]) // total
            steps.append(per_row)
            done = [t for t in made if t not in leaving and self.last_read.get(t, i) == i
                    and (t in self.ops[uid]["input_tensor_ids"] or t in self.ops[uid]["output_tensor_ids"])]
            per_row -= sum(self.whole_bytes(t) // total for t in done)
        fixed = sum(self.whole_bytes(t) for t in whole)
        return lambda length: fixed + max(steps) * length


def _source_axis(source: Any, dag: Mapping[str, Any]) -> Optional[Tuple[str, int]]:
    """(tensor, axis) a symbol is the length of; None for one read from a value."""
    if isinstance(source, InputSource) and source.dim is not None:
        return source.tensor_id, source.dim
    if isinstance(source, OutputSource) and source.op_uid in dag["ops"]:
        return dag["ops"][source.op_uid]["output_tensor_ids"][source.output], source.dim
    return None


def _dims(meta: Mapping[str, Any]) -> List[Any]:
    return list((meta.get("symbolic_shape") or {}).get("dims") or meta["shape"])


def _axis_bound_symbol(dag: Mapping[str, Any], uids: Sequence[str], sliced: Any, from_end: int) -> Optional[str]:
    """A symbol the chain reads anywhere but on its cut axis and that is that axis' length: a slice would give it the
    slice's. None where there is none."""
    symbols = symbol_table(dag)
    if not symbols:
        return None
    tensors, ops = dag["tensors"], dag["ops"]
    made = [ops[u]["output_tensor_ids"][0] for u in uids]
    cut = {*sliced, *made}
    read: Set[str] = set()
    for t in dict.fromkeys([*made, *(t for u in uids for t in ops[u]["input_tensor_ids"])]):
        dims = _dims(tensors[t])
        if t in cut:
            del dims[-from_end]
        mentioned_symbols(dims, symbols, read)
    mentioned_symbols([ops[u].get("attributes") for u in uids], symbols, read)
    for sid in sorted(read):
        at = _source_axis(source_of(symbols[sid]), dag)
        if at is not None and at[0] in cut and at[1] == len(_dims(tensors[at[0]])) - from_end:
            return sid
    return None


def _longest_slice(peak: Callable[[int], int], room: int, total: int) -> int:
    """The longest slice whose peak fits `room`, 0 where not even one entry does."""
    low, high = 0, total
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if peak(mid) <= room else (low, mid - 1)
    return low


def _chain_along(chain: _Chain, first: int, last: int, from_end: int, weight_bytes_of: Callable[[str], int],
                 budget: int, pinned: bool) -> Union[HostStagedSpec, HostStagedRefusal]:
    """The longest chain from `order[first]` cut along one axis, or why its first op is not."""
    head = chain.order[first]
    out = chain.shape(chain.ops[head]["output_tensor_ids"][0])
    total = int(out[-from_end])
    best: Union[HostStagedSpec, HostStagedRefusal, None] = None
    weights = 0
    for end in range(first + 1, last + 2):
        uids, uid = chain.order[first:end], chain.order[end - 1]
        why = _why_not_elementwise(chain.ops[uid]["op_type"], chain.ops[uid])
        fed = why or chain.inputs(uids, from_end, total)
        if isinstance(fed, str):
            return best or chain.refuse(uid, chain.bytes_of_op(uid), budget, fed)
        weights += int(weight_bytes_of(uid))
        leaving = chain.host_outputs(uids, end)
        peak = chain.peak(uids, fed, leaving, total, first)
        length = _longest_slice(peak, budget - weights, total)
        if not length:
            return best or chain.refuse(uid, peak(1) + weights, budget, "one entry of the cut axis is over the budget")
        count = -(-total // length)
        length = -(-total // count)
        crossing = (*fed[0], *leaving)
        read, given = (sum(chain.whole_bytes(t) for t in part) for part in (fed[0], leaving))
        best = HostStagedSpec(
            first_op=head, last_op=uid, op_uids=uids, op_class="elementwise", split_axis=len(out) - from_end,
            num_slices=count, slice_len=length, total_extent=total, pinned=pinned, weight_bytes=weights,
            peak_device_bytes=peak(length), in_host_bytes=read, out_host_bytes=given,
            max_slice_bytes=max((chain.whole_bytes(t) // total * length for t in crossing), default=0),
            dense_slices=count == 1 or all(math.prod(chain.shape(t)[:-from_end]) <= 1 for t in crossing),
            h2d_bytes=read + sum(chain.whole_bytes(t) for t in fed[1]), d2h_bytes=given,
            sliced_input_tids=fed[0], host_output_tids=leaving)
    return best


def plan_host_staged_stretch(dag: Mapping[str, Any], first_idx: int, max_end_idx: int,
                             shapes: Mapping[str, Sequence[int]], widths: Mapping[str, int],
                             weight_bytes_of: Callable[[str], int], budget_bytes: int, *, pinned: bool = True,
                             protected: Sequence[str] = ()) -> Union[HostStagedSpec, HostStagedRefusal]:
    """The longest chain of `dag` from `execution_order[first_idx]`, no further than `max_end_idx`, that runs in slices
    from the host within `budget_bytes`; the refusal of its first op where there is none.

    `shapes`, `widths`: each tensor's extents and bytes per element at the request priced. Every axis of the first
    output is tried; the longest chain wins, then the outermost axis."""
    chain = _Chain(dag, shapes, widths, protected)
    if not 0 <= first_idx <= max_end_idx < len(chain.order):
        raise ValueError(f"host-staged split: ops {first_idx}..{max_end_idx} of {len(chain.order)}")
    head = chain.order[first_idx]
    why = _why_not_elementwise(chain.ops[head]["op_type"], chain.ops[head])
    if why:
        return chain.refuse(head, chain.bytes_of_op(head), budget_bytes, why)
    out = chain.shape(chain.ops[head]["output_tensor_ids"][0])
    found = [_chain_along(chain, first_idx, max_end_idx, len(out) - axis, weight_bytes_of, int(budget_bytes), pinned)
             for axis, extent in enumerate(out) if int(extent) > 1]
    specs = [s for s in found if isinstance(s, HostStagedSpec)]
    if specs:
        return max(specs, key=lambda s: len(s.op_uids))
    if found:
        return min(found, key=lambda r: r.required_bytes)
    return chain.refuse(head, chain.bytes_of_op(head), budget_bytes, "its output has no axis to cut")


def price_host_staged_split(spec: HostStagedSpec) -> Dict[str, int]:
    """What a planned stretch costs: the card's bytes during a slice, weights included, the host's, and the transfers.
    Values parked in pageable memory, and slices that are not one run of bytes there, cross one buffer of a slice."""
    return {"device_bytes": spec.peak_device_bytes + spec.weight_bytes,
            "host_bytes": spec.in_host_bytes + spec.out_host_bytes,
            "transit_bytes": 0 if spec.pinned and spec.dense_slices else spec.max_slice_bytes,
            "h2d_bytes": spec.h2d_bytes, "d2h_bytes": spec.d2h_bytes, "num_slices": spec.num_slices}


# -- the run ------------------------------------------------------------------------------------


def _empty_on_host(shape: Sequence[int], like: Any, pinned: bool) -> Any:
    """A host tensor of `shape` and `like`'s dtype, page-locked when asked and a card is there to read it."""
    return Tensor.empty_host(tuple(shape), like.nbx_dtype, pinned=bool(pinned) and _nbx_device.available())


def _measure(value: Any, device: Any) -> Any:
    """`value`'s shape and dtype over one element on `device`."""
    one = value
    for axis in range(value.ndim):
        one = one.narrow(axis, 0, 1)
    return to_device(one.contiguous(), device).expand(*value.shape)


class _HostTransitStage:
    """The way between host RAM and the card for one slice. A dense page-locked window crosses as it is; any other goes
    through one page-locked buffer, `uint8`, read in each slice's own dtype: a stretch that reads fp16 and writes fp32
    allocates it once. Both ways are synchronous, so the buffer is free again when a call returns."""

    def __init__(self, device: Any, max_slice_bytes: int):
        self._device, self._max = device, int(max_slice_bytes)
        self._buf: Any = None
        self.buffer_bytes = 0
        self.allocations = 0

    def _window(self, like: Any) -> Any:
        """The buffer's head as a dense tensor of `like`'s shape and dtype; it grows where `like` is larger."""
        need = int(like.nbytes())
        if not need:
            return Tensor.empty_host(tuple(like.shape), like.nbx_dtype, pinned=False)
        if self._buf is None or need > self.buffer_bytes:
            self.buffer_bytes = max(need, self._max)
            self._buf = Tensor.empty_host((self.buffer_bytes,), DType.uint8, pinned=_nbx_device.available())
            self.allocations += 1
        width = need // like.numel()
        bits = self._buf.host_view()[:need].view("c16" if width == 16 else f"u{width}")     # numpy has no u16
        return Tensor.from_numpy(bits.reshape(tuple(like.shape)), dtype=like.nbx_dtype, device="cpu")

    def stage_to_device(self, view: Any) -> Any:
        """A slice of an input, dense, on the device."""
        if not is_parked(view, self._device):
            return to_device(view, self._device).contiguous()
        if not (view.is_pinned and view.is_contiguous()):
            view = self._window(view).copy_(view)
        return to_device(view, self._device)

    def copy_from_device(self, part: Any, place: Any) -> None:
        """A slice of an output into its place in host RAM."""
        crosses = is_parked(place, self._device) and not is_parked(part, self._device)
        if crosses and not (place.is_pinned and place.is_contiguous()):
            part = self._window(part).copy_(part)
        place.copy_(part)


def _tid_of(tensors: Mapping[str, Any], name: str) -> str:
    """The tensor a segment's input name stands for: a seam's is the tensor itself, a component input's has a prefix."""
    return name if name in tensors and not name.startswith("input::") else f"input::{name}"


def _names_only_measured(dag: Mapping[str, Any], sub: Mapping[str, Any]) -> FrozenSet[str]:
    """The names `sub` is fed for a length alone: no op reads them, and no symbol is one of their values."""
    read = {t for u in sub["execution_order"] for t in sub["ops"][u].get("input_tensor_ids") or ()}
    sources = [source_of(info) for info in symbol_table(sub).values()]
    valued = {s.tensor_id for s in sources if isinstance(s, InputSource) and s.dim is None}
    tids = {n: _tid_of(dag["tensors"], n) for n in sub.get("segment_input_names") or ()}
    return frozenset(n for n, t in tids.items() if not {t, f"input::{n}"} & (read | valued))


def _slice_graph(dag: Dict[str, Any], spec: HostStagedSpec, index: int, outputs: Sequence[str]) -> Dict[str, Any]:
    """The chain as a graph of its own whose cut axis has the length of the slice it is fed: that axis of every value
    carrying it is the symbol `_SLICE_SYMBOL`, bound from the first input read in slices."""
    segment = _layer_partition.Segment(index=index, first_op=spec.first_op, last_op=spec.last_op,
                                       op_count=len(spec.op_uids))
    sub = dict(_layer_partition.build_segment_graph(dag, segment, pass_ops=spec.op_uids, outputs=outputs))
    tensors = sub["tensors"] = dict(sub["tensors"])
    from_end = _from_end(dag, spec)
    fed = [t if t in tensors and t.startswith("input::") else f"input::{t}" for t in spec.sliced_input_tids]
    cut = {"type": "symbol", "symbol_id": _SLICE_SYMBOL, "id": _SLICE_SYMBOL}
    for tid in (*fed, *(t for u in spec.op_uids for t in dag["ops"][u]["output_tensor_ids"])):
        dims = _dims(tensors[tid])
        dims[-from_end] = dict(cut)
        tensors[tid] = {**tensors[tid], "symbolic_shape": {**(tensors[tid].get("symbolic_shape") or {}), "dims": dims}}
    context = dict(sub.get("symbolic_context") or {})
    symbols = dict(context.get("symbols") or {})
    read = mentioned_symbols([sub["ops"], [_dims(m) for m in tensors.values()]], symbols)
    axis = len(_dims(tensors[fed[0]])) - from_end
    context["symbols"] = {**{s: info for s, info in symbols.items() if s in read}, _SLICE_SYMBOL: {
        "source": f"{fed[0]}::dim_{axis}", "trace_value": spec.slice_len, "constraints": {}}}
    sub["symbolic_context"] = context
    return sub


def _from_end(dag: Mapping[str, Any], spec: HostStagedSpec) -> int:
    first = dag["ops"][spec.first_op]["output_tensor_ids"][0]
    return len(_dims(dag["tensors"][first])) - spec.split_axis


class HostStagedSplitter:
    """Runs one planned chain, a slice at a time, through the engine's executor."""

    def __init__(self, dag: Dict[str, Any], spec: HostStagedSpec, make_executor: Callable[[Dict[str, Any], Any], Any],
                 lender: Any = None, *, segment_index: int = 0):
        """`make_executor(graph, lender)`: an executor of the chain's graph that borrows what `lender` holds."""
        bound = _axis_bound_symbol(dag, spec.op_uids, spec.sliced_input_tids, _from_end(dag, spec))
        if bound is not None or not spec.sliced_input_tids:
            raise RuntimeError(f"host-staged split: {spec.first_op}..{spec.last_op} is not cut along axis "
                               f"{spec.split_axis} on this graph: {bound or 'no input'} carries the cut axis' length")
        self._dag, self._spec, self._make, self._lender = dag, spec, make_executor, lender
        self._index = segment_index
        self._from_end = _from_end(dag, spec)
        self._extra: List[str] = []
        self._ex: Any = None
        self._measured: FrozenSet[str] = frozenset()
        self._transit: Optional[_HostTransitStage] = None

    @property
    def outputs(self) -> List[str]:
        return [*self._spec.host_output_tids, *self._extra]

    def also_hand_out(self, tid: str) -> None:
        """Give `tid`, a value the chain makes and does not hand out, back with its outputs."""
        made = {t for u in self._spec.op_uids for t in self._dag["ops"][u]["output_tensor_ids"]}
        if tid in made and tid not in self.outputs:
            self._extra.append(tid)
            self.unload(keep_compiled=False)
            self._ex = None                       # its graph is built again with it among the outputs

    def unload(self, *, keep_compiled: bool) -> None:
        self._transit = None
        if self._ex is not None:
            self._ex.unload_weights(keep_compiled=keep_compiled)

    def drop_executor(self) -> None:
        self.unload(keep_compiled=False)
        self._ex = None

    def run(self, inputs: Mapping[str, Any], *args: Any, weights: Optional[Tuple[str, str]] = None,
            **kwargs: Any) -> Dict[str, Any]:
        """{tensor id: whole value in host RAM} of the chain's outputs. `inputs`: by segment input name.
        `weights`: the (container, component) its stored tensors are loaded from."""
        if self._ex is None:
            graph = _slice_graph(self._dag, self._spec, self._index, self.outputs)
            self._measured = _names_only_measured(self._dag, graph)
            self._ex = self._make(graph, self._lender)
        ex, tensors = self._ex, self._dag["tensors"]
        by_tid = {_tid_of(tensors, n): n for n in inputs}
        missing = [t for t in self._spec.sliced_input_tids if t not in by_tid]
        if missing:
            raise RuntimeError(f"host-staged split: {self._spec.first_op}..{self._spec.last_op} is not fed {missing}")
        sliced = {by_tid[t]: inputs[by_tid[t]] for t in self._spec.sliced_input_tids}
        extents = {n: int(x.shape[-self._from_end]) for n, x in sliced.items()}
        total = next(iter(extents.values()))
        if set(extents.values()) != {total}:
            raise RuntimeError(f"host-staged split: the inputs read in slices differ on the cut axis: {extents}")
        device = getattr(ex, "device", None)
        whole = self._read_whole(inputs, sliced, device)
        self._transit = self._transit or _HostTransitStage(device, self._spec.max_slice_bytes)
        done: Dict[str, Any] = {}
        if weights is not None:
            ex.load_weights(*weights)
        try:
            for start in range(0, total, self._spec.slice_len):
                length = min(self._spec.slice_len, total - start)
                feed = {n: self._transit.stage_to_device(x.narrow(x.ndim - self._from_end, start, length))
                        for n, x in sliced.items()}
                self._write(done, ex.run({**whole, **feed}, *args, **kwargs), total, start, length)
        finally:
            ex.unload_weights(keep_compiled=True)
        return done

    def _read_whole(self, inputs: Mapping[str, Any], sliced: Mapping[str, Any], device: Any) -> Dict[str, Any]:
        """What each slice reads whole, on the device; an input read for a length alone is one element of its shape."""
        return {n: _measure(x, device) if n in self._measured and hasattr(x, "shape") else to_device(x, device)
                for n, x in inputs.items() if n not in sliced}

    def _write(self, done: Dict[str, Any], made: Mapping[str, Any], total: int, start: int, length: int) -> None:
        """Each output of a slice into its place in the whole value, which waits in host RAM."""
        for tid in self.outputs:
            part = made[output_key(self._dag["tensors"].get(tid), tid)]
            axis = part.ndim - self._from_end
            if tid not in done:
                shape = [int(n) for n in part.shape]
                shape[axis] = total
                done[tid] = _empty_on_host(shape, part, self._spec.pinned)
            self._transit.copy_from_device(part, done[tid].narrow(axis, start, length))


class HostStagedPiece(SlicedPiece):
    """One piece of a streamed component, run in slices staged from host RAM."""

    def __init__(self, dag: Dict[str, Any], holder: Any, spec: Union[HostStagedSpec, Mapping[str, Any]],
                 make_executor: Callable[[Dict[str, Any], Any], Any]):
        """`dag`: the component's graph as Prism cut it. `holder`: the piece's own executor, whose weights the slices
        borrow. `spec`: the plan's stretch (`HostStagedSpec`, or its record)."""
        self._holder = holder
        self._spec = spec if isinstance(spec, HostStagedSpec) else HostStagedSpec.from_dict(spec)
        order = list(dag["execution_order"])
        first, last = order.index(self._spec.first_op), order.index(self._spec.last_op)
        if order[first:last + 1] != list(self._spec.op_uids):
            raise RuntimeError(f"host-staged piece: the plan's ops of {self._spec.first_op}..{self._spec.last_op} are "
                               f"not this graph's")
        self._full = dag
        self._splitter = HostStagedSplitter(dag, self._spec, make_executor, holder,
                                            segment_index=int(self._dag["segment_index"]))
        self._last_run: Dict[str, Any] = {}
        self._loaded = False
        self._nbx: Optional[Tuple[str, str]] = None

    def protect_tensor_id(self, tid: str) -> None:
        self._splitter.also_hand_out(tid)
        self._holder.protect_tensor_id(tid)

    # -- interceptors: none runs on a slice ----------------------------------------------------

    def _refuse_op_types(self, interceptors: Mapping[str, Any]) -> None:
        inside = {self._full["ops"][u]["op_type"] for u in self._spec.op_uids}
        hit = sorted(t for t in interceptors if t in inside)
        if hit:
            raise RuntimeError(
                f"host-staged piece: an interceptor for {hit} would run on slices inside the stretch "
                f"{self._spec.first_op}..{self._spec.last_op}; an interceptor keeps its own state across calls, and a "
                f"slice is not the call it was written for")

    def register_triton_interceptors(self, interceptors: Dict[str, Any]) -> None:
        self._refuse_op_types(interceptors)
        self._holder.register_triton_interceptors(interceptors)

    def register_op_interceptors(self, interceptors: Dict[str, Any]) -> None:
        self._refuse_op_types(interceptors)
        self._holder.register_op_interceptors(interceptors)

    def register_op_uid_interceptors(self, interceptors: Dict[str, Any], groups=(), planned=()) -> None:
        """Those of the ops outside the stretch go to the holder. One the PLAN tiles inside it is refused: the budget
        was accepted without it. One derived from the whole graph's liveness (an in-place reuse, a proxy chain) is not
        registered: its proof does not hold for a slice, and the slices run those ops as the graph writes them."""
        inside = set(self._spec.op_uids)
        hit = sorted(u for u in planned if u in inside and u in interceptors)
        if hit:
            raise RuntimeError(f"host-staged piece: the plan tiles {hit[:4]} inside the stretch "
                               f"{self._spec.first_op}..{self._spec.last_op}, which runs in slices from the host")
        outside = {u: f for u, f in interceptors.items() if u not in inside}
        if outside:
            self._holder.register_op_uid_interceptors(
                outside, groups=[g for g in groups if g and g[0] not in inside],
                planned=[u for u in planned if u in outside])

    def drop_op_uid_interceptors(self, op_uids) -> int:
        inside = set(self._spec.op_uids)
        outside = [u for u in op_uids if u not in inside]
        return self._holder.drop_op_uid_interceptors(outside) if outside else 0

    # -- its life ------------------------------------------------------------------------------

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        self._splitter.unload(keep_compiled=keep_compiled)
        self._holder.unload_weights(keep_compiled=keep_compiled)
        self._loaded = False
        self._last_run = {}

    def reload_from_source_graph(self) -> None:
        """Drop the slices' executor and reload the holder under the component's new contract."""
        self._splitter.drop_executor()
        self._last_run = {}
        self._holder.reload_from_source_graph()

    def sliced_input_names(self) -> Set[str]:
        """The fed names no slice reads whole on the card: those read a slice at a time, those read for a length."""
        names = {n for n in self._dag.get("segment_input_names") or ()
                 if _tid_of(self._full["tensors"], n) in self._spec.sliced_input_tids}
        return names | _names_only_measured(self._full, self._dag)

    def release_run_tensors(self) -> None:
        self._last_run = {}
        self._holder.release_run_tensors()

    def run(self, feed: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if not self._loaded:
            raise RuntimeError("host-staged piece: run before load_weights")
        self._last_run = self._splitter.run(feed, *args, weights=self._nbx, **kwargs)
        meta = self._dag.get("tensors") or {}
        lost = [t for t in self._dag.get("output_tensor_ids") or () if t not in self._last_run]
        if lost:
            raise RuntimeError(f"host-staged piece: the stretch did not make its output(s) {lost}")
        return {output_key(meta.get(t), t): self._last_run[t] for t in self._dag.get("output_tensor_ids") or ()}
