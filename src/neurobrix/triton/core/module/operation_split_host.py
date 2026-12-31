"""A stretch of a streamed component run in slices whose whole values stay in host RAM.

Rung 3 of the memory ladder: a chain of ops whose inputs and outputs do not fit the card together reads each input a
slice at a time from the host, and writes each output back there. `RULES` says what a slice of each op reads:
its own share of each input (elementwise, matrix products, embeddings, normalizations by row, attention, joins, and the
views that keep the cut axis whole); a window with its halo (convolutions, paddings, upsamplings), placed in the frame
of the whole axis by `_windows`; or the statistics of the whole input, taken in a first pass over it (group norm,
softmax and reductions over the cut axis), which only the first op of a chain does. `plan_host_staged_stretch` cuts the
chain and prices it, `HostStagedSplitter` runs it, `HostStagedPiece` is the piece `LayerStreamingStrategy` holds.
Each slice goes through the engine's own executor on a graph of the chain (`build_segment_graph`) whose cut axis is a
length of its own, so an op computes here exactly what it computes whole. An op this file does not cut is refused by
name (`HostStagedRefusal`).

The Triton branch's, Torch-free (RED_LINES.md lines 16-22); `neurobrix.pytorch.core.module.operation_split_host` is
the PyTorch branch's."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
import os
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import nbxtensor
from nbxtensor import Tensor, device as _nbx_device
from nbxtensor.dtype import DType, parse_dtype
from nbxtensor.io import ShardMaps

from neurobrix.core.optim.passes.dead_causal_mask import CAUSAL_FROM_MASK
from neurobrix.core.runtime.expert_files import locate, resolved_cache_path
from neurobrix.core.runtime.graph_executor import output_key
from neurobrix.core.runtime.op_arguments import op_argument, optional_argument
from neurobrix.core.runtime.symbols import (
    InputSource, OutputSource, lengths_read, mentioned_symbols, source_of, symbol_table)
from neurobrix.core.runtime.symexpr import SHAPE, ExpressionError, evaluate
from neurobrix.core.runtime.tied_weights import ties_of
from neurobrix.triton.core.module.operation_split_host_rules import (
    ATTENTION, BANDED, BATCH_NORMS, EFFICIENT_ATTENTION, ELEMENTWISE, GROUP_NORMS, PADS,
    PURE_VIEWS, REDUCTIONS, RESHAPES, RULES, SCALES, SIZES, SOFTMAXES, UPSAMPLES, NoCut, OpCut, asked_by, keys_axis,
    reduced_axes, sizes_follow)
from neurobrix.triton.mapped_pages import read_mapped_tensor
from neurobrix.triton.prism import layer_partition as _layer_partition
from neurobrix.triton.strategies.chunked_piece import SlicedPiece
from neurobrix.triton.strategies.tiled_norm import group_norm_apply, norm_statistics_of_slices
from neurobrix.triton.strategies.value_parking import is_parked, to_device
from neurobrix.triton.weight_loader import stored_dtype_in_compute

__all__ = ["HostStagedSpec", "HostStagedRefusal", "can_split_host_staged", "plan_host_staged_stretch",
           "price_host_staged_split", "HostStagedSplitter", "HostStagedPiece"]

#: the kinds of argument whose value a slice reads as the whole does
_READABLE = frozenset({"tensor", "scalar", "dtype", "device", "layout", "none", "symbol", "add", "sub", "mul", "neg",
                       "mod", "floordiv", "truediv"})
_SLICE_SYMBOL = "host_staged_slice"
_CAUSAL_ROWS = "host_staged_causal"
_WINDOW = "host_staged_window"
_GATHER = "host_staged_gather"


class _Beyond(NoCut):
    """A slice of the op reads more than its share: only a chain of windows takes it."""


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
    """One chain, the axis it is cut along and what a slice of it holds. `split_axis` is the first op's output's.
    `cuts`: for every value a slice reads or makes, [axis, unit], `unit` entries of that axis per entry of the cut, or
    None for one that is whole in each slice. `banded_tids`: the stored matrices read from the host in slices too.
    `dense_slices`: every slice read from the host or written to it is one run of bytes there. `windows`: for a chain
    with halos, how the window of each op is placed (`_read_window`); its cut is counted on the last op's output, every
    unit of `cuts` is 1, and `slice_len` and `total_extent` are entries of that output."""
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
    cuts: Dict[str, Optional[List[int]]] = field(default_factory=dict)
    banded_tids: List[str] = field(default_factory=list)
    windows: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "HostStagedSpec":
        unknown = sorted(set(record) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"host-staged spec: unknown field(s) {unknown}")
        return cls(**record)


# -- which op, which axis, how long a slice ----------------------------------------------------


def _unreadable_argument(attributes: Mapping[str, Any], lists: bool) -> Optional[str]:
    """The first argument no slice can be shown to read as the whole does; a memory format moves no value. `lists`: the
    op's own arguments hold some (sizes, normalized axes)."""
    named = [(str(i), a) for i, a in enumerate(attributes.get("args") or ())]
    named += [(k, a) for k, a in (attributes.get("kwargs") or {}).items() if k != "memory_format"]
    for name, arg in named:
        if isinstance(arg, (list, tuple)):
            readable = lists
        else:
            readable = not isinstance(arg, dict) or arg.get("type") in _READABLE or (
                lists and arg.get("type") in ("list", "tensor_tuple"))
        if not readable:
            return name
    return None


def _why_not_one_pass(op_type: str, op: Optional[Mapping[str, Any]]) -> Optional[str]:
    """None where `op` is cut in one pass along some axis, as far as its call says; else the reason it is not."""
    if op_type not in RULES:
        return "not a one-pass elementwise op"
    if op is None:
        return None
    attributes = op.get("attributes") or {}
    if op_type in ELEMENTWISE:
        fewest, most, mandatory = ELEMENTWISE[op_type]
        read, made = len(set(op.get("input_tensor_ids") or ())), len(op.get("output_tensor_ids") or ())
        if not fewest <= len(op.get("input_tensor_ids") or ()) <= most or not read or made != 1:
            return f"it reads {read} tensor(s) and makes {made}"
    else:
        mandatory = ()
    if not op.get("input_tensor_ids") or not op.get("output_tensor_ids"):
        return "it reads or makes no tensor"
    unreadable = _unreadable_argument(attributes, op_type not in ELEMENTWISE)
    if unreadable is not None:
        return f"its argument {unreadable!r} is of no kind a slice can read"
    for name, position in mandatory:
        op_argument(attributes, name, position, op=op_type)
    if op_type == "aten::div":
        mode = optional_argument(attributes, "rounding_mode", None)
        mode = mode.get("value") if isinstance(mode, dict) else mode
        if mode not in (None, "trunc", "floor"):
            return f"its rounding_mode is {mode!r}"
    if op_type in BATCH_NORMS:
        training = op_argument(attributes, "training", 5, op=op_type)
        if training is not False:
            return f"its training is {training!r}: its statistics are the whole batch's"
        for name, position in (("running_mean", 3), ("running_var", 4)):
            if optional_argument(attributes, name, position) is None:
                return f"it has no {name}: its statistics are the whole batch's"
    if op_type in ATTENTION:
        dropout = optional_argument(attributes, *ATTENTION[op_type][1])
        if dropout:
            return f"its dropout is {dropout!r}"
    return None


def can_split_host_staged(op_type: str, op_spec: Optional[Mapping[str, Any]] = None,
                          shapes: Optional[Mapping[str, Sequence[int]]] = None) -> bool:
    """Whether a slice of `op_type`'s output needs only a slice of its inputs, or the whole of some. `op_spec`, the
    graph's op: its arguments are read too. `shapes`: its output has an axis to cut."""
    if _why_not_one_pass(op_type, op_spec) is not None:
        return False
    if op_spec is None or shapes is None:
        return True
    for axis, unit in _axes_of(op_spec, lambda t: _known(shapes, t, "shape")):
        try:
            asked_by(op_spec, lambda t: _known(shapes, t, "shape"), axis, unit)
            return True
        except NoCut:
            continue
    return op_type in REDUCTIONS and bool(_axes_reduced_whole(op_spec, lambda t: _known(shapes, t, "shape")))


def _axes_reduced_whole(op: Mapping[str, Any], shape_of: Callable[[str], Sequence[int]]) -> List[int]:
    """The axes of a reduction's input that it goes over and that have entries to read apart."""
    shape = shape_of(op["input_tensor_ids"][0])
    try:
        return [a for a in reduced_axes(op, len(shape)) if int(shape[a]) > 1]
    except NoCut:
        return []


def _axes_of(op: Mapping[str, Any], shape_of: Callable[[str], Sequence[int]]) -> List[Tuple[int, int]]:
    """(axis, unit) an op's first output may be cut along, as the first op of a chain."""
    out = [int(n) for n in shape_of(op["output_tensor_ids"][0])]
    units = {1: None}
    if op["op_type"] == "aten::pixel_shuffle":
        units[optional_argument(op.get("attributes") or {}, "upscale_factor", 1)] = None
    return [(axis, unit) for axis, extent in enumerate(out) for unit in units
            if isinstance(unit, int) and extent > unit and extent % unit == 0]


def _known(table: Mapping[str, Any], tid: str, what: str) -> Any:
    if tid not in table:
        raise RuntimeError(f"ZERO FALLBACK: host-staged split: no {what} given for tensor {tid!r}")
    return table[tid]


class _Chain:
    """A graph as the planner reads it: its order, what is stored, what is owed, who reads a value last."""

    def __init__(self, dag: Mapping[str, Any], shapes: Mapping[str, Sequence[int]], widths: Mapping[str, int],
                 protected: Sequence[str], beside: Optional[Mapping[str, int]] = None,
                 casts: Optional[Mapping[str, Mapping[str, int]]] = None):
        self.dag, self.shapes, self.widths = dag, shapes, widths
        self.beside, self.casts = beside or {}, casts or {}
        self.tensors, self.ops = dag["tensors"], dag["ops"]
        self.order: List[str] = list(dag["execution_order"])
        self.views = _layer_partition.weight_views(dag)
        self.stored = set(self.views) | {t for t, meta in self.tensors.items() if meta.get("is_parameter")}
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

    def number(self, node: Any) -> int:
        """A number of an op's call at the request priced: written out, or an expression of the lengths fed."""
        def length(sid: str, _node: Any) -> int:
            at = _source_axis(source_of(symbol_table(self.dag).get(sid)), self.dag)
            if at is None or at[0] not in self.shapes:
                raise NoCut(f"its call reads the symbol {sid}, which is no length known here")
            return int(self.shapes[at[0]][at[1]])
        try:
            return int(evaluate(node, length, SHAPE))
        except ExpressionError as error:
            raise NoCut(f"its call says {node!r}, not a number: {error}") from error

    def whole_bytes(self, tid: str) -> int:
        return int(_known(self.widths, tid, "element width")) * math.prod(int(n) for n in self.shape(tid))

    def refuse(self, uid: str, required: int, budget: int, reason: str) -> HostStagedRefusal:
        return HostStagedRefusal(uid, self.ops[uid]["op_type"], int(required), int(budget), reason)

    def bytes_of_op(self, uid: str) -> int:
        op = self.ops[uid]
        read = {t for t in op.get("input_tensor_ids") or () if t not in self.stored}
        return sum(self.whole_bytes(t) for t in (*read, *(op.get("output_tensor_ids") or ())) if t not in self.stored)

    def makes_a_weight(self, uid: str) -> bool:
        """Whether an op only looks at stored tensors another way (`layer_partition.weight_views`)."""
        made = self.ops[uid].get("output_tensor_ids") or ()
        return bool(made) and all(t in self.views for t in made)

    def named(self, tid: str) -> str:
        roots = self.views[tid][1] if tid in self.views else ()
        return f"{tid} (of {', '.join(roots)})" if roots else tid

    def band_source(self, tid: str) -> Optional[str]:
        """The parameter whose entries `tid` holds as they are, or with its two axes swapped; None for another view."""
        if tid not in self.views:
            return tid
        uid, roots = self.views[tid]
        op = self.ops[uid]
        attributes = op.get("attributes") or {}
        swaps = len(self.shape(tid)) == 2 and (op["op_type"] == "aten::t" or op["op_type"] == "aten::transpose" and (
            op_argument(attributes, "dim0", 1, op=op["op_type"]) - op_argument(attributes, "dim1", 2, op=op["op_type"])
        ) % 2 == 1)
        return roots[0] if swaps and list(op["input_tensor_ids"]) == roots[:1] else None


class _Cutting:
    """Ops of a chain cut along one axis, taken in order: what each tensor is cut along (`cuts`: (axis, unit), None for
    one that is whole), what is fed in slices, what is fed whole, and which stored matrices are read in bands."""

    def __init__(self, chain: _Chain, total: int, banding: bool):
        self.chain, self.total, self.banding = chain, total, banding
        self.uids: List[str] = []
        self.cuts: Dict[str, Optional[Tuple[int, int]]] = {}
        self.made: Set[str] = set()
        self.sliced: List[str] = []
        self.whole: List[str] = []
        self.banded: List[str] = []
        self.kept: Set[str] = set()              # the stored tensors a slice loads whole
        self.causal_bytes = 0                    # of the causal rows fed to a slice, per entry of the cut
        self.row_bytes: Dict[str, int] = {}      # an op's own, beside its tensors, per entry
        self.two_pass: Set[str] = set()          # the ops whose `row_bytes` are their casts too
        self.statistics: Optional[str] = None    # the input read whole, a slice at a time, before the chain runs
        self.statistic_bytes = 0                 # what that first pass keeps beside the values of the chain

    def add(self, uid: str, only: Optional[Tuple[int, int]] = None) -> None:
        """Take the next op; `NoCut` says why it is not cut with the others. `only`: the one cut tried."""
        chain, op = self.chain, self.chain.ops[uid]
        if chain.makes_a_weight(uid):
            owed = [t for t in op["output_tensor_ids"] if t in chain.owed]
            if owed:
                raise NoCut(f"it hands out {chain.named(owed[0])}, a view of a weight")
            self.uids.append(uid)
            return
        why = _why_not_one_pass(op["op_type"], op)
        if why:
            raise NoCut(why)
        reason: Optional[NoCut] = None
        for axis, unit in ([only] if only else self._candidates(op)):
            try:
                self.commit(uid, self._checked(uid, op, axis, unit))
                return
            except NoCut as no:
                reason = no if reason is None or isinstance(no, _Beyond) else reason
        raise reason or NoCut(f"its output does not carry the {self.total} entries of the cut axis")

    def _candidates(self, op: Mapping[str, Any]) -> List[Tuple[int, int]]:
        """The axes of an op's output that may carry on its inputs' cut, the same place from the last first."""
        out = [int(n) for n in self.chain.shape(op["output_tensor_ids"][0])]
        known = [(t, self.cuts[t]) for t in op["input_tensor_ids"] if self.cuts.get(t)]
        units = {cut[1] for _, cut in known} or {1}
        if op["op_type"] == "aten::pixel_shuffle":
            factor = optional_argument(op.get("attributes") or {}, "upscale_factor", 1)
            units |= {u * factor for u in units if isinstance(factor, int)}
        elif op["op_type"] in RESHAPES:
            units |= {n // self.total for n in out if n % self.total == 0}
        places = {len(self.chain.shape(t)) - cut[0] for t, cut in known}
        found = [(axis, unit) for axis, n in enumerate(out) for unit in sorted(units) if n == self.total * unit]
        return sorted(found, key=lambda c: len(out) - c[0] not in places)

    def _checked(self, uid: str, spec: Mapping[str, Any], axis: int, unit: int) -> OpCut:
        op = asked_by(spec, self.chain.shape, axis, unit, self.chain.number)
        if op.window:
            raise _Beyond(f"a slice of it reads a window of {op.read[0]} wider than its share")
        return self._agreed(op)

    def _agreed(self, op: OpCut) -> OpCut:
        """`op`, where what it asks is what the chain has."""
        chain = self.chain
        if op.two_pass and self.made:
            raise NoCut("it reads the whole of its input before it makes a slice: a chain starts with it")
        for t in op.read:
            cut = op.asked[t]
            if t in self.cuts and self.cuts[t] != cut:
                raise NoCut(f"its input {t} is needed {'whole' if cut is None else 'along another axis'}, and the "
                             f"chain has it {'whole' if self.cuts[t] is None else 'in slices'}")
            if t in chain.stored:
                self._check_stored(op, t, cut)
        for t in op.unread:
            if t in chain.owed or t in chain.last_read:
                raise NoCut(f"its output {t} is read, and no slice makes a part of it")
        return op

    def _check_stored(self, op: OpCut, tid: str, cut: Optional[Tuple[int, int]]) -> None:
        source = self.chain.band_source(tid)
        if cut is None:
            if source in {self.chain.band_source(t) for t in self.banded} or tid in self.banded:
                raise NoCut(f"it needs the whole of {self.chain.named(tid)}, read in bands")
            return
        varies = f"its stored tensor {self.chain.named(tid)} varies along the cut axis"
        if not self.banding or op.kind not in BANDED or source is None:
            raise NoCut(varies)
        if tid not in self.chain.widths:
            raise NoCut(f"{varies}, and no element width is given for it")
        roots = {r for t in self.kept for r in (self.chain.views[t][1] if t in self.chain.views else (t,))}
        if source in roots:
            raise NoCut(f"{varies}, and another op needs the whole of it")

    def commit(self, uid: str, op: OpCut) -> None:
        for t in op.read:
            if t in self.chain.stored and op.asked[t] is None:
                self.kept.add(t)
            elif t not in self.cuts:
                (self.whole if op.asked[t] is None else self.sliced).append(t)
                if t in self.chain.stored:
                    self.banded.append(t)
                self.cuts[t] = op.asked[t]
        for t in op.made:
            if t not in op.unread:
                self.cuts[t] = op.asked[t]
                self.made.add(t)
        self.causal_bytes += op.causal_keys * op.unit
        if op.kind == EFFICIENT_ATTENTION:                # the zeros both branches make for its second output
            self.row_bytes[uid] = (math.prod(op.out[:-1]) // self.total
                                   * int(_known(self.chain.widths, op.made[0], "element width")))
        elif op.two_pass:                        # its slice in fp32, beside two values computed from it
            self.row_bytes[uid] = 3 * 4 * math.prod(op.out) // self.total
            self.two_pass.add(uid)
            self.statistics = op.read[0]
            if op.kind in SOFTMAXES:            # two values kept, two of a slice, and what puts them together
                self.statistic_bytes = 6 * 4 * (math.prod(op.out) // op.extent)
        self.uids.append(uid)

    def why_not_bound(self) -> Optional[str]:
        """Why no slice's length can be read from what the chain is fed; None where it can."""
        bound = _axis_bound_symbol(self.chain.dag, self.uids, self.cuts)
        if bound is not None:
            return f"the length {bound} it reads is the cut axis' own"
        if self.made and not any(self.cuts[t][1] == 1 for t in self.sliced):
            return "no input of the chain carries the cut axis"
        return None

    def only_moves(self) -> bool:
        return all(self.chain.makes_a_weight(u) or self.chain.ops[u]["op_type"] in PURE_VIEWS for u in self.uids)

    def host_outputs(self, end: int) -> List[str]:
        """What the chain makes that is read after it (`end`: the index past its last op), or owed."""
        return [t for u in self.uids for t in self.chain.ops[u]["output_tensor_ids"] if t in self.made
                and (t in self.chain.owed or self.chain.last_read.get(t, -1) >= end)]

    def weights(self, weight_bytes_of: Callable[[str], int]) -> int:
        """The stored bytes a slice loads: those of the ops, less the matrices read in bands."""
        total = 0
        for uid in self.uids:
            op = self.chain.ops[uid]
            held = {*op["input_tensor_ids"], *op["output_tensor_ids"]}
            banded = sum(self.chain.whole_bytes(t) for t in self.banded if t in held)
            total += max(0, int(weight_bytes_of(uid)) - banded)
        return total

    def copies(self, uid: str) -> Tuple[int, Dict[str, int], int]:
        """What an op holds beside its values (`beside`): (the casts of its operands a slice reads whole, {operand read in
        slices: its cast, whole}, the rest, whole)."""
        left, whole, cut = self.chain.beside.get(uid, 0), 0, {}
        for t, size in self.chain.casts.get(uid, {}).items():
            size = min(size, left)
            left -= size
            if self.cuts.get(t):
                cut[t] = size
            else:
                whole += size
        return whole, cut, left

    def peak(self, leaving: Sequence[str], first: int) -> Callable[[int], int]:
        """slice length -> bytes the card holds at the fullest op of a slice, the weights apart: every input to the end
        of the slice, an intermediate until its last reader, an output to the end."""
        chain, total = self.chain, self.total
        entry = {t: chain.whole_bytes(t) // total for t, cut in self.cuts.items() if cut}
        fixed = self.statistic_bytes + sum(chain.whole_bytes(t) for t, cut in self.cuts.items() if cut is None)
        per_row = sum(entry[t] for t in self.sliced) + self.causal_bytes
        steps, live = [], set()
        for i, uid in enumerate(self.uids, start=first):
            op = chain.ops[uid]
            new = {t for t in op["output_tensor_ids"] if t in entry and t in self.made}
            live |= new
            per_row += sum(entry[t] for t in new)
            whole, cut, rest = self.copies(uid)
            own, copied = self.row_bytes.get(uid, 0), -(-(sum(cut.values()) + rest) // total)
            steps.append((whole, per_row + (max(own, copied) if uid in self.two_pass else own + copied)))
            done = {t for t in live if t not in leaving and chain.last_read.get(t, i) <= i}
            per_row -= sum(entry[t] for t in done)
            live -= done
        return lambda length: fixed + max(whole + row * length for whole, row in steps)

    def entries(self) -> int:
        """The entries of the cut: a slice's length is counted in them."""
        return self.total

    def longest(self, leaving: Sequence[str], first: int, room: int) -> Tuple[int, int]:
        """(slices, entries of each) for the longest slice whose peak fits `room`; (0, 0) where one entry does not."""
        length = _longest_slice(self.peak(leaving, first), room, self.total)
        count = -(-self.total // length) if length else 0
        return count, -(-self.total // count) if count else 0

    def crossing(self, leaving: Sequence[str], length: int) -> Tuple[int, int]:
        """(bytes read in slices from the host over the whole run, bytes of the largest slice that crosses)"""
        whole = self.chain.whole_bytes
        return (sum(map(whole, self.sliced)),
                max((whole(t) // self.total * length for t in (*self.sliced, *leaving) if self.cuts[t]), default=0))


# -- the windows of a chain with halos ----------------------------------------------------------

_Window = Tuple[int, int]


def _extent_made(step: Mapping[str, Any], n: int) -> int:
    """The entries of the cut axis an op with a halo makes from `n`."""
    if step["kind"] == "reach":
        return (n + 2 * step["pad"] - step["reach"] - 1) // step["stride"] + 1
    if step["kind"] == "pad":
        return n + step["left"] + step["right"]
    return step["size"] if step["size"] is not None else math.floor(n * step["scale"])


def _extents(steps: Sequence[Mapping[str, Any]], fed: Mapping[str, int]) -> Dict[str, int]:
    """The entries of the cut axis of each value of the chain, from those of its inputs."""
    found = dict(fed)
    for step in steps:
        shares = {found[t] / unit for t, unit in step["reads"].items()}
        if len(shares) != 1 or shares != {int(min(shares))}:
            raise RuntimeError(f"host-staged split: the inputs of {step['op']} differ on the cut axis: "
                               f"{ {t: found[t] for t in step['reads']} }")
        share = int(shares.pop())
        if step.get("of") not in (None, share):
            raise RuntimeError(f"ZERO FALLBACK: host-staged split: {step['op']} was planned on {step['of']} entries of "
                               f"the cut axis, which its sizes are read from, and is fed {share}")
        found.update({t: share * unit if step["kind"] == "units" else _extent_made(step, share)
                      for t, unit in step["made"].items()})
    return found


def _samples(step: Mapping[str, Any], window: _Window, n: int,
             made: int) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """The entries of `n` that those of `window` of `made` are read from, counted on the whole axis in fp32 as ATen
    does (`UpSample.h`): (the entry, None, None), or the two around it and the share of the second."""
    at = np.arange(*window, dtype=np.float32)
    ratio = np.float32(1.0 / step["scale"]) if step["scale"] else np.float32(n) / np.float32(made)
    if step["how"] != "linear":
        at = at + np.float32(0.5) if step["how"] == "exact" else at
        return np.minimum(np.floor(at * ratio).astype(np.int64), n - 1), None, None
    if step["align"]:
        at = at * (np.float32(n - 1) / np.float32(made - 1) if made > 1 else np.float32(0))
    else:
        at = np.maximum((at + np.float32(0.5)) * ratio - np.float32(0.5), np.float32(0))
    low = np.minimum(np.floor(at).astype(np.int64), n - 1)
    return low, np.minimum(low + 1, n - 1), (at - low).astype(np.float32)


def _read_window(step: Mapping[str, Any], window: _Window, n: int, made: int) -> Tuple[_Window, _Window]:
    """(what an op reads of the `n` entries of its input to make `window` of its `made`, what it makes of it): run on a
    part, it also makes entries the part's own edges are padded for, which are right nowhere and nobody reads."""
    lo, hi = window
    if step["kind"] == "reach":
        stride = step["stride"]
        first = max(0, lo - -(-step["pad"] // stride))              # an output whose own step starts inside the axis
        start = min(first * stride, (n - 1) // stride * stride)
        stop = max(start + 1, min(n, (hi - 1) * stride - step["pad"] + step["reach"] + 1))
        return (start, stop), (start // stride, start // stride + _extent_made(step, stop - start))
    if step["kind"] == "pad":
        left, right = step["left"], step["right"]
        start, stop = min(max(0, lo - left), n - 1), max(1, min(n, hi - left))
        if step["mode"] == "reflect" and stop - start <= max(left, right):
            stop = min(n, start + max(left, right) + 1)             # a part holds what its own edges mirror
            start = max(0, stop - max(left, right) - 1)
        return (start, stop), (start, stop + left + right)
    low, high, _ = _samples(step, window, n, made)
    return (int(low.min()), int((low if high is None else high).max()) + 1), window


def _hull(one: Optional[_Window], other: _Window) -> _Window:
    return other if one is None else (min(one[0], other[0]), max(one[1], other[1]))


@dataclass
class _Part:
    """One slice of a chain on the cut axis: what the card holds of each value (`held`), what each op reads of its input
    (`reads`, by (op, tensor)), and what is written of each output."""
    held: Dict[str, _Window]
    reads: Dict[Tuple[str, str], _Window]
    written: Dict[str, _Window]


def _windows(steps: Sequence[Mapping[str, Any]], extents: Mapping[str, int], outputs: Sequence[str], start: int,
             stop: int) -> _Part:
    """The slice `start`..`stop` of the last op's output: each output's own share of it, and back from there, what each
    op needs of what is before it."""
    total = extents[next(iter(steps[-1]["made"]))]
    written = {t: (start * extents[t] // total, stop * extents[t] // total) for t in outputs}
    needed = {t: w for t, w in written.items() if w[0] < w[1]}
    held: Dict[str, _Window] = {}
    reads: Dict[Tuple[str, str], _Window] = {}
    for step in reversed(steps):
        window: Optional[_Window] = None
        for t in step["made"]:
            if t in needed:
                window = _hull(window, needed[t])
        made = next(iter(step["made"]))
        if window is None:                       # nobody reads it for this slice: an op still makes one entry
            at = start * extents[made] // total
            window = (at, at + 1)
        if step["kind"] == "units":
            unit = step["made"][made]
            first, last = window[0] // unit, -(-window[1] // unit)
            found = {t: (first * u, last * u) for t, u in step["reads"].items()}
            window = (first * unit, last * unit)
        else:
            source = next(iter(step["reads"]))
            found = {}
            found[source], window = _read_window(step, window, extents[source], extents[made])
        held.update(dict.fromkeys(step["made"], window))
        for t, w in found.items():
            reads[step["op"], t] = w
            needed[t] = _hull(needed.get(t), w)
    fed = {t for step in steps for t in step["reads"]} - set(held)
    held.update({t: needed[t] for t in fed})
    return _Part(held, reads, written)


class _WindowCutting(_Cutting):
    """A chain cut along one axis whose ops may have halos: each value is held on a window of its own (`steps`)."""

    def __init__(self, chain: _Chain, total: int, banding: bool):
        super().__init__(chain, total, banding)
        self.steps: List[Dict[str, Any]] = []

    def _candidates(self, op: Mapping[str, Any]) -> List[Tuple[int, int]]:
        known = {len(self.chain.shape(t)) - self.cuts[t][0] for t in op["input_tensor_ids"] if self.cuts.get(t)}
        rank = len(self.chain.shape(op["output_tensor_ids"][0]))
        return sorted(_axes_of(op, self.chain.shape), key=lambda c: rank - c[0] not in known)

    def _checked(self, uid: str, spec: Mapping[str, Any], axis: int, unit: int) -> OpCut:
        op = asked_by(spec, self.chain.shape, axis, unit, self.chain.number)
        if op.causal_keys:
            raise NoCut("it is causal along the cut axis, whose windows are no rows of its triangle")
        step = {"op": uid, **(op.window or {"kind": "units"}),
                "reads": {t: op.asked[t][1] for t in op.read if op.asked[t]},
                "made": {t: op.asked[t][1] for t in op.made if op.asked.get(t)}}
        if self.made and not any(t in self.cuts for t in step["reads"]):
            raise NoCut("nothing it reads is cut in the chain yet: its slices would be placed by nothing")
        if op.window and sizes_follow(spec):
            step["of"] = op.shape(op.read[0])[axis]
        op.window = step
        op.asked = {t: (cut[0], 1) if cut else None for t, cut in op.asked.items()}
        return self._agreed(op)

    def commit(self, uid: str, op: OpCut) -> None:
        super().commit(uid, op)
        self.steps.append(op.window)

    def extents(self) -> Dict[str, int]:
        return {t: int(self.chain.shape(t)[cut[0]]) for t, cut in self.cuts.items() if cut}

    def parts(self, leaving: Sequence[str], length: int, some: bool = False) -> List[_Part]:
        """The slices of `length` entries of the last output; `some`: those of its edges and a few between."""
        extents = self.extents()
        total = extents[next(iter(self.steps[-1]["made"]))]
        starts: Iterable[int] = range(0, total, length)
        if some and len(starts) > 9:
            starts = sorted({starts[i * (len(starts) - 1) // 8] for i in range(9)} | {starts[1], starts[-2]})
        cut = [t for t in leaving if self.cuts[t]]
        return [_windows(self.steps, extents, cut, s, min(s + length, total)) for s in starts]

    def entries(self) -> int:
        return self.extents()[next(iter(self.steps[-1]["made"]))]

    def peak(self, leaving: Sequence[str], first: int) -> Callable[[int], int]:
        held = self.held_bytes(leaving)
        return lambda length: max(held(part) for part in self.parts(leaving, length))

    def longest(self, leaving: Sequence[str], first: int, room: int) -> Tuple[int, int]:
        """As its parent's, found on some slices and held to on all: their windows are not all as wide."""
        total, held, peak = self.entries(), self.held_bytes(leaving), self.peak(leaving, first)
        length = _longest_slice(lambda n: max(map(held, self.parts(leaving, n, some=True))), room, total)
        while length:
            count = -(-total // length)
            length = -(-total // count)
            if peak(length) <= room:
                return count, length
            length -= max(1, length // 16)
        return 0, 0

    def crossing(self, leaving: Sequence[str], length: int) -> Tuple[int, int]:
        extents, parts = self.extents(), self.parts(leaving, length)
        entry = {t: self.chain.whole_bytes(t) // n for t, n in extents.items()}
        read = [entry[t] * (p.held[t][1] - p.held[t][0]) for p in parts for t in self.sliced]
        given = [entry[t] * (b - a) for p in parts for t, (a, b) in p.written.items()]
        return sum(read), max((*read, *given), default=0)

    def held_bytes(self, leaving: Sequence[str]) -> Callable[[_Part], int]:
        """slice -> bytes the card holds at its fullest op, the weights apart: as `peak`, each value on its window, and
        for the length of an op the copies of what it reads of a wider one."""
        chain, extents = self.chain, self.extents()
        entry = {t: chain.whole_bytes(t) // extents[t] for t in extents}
        fixed = self.statistic_bytes + sum(chain.whole_bytes(t) for t, cut in self.cuts.items() if cut is None)
        index = {uid: i for i, uid in enumerate(chain.order)}

        def size(part: _Part) -> int:
            span = {t: entry[t] * (b - a) for t, (a, b) in part.held.items()}
            now = fixed + sum(span[t] for t in self.sliced)
            most, live = now, set()
            for step in self.steps:
                uid, made = step["op"], next(iter(step["made"]))
                live |= set(step["made"])
                new = sum(span[t] for t in step["made"])
                rows = part.held[made][1] - part.held[made][0]
                beside = self.row_bytes.get(uid, 0) * self.total // extents[made] * rows
                if step["kind"] == "resample":
                    gathered = entry[next(iter(step["reads"]))] * rows
                    beside += max(gathered, 3 * gathered - new if step["how"] == "linear" else 0) + 24 * rows
                else:
                    beside += sum(entry[t] * (b - a) for t in step["reads"]
                                  for a, b in [part.reads[uid, t]] if (a, b) != part.held[t])
                whole, cut, rest = self.copies(uid)
                copied = -(-rest * rows // extents[made])
                for t, size in cut.items():
                    a, b = part.reads[uid, t]
                    copied += -(-size * (b - a) // extents[t])
                now += new
                most = max(most, now + whole + (max(beside, copied) if uid in self.two_pass else beside + copied))
                done = {t for t in live if t not in leaving and chain.last_read.get(t, -1) <= index[uid]}
                now -= sum(span[t] for t in done)
                live -= done
            return most
        return size


def _source_axis(source: Any, dag: Mapping[str, Any]) -> Optional[Tuple[str, int]]:
    """(tensor, axis) a symbol is the length of; None for one read from a value."""
    if isinstance(source, InputSource) and source.dim is not None:
        return source.tensor_id, source.dim
    if isinstance(source, OutputSource) and source.op_uid in dag["ops"]:
        return dag["ops"][source.op_uid]["output_tensor_ids"][source.output], source.dim
    return None


def _dims(meta: Mapping[str, Any]) -> List[Any]:
    return list((meta.get("symbolic_shape") or {}).get("dims") or meta["shape"])


def _value(number: float) -> Dict[str, Any]:
    return {"type": "scalar", "value": number}


def _with_argument(op: Mapping[str, Any], name: str, position: int, change: Callable[[Any], Any]) -> Mapping[str, Any]:
    """`op` with one argument rewritten wherever its call says it."""
    attributes = dict(op.get("attributes") or {})
    args, kwargs = list(attributes.get("args") or ()), dict(attributes.get("kwargs") or {})
    if len(args) > position:
        args[position] = change(args[position])
    for held in (kwargs, attributes):
        if name in held:
            held[name] = change(held[name])
    return {**op, "attributes": {**attributes, "args": args, "kwargs": kwargs}}


def _entry_set(at: int, value: Any) -> Callable[[Any], Any]:
    """A list argument with `value` as its entry `at`; one that is not said stays."""
    def change(raw: Any) -> Any:
        entries = raw["value"] if isinstance(raw, dict) and "value" in raw else raw
        if not isinstance(entries, (list, tuple)) or not at < len(entries):
            return raw
        entries = list(entries)
        entries[at] = value
        return {**raw, "value": entries} if isinstance(raw, dict) else entries
    return change


def _with_size(op: Mapping[str, Any], axis: int, rank: int, size: Any,
               padded: Sequence[int] = (0, 0)) -> Mapping[str, Any]:
    """`op` with `size` written where its call writes the length of its output's `axis`, of `rank`, and `padded` where
    it writes what it adds there."""
    kind = op["op_type"]
    if kind in SIZES:
        return _with_argument(op, *SIZES[kind], _entry_set(axis, size))
    if kind == "aten::native_group_norm":
        # its count of samples; the entries it is told each channel has are nobody's in a chain of two passes
        return _with_argument(op, *(("N", 3) if axis == 0 else ("HxW", 5)), lambda _: size if axis == 0 else _value(1))
    if kind in UPSAMPLES and axis > 1:
        # a slice has its entries of the cut axis already: the op leaves that one as it is
        axes, _, position = UPSAMPLES[kind]
        op = _with_argument(op, "output_size", 1, _entry_set(axis - 2, size))
        if isinstance(optional_argument(op["attributes"], "scale_factors", position), (list, tuple)):
            return _with_argument(op, "scale_factors", position, _entry_set(axis - 2, 1.0))
        return _with_argument(op, SCALES[axes][axis - 2], position + axis - 2,
                              lambda raw: None if raw is None else _value(1.0))
    if kind in PADS:
        name, at = PADS[kind][0], 2 * (rank - 1 - axis)
        for side in (0, 1):
            op = _with_argument(op, name, 1, _entry_set(at + side, padded[side]))
    return op


def _axis_bound_symbol(dag: Mapping[str, Any], uids: Sequence[str],
                       cuts: Mapping[str, Optional[Sequence[int]]]) -> Optional[str]:
    """A symbol the chain reads anywhere but on its cut axis and that is that axis' length: a slice would give it the
    slice's. None where there is none."""
    symbols = symbol_table(dag)
    if not symbols:
        return None
    tensors, ops = dag["tensors"], dag["ops"]
    read: Set[str] = set()
    for t in dict.fromkeys(t for u in uids for t in (*ops[u]["input_tensor_ids"], *ops[u]["output_tensor_ids"])):
        dims = _dims(tensors[t])
        if cuts.get(t):
            del dims[cuts[t][0]]
        mentioned_symbols(dims, symbols, read)
    for u in uids:
        made = ops[u]["output_tensor_ids"][0]
        op = _with_size(ops[u], cuts[made][0], len(_dims(tensors[made])), 0) if cuts.get(made) else ops[u]
        mentioned_symbols(op.get("attributes"), symbols, read)
    for sid in sorted(read):
        at = _source_axis(source_of(symbols[sid]), dag)
        if at is not None and cuts.get(at[0]) and at[1] == cuts[at[0]][0]:
            return sid
    return None


def _longest_slice(peak: Callable[[int], int], room: int, total: int) -> int:
    """The longest slice whose peak fits `room`, 0 where not even one entry does."""
    low, high = 0, total
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if peak(mid) <= room else (low, mid - 1)
    return low


def _spec_of(cutting: _Cutting, leaving: Sequence[str], count: int, length: int, peak: int, weights: int, axis: int) -> HostStagedSpec:
    """The plan of a chain in `count` slices of `length` entries, whose card bytes are priced."""
    chain, uids = cutting.chain, cutting.uids
    kinds = {chain.ops[u]["op_type"] for u in uids}
    windows = getattr(cutting, "steps", [])
    one_way = "windows" if windows else "elementwise" if kinds <= set(ELEMENTWISE) else "one_pass"
    read, largest = cutting.crossing(leaving, length)
    first_pass = chain.whole_bytes(cutting.statistics) if cutting.statistics else 0
    given = sum(map(chain.whole_bytes, leaving))
    return HostStagedSpec(
        first_op=uids[0], last_op=uids[-1], op_uids=list(uids), op_class="two_pass" if first_pass else one_way,
        split_axis=axis, num_slices=count, slice_len=length, total_extent=cutting.entries(),
        weight_bytes=weights, peak_device_bytes=peak, in_host_bytes=sum(map(chain.whole_bytes, cutting.sliced)),
        out_host_bytes=given, max_slice_bytes=largest,
        dense_slices=count == 1 or all(t not in chain.views and math.prod(chain.shape(t)[:cutting.cuts[t][0]]) <= 1
                                       for t in (*cutting.sliced, *leaving) if cutting.cuts[t]),
        h2d_bytes=read + first_pass + sum(map(chain.whole_bytes, cutting.whole)) + cutting.causal_bytes * cutting.total,
        d2h_bytes=given, sliced_input_tids=list(cutting.sliced), host_output_tids=list(leaving),
        cuts={t: list(c) if c else None for t, c in cutting.cuts.items()}, banded_tids=list(cutting.banded),
        windows=list(windows))


def _reduced_whole(chain: _Chain, first: int, head: int, axis: int, weight_bytes_of: Callable[[str], int],
                   budget: int) -> Union[HostStagedSpec, HostStagedRefusal]:
    """A reduction over `axis` of its input, which its output does not have: its statistic is taken from every slice of
    the input, and the output is whole on the card."""
    uid = chain.order[head]
    x, out = chain.ops[uid]["input_tensor_ids"][0], chain.ops[uid]["output_tensor_ids"][0]
    if x in chain.stored:
        return chain.refuse(uid, chain.bytes_of_op(uid), budget, f"it reads {chain.named(x)}, a stored tensor")
    cutting = _Cutting(chain, int(chain.shape(x)[axis]), False)
    cutting.uids, cutting.made = chain.order[first:head + 1], {out}
    cutting.cuts, cutting.sliced, cutting.statistics = {x: (axis, 1), out: None}, [x], x
    why = cutting.why_not_bound()
    if why:
        return chain.refuse(uid, chain.bytes_of_op(uid), budget, why)
    entry, weights = chain.whole_bytes(x) // cutting.total, cutting.weights(weight_bytes_of)
    beside = 3 * 8 * math.prod(chain.shape(out))     # the running value, a slice's, and the two put together
    _, cut, rest = cutting.copies(uid)               # it reads one tensor, its input
    narrowed = entry * chain.widths[out] // chain.widths[x] if chain.widths[out] < chain.widths[x] else 0
    entry += max(narrowed, -(-(sum(cut.values()) + rest) // cutting.total))     # a slice in the dtype it is reduced in
    length = _longest_slice(lambda n: entry * n + beside, budget - weights, cutting.total)
    if not length:
        return chain.refuse(uid, entry + beside + weights, budget, "one entry of the cut axis is over the budget")
    count = -(-cutting.total // length)
    length = -(-cutting.total // count)
    return _spec_of(cutting, cutting.host_outputs(head + 1), count, length, entry * length + beside, weights, axis)


def _chain_along(chain: _Chain, first: int, head: int, last: int, cut: Tuple[int, int], banding: bool,
                 weight_bytes_of: Callable[[str], int], budget: int,
                 windows: bool = False) -> Union[HostStagedSpec, HostStagedRefusal]:
    """The longest chain from `order[first]` cut along `cut`, (axis, unit) of what `order[head]` makes, its first op
    that reads more than weights; or why that op is not cut. `windows`: its ops may read a halo, and every value is
    held on a window of its own; a chain is tried so where an op stops the one whose values are cut alike."""
    out = chain.shape(chain.ops[chain.order[head]]["output_tensor_ids"][0])
    cutting = (_WindowCutting if windows else _Cutting)(chain, int(out[cut[0]]) // cut[1], banding)
    best: Union[HostStagedSpec, HostStagedRefusal, None] = None
    for i in range(first, last + 1):
        uid = chain.order[i]
        try:
            cutting.add(uid, cut if i == head else None)
        except _Beyond as no:
            if banding:
                return best or chain.refuse(uid, chain.bytes_of_op(uid), budget, str(no))
            wide = _chain_along(chain, first, head, last, cut, banding, weight_bytes_of, budget, windows=True)
            longer = isinstance(wide, HostStagedSpec) and best is not None and len(wide.op_uids) > len(best.op_uids)
            return wide if best is None or longer else best
        except NoCut as no:
            return best or chain.refuse(uid, chain.bytes_of_op(uid), budget, str(no))
        why = cutting.why_not_bound()
        if why:
            return best or chain.refuse(uid, chain.bytes_of_op(uid), budget, why)
        if cutting.only_moves():
            continue
        weights, leaving = cutting.weights(weight_bytes_of), cutting.host_outputs(i + 1)
        peak = cutting.peak(leaving, first)
        count, length = cutting.longest(leaving, first, budget - weights)
        if not length:
            why = "one entry of the cut axis is over the budget"
            for how, stored in ((" beside its stored ", cutting.kept), (", read in bands: ", cutting.banded)):
                why += how + ", ".join(sorted(map(chain.named, stored))) if stored else ""
            return best or chain.refuse(uid, peak(1) + weights, budget, why)
        best = _spec_of(cutting, leaving, count, length, peak(length), weights, cut[0])
    return best or chain.refuse(chain.order[head], chain.bytes_of_op(chain.order[head]), budget, "it only moves values")


def plan_host_staged_stretch(dag: Mapping[str, Any], first_idx: int, max_end_idx: int,
                             shapes: Mapping[str, Sequence[int]], widths: Mapping[str, int],
                             weight_bytes_of: Callable[[str], int], budget_bytes: int, *,
                             protected: Sequence[str] = (), beside: Optional[Mapping[str, int]] = None,
                             casts: Optional[Mapping[str, Mapping[str, int]]] = None
                             ) -> Union[HostStagedSpec, HostStagedRefusal]:
    """The longest chain of `dag` from `execution_order[first_idx]`, no further than `max_end_idx`, that runs in slices
    from the host within `budget_bytes`; the refusal of its first op where there is none.

    `beside`: {op: bytes it holds beside its values when it runs whole}, the copies of its operands among them, which
    `casts` states apart: {op: {tensor: bytes of its cast}}. A slice holds its share of what it reads in slices.
    `shapes`, `widths`: each tensor's extents and bytes per element at the request priced. Every axis of the first
    output is tried; the longest chain wins, then the outermost axis. Where none fits with the stored tensors whole on
    the card, a stored matrix may be read from the host in bands of the cut axis."""
    chain = _Chain(dag, shapes, widths, protected, beside, casts)
    if not 0 <= first_idx <= max_end_idx < len(chain.order):
        raise ValueError(f"host-staged split: ops {first_idx}..{max_end_idx} of {len(chain.order)}")
    budget = int(budget_bytes)
    head = next((i for i in range(first_idx, max_end_idx + 1) if not chain.makes_a_weight(chain.order[i])), None)
    if head is None:
        return chain.refuse(chain.order[first_idx], 0, budget, "it only moves values")
    uid = chain.order[head]
    why = _why_not_one_pass(chain.ops[uid]["op_type"], chain.ops[uid])
    if why:
        return chain.refuse(uid, chain.bytes_of_op(uid), budget, why)
    refused: List[HostStagedRefusal] = []
    for banding in (False, True):
        found = [_chain_along(chain, first_idx, head, max_end_idx, cut, banding, weight_bytes_of, budget)
                 for cut in _axes_of(chain.ops[uid], chain.shape)]
        specs = [s for s in found if isinstance(s, HostStagedSpec)]
        if specs:
            return max(specs, key=lambda s: len(s.op_uids))
        refused += found
    if chain.ops[uid]["op_type"] in REDUCTIONS:
        for axis in _axes_reduced_whole(chain.ops[uid], chain.shape):
            whole = _reduced_whole(chain, first_idx, head, axis, weight_bytes_of, budget)
            if isinstance(whole, HostStagedSpec):
                return whole
            refused.append(whole)
    if refused:
        return min(refused, key=lambda r: (r.required_bytes <= budget, r.required_bytes))
    return chain.refuse(uid, chain.bytes_of_op(uid), budget, "its output has no axis to cut")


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


def _to_transposed(value: Any) -> Any:
    return value.transpose(0, 1)


def _queries_are_last(attributes: Mapping[str, Any]) -> bool:
    """Which keys row i of a causal attention reads where it has fewer queries than keys: this branch's kernels read
    the queries as the last of the keys (bottom-right)."""
    return True


def _read_stored(holder: Any, nbx_path: str, component: str, key: str) -> Any:
    """One weight in host RAM, in the dtype the component's load would hold it in."""
    span = locate(nbx_path, component, {key})[key]
    value = read_mapped_tensor(ShardMaps(), span.shard, span.offset, span.shape, span.dtype, device="cpu")
    held = stored_dtype_in_compute(value.nbx_dtype, parse_dtype(holder.dtype))
    if held == value.nbx_dtype:
        return value
    return value.to(dtype=DType.float32).to(dtype=held)


def _banded_on_host(dag: Mapping[str, Any], tid: str, holder: Any, nbx_path: str, component: str) -> Any:
    """A stored matrix read in bands, whole in host RAM: the parameter, or its transposed view."""
    maker = next((op for op in dag["ops"].values() if tid in (op.get("output_tensor_ids") or ())), None)
    param = maker["input_tensor_ids"][0] if maker else tid
    name = dag["tensors"][param].get("weight_name") or param.removeprefix("param::")
    path = resolved_cache_path(nbx_path, getattr(holder, "_cache_path", None))
    key = ties_of(path, component).get(name, name)
    index = os.path.join(path, "components", component, "weights_index.json")
    with open(index, encoding="utf-8") as f:
        entry = json.load(f)["tensors"].get(key)
    if entry is None:
        raise RuntimeError(f"ZERO FALLBACK: host-staged split: component {component!r} stores no weight {key!r}, which "
                           f"{tid} is read from in bands (its index: {index})")
    if str(getattr(holder, "quantize_weights", None) or "none").strip().lower() != "none":
        raise RuntimeError(f"ZERO FALLBACK: host-staged split: weight {key!r} is quantized at its load "
                           f"({holder.quantize_weights}), and a band is read as it is stored")
    value = _read_stored(holder, path, component, key)
    return _to_transposed(value) if maker else value


def _entries(unit: int) -> Dict[str, Any]:
    """The length of a slice, `unit` entries of an axis per entry of the cut."""
    one = {"type": "symbol", "symbol_id": _SLICE_SYMBOL, "id": _SLICE_SYMBOL}
    return one if unit == 1 else {"type": "mul", "left": one, "right": unit}


def _causal_rows(dag: Mapping[str, Any], spec: HostStagedSpec) -> Dict[str, Tuple[str, Tuple[int, int], bool]]:
    """{attention op: (its K, its rows' (axis, unit), whether its queries are the last of its keys)} for the causal ones
    cut along their rows: a slice's rows are not the first ones, so it is fed their own part of the triangle."""
    found = {}
    for uid in spec.op_uids:
        op = dag["ops"][uid]
        if op["op_type"] not in ATTENTION:
            continue
        cut, attributes = spec.cuts[op["output_tensor_ids"][0]], op.get("attributes") or {}
        rank = len(_dims(dag["tensors"][op["output_tensor_ids"][0]]))
        if cut[0] == rank - 2 and optional_argument(attributes, *ATTENTION[op["op_type"]][2]):
            found[uid] = (op_argument(attributes, "key", 1, op=op["op_type"])["tensor_id"], tuple(cut),
                          _queries_are_last(attributes))
    return found


def _with_causal_rows(sub: Dict[str, Any], uid: str, key: str, unit: int) -> None:
    """`uid` reading its causal rows from an input of their own, in place of the flag."""
    name = f"{_CAUSAL_ROWS}::{uid}"
    tid, op = f"input::{name}", sub["ops"][uid]
    (mask_name, mask_at), _, (causal_name, causal_at) = ATTENTION[op["op_type"]]
    attributes = {k: v for k, v in op["attributes"].items() if k not in (CAUSAL_FROM_MASK, causal_name)}
    args, kwargs = list(attributes.get("args") or ()), dict(attributes.get("kwargs") or {})
    kwargs.pop(mask_name, None)
    if causal_name in kwargs:
        kwargs[causal_name] = {"type": "scalar", "value": False}
    if len(args) > causal_at:
        args[causal_at] = {"type": "scalar", "value": False}
    args[mask_at:mask_at + 1] = [{"type": "tensor", "tensor_id": tid}]
    read = list(op["input_tensor_ids"])
    sub["ops"] = {**sub["ops"], uid: {**op, "input_tensor_ids": [*read[:3], tid, *read[3:]],
                                      "attributes": {**attributes, "args": args, "kwargs": kwargs}}}
    keys = sub["tensors"][key]
    axis = keys_axis(attributes)
    sub["tensors"][tid] = {
        "tensor_id": tid, "shape": [1, keys["shape"][axis]], "dtype": "bool", "device": keys.get("device"),
        "producer_op_uid": None, "output_index": None, "consumer_op_uids": [uid], "is_parameter": False,
        "is_input": True, "weight_name": None, "input_name": name, "output_name": None,
        "symbolic_shape": {"dims": [_entries(unit), _dims(keys)[axis]]}}
    sub["input_tensor_ids"] = [*sub["input_tensor_ids"], tid]
    sub["segment_input_names"] = [*sub["segment_input_names"], name]


def _without_bands(dag: Dict[str, Any], spec: HostStagedSpec) -> Tuple[Dict[str, Any], List[str]]:
    """The graph with the matrices read in bands as values made before the chain, and the chain's ops without the views
    that made them: no slice loads those weights."""
    if not spec.banded_tids:
        return dag, list(spec.op_uids)
    banded = set(spec.banded_tids)
    gone = {u for u, op in dag["ops"].items() if banded & set(op.get("output_tensor_ids") or ())}
    tensors = {t: {**meta, "is_parameter": False, "weight_name": None, "producer_op_uid": None} if t in banded else meta
               for t, meta in dag["tensors"].items()}
    return ({**dag, "tensors": tensors, "ops": {u: op for u, op in dag["ops"].items() if u not in gone},
             "execution_order": [u for u in dag["execution_order"] if u not in gone]},
            [u for u in spec.op_uids if u not in gone])


_Key = Tuple[str, ...]


def _numbers_of(part: _Part, narrowed: Sequence[Tuple[str, str]]) -> Dict[_Key, int]:
    """The numbers a slice of a chain of windows writes in its graph: the length held of each value, and where, in what
    is held of its input, an op reads."""
    found: Dict[_Key, int] = {("held", t): b - a for t, (a, b) in part.held.items()}
    for uid, t in narrowed:
        (a, b), start = part.reads[uid, t], part.held[t][0]
        found.update({("from", uid, t): a - start, ("to", uid, t): b - start})
    return found


def _narrowed(steps: Sequence[Mapping[str, Any]], parts: Sequence[_Part]) -> Tuple[Tuple[str, str], ...]:
    """The (op, input) where some slice holds more of the input than the op reads; a resampling reads by index."""
    return tuple((step["op"], t) for step in steps if step["kind"] != "resample" for t in step["reads"]
                 if any(p.reads[step["op"], t] != p.held[t] for p in parts))


def _reading(node: Any, names: Mapping[str, str]) -> Any:
    """A record of the graph reading other tensors in place of some."""
    if isinstance(node, dict):
        return {k: _reading(v, names) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_reading(v, names) for v in node]
    return names.get(node, node) if isinstance(node, str) else node


class _WindowGraph:
    """The graph of a slice of a chain of windows, from the chain's own: a value is as long on the cut axis as what is
    held of it, an op is given the part it reads, and a resampling its entries by their place on the whole axis."""

    def __init__(self, sub: Dict[str, Any], spec: HostStagedSpec, keys: Sequence[_Key],
                 narrowed: Sequence[Tuple[str, str]]):
        self.sub, self.spec, self.narrowed = sub, spec, set(narrowed)
        self.places = {key: i for i, key in enumerate(keys)}
        self.order: List[str] = []

    def number(self, *key: str) -> Dict[str, Any]:
        sid = f"{_WINDOW}_{self.places[key]}"
        return {"type": "symbol", "symbol_id": sid, "id": sid}

    def symbols(self) -> Dict[str, Any]:
        return {f"{_WINDOW}_{i}": {"source": f"input::{_WINDOW}::val_{i}", "trace_value": 1, "constraints": {}}
                for i in self.places.values()}

    def _tensor(self, tid: str, dims: Sequence[Any], dtype: Any, like: Mapping[str, Any], maker: Optional[str],
               name: Optional[str] = None) -> str:
        self.sub["tensors"][tid] = {
            "tensor_id": tid, "shape": [n if isinstance(n, int) else 1 for n in dims], "dtype": dtype,
            "device": like.get("device"), "producer_op_uid": maker, "output_index": None if maker is None else 0,
            "consumer_op_uids": [], "is_parameter": False, "is_input": name is not None, "weight_name": None,
            "input_name": name, "output_name": None, "symbolic_shape": {"dims": list(dims)}}
        return tid

    def _feed(self, name: str, dims: Sequence[Any], dtype: Any, like: Mapping[str, Any]) -> str:
        self.sub["input_tensor_ids"] = [*self.sub["input_tensor_ids"], f"input::{name}"]
        self.sub["segment_input_names"] = [*self.sub["segment_input_names"], name]
        return self._tensor(f"input::{name}", dims, dtype, like, None, name)

    def _op(self, kind: str, name: str, read: Sequence[str], args: Sequence[Any], dims: Sequence[Any],
            like: Mapping[str, Any], **kwargs: Any) -> str:
        """One more op, before the one being placed: what it makes."""
        made = self._tensor(name, dims, like["dtype"], like, name)
        self.sub["ops"][name] = {"op_uid": name, "op_type": kind, "input_tensor_ids": list(read),
                                 "output_tensor_ids": [made], "attributes": {"args": list(args), "kwargs": kwargs}}
        self.order.append(name)
        return made

    def _part_read(self, uid: str, tid: str, held: str, axis: int) -> str:
        like = self.sub["tensors"][held]
        start, stop = self.number("from", uid, tid), self.number("to", uid, tid)
        dims = _dims(like)
        dims[axis] = {"type": "sub", "left": stop, "right": start}
        return self._op("aten::slice", f"{uid}::{_WINDOW}::{tid}", [held],
                        [{"type": "tensor", "tensor_id": held}, _value(axis), start, stop, _value(1)], dims, like)

    def _gathered(self, step: Mapping[str, Any], held: str, axis: int) -> str:
        """The input of a resampling at the entries its output reads: one for each, or two and their shares."""
        uid, like = step["op"], self.sub["tensors"][held]
        rows = self.number("held", next(iter(step["made"])))
        dims = _dims(like)
        dims[axis] = rows
        place = [1] * axis + [rows] + [1] * (len(dims) - axis - 1)

        def tensor(tid: str) -> Dict[str, Any]:
            return {"type": "tensor", "tensor_id": tid}

        def gather(side: str) -> str:
            index = self._feed(f"{_GATHER}::{uid}::{side}", [rows], "int64", like)
            return self._op("aten::index_select", f"{uid}::{_GATHER}::{side}", [held, index],
                            [tensor(held), _value(axis), tensor(index)], dims, like)

        def shared(side: str) -> str:
            value, share = gather(side), self._feed(f"{_GATHER}::{uid}::{side}_share", place, like["dtype"], like)
            return self._op("aten::mul", f"{uid}::{_GATHER}::{side}_part", [value, share],
                            [tensor(value), tensor(share)], dims, like)

        if step["how"] != "linear":
            return gather("low")
        parts = [shared("low"), shared("high")]
        return self._op("aten::add", f"{uid}::{_GATHER}::both", parts, list(map(tensor, parts)), dims, like,
                        alpha=_value(1))

    def build(self) -> Dict[str, Any]:
        steps = {step["op"]: step for step in self.spec.windows}
        for uid in self.sub["execution_order"]:
            step, op = steps.get(uid), self.sub["ops"][uid]
            names: Dict[str, str] = {}
            for t in step["reads"] if step else ():
                held, axis = t if t in op["input_tensor_ids"] else f"input::{t}", self.spec.cuts[t][0]
                if step["kind"] == "resample":
                    names[held] = self._gathered(step, held, axis)
                elif (uid, t) in self.narrowed:
                    names[held] = self._part_read(uid, t, held, axis)
            if names:
                self.sub["ops"][uid] = {**op, "input_tensor_ids": _reading(op["input_tensor_ids"], names),
                                        "attributes": _reading(op["attributes"], names)}
            self.order.append(uid)
        self.sub["execution_order"] = self.order
        self._feed(_WINDOW, [len(self.places)], "int64", {})
        return self.sub


def _slice_graph(dag: Dict[str, Any], spec: HostStagedSpec, index: int, outputs: Sequence[str],
                 keys: Sequence[_Key] = (), narrowed: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
    """The chain as a graph of its own whose cut axis has the length of the slice it is fed: that axis of every value
    carrying it is the symbol `_SLICE_SYMBOL`, bound from the first input read in slices, one for one; in a chain of
    windows, a number of the value's own among `keys`, which the slice is fed."""
    causal = _causal_rows(dag, spec)
    dag, uids = _without_bands(dag, spec)
    segment = _layer_partition.Segment(index=index, first_op=uids[0], last_op=uids[-1], op_count=len(uids))
    sub = dict(_layer_partition.build_segment_graph(dag, segment, pass_ops=uids, outputs=outputs))
    tensors = sub["tensors"] = dict(sub["tensors"])
    sub["ops"] = dict(sub["ops"])
    fed = {t: t if t in tensors and t.startswith("input::") else f"input::{t}" for t in spec.sliced_input_tids}
    windows = _WindowGraph(sub, spec, keys, narrowed) if spec.windows else None
    lengths = {t: windows.number("held", t) if windows else _entries(cut[1]) for t, cut in spec.cuts.items() if cut}
    for tid, length in lengths.items():
        for t in {tid, fed.get(tid, tid)} & set(tensors):
            dims = _dims(tensors[t])
            dims[spec.cuts[tid][0]] = length
            tensors[t] = {**tensors[t], "symbolic_shape": {**(tensors[t].get("symbolic_shape") or {}), "dims": dims}}
    padded = {step["op"]: (step["left"], step["right"]) for step in spec.windows if step["kind"] == "pad"}
    for uid in uids:
        made = dag["ops"][uid]["output_tensor_ids"][0]
        if made in lengths:
            sub["ops"][uid] = _with_size(sub["ops"][uid], spec.cuts[made][0], len(_dims(dag["tensors"][made])),
                                         lengths[made], padded.get(uid, (0, 0)))
    for uid, (key, cut, _) in causal.items():
        _with_causal_rows(sub, uid, key if key in tensors else f"input::{key}", cut[1])
    context = dict(sub.get("symbolic_context") or {})
    symbols = dict(context.get("symbols") or {})
    if windows:
        sub = windows.build()
        own = windows.symbols()
    else:
        first = next(t for t in spec.sliced_input_tids if spec.cuts[t][1] == 1)
        own = {_SLICE_SYMBOL: {"source": f"{fed[first]}::dim_{spec.cuts[first][0]}", "trace_value": spec.slice_len,
                               "constraints": {}}}
    read = mentioned_symbols([sub["ops"], [_dims(m) for m in tensors.values()]], symbols)
    context["symbols"] = {**{s: info for s, info in symbols.items() if s in read}, **own}
    sub["symbolic_context"] = context
    return sub


def _first_pass(dag: Mapping[str, Any], spec: HostStagedSpec) -> Optional[Tuple[str, str, int]]:
    """(op, its input, the axis) of the statistics taken over the whole input before a slice is made; None for a chain
    that needs none. Only the first op of a chain takes some."""
    uid = next((u for u in spec.op_uids if dag["ops"][u]["output_tensor_ids"][0] in spec.cuts), None)
    if uid is None:
        return None
    op = dag["ops"][uid]
    x, kind, attributes = op["input_tensor_ids"][0], op["op_type"], op.get("attributes") or {}
    cut = spec.cuts.get(x)
    if not cut:
        return None
    if kind in SOFTMAXES:
        over = op_argument(attributes, "dim", 1, op=kind) % len(_dims(dag["tensors"][x])) == cut[0]
    else:
        over = kind in GROUP_NORMS and cut[0] > 1 or kind in REDUCTIONS and (
            spec.cuts[op["output_tensor_ids"][0]] is None)
    return (uid, x, cut[0]) if over else None


def _on_card(value: np.ndarray, device: Any, like: Any = None) -> Any:
    """A small array of the slice on `device`, in the dtype of `like` where one is given."""
    if like is None:
        return to_device(Tensor.from_numpy(value, dtype=parse_dtype(str(value.dtype)), device="cpu"), device)
    value = Tensor.from_numpy(value.astype(np.float32), dtype=DType.float32, device="cpu")
    return to_device(value, device).to(dtype=like.nbx_dtype)


def _softmax_statistics(slices: Iterable[Any], dim: int) -> Tuple[Any, Any]:
    """(the greatest entry along `dim`, the sum of exp(x - it)) in fp32, from slices that follow each other there."""
    top = total = None
    for x in slices:
        x = x.float()
        greatest = nbxtensor.clamp(nbxtensor.amax(x, dim, keepdim=True), min=nbxtensor.finfo(DType.float32).min)
        summed = nbxtensor.sum(nbxtensor.exp(nbxtensor.sub(x, greatest)), dim, keepdim=True)
        del x                                    # before the next slice comes
        if top is None:
            top, total = greatest, summed
            continue
        new = nbxtensor.maximum(top, greatest)
        total = nbxtensor.add(nbxtensor.mul(total, nbxtensor.exp(nbxtensor.sub(top, new))),
                              nbxtensor.mul(summed, nbxtensor.exp(nbxtensor.sub(greatest, new))))
        top = new
    return top, total


def _reduction_statistics(slices: Iterable[Any], kind: str, dims: Sequence[int], keepdim: bool, count: int,
                          asked: Any = None) -> Any:
    """A reduction over all of its input, from slices of it: a float sum is held in fp32 or in the wider dtype `asked`,
    an integer one as it is; `_from_statistics` casts what is found once, to the dtype the op returns."""
    found = None
    for x in slices:
        if kind in ("aten::sum", "aten::mean"):
            narrow = (asked or x.nbx_dtype) in (DType.float16, DType.bfloat16)
            if narrow and asked:                 # its entries are those of the dtype asked, as the op casts them
                x = x.to(asked)
            part = nbxtensor.sum(x, list(dims), keepdim=keepdim, dtype=DType.float32 if narrow else asked)
            put = nbxtensor.add
        elif kind == "aten::amax":
            part, put = nbxtensor.amax(x, list(dims), keepdim=keepdim), nbxtensor.maximum
        else:
            part, put = x, nbxtensor.minimum
            for d in sorted(dims, reverse=True):
                part = nbxtensor.min(part, d, keepdim=keepdim)[0]
        del x                                    # before the next slice comes
        found = part if found is None else put(found, part)
    return nbxtensor.div(found, count) if kind == "aten::mean" else found


def _statistics_of(slices: Iterable[Any], op: Mapping[str, Any], shape: Sequence[int]) -> Any:
    """What the first pass over an op's input finds, `slices` of it on the card one at a time."""
    kind, attributes = op["op_type"], op.get("attributes") or {}
    if kind in GROUP_NORMS:
        group = op_argument(attributes, "num_groups" if kind == "aten::group_norm" else "group", GROUP_NORMS[kind][2],
                            op=kind)
        eps = optional_argument(attributes, "eps", 4 if kind == "aten::group_norm" else 7)
        return norm_statistics_of_slices(slices, int(group), 1e-5 if eps is None else float(eps))
    if kind in SOFTMAXES:
        top, total = _softmax_statistics(slices, op_argument(attributes, "dim", 1, op=kind) % len(shape))
        # a line of -inf alone sums to 0: `_safe_softmax` returns 0 there, the two others 0 / 0
        return top, nbxtensor.where(nbxtensor.eq(total, 0), nbxtensor.ones_like(total), total) if kind == "aten::_safe_softmax" else total
    dims = reduced_axes(op, len(shape))
    asked = optional_argument(attributes, "dtype", None)
    return _reduction_statistics(slices, kind, dims, bool(optional_argument(attributes, "keepdim", 2)),
                                 math.prod(shape[d] for d in dims), parse_dtype(asked) if asked else None)


def _from_statistics(op: Mapping[str, Any], found: Callable[[], Any]) -> Callable[..., Any]:
    """An op of two passes on one slice of its input: the statistics of the whole of it are `found`."""
    kind = op["op_type"]

    def norm(x: Any, *args: Any, **kwargs: Any) -> Any:
        weight, bias, group = (args[at - 1] if len(args) >= at else kwargs.get(name) for name, at in zip(
            ("weight", "bias", "num_groups" if kind == "aten::group_norm" else "group"), GROUP_NORMS[kind]))
        made = group_norm_apply(x, weight, bias, int(group), *found())
        return made[0] if kind == "aten::group_norm" else made

    def softmax(x: Any, *args: Any, **kwargs: Any) -> Any:
        last = args[1] if len(args) > 1 else kwargs.get("half_to_float" if kind == "aten::_softmax" else "dtype")
        dtype = (DType.float32 if last else None) if kind == "aten::_softmax" else last
        top, total = found()
        share = nbxtensor.div(nbxtensor.exp(nbxtensor.sub(x.float(), top)), total)
        return share.to(dtype=parse_dtype(dtype) if dtype else x.nbx_dtype)

    def reduction(x: Any, *_args: Any, **kwargs: Any) -> Any:
        dtype = kwargs.get("dtype") or (x.nbx_dtype if x.is_floating_point() else None)
        return found() if dtype is None else found().to(dtype=parse_dtype(dtype))

    of_slice = norm if kind in GROUP_NORMS else softmax if kind in SOFTMAXES else reduction
    of_slice.self_manages_dtype = of_slice is not norm     # the engine's dtype rules wrap the norm, as they do the op's
    return of_slice
class HostStagedSplitter:
    """Runs one planned chain, a slice at a time, through the engine's executor."""

    def __init__(self, dag: Dict[str, Any], spec: HostStagedSpec, make_executor: Callable[[Dict[str, Any], Any], Any],
                 lender: Any = None, *, segment_index: int = 0):
        """`make_executor(graph, lender)`: an executor of the chain's graph that borrows what `lender` holds."""
        unsaid = [t for t in (*spec.sliced_input_tids, *spec.host_output_tids) if t not in spec.cuts]
        unsaid += [t for u in spec.op_uids if not (dag["ops"][u]["output_tensor_ids"][0] in spec.cuts
                                                  or dag["ops"][u]["op_type"] in PURE_VIEWS)
                   for t in dag["ops"][u]["output_tensor_ids"][:1]]
        if unsaid:
            raise RuntimeError(f"host-staged split: the plan of {spec.first_op}..{spec.last_op} does not say how "
                               f"{unsaid} is cut")
        bound = _axis_bound_symbol(dag, spec.op_uids, spec.cuts)
        if bound is not None or not spec.sliced_input_tids:
            raise RuntimeError(f"host-staged split: {spec.first_op}..{spec.last_op} is not cut along axis "
                               f"{spec.split_axis} on this graph: {bound or 'no input'} carries the cut axis' length")
        self._dag, self._spec, self._make, self._lender = dag, spec, make_executor, lender
        self._index = segment_index
        self._causal = _causal_rows(dag, spec)
        self._extra: List[str] = []
        self._first_pass = _first_pass(dag, spec)
        self._statistics: Any = None
        self._narrowed: Tuple[Tuple[str, str], ...] = ()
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
            if tid not in self._spec.cuts or tid in self._spec.banded_tids:
                raise RuntimeError(f"host-staged split: no slice of {self._spec.first_op}..{self._spec.last_op} makes "
                                   f"a part of {tid}")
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
        tensors = self._dag["tensors"]
        by_tid = {_tid_of(tensors, n): n for n in inputs}
        missing = [t for t in self._spec.sliced_input_tids if t not in by_tid]
        if missing:
            raise RuntimeError(f"host-staged split: {self._spec.first_op}..{self._spec.last_op} is not fed {missing}")
        sliced = {by_tid[t]: inputs[by_tid[t]] for t in self._spec.sliced_input_tids}
        fed = {t: inputs[n] for t, n in by_tid.items()}
        extents, parts = self._parts_of(fed)
        ex = self._executor(parts)
        device = getattr(ex, "device", None)
        whole = self._read_whole(inputs, sliced, device)
        keys = {uid: self._keys_of(uid, fed) for uid in self._causal}
        self._transit = self._transit or _HostTransitStage(device, self._spec.max_slice_bytes)
        done: Dict[str, Any] = {}
        if self._first_pass is not None:
            self._statistics = self._taken_over(fed[self._first_pass[1]], parts)
        if weights is not None:
            ex.load_weights(*weights)
        try:
            for part in parts:
                feed = {}
                for t in self._spec.sliced_input_tids:
                    a, b = part.held[t]
                    feed[by_tid[t]] = self._transit.stage_to_device(
                        sliced[by_tid[t]].narrow(self._spec.cuts[t][0], a, b - a))
                for uid, (count, offset) in keys.items():
                    rows = np.arange(*part.held[self._dag["ops"][uid]["output_tensor_ids"][0]])[:, None]
                    feed[f"{_CAUSAL_ROWS}::{uid}"] = _on_card(np.arange(count) <= rows + offset, device)
                feed.update(self._window_feed(part, extents, fed, device))
                self._write(done, ex.run({**whole, **feed}, *args, **kwargs), extents, part)
                ex.release_run_tensors()         # the price counts one slice's values: none stays through the next
        finally:
            self._statistics = None
            ex.unload_weights(keep_compiled=True)
        return done

    def _parts_of(self, fed: Mapping[str, Any]) -> Tuple[Dict[str, int], List[_Part]]:
        """The extent of each value on the cut axis for what is fed, and the slices of the run."""
        spec = self._spec
        fed_extents = {t: int(fed[t].shape[spec.cuts[t][0]]) for t in spec.sliced_input_tids}
        if spec.windows:
            extents = _extents(spec.windows, fed_extents)
            total = extents[next(iter(spec.windows[-1]["made"]))]
            cut = [t for t in self.outputs if spec.cuts[t]]
            return extents, [_windows(spec.windows, extents, cut, start, min(start + spec.slice_len, total))
                             for start in range(0, total, spec.slice_len)]
        shares = {t: n / spec.cuts[t][1] for t, n in fed_extents.items()}
        total = next(iter(shares.values()))
        if set(shares.values()) != {total}:
            raise RuntimeError(f"host-staged split: the inputs read in slices differ on the cut axis: {shares}")
        total, units = int(total), {t: cut[1] for t, cut in spec.cuts.items() if cut}
        starts = range(0, total, spec.slice_len)
        if self._first_pass is not None and not any(spec.cuts[t] for t in self.outputs):
            starts = starts[:1]                  # the first pass has read it all: no slice makes a part of its own
        held = [{t: (start * unit, min(start + spec.slice_len, total) * unit) for t, unit in units.items()}
                for start in starts]
        return {t: total * unit for t, unit in units.items()}, [_Part(h, {}, h) for h in held]

    def _executor(self, parts: Sequence[_Part]) -> Any:
        """The executor of the chain's graph, built again where the slices no longer read what it was written for."""
        narrowed = _narrowed(self._spec.windows, parts)
        if self._ex is None or narrowed != self._narrowed:
            self.drop_executor()
            self._narrowed = narrowed
            keys = list(_numbers_of(parts[0], narrowed)) if self._spec.windows else []
            graph = _slice_graph(self._dag, self._spec, self._index, self.outputs, keys, narrowed)
            self._measured = _names_only_measured(self._dag, graph)
            self._ex = self._make(graph, self._lender)
            if self._first_pass is not None:
                uid = self._first_pass[0]
                self._ex.register_op_uid_interceptors(
                    {uid: _from_statistics(self._dag["ops"][uid], lambda: self._statistics)})
        return self._ex

    def _taken_over(self, x: Any, parts: Sequence[_Part]) -> Any:
        """The statistics of the whole of `x`, which waits in host RAM: the card holds one slice of it at a time."""
        uid, tid, axis = self._first_pass
        most, total = max(b - a for a, b in (p.held[tid] for p in parts)), int(x.shape[axis])
        return _statistics_of((self._transit.stage_to_device(x.narrow(axis, a, min(most, total - a)))
                               for a in range(0, total, most)), self._dag["ops"][uid], [int(n) for n in x.shape])

    def _window_feed(self, part: _Part, extents: Mapping[str, int], fed: Mapping[str, Any],
                     device: Any) -> Dict[str, Any]:
        """What a slice of a chain of windows is fed beside its inputs: its numbers, and the entries its resamplings
        read, counted from the first one held."""
        if not self._spec.windows:
            return {}
        numbers = np.array(list(_numbers_of(part, self._narrowed).values()), dtype=np.int64)
        found = {_WINDOW: Tensor.from_numpy(numbers, dtype=DType.int64, device="cpu")}
        like = fed[self._spec.sliced_input_tids[0]]
        for step in self._spec.windows:
            if step["kind"] != "resample":
                continue
            (source,), made = step["reads"], next(iter(step["made"]))
            low, high, share = _samples(step, part.held[made], extents[source], extents[made])
            name, first = f"{_GATHER}::{step['op']}", part.held[source][0]
            found[f"{name}::low"] = _on_card(low - first, device)
            if high is not None:
                axis = self._spec.cuts[made][0]
                place = [1] * axis + [-1] + [1] * (len(_dims(self._dag["tensors"][made])) - axis - 1)
                found[f"{name}::high"] = _on_card(high - first, device)
                found[f"{name}::low_share"] = _on_card((1 - share).reshape(place), device, like)
                found[f"{name}::high_share"] = _on_card(share.reshape(place), device, like)
        return found

    def _read_whole(self, inputs: Mapping[str, Any], sliced: Mapping[str, Any], device: Any) -> Dict[str, Any]:
        """What each slice reads whole, on the device; an input read for a length alone is one element of its shape."""
        return {n: _measure(x, device) if n in self._measured and hasattr(x, "shape") else to_device(x, device)
                for n, x in inputs.items() if n not in sliced}

    def _keys_of(self, uid: str, fed: Mapping[str, Any]) -> Tuple[int, int]:
        """(keys, offset) of a causal attention: its row i reads key j where j <= i + offset."""
        key, (axis, unit), last = self._causal[uid]
        op = self._dag["ops"][uid]
        shape = fed[key].shape if key in fed else self._dag["tensors"][key]["shape"]
        count = int(shape[keys_axis(op["attributes"])])
        if not last:
            return count, 0
        query = op_argument(op["attributes"], "query", 0, op=op["op_type"])["tensor_id"]
        rows = self._total_of(fed) * unit
        if rows > count:
            raise RuntimeError(f"ZERO FALLBACK: host-staged split: {uid} is causal over {rows} queries ({query}) and "
                               f"{count} keys: the queries must be the last of the keys")
        return count, count - rows

    def _total_of(self, fed: Mapping[str, Any]) -> int:
        first = self._spec.sliced_input_tids[0]
        axis, unit = self._spec.cuts[first]
        return int(fed[first].shape[axis]) // unit

    def _write(self, done: Dict[str, Any], made: Mapping[str, Any], extents: Mapping[str, int], part: _Part) -> None:
        """Each output of a slice into its place in the whole value, which waits in host RAM; one that is the same in
        every slice is kept from the first."""
        for tid in self.outputs:
            value, cut = made[output_key(self._dag["tensors"].get(tid), tid)], self._spec.cuts[tid]
            shape = [int(n) for n in value.shape]
            if cut is None:
                if tid not in done:
                    done[tid] = _empty_on_host(shape, value, self._spec.pinned)
                    self._transit.copy_from_device(value, done[tid])
                continue
            axis, (first, stop), (start, end) = cut[0], part.held[tid], part.written[tid]
            if axis >= len(shape):
                raise RuntimeError(f"ZERO FALLBACK: host-staged split: a slice of {stop - first} made {tid} in "
                                   f"{shape}, which has no axis {axis} to write it on: its kernel does not give the "
                                   f"plan's shape")
            if shape[axis] != stop - first:
                raise RuntimeError(f"host-staged split: a slice made {shape[axis]} entries of {tid} on its axis "
                                   f"{axis}, not {stop - first}")
            if tid not in done:
                shape[axis] = extents[tid]
                done[tid] = _empty_on_host(shape, value, self._spec.pinned)
            if start < end:
                self._transit.copy_from_device(value.narrow(axis, start - first, end - start),
                                               done[tid].narrow(axis, start, end - start))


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
        self._bands: Dict[str, Any] = {}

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

    def load_weights(self, nbx_path: Any, component: str, *args: Any, **kwargs: Any) -> Any:
        """The holder's load; where a stored matrix is read in bands, that matrix into host RAM instead: the holder
        would put the whole of it on the card, and the slices' executor loads the other weights itself."""
        if not self._spec.banded_tids:
            return super().load_weights(nbx_path, component, *args, **kwargs)
        self._nbx = (nbx_path, component)
        self._bands = {t: _banded_on_host(self._full, t, self._holder, nbx_path, component)
                       for t in self._spec.banded_tids}
        self._loaded = True

    def unload_weights(self, *, keep_compiled: bool = False) -> None:
        self._bands = {}
        self._splitter.unload(keep_compiled=keep_compiled)
        self._holder.unload_weights(keep_compiled=keep_compiled)
        self._loaded = False
        self._last_run = {}

    def reload_from_source_graph(self) -> None:
        """Drop the slices' executor and reload the holder under the component's new contract."""
        self._splitter.drop_executor()
        self._last_run = {}
        if not self._spec.banded_tids:
            self._holder.reload_from_source_graph()
        elif self._loaded:
            self.load_weights(*self._nbx)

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
        self._last_run = self._splitter.run({**feed, **self._bands}, *args, weights=self._nbx, **kwargs)
        meta = self._dag.get("tensors") or {}
        lost = [t for t in self._dag.get("output_tensor_ids") or () if t not in self._last_run]
        if lost:
            raise RuntimeError(f"host-staged piece: the stretch did not make its output(s) {lost}")
        return {output_key(meta.get(t), t): self._last_run[t] for t in self._dag.get("output_tensor_ids") or ()}
