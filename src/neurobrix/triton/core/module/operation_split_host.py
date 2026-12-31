"""A stretch of a streamed component run in slices whose whole values stay in host RAM.

Rung 3 of the memory ladder: a chain of ops cut in one pass (elementwise, matrix products, embeddings, normalizations
by row, attention, and the views that keep the cut axis whole) whose inputs and outputs do not fit the card together
reads each input a slice at a time from the host, and writes each output back there. `_RULES` says what a slice of each
op reads. `plan_host_staged_stretch` cuts the chain and prices it, `HostStagedSplitter` runs it, `HostStagedPiece` is
the piece `LayerStreamingStrategy` holds. `plan_host_staged_stretch` cuts
the chain and prices it, `HostStagedSplitter` runs it, `HostStagedPiece` is the piece `LayerStreamingStrategy` holds.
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
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from nbxtensor import Tensor, device as _nbx_device
from nbxtensor.dtype import DType, parse_dtype
from nbxtensor.io import ShardMaps

from neurobrix.core.optim.passes.dead_causal_mask import CAUSAL_FROM_MASK
from neurobrix.core.runtime.expert_files import locate, resolved_cache_path
from neurobrix.core.runtime.graph_executor import output_key
from neurobrix.core.runtime.op_arguments import op_argument, optional_argument
from neurobrix.core.runtime.symbols import (
    InputSource, OutputSource, lengths_read, mentioned_symbols, source_of, symbol_table)
from neurobrix.core.runtime.tied_weights import ties_of
from neurobrix.triton.mapped_pages import read_mapped_tensor
from neurobrix.triton.prism import layer_partition as _layer_partition
from neurobrix.triton.strategies.chunked_piece import SlicedPiece
from neurobrix.triton.strategies.value_parking import is_parked, to_device
from neurobrix.triton.weight_loader import stored_dtype_in_compute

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
    "custom::swiglu_fused": (1, 2, (("up", 1),)),
    "custom::geglu_fused": (1, 2, (("up", 1),)),
}
#: the kinds of argument whose value a slice reads as the whole does
_READABLE = frozenset({"tensor", "scalar", "dtype", "device", "layout", "none", "symbol", "add", "sub", "mul", "neg",
                       "mod", "floordiv", "truediv"})
#: the ops whose sizes are written out, and where: a slice has its own length at the cut axis
_SIZES = {"aten::view": ("size", 1), "aten::_unsafe_view": ("size", 1), "aten::reshape": ("shape", 1),
          "aten::expand": ("size", 1)}
_EFFICIENT = "aten::_scaled_dot_product_efficient_attention"
#: attention op -> where its mask, dropout and causal flag sit
_ATTENTION = {"aten::scaled_dot_product_attention": (("attn_mask", 3), ("dropout_p", 4), ("is_causal", 5)),
              _EFFICIENT: (("attn_bias", 3), ("dropout_p", 5), ("is_causal", 6))}
_BATCH_NORMS = ("aten::batch_norm", "aten::native_batch_norm")
_SLICE_SYMBOL = "host_staged_slice"
_CAUSAL_ROWS = "host_staged_causal"


# -- one rule per op: what a slice of its output reads -----------------------------------------


class _NoCut(Exception):
    """Why an op is not cut along an axis."""


class _Op:
    """One op cut along `axis` of its first output, `unit` entries of it per entry of the cut: its arguments by their
    place in the schema, and `asked`, what a slice needs of each tensor: (axis, unit), or None for the whole of it."""

    def __init__(self, op: Mapping[str, Any], shape_of: Callable[[str], Sequence[int]], axis: int, unit: int = 1):
        self.kind, self.attributes = op["op_type"], op.get("attributes") or {}
        self.read = tuple(dict.fromkeys(op.get("input_tensor_ids") or ()))
        self.made = tuple(op.get("output_tensor_ids") or ())
        self._shape_of = shape_of
        self.axis, self.unit = axis, unit
        self.out = self.shape(self.made[0])
        self.extent, self.from_end = self.out[axis], len(self.out) - axis
        self.asked: Dict[str, Optional[Tuple[int, int]]] = {self.made[0]: (axis, unit)}
        self.unread: Tuple[str, ...] = ()        # outputs no slice gives
        self.causal_keys = 0                     # the keys a row of its causal mask covers, where the cut needs one

    def shape(self, tid: str) -> List[int]:
        return [int(n) for n in self._shape_of(tid)]

    def value(self, name: str, position: Optional[int]) -> Any:
        return optional_argument(self.attributes, name, position)

    def integer(self, name: str, position: int, default: Optional[int] = None) -> int:
        value = self.value(name, position)
        value = default if value is None else value
        if not isinstance(value, int) or isinstance(value, bool):
            raise _NoCut(f"its {name} is {value!r}, not a number")
        return value

    def dim(self, name: str, position: int, rank: int, default: Optional[int] = None) -> int:
        value = self.integer(name, position, default)
        return value + rank if value < 0 else value

    def listed(self, name: str, position: int) -> List[Any]:
        value = self.value(name, position)
        if not isinstance(value, (list, tuple)):
            raise _NoCut(f"its {name} is {value!r}, not a list")
        return list(value)

    def maybe(self, name: str, position: int) -> Optional[str]:
        """The tensor at a place of the schema; None where there is none."""
        value = self.value(name, position)
        return value["tensor_id"] if isinstance(value, dict) and value.get("tensor_id") else None

    def tensor(self, name: str, position: int) -> str:
        tid = self.maybe(name, position)
        if tid is None:
            raise _NoCut(f"its {name} is no tensor")
        return tid

    def _ask(self, tid: str, cut: Optional[Tuple[int, int]]) -> None:
        if self.asked.setdefault(tid, cut) != cut:
            raise _NoCut(f"its tensor {tid} is needed in two ways")

    def whole(self, *tids: Optional[str]) -> None:
        for tid in tids:
            if tid is not None:
                self._ask(tid, None)

    def take(self, tid: str, axis: int, unit: Optional[int] = None) -> None:
        """A slice needs the slice of `tid` along `axis`, which has the extent of the output's (`unit`: its share)."""
        unit = self.unit if unit is None else unit
        shape = self.shape(tid)
        if not 0 <= axis < len(shape) or shape[axis] * self.unit != self.extent * unit:
            raise _NoCut(f"its input {tid} has another extent on the cut axis")
        self._ask(tid, (axis, unit))

    def slice_or_whole(self, tid: Optional[str], from_end: Optional[int] = None, dropped: int = 0) -> None:
        """A tensor broadcast to the output: its slice, or the whole of it where it has one entry there. `from_end`:
        the cut axis' place from the last; `dropped`: the last axes of `tid` that are no batch axis."""
        if tid is None:
            return
        shape = self.shape(tid)
        axis = len(shape) - dropped - (self.from_end if from_end is None else from_end)
        if axis < 0 or shape[axis] == 1:
            self.whole(tid)
        else:
            self.take(tid, axis)


def _cut_elementwise(op: _Op) -> None:
    for tid in op.read:
        op.slice_or_whole(tid)


def _cut_product(op: _Op, left: str, right: str) -> None:
    """`left @ right`: a row reads its row of `left`, a column its column of `right`, a batch entry both."""
    a, b = op.shape(left), op.shape(right)
    places = (["column"] if len(b) > 1 else []) + (["row"] if len(a) > 1 else [])
    if op.from_end > len(places):
        for tid, shape in ((left, a), (right, b)):
            op.slice_or_whole(tid, op.from_end - len(places), dropped=min(2, len(shape)))
    elif places[op.from_end - 1] == "row":
        op.take(left, len(a) - 2)
        op.whole(right)
    else:
        op.take(right, len(b) - 1)
        op.whole(left)


def _cut_matmul(op: _Op) -> None:
    _cut_product(op, op.tensor("self", 0), op.tensor("mat2", 1))


def _cut_matmul_other(op: _Op) -> None:
    _cut_product(op, op.tensor("self", 0), op.tensor("other", 1))


def _cut_addmm(op: _Op) -> None:
    second = "batch" if op.kind == "aten::baddbmm" else "mat"
    _cut_product(op, op.tensor(f"{second}1", 1), op.tensor(f"{second}2", 2))
    op.slice_or_whole(op.tensor("self", 0))


def _cut_linear(op: _Op) -> None:
    x, weight, bias = op.tensor("input", 0), op.tensor("weight", 1), op.maybe("bias", 2)
    if len(op.shape(weight)) != 2:
        raise _NoCut(f"its weight {weight} is no matrix")
    if op.from_end > 1:
        op.take(x, op.axis)
        op.whole(weight, bias)
        return
    op.take(weight, 0)
    if bias is not None:
        op.take(bias, 0)
    op.whole(x)


def _cut_embedding(op: _Op) -> None:
    weight, indices = op.tensor("weight", 0), op.tensor("indices", 1)
    if op.from_end == 1:
        op.take(weight, 1)
        op.whole(indices)
    else:
        op.take(indices, op.axis)
        op.whole(weight)


def _outside(op: _Op, normalized: int) -> None:
    if op.from_end <= normalized:
        raise _NoCut("the cut axis is one it normalizes over")


def _cut_layer_norm(op: _Op) -> None:
    _outside(op, len(op.listed("normalized_shape", 1)))
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.maybe("weight", 2), op.maybe("bias", 3))
    for tid in op.made[1:]:
        op.take(tid, op.axis)


def _cut_rms_norm(op: _Op) -> None:
    own = op.kind == "custom::rms_norm"
    _outside(op, 1 if own else len(op.listed("normalized_shape", 1)))
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.tensor("weight", 1) if own else op.maybe("weight", 2))


def _cut_residual_rms_norm(op: _Op) -> None:
    """(norm(x + residual), x + residual)"""
    _outside(op, 1)
    op.slice_or_whole(op.tensor("x", 0))
    op.slice_or_whole(op.tensor("residual", 1))
    op.whole(op.tensor("weight", 2))
    for tid in op.made[1:]:
        op.take(tid, op.axis)


def _cut_batch_norm(op: _Op) -> None:
    if op.axis == 1:
        raise _NoCut("the cut axis is its channels', which its statistics are read along")
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.maybe("weight", 1), op.maybe("bias", 2), op.tensor("running_mean", 3), op.tensor("running_var", 4))
    op.whole(*op.made[1:])                       # the statistics it read: the same in every slice


def _cut_attention(op: _Op) -> None:
    (mask_name, mask_at), _, (causal_name, causal_at) = _ATTENTION[op.kind]
    query, key, value = op.tensor("query", 0), op.tensor("key", 1), op.tensor("value", 2)
    mask = op.maybe(mask_name, mask_at)
    if op.from_end == 1:
        raise _NoCut("the cut axis is its heads' width")
    op.take(query, op.axis)
    op.slice_or_whole(mask)
    if op.from_end == 2:
        op.whole(key, value)
        if op.value(causal_name, causal_at):
            if mask is not None:
                raise _NoCut("it is causal and has a mask besides")
            op.causal_keys = op.shape(key)[_keys_axis(op.attributes)]
    else:
        op.slice_or_whole(key)
        op.slice_or_whole(value)
    op.unread = op.made[1:]


def _keys_axis(attributes: Mapping[str, Any]) -> int:
    """K's axis of keys, from the layout recorded on the whole graph (`core/runtime/graph/sdpa_layout`)."""
    layout = attributes.get("nbx_k_pre_transposed")
    if layout is None:
        raise _NoCut("it carries no recorded layout of K (nbx_k_pre_transposed)")
    return -1 if layout else -2


def _cut_reshape(op: _Op) -> None:
    """The input's axis of the same extent with as many entries before it: no other axis is mixed with the cut's."""
    source = op.read[0]
    if op.kind in _SIZES and len(op.listed(*_SIZES[op.kind])) != len(op.out):
        raise _NoCut("its sizes are not its output's axes")
    shape, before = op.shape(source), math.prod(op.out[:op.axis])
    for axis, extent in enumerate(shape):
        if extent == op.extent and math.prod(shape[:axis]) == before:
            return op.take(source, axis)
    raise _NoCut("it mixes the cut axis with another")


def _cut_expand(op: _Op) -> None:
    if len(op.listed("size", 1)) != len(op.out):
        raise _NoCut("its sizes are not its output's axes")
    op.slice_or_whole(op.read[0])


def _cut_moved_axes(op: _Op) -> None:
    """The views that keep, drop, add or swap whole axes."""
    source, rank = op.read[0], len(op.shape(op.read[0]))
    axis = op.axis
    if op.kind == "aten::permute":
        dims = op.listed("dims", 1)
        if not all(isinstance(d, int) for d in dims):
            raise _NoCut(f"its dims are {dims!r}")
        axis = dims[axis] % rank
    elif op.kind in ("aten::transpose", "aten::t"):
        swapped = ((op.dim("dim0", 1, rank), op.dim("dim1", 2, rank)) if op.kind == "aten::transpose"
                   else (0, rank - 1))
        axis = {swapped[0]: swapped[1], swapped[1]: swapped[0]}.get(axis, axis)
    elif op.kind == "aten::unsqueeze":
        axis -= axis > op.dim("dim", 1, rank + 1)
    elif op.kind == "aten::select":
        axis += axis >= op.dim("dim", 1, rank)
    elif op.kind == "aten::squeeze":
        said = op.value("dim", 1)
        said = [said] if isinstance(said, int) else said
        if not isinstance(said, (list, tuple)) or not all(isinstance(d, int) for d in said):
            raise _NoCut("it drops every axis of one entry, a slice's own among them")
        shape = op.shape(source)
        gone = {d % rank for d in said if shape[d % rank] == 1}
        axis = [a for a in range(rank) if a not in gone][axis]
        if axis in {d % rank for d in said}:
            raise _NoCut("it drops the cut axis where a slice has one entry")
    op.take(source, axis)


def _cut_slice(op: _Op) -> None:
    source = op.read[0]
    shape = op.shape(source)
    if op.dim("dim", 1, len(shape), 0) == op.axis:
        end = op.value("end", 3)
        kept = op.integer("start", 2, 0) == 0 and op.integer("step", 4, 1) == 1 and (
            end is None or (isinstance(end, int) and end >= shape[op.axis]))
        if not kept:
            raise _NoCut("it takes a part of the cut axis")
    op.take(source, op.axis)


def _cut_pixel_shuffle(op: _Op) -> None:
    factor = op.integer("upscale_factor", 1)
    if op.from_end == 3:
        raise _NoCut("the cut axis is its channels', which it spreads over the plane")
    unit = op.unit
    if op.from_end < 3:
        if unit % factor:
            raise _NoCut(f"a slice of {unit} is not a whole number of its {factor} rows")
        unit //= factor
    op.take(op.tensor("self", 0), op.axis, unit)


def _cut_scatter(op: _Op) -> None:
    source, index, src = op.tensor("self", 0), op.tensor("index", 2), op.maybe("src", 3)
    if op.dim("dim", 1, len(op.out)) == op.axis:
        raise _NoCut("the cut axis is the one it scatters along")
    op.take(source, op.axis)
    op.take(index, op.axis)
    if src is not None:
        op.take(src, op.axis)


#: the views: they move no value, and a chain of nothing else is not worth a slice
_PURE_VIEWS: Dict[str, Callable[[_Op], None]] = {
    **{f"aten::{n}": _cut_reshape for n in ("view", "reshape", "_unsafe_view", "flatten")},
    **{f"aten::{n}": _cut_moved_axes for n in ("unsqueeze", "squeeze", "permute", "transpose", "t", "select", "alias",
                                               "detach", "view_as_complex", "view_as_real")},
    "aten::slice": _cut_slice, "aten::expand": _cut_expand}
#: the products and the table a stored matrix too large for the card is read from in bands
_BANDED: Dict[str, Callable[[_Op], None]] = {
    "aten::mm": _cut_matmul, "aten::bmm": _cut_matmul, "aten::matmul": _cut_matmul_other, "aten::addmm": _cut_addmm,
    "aten::baddbmm": _cut_addmm, "aten::linear": _cut_linear, "aten::embedding": _cut_embedding}
_RULES: Dict[str, Callable[[_Op], None]] = {
    **{kind: _cut_elementwise for kind in _ELEMENTWISE}, **_PURE_VIEWS, **_BANDED,
    "aten::layer_norm": _cut_layer_norm, "aten::native_layer_norm": _cut_layer_norm,
    "aten::rms_norm": _cut_rms_norm, "custom::rms_norm": _cut_rms_norm,
    "custom::residual_rms_norm_fused": _cut_residual_rms_norm,
    **{kind: _cut_batch_norm for kind in _BATCH_NORMS}, **{kind: _cut_attention for kind in _ATTENTION},
    "aten::pixel_shuffle": _cut_pixel_shuffle, "aten::scatter": _cut_scatter}


def _asked_by(op: Mapping[str, Any], shape_of: Callable[[str], Sequence[int]], axis: int, unit: int = 1) -> _Op:
    """`op` cut along `axis` of its first output, every tensor of it accounted for."""
    cut = _Op(op, shape_of, axis, unit)
    _RULES[cut.kind](cut)
    lost = [t for t in (*cut.read, *cut.made) if t not in cut.asked and t not in cut.unread]
    if lost:
        raise _NoCut(f"no rule says what a slice needs of its tensor {lost[0]}")
    return cut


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
    `dense_slices`: every slice read from the host or written to it is one run of bytes there."""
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
                lists and arg.get("type") == "list")
        if not readable:
            return name
    return None


def _why_not_one_pass(op_type: str, op: Optional[Mapping[str, Any]]) -> Optional[str]:
    """None where `op` is cut in one pass along some axis, as far as its call says; else the reason it is not."""
    if op_type not in _RULES:
        return "not a one-pass elementwise op"
    if op is None:
        return None
    attributes = op.get("attributes") or {}
    if op_type in _ELEMENTWISE:
        fewest, most, mandatory = _ELEMENTWISE[op_type]
        read, made = len(set(op.get("input_tensor_ids") or ())), len(op.get("output_tensor_ids") or ())
        if not fewest <= len(op.get("input_tensor_ids") or ()) <= most or not read or made != 1:
            return f"it reads {read} tensor(s) and makes {made}"
    else:
        mandatory = ()
    if not op.get("input_tensor_ids") or not op.get("output_tensor_ids"):
        return "it reads or makes no tensor"
    unreadable = _unreadable_argument(attributes, op_type not in _ELEMENTWISE)
    if unreadable is not None:
        return f"its argument {unreadable!r} is of no kind a slice can read"
    for name, position in mandatory:
        op_argument(attributes, name, position, op=op_type)
    if op_type == "aten::div":
        mode = optional_argument(attributes, "rounding_mode", None)
        mode = mode.get("value") if isinstance(mode, dict) else mode
        if mode not in (None, "trunc", "floor"):
            return f"its rounding_mode is {mode!r}"
    if op_type in _BATCH_NORMS:
        training = op_argument(attributes, "training", 5, op=op_type)
        if training is not False:
            return f"its training is {training!r}: its statistics are the whole batch's"
        for name, position in (("running_mean", 3), ("running_var", 4)):
            if optional_argument(attributes, name, position) is None:
                return f"it has no {name}: its statistics are the whole batch's"
    if op_type in _ATTENTION:
        dropout = optional_argument(attributes, *_ATTENTION[op_type][1])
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
            _asked_by(op_spec, lambda t: _known(shapes, t, "shape"), axis, unit)
            return True
        except _NoCut:
            continue
    return False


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
                 protected: Sequence[str]):
        self.dag, self.shapes, self.widths = dag, shapes, widths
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
        swaps = op["op_type"] in ("aten::t", "aten::transpose") and len(self.shape(tid)) == 2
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

    def add(self, uid: str, only: Optional[Tuple[int, int]] = None) -> None:
        """Take the next op; `_NoCut` says why it is not cut with the others. `only`: the one cut tried."""
        chain, op = self.chain, self.chain.ops[uid]
        if chain.makes_a_weight(uid):
            owed = [t for t in op["output_tensor_ids"] if t in chain.owed]
            if owed:
                raise _NoCut(f"it hands out {chain.named(owed[0])}, a view of a weight")
            self.uids.append(uid)
            return
        why = _why_not_one_pass(op["op_type"], op)
        if why:
            raise _NoCut(why)
        reason: Optional[_NoCut] = None
        for axis, unit in ([only] if only else self._candidates(op)):
            try:
                self._commit(uid, self._checked(op, axis, unit))
                return
            except _NoCut as no:
                reason = reason or no
        raise reason or _NoCut(f"its output does not carry the {self.total} entries of the cut axis")

    def _candidates(self, op: Mapping[str, Any]) -> List[Tuple[int, int]]:
        """The axes of an op's output that may carry on its inputs' cut, the same place from the last first."""
        out = [int(n) for n in self.chain.shape(op["output_tensor_ids"][0])]
        known = [(t, self.cuts[t]) for t in op["input_tensor_ids"] if self.cuts.get(t)]
        units = {cut[1] for _, cut in known} or {1}
        if op["op_type"] == "aten::pixel_shuffle":
            factor = optional_argument(op.get("attributes") or {}, "upscale_factor", 1)
            units |= {u * factor for u in units if isinstance(factor, int)}
        places = {len(self.chain.shape(t)) - cut[0] for t, cut in known}
        found = [(axis, unit) for axis, n in enumerate(out) for unit in sorted(units) if n == self.total * unit]
        return sorted(found, key=lambda c: len(out) - c[0] not in places)

    def _checked(self, spec: Mapping[str, Any], axis: int, unit: int) -> _Op:
        chain, op = self.chain, _asked_by(spec, self.chain.shape, axis, unit)
        for t in op.read:
            cut = op.asked[t]
            if t in self.cuts and self.cuts[t] != cut:
                raise _NoCut(f"its input {t} is needed {'whole' if cut is None else 'along another axis'}, and the "
                             f"chain has it {'whole' if self.cuts[t] is None else 'in slices'}")
            if t in chain.stored:
                self._check_stored(op, t, cut)
        for t in op.unread:
            if t in chain.owed or t in chain.last_read:
                raise _NoCut(f"its output {t} is read, and no slice makes a part of it")
        return op

    def _check_stored(self, op: _Op, tid: str, cut: Optional[Tuple[int, int]]) -> None:
        source = self.chain.band_source(tid)
        if cut is None:
            if source in {self.chain.band_source(t) for t in self.banded} or tid in self.banded:
                raise _NoCut(f"it needs the whole of {self.chain.named(tid)}, read in bands")
            return
        varies = f"its stored tensor {self.chain.named(tid)} varies along the cut axis"
        if not self.banding or op.kind not in _BANDED or source is None:
            raise _NoCut(varies)
        if tid not in self.chain.widths:
            raise _NoCut(f"{varies}, and no element width is given for it")
        roots = {r for t in self.kept for r in (self.chain.views[t][1] if t in self.chain.views else (t,))}
        if source in roots:
            raise _NoCut(f"{varies}, and another op needs the whole of it")

    def _commit(self, uid: str, op: _Op) -> None:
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
        if op.kind == _EFFICIENT:                # the zeros both branches make for its second output
            self.row_bytes[uid] = (math.prod(op.out[:-1]) // self.total
                                   * int(_known(self.chain.widths, op.made[0], "element width")))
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
        return all(self.chain.makes_a_weight(u) or self.chain.ops[u]["op_type"] in _PURE_VIEWS for u in self.uids)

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

    def peak(self, leaving: Sequence[str], first: int) -> Callable[[int], int]:
        """slice length -> bytes the card holds at the fullest op of a slice, the weights apart: every input to the end
        of the slice, an intermediate until its last reader, an output to the end."""
        chain, total = self.chain, self.total
        entry = {t: chain.whole_bytes(t) // total for t, cut in self.cuts.items() if cut}
        fixed = sum(chain.whole_bytes(t) for t, cut in self.cuts.items() if cut is None)
        per_row = sum(entry[t] for t in self.sliced) + self.causal_bytes
        steps, live = [], set()
        for i, uid in enumerate(self.uids, start=first):
            op = chain.ops[uid]
            new = {t for t in op["output_tensor_ids"] if t in entry and t in self.made}
            live |= new
            per_row += sum(entry[t] for t in new)
            steps.append(per_row + self.row_bytes.get(uid, 0))
            done = {t for t in live if t not in leaving and chain.last_read.get(t, i) <= i}
            per_row -= sum(entry[t] for t in done)
            live -= done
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


def _with_size(op: Mapping[str, Any], axis: int, size: Any) -> Mapping[str, Any]:
    """`op` with `size` written at `axis` of its sizes, where it has some and that one is not left to infer (-1)."""
    if op["op_type"] not in _SIZES:
        return op
    name, position = _SIZES[op["op_type"]]
    attributes = dict(op.get("attributes") or {})
    args, kwargs = list(attributes.get("args") or ()), dict(attributes.get("kwargs") or {})
    held, at = (args, position) if len(args) > position else (kwargs, name)
    raw = held[at]
    sizes = list(raw["value"] if isinstance(raw, dict) else raw)
    if sizes[axis] in (-1, {"type": "scalar", "value": -1}):
        return op
    sizes[axis] = size
    held[at] = {**raw, "value": sizes} if isinstance(raw, dict) else sizes
    return {**op, "attributes": {**attributes, "args": args, "kwargs": kwargs}}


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
        cut = cuts.get(ops[u]["output_tensor_ids"][0])
        mentioned_symbols((_with_size(ops[u], cut[0], 0) if cut else ops[u]).get("attributes"), symbols, read)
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


def _chain_along(chain: _Chain, first: int, head: int, last: int, cut: Tuple[int, int], banding: bool,
                 weight_bytes_of: Callable[[str], int], budget: int,
                 pinned: bool) -> Union[HostStagedSpec, HostStagedRefusal]:
    """The longest chain from `order[first]` cut along `cut`, (axis, unit) of what `order[head]` makes, its first op
    that reads more than weights; or why that op is not cut."""
    out = chain.shape(chain.ops[chain.order[head]]["output_tensor_ids"][0])
    total = int(out[cut[0]]) // cut[1]
    cutting = _Cutting(chain, total, banding)
    best: Union[HostStagedSpec, HostStagedRefusal, None] = None
    for i in range(first, last + 1):
        uid = chain.order[i]
        try:
            cutting.add(uid, cut if i == head else None)
        except _NoCut as no:
            return best or chain.refuse(uid, chain.bytes_of_op(uid), budget, str(no))
        why = cutting.why_not_bound()
        if why:
            return best or chain.refuse(uid, chain.bytes_of_op(uid), budget, why)
        if cutting.only_moves():
            continue
        weights, leaving = cutting.weights(weight_bytes_of), cutting.host_outputs(i + 1)
        peak = cutting.peak(leaving, first)
        length = _longest_slice(peak, budget - weights, total)
        if not length:
            why = "one entry of the cut axis is over the budget"
            for how, stored in ((" beside its stored ", cutting.kept), (", read in bands: ", cutting.banded)):
                why += how + ", ".join(sorted(map(chain.named, stored))) if stored else ""
            return best or chain.refuse(uid, peak(1) + weights, budget, why)
        count = -(-total // length)
        length = -(-total // count)
        parted = [t for t in leaving if cutting.cuts[t]]
        crossing = (*cutting.sliced, *parted)
        read, given = (sum(chain.whole_bytes(t) for t in part) for part in (cutting.sliced, leaving))
        kinds = {chain.ops[u]["op_type"] for u in cutting.uids}
        best = HostStagedSpec(
            first_op=chain.order[first], last_op=uid, op_uids=list(cutting.uids),
            op_class="elementwise" if kinds <= set(_ELEMENTWISE) else "one_pass", split_axis=cut[0],
            num_slices=count, slice_len=length, total_extent=total, pinned=pinned, weight_bytes=weights,
            peak_device_bytes=peak(length), in_host_bytes=read, out_host_bytes=given,
            max_slice_bytes=max((chain.whole_bytes(t) // total * length for t in crossing), default=0),
            dense_slices=count == 1 or all(
                t not in chain.views and math.prod(chain.shape(t)[:cutting.cuts[t][0]]) <= 1 for t in crossing),
            h2d_bytes=read + sum(chain.whole_bytes(t) for t in cutting.whole) + cutting.causal_bytes * total,
            d2h_bytes=given, sliced_input_tids=list(cutting.sliced), host_output_tids=leaving,
            cuts={t: list(c) if c else None for t, c in cutting.cuts.items()}, banded_tids=list(cutting.banded))
    return best or chain.refuse(chain.order[head], chain.bytes_of_op(chain.order[head]), budget, "it only moves values")


def plan_host_staged_stretch(dag: Mapping[str, Any], first_idx: int, max_end_idx: int,
                             shapes: Mapping[str, Sequence[int]], widths: Mapping[str, int],
                             weight_bytes_of: Callable[[str], int], budget_bytes: int, *, pinned: bool = True,
                             protected: Sequence[str] = ()) -> Union[HostStagedSpec, HostStagedRefusal]:
    """The longest chain of `dag` from `execution_order[first_idx]`, no further than `max_end_idx`, that runs in slices
    from the host within `budget_bytes`; the refusal of its first op where there is none.

    `shapes`, `widths`: each tensor's extents and bytes per element at the request priced. Every axis of the first
    output is tried; the longest chain wins, then the outermost axis. Where none fits with the stored tensors whole on
    the card, a stored matrix may be read from the host in bands of the cut axis."""
    chain = _Chain(dag, shapes, widths, protected)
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
        found = [_chain_along(chain, first_idx, head, max_end_idx, cut, banding, weight_bytes_of, budget, pinned)
                 for cut in _axes_of(chain.ops[uid], chain.shape)]
        specs = [s for s in found if isinstance(s, HostStagedSpec)]
        if specs:
            return max(specs, key=lambda s: len(s.op_uids))
        refused += found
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
        if op["op_type"] not in _ATTENTION:
            continue
        cut, attributes = spec.cuts[op["output_tensor_ids"][0]], op.get("attributes") or {}
        rank = len(_dims(dag["tensors"][op["output_tensor_ids"][0]]))
        if cut[0] == rank - 2 and optional_argument(attributes, *_ATTENTION[op["op_type"]][2]):
            found[uid] = (op_argument(attributes, "key", 1, op=op["op_type"])["tensor_id"], tuple(cut),
                          _queries_are_last(attributes))
    return found


def _with_causal_rows(sub: Dict[str, Any], uid: str, key: str, unit: int) -> None:
    """`uid` reading its causal rows from an input of their own, in place of the flag."""
    name = f"{_CAUSAL_ROWS}::{uid}"
    tid, op = f"input::{name}", sub["ops"][uid]
    (mask_name, mask_at), _, (causal_name, causal_at) = _ATTENTION[op["op_type"]]
    attributes = {k: v for k, v in op["attributes"].items() if k != CAUSAL_FROM_MASK}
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
    axis = _keys_axis(attributes)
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


def _slice_graph(dag: Dict[str, Any], spec: HostStagedSpec, index: int, outputs: Sequence[str]) -> Dict[str, Any]:
    """The chain as a graph of its own whose cut axis has the length of the slice it is fed: that axis of every value
    carrying it is the symbol `_SLICE_SYMBOL`, bound from the first input read in slices, one for one."""
    causal = _causal_rows(dag, spec)
    dag, uids = _without_bands(dag, spec)
    segment = _layer_partition.Segment(index=index, first_op=uids[0], last_op=uids[-1], op_count=len(uids))
    sub = dict(_layer_partition.build_segment_graph(dag, segment, pass_ops=uids, outputs=outputs))
    tensors = sub["tensors"] = dict(sub["tensors"])
    fed = {t: t if t in tensors and t.startswith("input::") else f"input::{t}" for t in spec.sliced_input_tids}
    for tid, cut in spec.cuts.items():
        for t in {tid, fed.get(tid, tid)} & set(tensors):
            if cut:
                dims = _dims(tensors[t])
                dims[cut[0]] = _entries(cut[1])
                tensors[t] = {**tensors[t],
                              "symbolic_shape": {**(tensors[t].get("symbolic_shape") or {}), "dims": dims}}
    sub["ops"] = dict(sub["ops"])
    for uid in uids:
        cut = spec.cuts.get(dag["ops"][uid]["output_tensor_ids"][0])
        if cut:
            sub["ops"][uid] = _with_size(sub["ops"][uid], cut[0], _entries(cut[1]))
    for uid, (key, cut, _) in causal.items():
        _with_causal_rows(sub, uid, key if key in tensors else f"input::{key}", cut[1])
    context = dict(sub.get("symbolic_context") or {})
    symbols = dict(context.get("symbols") or {})
    read = mentioned_symbols([sub["ops"], [_dims(m) for m in tensors.values()]], symbols)
    first = next(t for t in spec.sliced_input_tids if spec.cuts[t][1] == 1)
    context["symbols"] = {**{s: info for s, info in symbols.items() if s in read}, _SLICE_SYMBOL: {
        "source": f"{fed[first]}::dim_{spec.cuts[first][0]}", "trace_value": spec.slice_len, "constraints": {}}}
    sub["symbolic_context"] = context
    return sub


class HostStagedSplitter:
    """Runs one planned chain, a slice at a time, through the engine's executor."""

    def __init__(self, dag: Dict[str, Any], spec: HostStagedSpec, make_executor: Callable[[Dict[str, Any], Any], Any],
                 lender: Any = None, *, segment_index: int = 0):
        """`make_executor(graph, lender)`: an executor of the chain's graph that borrows what `lender` holds."""
        unsaid = [t for t in (*spec.sliced_input_tids, *spec.host_output_tids) if t not in spec.cuts]
        unsaid += [t for u in spec.op_uids if not (dag["ops"][u]["output_tensor_ids"][0] in spec.cuts
                                                  or dag["ops"][u]["op_type"] in _PURE_VIEWS)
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
        cuts = {by_tid[t]: self._spec.cuts[t] for t in self._spec.sliced_input_tids}
        extents = {n: int(x.shape[cuts[n][0]]) / cuts[n][1] for n, x in sliced.items()}
        total = next(iter(extents.values()))
        if set(extents.values()) != {total}:
            raise RuntimeError(f"host-staged split: the inputs read in slices differ on the cut axis: {extents}")
        total = int(total)
        device = getattr(ex, "device", None)
        whole = self._read_whole(inputs, sliced, device)
        keys = {uid: self._keys_of(uid, {t: inputs[n] for t, n in by_tid.items()}) for uid in self._causal}
        self._transit = self._transit or _HostTransitStage(device, self._spec.max_slice_bytes)
        done: Dict[str, Any] = {}
        if weights is not None:
            ex.load_weights(*weights)
        try:
            for start in range(0, total, self._spec.slice_len):
                length = min(self._spec.slice_len, total - start)
                feed = {n: self._transit.stage_to_device(x.narrow(cuts[n][0], start * cuts[n][1], length * cuts[n][1]))
                        for n, x in sliced.items()}
                for uid, (count, offset) in keys.items():
                    unit = self._causal[uid][1][1]
                    rows = np.arange(start * unit, (start + length) * unit)[:, None]
                    seen = Tensor.from_numpy(np.arange(count) <= rows + offset, dtype=DType.bool_, device="cpu")
                    feed[f"{_CAUSAL_ROWS}::{uid}"] = to_device(seen, device)
                self._write(done, ex.run({**whole, **feed}, *args, **kwargs), total, start, length)
        finally:
            ex.unload_weights(keep_compiled=True)
        return done

    def _read_whole(self, inputs: Mapping[str, Any], sliced: Mapping[str, Any], device: Any) -> Dict[str, Any]:
        """What each slice reads whole, on the device; an input read for a length alone is one element of its shape."""
        return {n: _measure(x, device) if n in self._measured and hasattr(x, "shape") else to_device(x, device)
                for n, x in inputs.items() if n not in sliced}

    def _keys_of(self, uid: str, fed: Mapping[str, Any]) -> Tuple[int, int]:
        """(keys, offset) of a causal attention: its row i reads key j where j <= i + offset."""
        key, (axis, unit), last = self._causal[uid]
        op = self._dag["ops"][uid]
        shape = fed[key].shape if key in fed else self._dag["tensors"][key]["shape"]
        count = int(shape[_keys_axis(op["attributes"])])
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

    def _write(self, done: Dict[str, Any], made: Mapping[str, Any], total: int, start: int, length: int) -> None:
        """Each output of a slice into its place in the whole value, which waits in host RAM; one that is the same in
        every slice is kept from the first."""
        for tid in self.outputs:
            part, cut = made[output_key(self._dag["tensors"].get(tid), tid)], self._spec.cuts[tid]
            shape = [int(n) for n in part.shape]
            if cut is None:
                if tid not in done:
                    done[tid] = _empty_on_host(shape, part, self._spec.pinned)
                    self._transit.copy_from_device(part, done[tid])
                continue
            axis, unit = cut
            if axis >= len(shape):
                raise RuntimeError(f"ZERO FALLBACK: host-staged split: a slice of {length} made {tid} in {shape}, which "
                                   f"has no axis {axis} to write it on: its kernel does not give the plan's shape")
            if shape[axis] != length * unit:
                raise RuntimeError(f"host-staged split: a slice of {length} made {shape[axis]} entries of {tid} on its "
                                   f"axis {axis}, not {length * unit}")
            if tid not in done:
                shape[axis] = total * unit
                done[tid] = _empty_on_host(shape, part, self._spec.pinned)
            self._transit.copy_from_device(part, done[tid].narrow(axis, start * unit, length * unit))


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
