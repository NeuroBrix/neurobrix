"""What a slice of each op's output reads: one rule per op, for the chains `operation_split_host` runs from host RAM.

`RULES` maps an op type to the rule that cuts it. A rule fills an `OpCut`: for every tensor of the op, the axis and the
share a slice needs of it or the whole of it, the window of a convolution, a padding or an upsampling, and whether the
op reads all of its input before it makes a slice. An op, or an axis of it, that no slice gives raises `NoCut` with the
reason. No value is read here, only shapes and the call's arguments.

The Triton branch's, Torch-free (RED_LINES.md lines 16-22);
`neurobrix.pytorch.core.module.operation_split_host_rules` is the PyTorch branch's."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from neurobrix.core.runtime.op_arguments import optional_argument

_UNARY = (1, 1, ())
_BINARY = (1, 2, (("other", 1),))
#: op type -> (fewest tensors it reads, most, its mandatory arguments as (name, position)). Each output element of
#: these comes from the elements of the same place in its inputs, broadcast to its shape.
ELEMENTWISE: Dict[str, Tuple[int, int, Tuple[Tuple[str, int], ...]]] = {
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
#: the ops whose sizes are written out, and where: a slice has its own length at the cut axis
SIZES = {"aten::view": ("size", 1), "aten::_unsafe_view": ("size", 1), "aten::reshape": ("shape", 1),
          "aten::expand": ("size", 1)}
EFFICIENT_ATTENTION = "aten::_scaled_dot_product_efficient_attention"
#: attention op -> where its mask, dropout and causal flag sit
ATTENTION = {"aten::scaled_dot_product_attention": (("attn_mask", 3), ("dropout_p", 4), ("is_causal", 5)),
              EFFICIENT_ATTENTION: (("attn_bias", 3), ("dropout_p", 5), ("is_causal", 6))}
BATCH_NORMS = ("aten::batch_norm", "aten::native_batch_norm")
#: convolution -> where its groups sit; the arguments before them are at the same places in all
CONVOLUTIONS = {"aten::convolution": 8, "aten::conv1d": 6, "aten::conv2d": 6, "aten::conv3d": 6}
#: padding -> (the name of its sizes, what it fills the edges with; None: its call says)
PADS = {"aten::constant_pad_nd": ("pad", "constant"), "aten::pad": ("pad", None),
         **{f"aten::replication_pad{n}d": ("padding", "replicate") for n in (1, 2, 3)},
         **{f"aten::reflection_pad{n}d": ("padding", "reflect") for n in (1, 2, 3)}}
#: upsampling -> (its axes, how it reads its input, where its scales sit)
UPSAMPLES = {**{f"aten::{name}{n}d": (n, how, 2) for name, how in (("upsample_nearest", "nearest"),
                                                                    ("_upsample_nearest_exact", "exact"))
                 for n in (1, 2, 3)},
              "aten::upsample_linear1d": (1, "linear", 3), "aten::upsample_bilinear2d": (2, "linear", 3),
              "aten::upsample_trilinear3d": (3, "linear", 3)}
SCALES = {1: ("scales",), 2: ("scales_h", "scales_w"), 3: ("scales_d", "scales_h", "scales_w")}
#: group norm -> where its weight, bias and groups sit
GROUP_NORMS = {"aten::native_group_norm": (1, 2, 6), "aten::group_norm": (2, 3, 1)}
SOFTMAXES = ("aten::softmax", "aten::_softmax", "aten::_safe_softmax")
REDUCTIONS = ("aten::sum", "aten::mean", "aten::amax", "aten::amin")
#: a reduction cut only along an axis it leaves: its `ord` comes before its axes
VECTOR_NORM = "aten::linalg_vector_norm"
_SPLITS = {"aten::split": "split_size", "aten::split_with_sizes": "split_sizes", "aten::chunk": "chunks"}


class NoCut(Exception):
    """Why an op is not cut along an axis."""


def _written(node: Any) -> int:
    """A number an op's call writes out."""
    value = node.get("value") if isinstance(node, dict) and node.get("type") == "scalar" else node
    if not isinstance(value, int) or isinstance(value, bool):
        raise NoCut(f"its call says {node!r}, not a number")
    return value


class OpCut:
    """One op cut along `axis` of its first output, `unit` entries of it per entry of the cut: its arguments by their
    place in the schema, and `asked`, what a slice needs of each tensor: (axis, unit), or None for the whole of it."""

    def __init__(self, op: Mapping[str, Any], shape_of: Callable[[str], Sequence[int]], axis: int, unit: int = 1,
                 number: Callable[[Any], int] = _written):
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
        self.number = number                     # what a number of its call is at the request priced
        self.window: Dict[str, Any] = {}         # how a slice's window of its input is placed, where it has a halo
        self.two_pass = False                    # whether it reads the whole of its input before it makes a slice

    def shape(self, tid: str) -> List[int]:
        return [int(n) for n in self._shape_of(tid)]

    def value(self, name: str, position: Optional[int]) -> Any:
        return optional_argument(self.attributes, name, position)

    def integer(self, name: str, position: int, default: Optional[int] = None) -> int:
        value = self.value(name, position)
        value = default if value is None else value
        if not isinstance(value, int) or isinstance(value, bool):
            raise NoCut(f"its {name} is {value!r}, not a number")
        return value

    def dim(self, name: str, position: int, rank: int, default: Optional[int] = None) -> int:
        value = self.integer(name, position, default)
        return value + rank if value < 0 else value

    def listed(self, name: str, position: int) -> List[Any]:
        value = self.value(name, position)
        if not isinstance(value, (list, tuple)):
            raise NoCut(f"its {name} is {value!r}, not a list")
        return list(value)

    def maybe(self, name: str, position: int) -> Optional[str]:
        """The tensor at a place of the schema; None where there is none."""
        value = self.value(name, position)
        return value["tensor_id"] if isinstance(value, dict) and value.get("tensor_id") else None

    def tensor(self, name: str, position: int) -> str:
        tid = self.maybe(name, position)
        if tid is None:
            raise NoCut(f"its {name} is no tensor")
        return tid

    def _ask(self, tid: str, cut: Optional[Tuple[int, int]]) -> None:
        if self.asked.setdefault(tid, cut) != cut:
            raise NoCut(f"its tensor {tid} is needed in two ways")

    def whole(self, *tids: Optional[str]) -> None:
        for tid in tids:
            if tid is not None:
                self._ask(tid, None)

    def take(self, tid: str, axis: int, unit: Optional[int] = None) -> None:
        """A slice needs the slice of `tid` along `axis`, which has the extent of the output's (`unit`: its share)."""
        unit = self.unit if unit is None else unit
        shape = self.shape(tid)
        if not 0 <= axis < len(shape) or shape[axis] * self.unit != self.extent * unit:
            raise NoCut(f"its input {tid} has another extent on the cut axis")
        self._ask(tid, (axis, unit))

    def reads_window(self, tid: str, kind: str, **numbers: Any) -> None:
        """A slice reads a window of `tid`, on the axis of the same place, that `_read_window` places."""
        self.window = {"kind": kind, **numbers}
        self._ask(tid, (self.axis, 1))

    def spatial(self, name: str, position: Optional[int], default: int) -> int:
        """The number of the cut axis in a list with one number for each axis after the channels, or one for all."""
        value = self.value(name, position)
        values = list(value) if isinstance(value, (list, tuple)) else [default if value is None else value]
        if any(isinstance(v, str) for v in values) or len(values) not in (1, len(self.out) - 2):
            raise NoCut(f"its {name} is {value!r}")
        return self.number(values[self.axis - 2 if len(values) > 1 else 0])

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


def _cut_elementwise(op: OpCut) -> None:
    for tid in op.read:
        op.slice_or_whole(tid)


def _cut_product(op: OpCut, left: str, right: str) -> None:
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


def _cut_matmul(op: OpCut) -> None:
    _cut_product(op, op.tensor("self", 0), op.tensor("mat2", 1))


def _cut_matmul_other(op: OpCut) -> None:
    _cut_product(op, op.tensor("self", 0), op.tensor("other", 1))


def _cut_addmm(op: OpCut) -> None:
    second = "batch" if op.kind == "aten::baddbmm" else "mat"
    _cut_product(op, op.tensor(f"{second}1", 1), op.tensor(f"{second}2", 2))
    op.slice_or_whole(op.tensor("self", 0))


def _cut_linear(op: OpCut) -> None:
    x, weight, bias = op.tensor("input", 0), op.tensor("weight", 1), op.maybe("bias", 2)
    if len(op.shape(weight)) != 2:
        raise NoCut(f"its weight {weight} is no matrix")
    if op.from_end > 1:
        op.take(x, op.axis)
        op.whole(weight, bias)
        return
    op.take(weight, 0)
    if bias is not None:
        op.take(bias, 0)
    op.whole(x)


def _cut_embedding(op: OpCut) -> None:
    weight, indices = op.tensor("weight", 0), op.tensor("indices", 1)
    if op.from_end == 1:
        op.take(weight, 1)
        op.whole(indices)
    else:
        op.take(indices, op.axis)
        op.whole(weight)


def _outside(op: OpCut, normalized: int) -> None:
    if op.from_end <= normalized:
        raise NoCut("the cut axis is one it normalizes over")


def _cut_layer_norm(op: OpCut) -> None:
    _outside(op, len(op.listed("normalized_shape", 1)))
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.maybe("weight", 2), op.maybe("bias", 3))
    for tid in op.made[1:]:                      # its statistics, recorded at the build's extent where no op reads them
        if op.shape(tid)[op.axis] == op.extent:
            op.take(tid, op.axis)
        else:
            op.unread += (tid,)


def _cut_rms_norm(op: OpCut) -> None:
    own = op.kind == "custom::rms_norm"
    _outside(op, 1 if own else len(op.listed("normalized_shape", 1)))
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.tensor("weight", 1) if own else op.maybe("weight", 2))


def _cut_residual_rms_norm(op: OpCut) -> None:
    """(norm(x + residual), x + residual)"""
    _outside(op, 1)
    op.slice_or_whole(op.tensor("x", 0))
    op.slice_or_whole(op.tensor("residual", 1))
    op.whole(op.tensor("weight", 2))
    for tid in op.made[1:]:
        op.take(tid, op.axis)


def _cut_batch_norm(op: OpCut) -> None:
    if op.axis == 1:
        raise NoCut("the cut axis is its channels', which its statistics are read along")
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.maybe("weight", 1), op.maybe("bias", 2), op.tensor("running_mean", 3), op.tensor("running_var", 4))
    op.whole(*op.made[1:])                       # the statistics it read: the same in every slice


def _cut_attention(op: OpCut) -> None:
    (mask_name, mask_at), _, (causal_name, causal_at) = ATTENTION[op.kind]
    query, key, value = op.tensor("query", 0), op.tensor("key", 1), op.tensor("value", 2)
    mask = op.maybe(mask_name, mask_at)
    if op.from_end == 1:
        raise NoCut("the cut axis is its heads' width")
    op.take(query, op.axis)
    op.slice_or_whole(mask)
    if op.from_end == 2:
        op.whole(key, value)
        if op.value(causal_name, causal_at):
            if mask is not None:
                raise NoCut("it is causal and has a mask besides")
            op.causal_keys = op.shape(key)[keys_axis(op.attributes)]
    else:
        op.slice_or_whole(key)
        op.slice_or_whole(value)
    op.unread = op.made[1:]


def keys_axis(attributes: Mapping[str, Any]) -> int:
    """K's axis of keys, from the layout recorded on the whole graph (`core/runtime/graph/sdpa_layout`)."""
    layout = attributes.get("nbx_k_pre_transposed")
    if layout is None:
        raise NoCut("it carries no recorded layout of K (nbx_k_pre_transposed)")
    return -1 if layout else -2


def _cut_reshape(op: OpCut) -> None:
    """The input's axis with as many entries before it that is a whole number of the cut's: an axis after the cut's may
    be folded into it (a batch and its rows, seen as rows), never one before it."""
    source = op.read[0]
    if op.kind in SIZES and len(op.listed(*SIZES[op.kind])) != len(op.out):
        raise NoCut("its sizes are not its output's axes")
    shape, before, entries = op.shape(source), math.prod(op.out[:op.axis]), op.extent // op.unit
    for axis, extent in enumerate(shape):
        if extent > 1 and extent % entries == 0 and math.prod(shape[:axis]) == before:
            return op.take(source, axis, extent // entries)
    raise NoCut("it mixes the cut axis with another")


def _cut_expand(op: OpCut) -> None:
    if len(op.listed("size", 1)) != len(op.out):
        raise NoCut("its sizes are not its output's axes")
    op.slice_or_whole(op.read[0])


def _cut_moved_axes(op: OpCut) -> None:
    """The views that keep, drop, add or swap whole axes."""
    source, rank = op.read[0], len(op.shape(op.read[0]))
    axis = op.axis
    if op.kind == "aten::permute":
        dims = op.listed("dims", 1)
        if not all(isinstance(d, int) for d in dims):
            raise NoCut(f"its dims are {dims!r}")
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
            raise NoCut("it drops every axis of one entry, a slice's own among them")
        shape = op.shape(source)
        gone = {d % rank for d in said if shape[d % rank] == 1}
        axis = [a for a in range(rank) if a not in gone][axis]
        if axis in {d % rank for d in said}:
            raise NoCut("it drops the cut axis where a slice has one entry")
    op.take(source, axis)


def _cut_slice(op: OpCut) -> None:
    source = op.read[0]
    shape = op.shape(source)
    if op.dim("dim", 1, len(shape), 0) == op.axis:
        end = op.value("end", 3)
        kept = op.integer("start", 2, 0) == 0 and op.integer("step", 4, 1) == 1 and (
            end is None or (isinstance(end, int) and end >= shape[op.axis]))
        if not kept:
            raise NoCut("it takes a part of the cut axis")
    op.take(source, op.axis)


def _cut_pixel_shuffle(op: OpCut) -> None:
    factor = op.integer("upscale_factor", 1)
    if op.from_end == 3:
        raise NoCut("the cut axis is its channels', which it spreads over the plane")
    unit = op.unit
    if op.from_end < 3:
        if unit % factor:
            raise NoCut(f"a slice of {unit} is not a whole number of its {factor} rows")
        unit //= factor
    op.take(op.tensor("self", 0), op.axis, unit)


def _cut_scatter(op: OpCut) -> None:
    source, index, src = op.tensor("self", 0), op.tensor("index", 2), op.maybe("src", 3)
    if op.dim("dim", 1, len(op.out)) == op.axis:
        raise NoCut("the cut axis is the one it scatters along")
    op.take(source, op.axis)
    op.take(index, op.axis)
    if src is not None:
        op.take(src, op.axis)


def _cut_slice_scatter(op: OpCut) -> None:
    if op.dim("dim", 2, len(op.out), 0) == op.axis:
        raise NoCut("the cut axis is the one it writes a part of")
    op.take(op.tensor("self", 0), op.axis)
    op.take(op.tensor("src", 1), op.axis)


def _cut_convolution(op: OpCut) -> None:
    x, weight = op.tensor("input", 0), op.tensor("weight", 1)
    if len(op.shape(weight)) != len(op.out) or len(op.out) < 3:
        raise NoCut("its input has no batch axis")
    if op.kind == "aten::convolution" and op.value("transposed", 6):
        raise NoCut("it is transposed: a slice of its output adds up parts of its neighbours")
    if op.axis == 1:
        raise NoCut("the cut axis is its channels', which it mixes")
    op.whole(weight, op.maybe("bias", 2))
    if op.axis == 0:
        return op.take(x, 0)
    stride, pad, dilation = (op.spatial(n, at, d) for n, at, d in (("stride", 3, 1), ("padding", 4, 0),
                                                                   ("dilation", 5, 1)))
    reach = dilation * (op.shape(weight)[op.axis] - 1)
    if (stride, pad, reach) == (1, 0, 0):
        return op.take(x, op.axis)
    op.reads_window(x, "reach", stride=stride, pad=pad, reach=reach)


def sizes_follow(op: Mapping[str, Any]) -> bool:
    """Whether the sizes an op with a halo writes come from the request's lengths."""
    attributes = op.get("attributes") or {}
    names = [(n, at) for n, at in (("stride", 3), ("padding", 4), ("dilation", 5)) if op["op_type"] in CONVOLUTIONS]
    names += [(PADS[op["op_type"]][0], 1)] if op["op_type"] in PADS else []
    names += [("output_size", 1)] if op["op_type"] in UPSAMPLES else []
    said = [optional_argument(attributes, *name) for name in names]
    return any(isinstance(v, dict) and v.get("type") != "scalar" for value in said
               for v in (value if isinstance(value, (list, tuple)) else [value]))


def _pad_sizes(op: OpCut) -> Tuple[int, int]:
    """What is added before and after the cut axis: the sizes are written from the last axis."""
    sizes, at = op.listed(PADS[op.kind][0], 1), 2 * (op.from_end - 1)
    return (op.number(sizes[at]), op.number(sizes[at + 1])) if at + 1 < len(sizes) else (0, 0)


def _cut_pad(op: OpCut) -> None:
    x, mode = op.read[0], PADS[op.kind][1] or op.value("mode", 2) or "constant"
    if mode not in ("constant", "replicate", "reflect"):
        raise NoCut(f"its mode is {mode!r}")
    left, right = _pad_sizes(op)
    if min(left, right) < 0:
        raise NoCut("it takes entries off the cut axis")
    if left or right or sizes_follow({"op_type": op.kind, "attributes": op.attributes}):
        op.reads_window(x, "pad", left=left, right=right, mode=mode)
    else:
        op.take(x, op.axis)


def _written_scale(op: OpCut) -> Tuple[Optional[float], bool]:
    """(the scale an upsampling's call writes for the cut axis, whether its output's length comes from it)"""
    axes, _, position = UPSAMPLES[op.kind]
    factors = op.value("scale_factors", position)
    if isinstance(factors, (list, tuple)):
        found, sized = factors[op.axis - 2], False
    else:
        found, sized = op.value(SCALES[axes][op.axis - 2], position + op.axis - 2), True
    found = found.get("value") if isinstance(found, dict) and found.get("type") == "scalar" else found
    if found is not None and not isinstance(found, (int, float)):
        raise NoCut(f"its scale is {found!r}")
    return (float(found) if found else None), sized


def _cut_upsample(op: OpCut) -> None:
    x, (_, how, _) = op.read[0], UPSAMPLES[op.kind]
    if op.axis < 2:
        return op.take(x, op.axis)
    scale, sized = _written_scale(op)
    op.reads_window(x, "resample", how=how, align=how == "linear" and bool(op.value("align_corners", 2)), scale=scale,
                    size=op.extent if sized or scale is None else None)


def _cut_group_norm(op: OpCut) -> None:
    weight, bias, _ = GROUP_NORMS[op.kind]
    if op.axis == 1:
        raise NoCut("the cut axis is its channels', which its groups are made of")
    op.take(op.tensor("input", 0), op.axis)
    op.whole(op.maybe("weight", weight), op.maybe("bias", bias))
    op.two_pass = op.axis > 1
    for tid in op.made[1:]:                      # mean and rstd, one per sample and group
        op.whole(tid) if op.two_pass else op.take(tid, 0)


def _cut_softmax(op: OpCut) -> None:
    op.take(op.read[0], op.axis)
    op.two_pass = op.dim("dim", 1, len(op.out)) == op.axis


def reduced_axes(op: Mapping[str, Any], rank: int) -> List[int]:
    """The axes a reduction goes over: those its call names, all where it names none."""
    said = optional_argument(op.get("attributes") or {}, "dim", 2 if op["op_type"] == VECTOR_NORM else 1)
    said = [said] if isinstance(said, int) else said
    if not all(isinstance(d, int) for d in said or ()):
        raise NoCut(f"its dim is {said!r}")
    return sorted({d % rank for d in said}) if said and rank else list(range(rank))


def _cut_reduction(op: OpCut) -> None:
    x = op.read[0]
    rank = len(op.shape(x))
    gone = reduced_axes({"op_type": op.kind, "attributes": op.attributes}, rank)
    kept = op.value("keepdim", 3 if op.kind == VECTOR_NORM else 2)
    left = list(range(rank)) if kept else [a for a in range(rank) if a not in gone]
    op.take(x, left[op.axis])


def _cut_joined(op: OpCut) -> None:
    """cat and stack along another axis than the cut; ATen's empty tensors of one axis carry nothing."""
    dim, stacked = op.dim("dim", 1, len(op.out), 0), op.kind == "aten::stack"
    if dim == op.axis:
        raise NoCut("the cut axis is the one it joins along")
    for tid in op.read:
        if op.shape(tid) == [0]:
            op.whole(tid)
        else:
            op.take(tid, op.axis - (stacked and dim < op.axis))


def _cut_split(op: OpCut) -> None:
    if op.dim("dim", 2, len(op.out), 0) == op.axis:
        raise NoCut("the cut axis is the one it splits")
    for tid in (*op.read[:1], *op.made[1:]):
        op.take(tid, op.axis)


def _cut_shaped_like(op: OpCut) -> None:
    """What it makes has the shape of its input and none of its values."""
    op.take(op.tensor("self", 0), op.axis)


#: the reshapes: they may fold the axes after the cut's into it, or take them apart
RESHAPES = tuple(f"aten::{n}" for n in ("view", "reshape", "_unsafe_view", "flatten"))
#: the views: they move no value, and a chain of nothing else is not worth a slice
PURE_VIEWS: Dict[str, Callable[[OpCut], None]] = {
    **{kind: _cut_reshape for kind in RESHAPES},
    **{f"aten::{n}": _cut_moved_axes for n in ("unsqueeze", "squeeze", "permute", "transpose", "t", "select", "alias",
                                               "detach", "view_as_complex", "view_as_real")},
    "aten::slice": _cut_slice, "aten::expand": _cut_expand}
#: the products and the table a stored matrix too large for the card is read from in bands
BANDED: Dict[str, Callable[[OpCut], None]] = {
    "aten::mm": _cut_matmul, "aten::bmm": _cut_matmul, "aten::matmul": _cut_matmul_other, "aten::addmm": _cut_addmm,
    "aten::baddbmm": _cut_addmm, "aten::linear": _cut_linear, "aten::embedding": _cut_embedding}
RULES: Dict[str, Callable[[OpCut], None]] = {
    **{kind: _cut_elementwise for kind in ELEMENTWISE}, **PURE_VIEWS, **BANDED,
    "aten::layer_norm": _cut_layer_norm, "aten::native_layer_norm": _cut_layer_norm,
    "aten::rms_norm": _cut_rms_norm, "custom::rms_norm": _cut_rms_norm,
    "custom::residual_rms_norm_fused": _cut_residual_rms_norm,
    **{kind: _cut_batch_norm for kind in BATCH_NORMS}, **{kind: _cut_attention for kind in ATTENTION},
    "aten::pixel_shuffle": _cut_pixel_shuffle, "aten::scatter": _cut_scatter,
    "aten::slice_scatter": _cut_slice_scatter,
    **{f"aten::{n}_like": _cut_shaped_like for n in ("empty", "zeros", "ones")},
    **{kind: _cut_convolution for kind in CONVOLUTIONS}, **{kind: _cut_pad for kind in PADS},
    **{kind: _cut_upsample for kind in UPSAMPLES}, **{kind: _cut_group_norm for kind in GROUP_NORMS},
    **{kind: _cut_softmax for kind in SOFTMAXES}, **{kind: _cut_reduction for kind in (*REDUCTIONS, VECTOR_NORM)},
    "aten::cat": _cut_joined, "aten::stack": _cut_joined, **{kind: _cut_split for kind in _SPLITS}}


def asked_by(op: Mapping[str, Any], shape_of: Callable[[str], Sequence[int]], axis: int, unit: int = 1,
              number: Callable[[Any], int] = _written) -> OpCut:
    """`op` cut along `axis` of its first output, every tensor of it accounted for."""
    cut = OpCut(op, shape_of, axis, unit, number)
    RULES[cut.kind](cut)
    lost = [t for t in (*cut.read, *cut.made) if t not in cut.asked and t not in cut.unread]
    if lost:
        raise NoCut(f"no rule says what a slice needs of its tensor {lost[0]}")
    return cut
