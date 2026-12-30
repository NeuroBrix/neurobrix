"""The PyTorch engine's operation splitter (compiled and sequential modes), on torch: `OperationSplitter`.
The Triton engine's is its own (`neurobrix.triton.core.module.operation_splitter`); a Triton mode reaching
this module is refused by name.

OperationSplitter - intercepts specific ops by op_uid to stream-execute them without ever materializing the full
intermediate tensor that would OOM (Prism's plan, `OperationSplitPlan`, names them): upsample -> conv fusion pairs,
banded convolutions and rms norms, chunked rank-5 convolutions, in-place adds and activations, the broadcast
pixel-shuffle chain and the band-streamed residual chains.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# The plan Prism hands over is shared by both engines: plain Python, no tensor (one class, one object).
from neurobrix.core.module.operation_splitter import OperationSplitPlan
from neurobrix.core.runtime.op_arguments import adds_unscaled
from neurobrix.pytorch import operation_split_sizes
from neurobrix.pytorch.kernels.ops import residual_chain_torch as _chain
from neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch import (
    fused_upsample_conv2d,
    make_upsample_proxy_interceptor,
    tiled_conv2d_spatial,
    tiled_rms_norm_spatial,
)

logger = logging.getLogger(__name__)

_TRITON_MODES = ("triton", "triton_sequential")


def _collect_arg_tids(arg, out_set) -> None:
    """Add to `out_set` every tensor id an op argument names (a tensor, a tuple of tensors, or a list of either)."""
    if isinstance(arg, dict):
        atype = arg.get("type")
        if atype in ("tensor", "tensor_ref"):
            t = arg.get("tensor_id")
            if t:
                out_set.add(t)
        elif atype == "tensor_tuple":
            for t in arg.get("tensor_ids", []):
                out_set.add(t)
        elif atype == "list":
            for item in arg.get("value", []):
                _collect_arg_tids(item, out_set)


# ============================================================================
# Operation split - intercepts specific ops by op_uid to stream-execute them
# without ever materializing the full intermediate tensor that would OOM.
#
# Pattern: Prism's ActivationProfiler flags ops whose output + workspace
# exceed the per-GPU VRAM budget. For Sana 4Kpx VAE the dominant overflow
# is the upsample_nearest2d::4 → convolution::62 pair (16 GB intermediate
# fp32 tensor consumed exactly once by the conv). Operation split fuses
# each pair via fused_upsample_conv2d which streams band-by-band without
# ever materializing the upsampled tensor. The interceptors ride on the
# graph executor's per-op_uid interceptor mechanism.
# ============================================================================


def conv3d_chunked(input_tensor, weight, bias=None, stride=1, padding=0, dilation=1,
                   transposed=False, output_padding=0, groups=1, *args, **kwargs):
    """A rank-5 convolution Prism planned to chunk (`OperationSplitPlan.conv3d_chunks`): F.conv3d over temporal output
    chunks, each chunk's input the frames its receptive field reads. Chunks of `operation_split_sizes.chunk_frames(frame
    bytes)` output frames."""
    def _t(v):
        return tuple(v) if isinstance(v, (list, tuple)) else (v, v, v)
    st, sh, sw = _t(stride)
    pt, ph, pw = _t(padding)
    dt, dh, dw = _t(dilation)
    kt = weight.shape[2]
    es = input_tensor.element_size()
    _need, frame = operation_split_sizes.conv3d_need(tuple(input_tensor.shape), tuple(weight.shape), (st, sh, sw),
                                            (pt, ph, pw), (dt, dh, dw), es, es)
    tc = operation_split_sizes.chunk_frames(frame)
    B, _Cin, T = input_tensor.shape[0], input_tensor.shape[1], input_tensor.shape[2]
    t_out = (T + 2 * pt - dt * (kt - 1) - 1) // st + 1
    out = None
    for t0 in range(0, t_out, tc):
        n = min(tc, t_out - t0)
        t_start = t0 * st - pt
        t_end = (t0 + n - 1) * st + dt * (kt - 1) + 1 - pt
        pad_l = max(0, -t_start)
        pad_r = max(0, t_end - T)
        xs = input_tensor[:, :, max(0, t_start):min(T, t_end)]
        if pad_l or pad_r:
            xs = F.pad(xs, (0, 0, 0, 0, pad_l, pad_r))
        y = F.conv3d(xs, weight, bias, (st, sh, sw), (0, ph, pw), (dt, dh, dw), groups)
        if out is None:
            out = torch.empty((B, y.shape[1], t_out, y.shape[3], y.shape[4]), dtype=y.dtype, device=y.device)
        out[:, :, t0:t0 + n] = y
        del xs, y
    return out


# --- the DAG reads the detectors share --------------------------------------------------------------------------------

def _ops_by_uid(dag: Dict[str, Any]) -> Dict[str, Any]:
    """The DAG's ops keyed by op_uid (the DAG holds them as a list or already keyed)."""
    ops = dag.get("ops", {})
    return {o["op_uid"]: o for o in ops} if isinstance(ops, list) else ops


def _arg_consumers(ops_by_uid: Dict[str, Any], order: List[str]) -> Dict[str, List[str]]:
    """tensor id -> the op_uids whose arguments (args and kwargs) read it, in execution order."""
    consumers: Dict[str, List[str]] = {}
    for op_uid in order:
        op = ops_by_uid.get(op_uid)
        if op is None:
            continue
        seen: set = set()
        attrs = op.get("attributes", {})
        for arg in attrs.get("args", []):
            _collect_arg_tids(arg, seen)
        for arg in attrs.get("kwargs", {}).values():
            _collect_arg_tids(arg, seen)
        for tid in seen:
            consumers.setdefault(tid, []).append(op_uid)
    return consumers


def _broadcast_dim(in_sh, out_sh) -> Tuple[int, int]:
    """(the one dim an expand broadcast from 1 to > 1, its size); (-1, 1) for none, or for more than one."""
    broadcast_dim, broadcast_factor = -1, 1
    for d in range(len(in_sh)):
        if in_sh[d] == 1 and out_sh[d] > 1:
            if broadcast_dim != -1:
                return -1, 1          # multiple broadcast dims - not this pattern
            broadcast_dim, broadcast_factor = d, out_sh[d]
    return broadcast_dim, broadcast_factor


def _sole_consumer(op: Dict[str, Any], op_type: str, consumers, ops_by_uid) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(uid, op) of the one consumer of `op`'s first output when it is an `op_type`, else None."""
    out_tid = op.get("output_tensor_ids", [None])[0]
    if out_tid is None:
        return None
    cons = consumers.get(out_tid, [])
    if len(cons) != 1:
        return None
    nxt = ops_by_uid.get(cons[0])
    if nxt is None or nxt.get("op_type") != op_type:
        return None
    return cons[0], nxt


def _pixel_shuffle_chain(op_uid: str, op: Dict[str, Any], consumers, ops_by_uid) -> Optional[Dict[str, Any]]:
    """The `expand -> clone -> view -> pixel_shuffle` chain starting at the expand `op`, None when it is not one."""
    in_shapes, out_shapes = op.get("input_shapes", []), op.get("output_shapes", [])
    if not in_shapes or not out_shapes or len(in_shapes[0]) != len(out_shapes[0]):
        return None
    broadcast_dim, broadcast_factor = _broadcast_dim(in_shapes[0], out_shapes[0])
    if broadcast_dim == -1:
        return None
    clone = _sole_consumer(op, "aten::clone", consumers, ops_by_uid)
    view = clone and _sole_consumer(clone[1], "aten::view", consumers, ops_by_uid)
    shuffle = view and _sole_consumer(view[1], "aten::pixel_shuffle", consumers, ops_by_uid)
    if not shuffle:
        return None
    ps_args = shuffle[1].get("attributes", {}).get("args", [])       # the upscale factor: the second argument
    upscale_factor = ps_args[1].get("value") if len(ps_args) >= 2 and isinstance(ps_args[1], dict) else None
    if upscale_factor is None:
        return None
    return {
        "expand_uid": op_uid,
        "clone_uid": clone[0],
        "view_uid": view[0],
        "pixel_shuffle_uid": shuffle[0],
        "bcast_dim": int(broadcast_dim),
        "bcast_factor": int(broadcast_factor),
        "post_clone_shape": tuple(clone[1].get("output_shapes", [[]])[0]),
        "post_view_shape": tuple(view[1].get("output_shapes", [[]])[0]),
        "upscale_factor": int(upscale_factor),
    }


#: Chain-eligible op types: pointwise and spatial-local ops, with optional feature-dim transformations.
#: A convolution adds (kH - 1) // 2 rows of halo to the input band; pointwise ops and the adds mid-chain (broadcast
#: bias adds) add none; custom::rms_norm reduces along the LAST (feature) dim, per pixel, no halo; permute / view /
#: reshape are zero-copy reshapes (the NCHW <-> NHWC sandwich around the rms_norm).
_CHAIN_OP_TYPES = {
    "aten::convolution": "conv",
    "aten::silu": "pointwise",
    "aten::gelu": "pointwise",
    "aten::relu": "pointwise",
    "aten::add": "pointwise",
    "aten::mul": "pointwise",
    "custom::rms_norm": "rms_norm",
    "aten::permute": "permute",
    "aten::view": "reshape",
    "aten::reshape": "reshape",
}

#: The longest chain walked from its start (a safety bound: real chains are far shorter).
_CHAIN_WALK_LIMIT = 32


def _out_shape(op: Dict[str, Any], shape_of) -> Optional[List[int]]:
    """An op's first output extents: at the request through `shape_of`, else the DAG's built extents."""
    if shape_of is None:
        return (op.get("output_shapes") or [None])[0]
    outs = op.get("output_tensor_ids") or []
    return shape_of(outs[0]) if outs else None


def _adds_plainly(op: Dict[str, Any]) -> bool:
    """False for an `aten::add` that scales its second input: a band-streamed chain adds its terms as they are."""
    return op.get("op_type") != "aten::add" or adds_unscaled(op)


def _fork_and_merge(t_base_consumers: List[str], ops_by_uid, exec_idx) -> Optional[Tuple[str, str]]:
    """(merge_uid, chain_start_uid) among a fork's two consumers: the merge is the one aten::add, after the start."""
    c_a, c_b = t_base_consumers
    type_a = ops_by_uid.get(c_a, {}).get("op_type")
    type_b = ops_by_uid.get(c_b, {}).get("op_type")
    if type_a == "aten::add" and type_b != "aten::add":
        merge_uid, chain_start_uid = c_a, c_b
    elif type_b == "aten::add" and type_a != "aten::add":
        merge_uid, chain_start_uid = c_b, c_a
    else:
        return None
    if exec_idx.get(merge_uid, -1) <= exec_idx.get(chain_start_uid, -1) or not _adds_plainly(ops_by_uid[merge_uid]):
        return None
    return merge_uid, chain_start_uid


def _walk_chain(chain_start_uid: str, merge_uid: str, ops_by_uid, consumers) -> Optional[Tuple[List[str], int]]:
    """(the chain's op_uids, its summed conv halo) of the linear chain from `chain_start_uid` to the merge: each op
    of a chain-eligible type and read by exactly one consumer, the next op; None when the walk does not reach the
    merge."""
    chain_uids: List[str] = []
    halo_total = 0
    cur_uid = chain_start_uid
    for _ in range(_CHAIN_WALK_LIMIT):
        cur_op = ops_by_uid.get(cur_uid, {})
        category = _CHAIN_OP_TYPES.get(cur_op.get("op_type", ""))
        if category is None or not _adds_plainly(cur_op):
            return None
        if category == "conv":
            in_shapes = cur_op.get("input_shapes", [])
            if len(in_shapes) >= 2 and len(in_shapes[1]) == 4:      # weight [out_c, in_c, kH, kW]
                halo_total += (int(in_shapes[1][2]) - 1) // 2
        chain_uids.append(cur_uid)
        cur_outs = cur_op.get("output_tensor_ids", [])
        cur_cons = consumers.get(cur_outs[0], []) if len(cur_outs) == 1 else []
        if len(cur_cons) != 1:
            return None
        if cur_cons[0] == merge_uid:
            return chain_uids, halo_total
        cur_uid = cur_cons[0]
    return None


def _band_tileable(chain_uids: List[str], spatial_h: int, ops_by_uid, shape_of) -> bool:
    """Whether every chain intermediate is rank 4 and holds the fork's `spatial_h` rows along some axis (NCHW and
    NHWC both qualify); rank-5+ broadcast chains have their own pattern, rank 3 does not belong in a spatial chain."""
    for cu in chain_uids:
        shp = _out_shape(ops_by_uid.get(cu, {}), shape_of)
        if not shp or len(shp) != 4 or spatial_h not in [int(d) for d in shp]:
            return False
    return True


def _residual_chain_at(fork_uid: str, dag_view: Dict[str, Any], threshold_bytes: int,
                       shape_of) -> Optional[Dict[str, Any]]:
    """The residual chain forking at `fork_uid` (`OperationSplitter._detect_residual_chains`), None when the op
    forks none. `dag_view`: ops_by_uid, consumers, exec_idx and output_ids of the DAG."""
    ops_by_uid, consumers = dag_view["ops_by_uid"], dag_view["consumers"]
    fork_op = ops_by_uid.get(fork_uid)
    out_tids = fork_op.get("output_tensor_ids", []) if fork_op is not None else []
    if len(out_tids) != 1 or out_tids[0] in dag_view["output_ids"]:
        return None
    t_base_consumers = consumers.get(out_tids[0], [])
    if len(t_base_consumers) != 2:          # EXACTLY 2 consumers: the chain start and the merge
        return None
    fork_oshape = _out_shape(fork_op, shape_of)
    if not fork_oshape or len(fork_oshape) != 4:
        return None
    elems = 1
    for d in fork_oshape:
        elems *= max(1, int(d))
    if elems * 4 < threshold_bytes:         # the base's size at fp32 (conservative)
        return None
    ends = _fork_and_merge(t_base_consumers, ops_by_uid, dag_view["exec_idx"])
    walked = ends and _walk_chain(ends[1], ends[0], ops_by_uid, consumers)
    if not walked or len(walked[0]) < 3:
        return None
    if not _band_tileable(walked[0], int(fork_oshape[2]), ops_by_uid, shape_of):
        return None
    return {
        "fork_uid": fork_uid,
        "merge_uid": ends[0],
        "chain_uids": list(walked[0]),
        "spatial_axis": 2,
        "halo": int(walked[1]),
        "shape": [int(x) for x in fork_oshape],
        "bytes_fp32": int(elems * 4),
    }


# --- the interceptors the plan wires ----------------------------------------------------------------------------------

def make_conv_interceptor(tile_factor: int) -> Callable:
    """The conv of a fusion pair: reads the upsample's proxy and runs the band-streamed fused kernel."""
    def _conv(input_or_proxy, weight, bias=None, stride=1, padding=0, dilation=1,
              transposed=False, output_padding=0, groups=1, *args, **kwargs):
        return fused_upsample_conv2d(
            input_or_proxy, weight, bias,
            stride=stride, padding=padding, dilation=dilation,
            transposed=transposed, output_padding=output_padding,
            groups=groups, tile_factor=tile_factor,
        )
    return _conv


def make_tiled_conv(tile_factor: int) -> Callable:
    """A standalone conv run in bands of its output rows (its input already materialized; its workspace would OOM)."""
    def _tiled(input_tensor, weight, bias=None, stride=1, padding=0, dilation=1,
               transposed=False, output_padding=0, groups=1, *args, **kwargs):
        return tiled_conv2d_spatial(
            input_tensor, weight, bias,
            stride=stride, padding=padding, dilation=dilation,
            transposed=transposed, output_padding=output_padding,
            groups=groups, tile_factor=tile_factor,
        )
    return _tiled


def make_tiled_rms(tile_factor: int) -> Callable:
    """An rms_norm run in bands of rows."""
    def _tiled(x, weight, *, epsilon, weight_dtype=None):         # `epsilon`: the name the graph's op states it under
        return tiled_rms_norm_spatial(x, weight, epsilon, tile_factor=tile_factor, weight_dtype=weight_dtype)
    return _tiled


def _add_into(target: torch.Tensor, other: Any, alpha: float) -> torch.Tensor:
    """`target + alpha * other` written into `target`, `other` cast to the target's dtype where the promotion keeps
    the target's; a wider result is `torch.add` in a new buffer, never written into the narrower target."""
    if hasattr(other, 'dtype') and other.dtype != target.dtype:
        if torch.promote_types(target.dtype, other.dtype) == target.dtype:
            other = other.to(target.dtype)
        else:
            return torch.add(target, other, alpha=alpha)
    target.add_(other, alpha=alpha)
    return target


def _inplace_add_interceptor(reuse_index: int) -> Callable:
    """A residual aten::add whose input `reuse_index` dies at it (Prism's liveness proof): written into that input."""
    def _inplace_add(a, b, alpha=1.0, *args, **kwargs):
        target = a if reuse_index == 0 else b
        other = b if reuse_index == 0 else a
        if not isinstance(target, torch.Tensor):
            raise TypeError(f"ZERO FALLBACK: an in-place add met a {type(target).__name__} as its target, not a torch "
                            f"tensor")
        if reuse_index == 1 and float(alpha) != 1.0:        # b += alpha * a is not a + alpha * b
            return torch.add(a, b, alpha=float(alpha))
        return _add_into(target, other, float(alpha))
    _inplace_add.self_manages_dtype = True
    return _inplace_add


def _clone_proxy_interceptor() -> Callable:
    """The clone of a broadcast pixel-shuffle chain: the graph's `clone(..., memory_format=torch.contiguous_format)`
    made explicit, so the downstream view always sees a strictly contiguous tensor."""
    def _clone_proxy(input_tensor, *_args, **_kwargs):
        return input_tensor.clone(memory_format=torch.contiguous_format)
    _clone_proxy.self_manages_dtype = True
    return _clone_proxy


def _view_proxy_interceptor() -> Callable:
    """The view of a broadcast pixel-shuffle chain, as `.reshape()`: the same on a contiguous tensor, and it tolerates
    an input the upstream clone left non-contiguous (torch's own advice: "Use .reshape(...) instead.")."""
    def _view_proxy(input_tensor, *args, **_kwargs):
        if args:
            first = args[0]
            if isinstance(first, (list, tuple)):
                return input_tensor.reshape(*first)
            return input_tensor.reshape(*args)
        return input_tensor.reshape(input_tensor.shape)
    _view_proxy.self_manages_dtype = True
    return _view_proxy


def _pixel_shuffle_proxy_interceptor() -> Callable:
    """The pixel_shuffle of a broadcast pixel-shuffle chain: torch's own."""
    def _pixel_shuffle_proxy(input_tensor, upscale_factor, *_args, **_kwargs):
        return F.pixel_shuffle(input_tensor, int(upscale_factor))
    _pixel_shuffle_proxy.self_manages_dtype = True
    return _pixel_shuffle_proxy


class _ChainNode:
    """The one interceptor of an op_uid that a residual chain touches. One uid may be at once the merge of chain N
    and the fork of chain N+1 (DC-AE stacked residual blocks at the same spatial scale); each call, in order:

    1. drain a chain whose merge ends here (its precomputed result, from the registry, is this op's value);
    2. as a chain intermediate: at the first one, run the band-streamed chain on the pending fork value (the fork's
       input slots are freed by the dispatcher between the fork call and this one - that is what makes the peak fit
       on a tight 16 GiB card), then answer a `ChainSentinel` (the chain's ops downstream are intercepted too);
    3. if no chain gave the value, run the natural add (this node forks one or more chains), in place when the plan
       says its input dies here;
    4. stash the value for every chain that starts here (deferred to its first intermediate).

    `registry` (chain_id -> merge result) and `pending` (chain_id -> fork value) are the engine's, shared by every
    node: a fork's entry is drained by another node's call.

    `executor` is the one that RUNS the op: the component's own, or the piece that holds the op when the component is
    streamed (`bound_to`, asked by `LayerStreamingStrategy`). Its graph and its weights are read at each run and never
    kept: a piece's weights leave with the piece.
    """

    self_manages_dtype = True

    def __init__(self, uid: str, roles: Dict[str, List[Dict[str, Any]]], executor, registry: Dict[str, Any],
                 pending: Dict[str, Any], reuse_index: Optional[int]):
        self.uid = uid
        self.roles = roles
        self.executor = executor
        self.registry = registry
        self.pending = pending
        self.reuse_index = reuse_index

    def bound_to(self, executor) -> "_ChainNode":
        """This node for `executor`: same roles, same registry and pending map, the graph and weights it holds."""
        return _ChainNode(self.uid, self.roles, executor, self.registry, self.pending, self.reuse_index)

    def __call__(self, *args, **kwargs):
        value = None
        for merge_spec in self.roles["merges"]:
            if merge_spec["chain_id"] in self.registry:
                value = self.registry.pop(merge_spec["chain_id"])
                break
        if self.roles["intermediate_for"]:
            return self._intermediate(self.roles["intermediate_for"][0])
        if value is None:
            if len(args) < 2:
                return None
            value = self._natural_add(args, kwargs)
        for fork_spec in self.roles["forks"]:
            if isinstance(value, torch.Tensor):
                self.pending[fork_spec["chain_id"]] = value
        return value

    def _resolve(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return _chain.resolve_chain_weights(spec, self.executor._dag, getattr(self.executor, "_weights", None) or {})

    def _intermediate(self, spec: Dict[str, Any]):
        """A chain intermediate: the chain run at its first one, a sentinel for the chain's result at every one
        (None while the chain is not computed)."""
        cid = spec["chain_id"]
        if cid in self.pending:
            self._run_chain(spec, self.pending.pop(cid))
        if cid in self.registry:
            t = self.registry[cid]
            return _chain.ChainSentinel(cid, tuple(spec["shape"]), t.dtype, t.device)
        return None

    def _run_chain(self, spec: Dict[str, Any], t_base: torch.Tensor) -> None:
        """The band-streamed chain on the fork value, its result registered. ZERO FALLBACK: a chain whose weights do
        not resolve, or whose merge fails, is a crash naming the chain and the op - never the un-merged base tensor
        substituted (the chain ops are intercepted: they would be silently dropped, the run continuing to a wrong
        output; engine audit #2, 2026-07-05)."""
        cid = spec["chain_id"]
        cw = self._resolve(spec)
        if not cw:
            raise RuntimeError(
                f"Residual-chain weight resolution failed for chain '{cid}' at op '{self.uid}': "
                f"resolve_chain_weights could not resolve a required param:: weight from the DAG/executor weights. "
                f"Refusing to substitute the un-merged base tensor - the chain ops are intercepted and would be "
                f"silently dropped.")
        try:
            pre = torch.cuda.memory_allocated() / 1024**2
            # Both are the plan's: the detector writes the halo, Prism the band factor (`residual_chain_band_factor`).
            merge_out = _chain.band_streamed_chain_torch(t_base, cw, tile_factor=int(spec["tile_factor"]),
                                                         halo=int(spec["halo"]))
            post = torch.cuda.memory_allocated() / 1024**2
            logger.debug(f"[S5_CHAIN_OK] {cid} pre={pre:.0f}MB post={post:.0f}MB")
            self.registry[cid] = merge_out
        except Exception as e:
            raise RuntimeError(
                f"Band-streamed residual-chain merge failed for chain '{cid}' at op '{self.uid}' "
                f"({type(e).__name__}: {e}). Refusing to substitute the un-merged base tensor - that continues the "
                f"run to a silently corrupt output. Fix the chain wrapper / kernel failure at its source.") from e

    def _natural_add(self, args, kwargs):
        """The fork's own add. With an in-place reuse contract (the plan's in-place adds: the chain node replaces
        the standalone in-place-add interceptor of its uid, so it honours the contract itself - a fork add of the
        8 GiB class must not allocate a fresh buffer its dying input already owns, Sana 4Kpx VAE aten.add::86), the
        result is written INTO the dying input. Reusing input 1 computes b += alpha * a, equal to a + alpha * b
        only when alpha == 1, so that reuse requires alpha == 1."""
        alpha = kwargs.get("alpha", 1.0)
        if len(args) > 2 and isinstance(args[2], (int, float)):
            alpha = args[2]
        ridx = self.reuse_index
        if ridx is not None and (ridx == 0 or float(alpha) == 1.0):
            target = args[0] if ridx == 0 else args[1]
            other = args[1] if ridx == 0 else args[0]
            if isinstance(target, torch.Tensor) and isinstance(other, torch.Tensor):
                # `other` cast to the target's dtype where the promotion keeps the target's; a wider result is the
                # plain add below, in a new buffer, never written into the narrower target
                if other.dtype != target.dtype and torch.promote_types(target.dtype, other.dtype) == target.dtype:
                    other = other.to(target.dtype)
                if other.dtype == target.dtype:
                    return target.add_(other, alpha=float(alpha))
        if isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            return torch.add(args[0], args[1], alpha=float(alpha))
        return args[0] + args[1]


def _chain_roles(plan: OperationSplitPlan) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """op_uid -> its roles in the plan's residual chains: the chains it forks, merges, and is an intermediate of
    (each spec carrying its chain_id, `<component>::<fork>-><merge>`)."""
    roles: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    def _of(uid):
        return roles.setdefault(uid, {"forks": [], "merges": [], "intermediate_for": []})
    for spec in plan.residual_chains:
        spec_with_cid = dict(spec)
        spec_with_cid["chain_id"] = f"{plan.component_name}::{spec['fork_uid']}->{spec['merge_uid']}"
        _of(spec["fork_uid"])["forks"].append(spec_with_cid)
        _of(spec["merge_uid"])["merges"].append(spec_with_cid)
        for uid in spec["chain_uids"]:
            _of(uid)["intermediate_for"].append(spec_with_cid)
    return roles


class OperationSplitter:
    """Builds and registers per-op_uid interceptors on a GraphExecutor.

    Constructed by Prism via from_operation_split_plan() once the strategy
    cascade has decided that operation split is necessary on a given
    component. Wires interceptors via graph_executor.register_op_uid_interceptors
    which is hot-swap-safe (no recompilation of the sequence).
    """

    # aten op -> the torch.nn.functional function that computes it. Each is strictly element-wise with MATCHED
    # OFFSETS (no cross-lane read): that is what makes writing into the input correct by construction, and the only
    # property that admits an op to this map. An op that reduces, gathers, shifts or reads a neighbour does NOT
    # belong here however element-wise it looks from outside; the gate at
    # tests/unit/kernels/test_an_elementwise_op_can_write_into_its_input.py runs each one both ways and compares.
    INPLACE_SAFE_UNARY = {
        "aten::leaky_relu": "leaky_relu",
        "aten::relu": "relu",
        "aten::silu": "silu",
        "aten::gelu": "gelu",
        "aten::hardswish": "hardswish",
        "aten::elu": "elu",
        "aten::mish": "mish",
    }

    def __init__(self, plan: OperationSplitPlan):
        self.plan = plan

    @classmethod
    def from_operation_split_plan(cls, plan: OperationSplitPlan) -> Optional["OperationSplitter"]:
        """Factory - returns None if the plan is empty (no overflow ops)."""
        if plan.is_empty():
            return None
        return cls(plan)

    @staticmethod
    def _detect_pixel_shuffle_broadcast_chains(graph_executor) -> List[Dict[str, Any]]:
        """Detect the expand→clone→view→pixel_shuffle pattern in the DAG.

        Returns one dict per chain with the uids and broadcast/shape metadata for register_into_graph_executor to
        wire the clone, view and pixel_shuffle interceptors. Pattern criteria (all must hold):
          1. the expand broadcasts exactly one dim (input size 1, output size > 1);
          2. expand's only consumer is an aten.clone op;
          3. clone's only consumer is an aten.view op;
          4. view's only consumer is an aten.pixel_shuffle op, whose upscale factor (its second argument) is read.

        On Sana 4Kpx VAE this matches 1 chain (expand::41 → clone::5 → view::95 → pixel_shuffle::4). Universal: any
        model with this decomposition pattern is matched.
        """
        dag = getattr(graph_executor, '_dag', None)
        if dag is None:
            return []
        ops_by_uid = _ops_by_uid(dag)
        order = dag.get("execution_order", [])
        consumers = _arg_consumers(ops_by_uid, order)
        chains: List[Dict[str, Any]] = []
        for op_uid in order:
            op = ops_by_uid.get(op_uid)
            if op is None or op.get("op_type") != "aten::expand":
                continue
            chain = _pixel_shuffle_chain(op_uid, op, consumers, ops_by_uid)
            if chain is not None:
                chains.append(chain)
        return chains

    @staticmethod
    def build_inplace_unary_interceptor(op_type, min_bytes):
        """Return the runtime interceptor for one in-place-safe unary.

        In-place (the shared-buffer optimisation) is applied only when the tensor is BIG enough to be worth it
        (`min_bytes`, read from the tensor at call time) AND contiguous; otherwise the ordinary out-of-place op
        runs. A tensor that is not a torch tensor is refused by name.
        """
        fn_name = OperationSplitter.INPLACE_SAFE_UNARY[op_type]
        tfn = getattr(F, fn_name, None)
        if tfn is None:
            raise RuntimeError(
                f"ZERO FALLBACK: in-place-unary interceptor for {op_type!r} has no torch.nn.functional.{fn_name}. "
                f"Register a torch route before marking it in-place safe.")

        def _inplace_unary(x, *args, **kwargs):
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"ZERO FALLBACK: the in-place-unary interceptor for {op_type!r} met a "
                                f"{type(x).__name__}, not a torch tensor")
            # Bytes at the tensor's own width - no guessed width.
            _n = 1
            for _d in x.shape:
                _n *= int(_d)
            if _n * x.element_size() >= min_bytes and x.is_contiguous():
                try:
                    return tfn(x, *args, inplace=True, **kwargs)
                except TypeError:
                    return tfn(x, *args, **kwargs)     # no `inplace` kwarg on this one (gelu)
            return tfn(x, *args, **kwargs)

        _inplace_unary.self_manages_dtype = True
        return _inplace_unary

    @staticmethod
    def _detect_inplace_unary_candidates(graph_executor) -> List[Tuple[str, str]]:
        """Element-wise unary ops that can write into the buffer they consume.

        An activation reads one tensor and writes another of identical shape. Where the tensor it reads has NO other
        consumer and is not a graph output, the second buffer is pure waste. The case that motivated it:
        real-esrgan-x8 at 1024x1024 on a 16 GB V100, `aten.convolution::349` producing [1, 64, 8192, 8192] fp16
        (8 GiB) consumed by `aten.leaky_relu::278` alone, the activation asking for another 8 GiB with 6.4 GB free.
        Writing into the input takes that pair's peak from 16.4 GB to 8.2 GB.

        Same liveness rule as Prism's in-place adds (`PrismSolver._identify_inplace_add_candidates_static`) and the
        same DAG-static basis. Returns `(op_uid, op_type)` for every op whose input provably dies at it. Liveness is
        a property of the GRAPH and is settled here; size is a property of the REQUEST (the DAG carries the BUILT
        extents) and is settled in the interceptor, which holds the real tensor - so this detector takes no byte
        threshold.
        """
        dag = getattr(graph_executor, '_dag', None)
        if dag is None:
            return []
        ops_by_uid = _ops_by_uid(dag)
        order = dag.get("execution_order", [])
        output_ids = set(dag.get("output_tensor_ids", []))
        consumers: Dict[str, List[str]] = {}
        for op_uid in order:
            op = ops_by_uid.get(op_uid)
            if op is None:
                continue
            for tid in op.get("input_tensor_ids", []) or []:
                consumers.setdefault(tid, []).append(op_uid)
        out: List[Tuple[str, str]] = []
        for op_uid in order:
            op = ops_by_uid.get(op_uid)
            if op is None or op.get("op_type", "") not in OperationSplitter.INPLACE_SAFE_UNARY:
                continue
            in_tids = op.get("input_tensor_ids", []) or []
            oshapes = op.get("output_shapes", []) or []
            ishapes = op.get("input_shapes", []) or []
            # Exactly one input, and the output the SAME shape: an activation that broadcast or changed rank would
            # write a different number of elements into the buffer it read.
            if len(in_tids) != 1 or not oshapes or not ishapes or list(ishapes[0]) != list(oshapes[0]):
                continue
            # The liveness proof: a tensor read by anything else, or handed back as a graph output, is still needed.
            if consumers.get(in_tids[0], []) != [op_uid] or in_tids[0] in output_ids:
                continue
            out.append((op_uid, op.get("op_type", "")))
        return out

    @staticmethod
    def _detect_residual_chains(
        graph_executor,
        shape_of: Optional[Callable[[str], Optional[List[int]]]] = None,
    ) -> List[Dict[str, Any]]:
        """Detect long residual chains (`fork → ≥3-op chain → merge`).

        Structural signature (NO model name lookup):

          1. A producer op (the **fork**) produces a tensor `T_base`.
          2. `T_base` has EXACTLY 2 consumers: the first op of a chain
             AND an `aten::add` (the **merge**) that takes `T_base` as
             one of its inputs.
          3. Between the chain start and merge: a linear chain of N ≥ 3
             intermediate ops where each op has exactly ONE consumer
             (the next op in the chain). The last chain op feeds the
             merge as the OTHER input.
          4. All chain intermediates AND `T_base` share the same spatial
             extent (H) so the chain is uniformly band-tileable.
          5. `T_base` size (fp32, conservative) ≥ the branch's
             `operation_split_sizes.residual_chain_min_base_bytes_fp32()`.

        Returns a list of dicts:
          {"fork_uid": str, "merge_uid": str, "chain_uids": [str, ...],
           "spatial_axis": 2, "halo": int, "shape": [N, C, H, W],
           "bytes_fp32": int}

        `spatial_axis` is the H dimension of NCHW tensors (axis 2), the axis the chain is tiled along. `halo` is the
        accumulated `(kernel_size - 1) // 2` across all chain convolutions; the caller expands the input band by it.

        Validated on Sana 4Kpx VAE: matches 4 chains (one per DC-AE block at 4096², 2048², 1024², 512²); returns []
        for Sana 1024 VAE, PixArt KL-AE, TinyLlama.

        `shape_of(tensor_id)`: the tensor's extents at the REQUEST (`PrismSolver._request_shape_of`, the one sizing
        rule): the base-size threshold, the spatial test and the spec's `shape` / `bytes_fp32` (which set the band
        factor) are read from it. Without it, the DAG's built extents.
        """
        threshold_bytes = operation_split_sizes.residual_chain_min_base_bytes_fp32()
        dag = getattr(graph_executor, '_dag', None)
        if dag is None:
            return []
        ops_by_uid = _ops_by_uid(dag)
        order = dag.get("execution_order", [])
        dag_view = {"ops_by_uid": ops_by_uid, "consumers": _arg_consumers(ops_by_uid, order),
                    "exec_idx": {uid: i for i, uid in enumerate(order)},
                    "output_ids": set(dag.get("output_tensor_ids", []))}
        chains: List[Dict[str, Any]] = []
        seen_chains: set = set()
        for fork_uid in order:
            chain = _residual_chain_at(fork_uid, dag_view, threshold_bytes, shape_of)
            # never the same merge registered as the end of two different forks' chains (defensive)
            if chain is None or (fork_uid, chain["merge_uid"]) in seen_chains:
                continue
            seen_chains.add((fork_uid, chain["merge_uid"]))
            chains.append(chain)
        return chains

    def register_into_graph_executor(self, graph_executor) -> int:
        """Wire all op_uid interceptors. Returns the count registered.

        Called by RuntimeExecutor right after the component's GraphExecutor is created, BEFORE the first execute()
        so interceptors are in place when the sequence is compiled. A Triton mode is refused by name: the Triton
        engine's operation split is its own.
        """
        mode = getattr(graph_executor, "mode", None)
        if mode in _TRITON_MODES:
            raise RuntimeError(
                f"ZERO FALLBACK: [OperationSplitter] '{self.plan.component_name}': mode {mode!r} is the Triton "
                f"engine's - this is the PyTorch engine's operation split (compiled / sequential)")
        OperationSplitPlan.refuse_host_staged_whole(self.plan)
        self._take_decisions(graph_executor)
        interceptors: Dict[str, Callable] = {}
        self._wire_fusion_pairs(interceptors)
        self._wire_tiled_ops(interceptors)
        for op_uid, reuse_index in self.plan.inplace_adds:
            interceptors[op_uid] = _inplace_add_interceptor(reuse_index)
        if self.plan.inplace_unary:
            # `operation_split_sizes.inplace_min_bytes()`, the same figure the in-place adds use; compared at call time with
            # the tensor's bytes, never the DAG's (see `_detect_inplace_unary_candidates`).
            min_bytes = int(operation_split_sizes.inplace_min_bytes())
            for op_uid, op_type in self.plan.inplace_unary:
                interceptors[op_uid] = OperationSplitter.build_inplace_unary_interceptor(op_type, min_bytes)
        chain_specs = self._wire_pixel_shuffle_chains(interceptors, graph_executor)
        chains_active = bool(self.plan.residual_chains) and mode in ("compiled", "sequential")
        if chains_active:
            self._wire_residual_chains(interceptors, graph_executor)
        return self._register(graph_executor, interceptors, chain_specs, chains_active, mode)

    def _take_decisions(self, graph_executor) -> None:
        """The in-place residual adds are Prism's decision, taken at the REQUEST it priced
        (`_identify_inplace_add_candidates_static` under `_request_shape_of`) and handed over with every plan it
        emits; the runtime never re-detects them at the DAG's BUILT extents (a re-detection there installed adds the
        estimate never priced or dropped adds it did: Sana_1600M_4Kpx_BF16 rebuilt at a 7x10 latent, 2026-10-12).
        A plan that carries no decision is refused by name. The in-place activations are detected here, on the
        DAG's liveness, when the plan carries none."""
        if self.plan.inplace_adds is None:
            raise RuntimeError(
                f"[OperationSplitter] '{self.plan.component_name}': the plan carries no "
                f"in-place-add decision (inplace_adds is None) - Prism decides them at the "
                f"request it prices and hands them over with the plan; the runtime does not "
                f"re-detect them at the build's extents")
        if not self.plan.inplace_unary:
            self.plan.inplace_unary = self._detect_inplace_unary_candidates(graph_executor)

    def _wire_fusion_pairs(self, interceptors: Dict[str, Callable]) -> None:
        """Upsample → conv fusion pairs: the upsample answers a FusionUpsampleProxy (no compute), the conv reads it
        and runs the band-streaming fused kernel."""
        for upsample_uid, conv_uid, tile_factor in self.plan.fusion_pairs:
            interceptors[upsample_uid] = make_upsample_proxy_interceptor()
            interceptors[conv_uid] = make_conv_interceptor(tile_factor)

    def _wire_tiled_ops(self, interceptors: Dict[str, Callable]) -> None:
        """The chunked rank-5 convolutions, then the standalone tiled ops (no fusion: the input is materialized but
        the op's workspace alone would OOM): convolutions and rms norms. Any other op the plan tiles is refused by
        name - the budget was accepted with it banded, so it is never run whole instead."""
        for op_uid in self.plan.conv3d_chunks:
            interceptors[op_uid] = conv3d_chunked
        for op_uid, op_type, tile_factor in self.plan.tiled_ops:
            cl = op_type.split("::")[-1]
            if cl in ("convolution", "conv2d", "_convolution"):
                interceptors[op_uid] = make_tiled_conv(tile_factor)
            elif cl == "rms_norm":
                interceptors[op_uid] = make_tiled_rms(tile_factor)
            else:
                raise RuntimeError(
                    f"[OperationSplitter] '{self.plan.component_name}': the plan tiles "
                    f"{op_uid} ({op_type}) and no tiled implementation of {cl!r} exists - the "
                    f"budget was accepted with it banded, so it is never run whole instead")

    def _wire_pixel_shuffle_chains(self, interceptors: Dict[str, Callable], graph_executor) -> List[Dict[str, Any]]:
        """The `expand -> clone -> view -> pixel_shuffle` chains of the DAG: an explicit contiguous clone, a reshape
        for the view and torch's pixel_shuffle. Returns the chains wired."""
        chain_specs = self._detect_pixel_shuffle_broadcast_chains(graph_executor)
        for spec in chain_specs:
            interceptors[spec['clone_uid']] = _clone_proxy_interceptor()
            interceptors[spec['view_uid']] = _view_proxy_interceptor()
            interceptors[spec['pixel_shuffle_uid']] = _pixel_shuffle_proxy_interceptor()
            logger.debug(
                f"[OperationSplitter] F2 pixel_shuffle broadcast-aware "
                f"chain wired: {spec['expand_uid']} -> {spec['clone_uid']} -> "
                f"{spec['view_uid']} -> {spec['pixel_shuffle_uid']} (bcast_dim={spec['bcast_dim']} "
                f"bcast={spec['bcast_factor']} r={spec['upscale_factor']})")
        return chain_specs

    def _wire_residual_chains(self, interceptors: Dict[str, Callable], graph_executor) -> None:
        """Residual chain band-streaming: one `_ChainNode` on the fork, every chain intermediate and the merge of each
        chain of the plan. A uid that is also an in-place add takes the chain node (which honours the reuse)."""
        if not hasattr(self, "_chain_registry"):
            self._chain_registry: Dict[str, Any] = {}       # chain_id -> precomputed merge tensor
        if not hasattr(self, "_pending_chain"):
            self._pending_chain: Dict[str, Any] = {}        # chain_id -> the fork's value, drained at its first intermediate
        reuse = dict(self.plan.inplace_adds or [])
        roles = _chain_roles(self.plan)
        for uid, node_roles in roles.items():
            interceptors[uid] = _ChainNode(uid, node_roles, graph_executor, self._chain_registry, self._pending_chain,
                                           reuse.get(uid))
        logger.debug(
            f"[S5] residual chains wired: "
            f"{len(self.plan.residual_chains)} chains across "
            f"{len(roles)} op nodes "
            f"on component '{self.plan.component_name}'"
        )

    def _register(self, graph_executor, interceptors: Dict[str, Callable], chain_specs, chains_active: bool,
                  mode) -> int:
        """Hand the interceptors to the graph executor with what a streamed component's pieces
        (`LayerStreamingStrategy`) must be told:
          groups  - interceptors that hand each other a value no executor knows (a fusion proxy, a residual chain's
                    stashed band result; the pixel-shuffle chain is kept whole too): one executor runs all of a
                    group, a group split across a seam is refused;
          planned - the ops the PLAN tiles (`operation_split`, priced by Prism): a piece runs each of them banded,
                    or the run is refused. The in-place reuses and the pixel-shuffle chain are detected on the
                    whole graph's liveness, and are not the plan's.
        Every op the plan tiles runs tiled, or the run is refused by name."""
        groups = [(u, c) for u, c, _tf in self.plan.fusion_pairs]
        groups += [(sp['clone_uid'], sp['view_uid'], sp['pixel_shuffle_uid']) for sp in chain_specs]
        planned = [u for g in groups[:len(self.plan.fusion_pairs)] for u in g]
        planned += [t[0] for t in self.plan.tiled_ops]
        planned += list(self.plan.conv3d_chunks)
        chains = [(sp["fork_uid"], *sp["chain_uids"], sp["merge_uid"]) for sp in self.plan.residual_chains]
        planned += [u for g in chains for u in g]
        if chains_active:
            groups += chains
        unwired = [u for u in dict.fromkeys(planned) if u not in interceptors]
        if unwired:
            raise RuntimeError(
                f"[OperationSplitter] '{self.plan.component_name}': the plan tiles "
                f"{len(unwired)} op(s) no interceptor runs in mode {mode!r} - {unwired[:5]}"
                f"{' (residual chains: a mode without the chain wrapper)' if chains and not chains_active else ''}")
        if not interceptors:
            return 0
        partial = [g for g in groups if not all(u in interceptors for u in g)]
        if partial:
            raise RuntimeError(
                f"[OperationSplitter] '{self.plan.component_name}': the interceptor group(s) "
                f"{partial[:3]} are wired in part - a proxy would reach an op that cannot read it")
        graph_executor.register_op_uid_interceptors(interceptors, groups=groups, planned=list(dict.fromkeys(planned)))
        logger.debug(
            f"[OperationSplitter] Registered {len(interceptors)} op_uid "
            f"interceptors on component '{self.plan.component_name}': "
            f"fusion_pairs={len(self.plan.fusion_pairs)} "
            f"tiled_ops={len(self.plan.tiled_ops)} "
            f"inplace_adds={len(self.plan.inplace_adds or [])} "
            f"residual_chains={len(self.plan.residual_chains)}"
        )
        return len(interceptors)

    def __repr__(self) -> str:
        return f"OperationSplitter({self.plan})"
