"""Which 3-D convolutions of a plan run in chunks of output frames, and what each of them holds while it runs.

The PyTorch engine runs a 3-D convolution whole (`F.conv3d`) or its output frames in chunks (`conv3d_chunked`),
the same numbers either way, and prices each cuDNN workspace from the vendor profile (`op_workspace.conv3d_workspace_bytes`).
The plan names the ones that run in chunks (`OperationSplitPlan.conv3d_chunks`): over the whole input of a component
(`over_the_op_budget`), or over one of the tiles its vendor cuts it in (`of_a_tile`)."""
from __future__ import annotations

import math
from typing import Any, Callable, Collection, Dict, FrozenSet, List, Mapping, Tuple

from neurobrix.core.runtime.op_arguments import op_argument
from neurobrix.pytorch import operation_split_sizes
from neurobrix.pytorch.prism.op_workspace import conv3d_workspace_bytes

#: a graph's convolution writes its arguments in this order after its input, its weight and its bias
_ARGUMENTS = (("stride", 3, 1), ("padding", 4, 0), ("dilation", 5, 1), ("groups", 8, 1))


class DeclaredWorkspace:
    """(x_shape, w_shape, attrs, x_width, out_width) -> the bytes a 3-D convolution holds beside its input and output
    while it runs, as the vendor file states it (`op_workspace.conv3d_workspace_bytes`); those of `chunked` (their
    graph uids) are priced on one temporal chunk of input frames, never the full T frames."""

    def __init__(self, memory_cfg: Mapping[str, Any], profile_label: str = "", chunked: Collection[str] = ()):
        self._memory_cfg = memory_cfg
        self._profile_label = profile_label
        self._chunked = frozenset(chunked)
        self._asked: Dict[str, Tuple[Any, ...]] = {}

    def __call__(self, x_shape, w_shape, attrs, x_width, out_width) -> int:
        uid = attrs.get("op_uid")
        asked = (tuple(int(d) for d in x_shape), tuple(int(d) for d in w_shape), attrs, int(x_width), int(out_width))
        if uid is not None:
            self._asked[uid] = asked
        return self._bytes(asked, uid in self._chunked)

    def _bytes(self, asked, in_chunks: bool) -> int:
        x_shape, w_shape, attrs, x_width, out_width = asked
        whole_input_bytes = math.prod(x_shape) * x_width
        if not in_chunks or len(x_shape) != 5 or len(w_shape) != 5:
            return conv3d_workspace_bytes(self._memory_cfg, whole_input_bytes, profile_label=self._profile_label)
        stride, padding, dilation, _groups = (
            op_argument(attrs, n, pos, op="aten::convolution", when_none=d) for n, pos, d in _ARGUMENTS
        )
        B, Cin, T, H, W = x_shape
        Cout, _Cg, kt, kh, kw = w_shape
        st, sh, sw = (tuple(int(v) for v in stride) if isinstance(stride, (list, tuple)) else (int(stride),) * 3)
        pt, ph, pw = (tuple(int(v) for v in padding) if isinstance(padding, (list, tuple)) else (int(padding),) * 3)
        dt, dh, dw = (tuple(int(v) for v in dilation) if isinstance(dilation, (list, tuple)) else (int(dilation),) * 3)
        _need, frame = operation_split_sizes.conv3d_need(x_shape, w_shape, stride, padding, dilation, x_width, out_width)
        t_out = (T + 2 * pt - dt * (kt - 1) - 1) // st + 1
        oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        if t_out <= 0 or oh <= 0 or ow <= 0:
            return conv3d_workspace_bytes(self._memory_cfg, whole_input_bytes, profile_label=self._profile_label)
        tc = operation_split_sizes.chunk_frames(frame)
        n = min(tc, t_out)
        t_in_chunk = (n - 1) * st + (kt - 1) * dt + 1
        chunk_input_bytes = B * Cin * t_in_chunk * H * W * x_width
        chunk_out_bytes = B * Cout * n * oh * ow * out_width
        padded_chunk_bytes = chunk_input_bytes if pt > 0 else 0
        ws_bytes = conv3d_workspace_bytes(self._memory_cfg, chunk_input_bytes, profile_label=self._profile_label)
        return padded_chunk_bytes + chunk_out_bytes + ws_bytes

    def lighter_in_chunks(self, uid: str) -> FrozenSet[str]:
        """The convolutions met that hold as much as `uid` or more when they run whole, and less in chunks; empty when
        `uid` is none of them."""
        def saved(one):
            return not op_argument(self._asked[one][2], "transposed", 6, op="aten::convolution", when_none=False) and \
                self._bytes(self._asked[one], True) < self._bytes(self._asked[one], False)
        if uid not in self._asked or uid in self._chunked or not saved(uid):
            return frozenset()
        least = self._bytes(self._asked[uid], False)
        return frozenset(one for one in self._asked if one not in self._chunked
                         and self._bytes(self._asked[one], False) >= least and saved(one))


def of_a_tile(peak_of: Callable[[FrozenSet[str]], Tuple[int, str, Any]], budget_bytes: int) -> Tuple[FrozenSet[str], int]:
    """(the convolutions a vendor's tile runs in chunks, the tile's peak with them): none while the tile holds at most
    `budget_bytes`; then, as long as its peak sits at a convolution that holds less in chunks, that one and those that
    hold as much. `peak_of(chunked)`: (the peak bytes, the op it sits at, the `DeclaredWorkspace` it was priced by)."""
    chunked: FrozenSet[str] = frozenset()
    while True:
        peak, at, declared = peak_of(chunked)
        more = declared.lighter_in_chunks(at) if peak > budget_bytes and isinstance(declared, DeclaredWorkspace) else ()
        if not more:
            return chunked, peak
        chunked |= more


def over_the_op_budget(graph: Mapping[str, Any], profiler, symbols, dtype_bytes: int, budget_bytes: int) -> List[str]:
    """The rank-5 convolutions of `graph` whose ONE-SHOT peak at this request exceeds the op budget - the ones that
    stream their temporal output in chunks (`operation_split_sizes.conv3d_need`)."""
    ops, tensors, out = graph.get("ops", {}), graph.get("tensors", {}), []
    for uid in graph.get("execution_order", []):
        op = ops.get(uid, {})
        ins, at = op.get("input_tensor_ids") or [], op.get("attributes") or {}
        if "convolution" not in op.get("op_type", "") or len(ins) < 2 or any(t not in tensors for t in ins[:2]):
            continue
        x, w = (profiler._resolve_shape(tensors[t], symbols) for t in ins[:2])
        if len(w) != 5 or len(x) != 5 or op_argument(at, "transposed", 6, op="aten::convolution", when_none=False):
            continue
        stride, padding, dilation, _groups = (
            op_argument(at, n, pos, op="aten::convolution", when_none=d) for n, pos, d in _ARGUMENTS
        )
        need, _frame = operation_split_sizes.conv3d_need(x, w, stride, padding, dilation, dtype_bytes, dtype_bytes)
        if need and need > budget_bytes:
            out.append(uid)
    return out


def of_tiled_components(op_plans: Mapping[str, Any], tilings: Mapping[str, Any], new_plan) -> Dict[str, Any]:
    """`op_plans` ({component: its operation split}) without the components `tilings` runs in tiles: theirs were read on
    the whole input and a tile is a fraction of it (a residual chain cut in bands inside a spatial tile left seams).
    What a tile needs is what its own price asked: the convolutions its tiling names (`conv3d_chunks`)."""
    kept = {name: plan for name, plan in op_plans.items() if name not in tilings}
    for name, spec in tilings.items():
        uids = spec.get("conv3d_chunks") if isinstance(spec, Mapping) else None
        if uids:
            kept[name] = plan = new_plan(name)
            plan.inplace_adds = []
            for uid in uids:
                plan.add_conv3d_chunk(uid)
    return kept


def try_rung1_parity(self, candidates, strategies, profile, container, neural_components,
                     input_config, component_dtypes, shard_sizes):
    """Echelon 1 (Order 504): tried ONLY after all Echelon 0 rungs (base cascade, guidance split,
    token-axis split, parked values) produced no all-accelerator candidate. Restores full solver
    state if Echelon 1 does not yield an all-accelerator candidate."""
    import os
    devs = getattr(profile, "devices", None) or ()
    if (os.environ.get("NBX_FORCE_STRATEGY") or not devs
            or all(str(getattr(d, "device_string", "")).startswith("cpu") for d in devs)
            or any(self._holds_on_accelerator(c) for c in candidates)
            or getattr(self, "_pre_declared", None) is None):
        return None
    import copy
    saved = {k: copy.deepcopy(self.__dict__[k]) for k in self._RUNG_STATE if k in self.__dict__}
    absent = [k for k in self._RUNG_STATE if k not in self.__dict__]
    saved_meta = (
        list(self._cfg_split), self._cfg_split_reason, self._token_split, self._swap_values,
        getattr(self, "_regions_beyond_walls", False), getattr(self, "_outputs_on_host", False),
        copy.deepcopy(getattr(self, "_later_rung_refusals", {})), copy.deepcopy(self.__dict__.get("_cut_basis")),
    )
    raw_mem, raw_ic = self._pre_declared
    self._rung1_parity, self._token_split, self._swap_values = True, False, False
    self._regions_beyond_walls, self._outputs_on_host, self._later_rung_refusals = False, False, {}
    self._cfg_split, self._cfg_split_reason = [], ""
    self._strategies_tried, self._layer_streaming_declined, self._rejected = [], {}, []
    self._component_tiling, self._component_stream, self._component_tails = {}, {}, {}
    self._tiling_exactness, self._tiling_declined, self._stream_declined = {}, {}, {}
    self._input_config = raw_ic
    mem = copy.deepcopy(raw_mem)
    self._declared_streams(container, mem, profile)
    ranked = sorted(mem.items(), key=lambda x: -x[1].total_bytes)
    devs = self._prepare_devices(profile)
    cands = self._evaluate_all_strategies(strategies, ranked, mem, devs, shard_sizes, profile, container)
    ic = raw_ic
    for rung_fn in (self._split_guidance_batch, self._split_token_axis):
        res = rung_fn(cands, container, neural_components, ic, profile, component_dtypes, strategies, devs, shard_sizes)
        if res is not None:
            cands, mem, ic, devs = res
            ranked = sorted(mem.items(), key=lambda x: -x[1].total_bytes)
    if not any(self._holds_on_accelerator(c) for c in cands):
        _rungs = [{}, {"beyond_walls": True}, {"beyond_walls": True, "host_outputs": True}]
        for _r in _rungs[:2] if any(d.has_unified_memory for d in profile.devices) else _rungs:
            _p = self._park_values_between_pieces(cands, strategies, ranked, mem, devs, shard_sizes, profile, container, **_r)
            if _p is not None:
                cands = _p
                break
    if any(self._holds_on_accelerator(c) for c in cands):
        return cands, mem, ic, devs
    self.__dict__.update(saved)
    for k in absent:
        self.__dict__.pop(k, None)
    (self._cfg_split, self._cfg_split_reason, self._token_split, self._swap_values,
     self._regions_beyond_walls, self._outputs_on_host, self._later_rung_refusals, _cb) = saved_meta
    if _cb is not None:
        self._cut_basis = _cb
    self._rung1_parity = False
    return None
