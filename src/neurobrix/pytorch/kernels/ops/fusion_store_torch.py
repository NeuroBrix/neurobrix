"""PyTorch Kernel Fusion Store : fused ops and DAG-level fusion pass for CompiledSequence."""
from __future__ import annotations

import functools
import logging
import os
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from neurobrix.pytorch.core.dtype.engine import rms_norm_fp32

_log = logging.getLogger(__name__)


def _mul_after_act(act: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Multiply a fresh activation buffer by ``up`` with operand-aware promotion and broadcast safety."""
    if act.dtype != up.dtype:
        dt = torch.result_type(act, up)
        if act.dtype != dt:
            act = act.to(dt)
        if up.dtype != dt:
            up = up.to(dt)
    if act.shape == up.shape or torch.broadcast_shapes(act.shape, up.shape) == act.shape:
        return act.mul_(up)
    return act * up


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU activation: ``silu(gate) * up`` with safe in-place multiply on the fresh activation buffer."""
    return _mul_after_act(F.silu(gate), up)


def fused_geglu(gate: torch.Tensor, up: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """Fused GeGLU activation: ``gelu(gate, approximate=...) * up`` with safe in-place multiply."""
    return _mul_after_act(F.gelu(gate, approximate=approximate), up)


def fused_residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm returning ``(normed, updated_residual)``."""
    res = torch.add(x, residual)
    return rms_norm_fp32(res, weight, eps), res


def fused_adaln_modulate(x_normed: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """adaLN modulation `x * (scale + 1) + shift`: the three ops of the chain, each rounded as torch rounds it (the
    PyTorch branch is the referee the Triton kernel is held to, bit for bit)."""
    return torch.add(torch.mul(x_normed, torch.add(scale, 1)), shift)


def _rope_matrix(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The rotation's coefficients as [..., 2 (output half i), 2 (input half j), D/2]: [[cos0, -sin0], [sin1, cos1]],
    from one cat of the halves (cos0, cos1, sin0, sin1, cos0, cos1), read as the view whose (i, j) row is 3i + 2j,
    and one negation of sin0 in place."""
    half = cos.shape[-1] // 2
    rows = torch.cat((cos.unflatten(-1, (2, half)), sin.unflatten(-1, (2, half)), cos.unflatten(-1, (2, half))), -2)
    rows.select(-2, 2).neg_()
    st = rows.stride()
    return rows.as_strided(rows.shape[:-2] + (2, 2, half), st[:-2] + (3 * st[-2], 2 * st[-2], st[-1]),
                           rows.storage_offset())


def _rope_apply(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """`x * cos + rotate_half(x) * sin` from the coefficients `m`: one multiply makes the chain's four products
    (x0*cos0, x1*(-sin0), x0*sin1, x1*cos1, each rounded as the chain's mul rounds it, the negation exact) and one add
    sums each output half's two, as the chain's add does."""
    p = x.unflatten(-1, (2, x.shape[-1] // 2)).unsqueeze(-3) * m
    return torch.add(p.select(-2, 0), p.select(-2, 1)).flatten(-2)


def fused_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
               sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE on a layer's queries and keys, `x * cos + rotate_half(x) * sin` for each, as the rotate_half chain it
    replaces computes it: each product and each sum rounded once in torch's promoted dtype of x and the tables, 2
    launches for the shared coefficients and 2 for each of q and k (the chain: 5 for each). The tables' last dim is
    the rotated dim; tables that differ in shape or dtype, or a dim that is not theirs or not even, are refused."""
    d = cos.shape[-1]
    if cos.shape != sin.shape or cos.dtype != sin.dtype or d % 2 or q.shape[-1] != d or k.shape[-1] != d:
        raise RuntimeError(f"ZERO FALLBACK: custom::rope_fused rotates the last dim of q and k by cos and sin tables "
                           f"of one shape and dtype over an even dim; got q {tuple(q.shape)}, k {tuple(k.shape)}, "
                           f"cos {tuple(cos.shape)} {cos.dtype}, sin {tuple(sin.shape)} {sin.dtype}")
    m = _rope_matrix(cos, sin)
    return _rope_apply(q, m), _rope_apply(k, m)


def fused_indexed_bmm(weight: torch.Tensor, indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute ``torch.bmm(weight.index_select(0, indices), x)`` in bounded <=64 MB chunks."""
    n = int(indices.shape[0])
    m, k = int(weight.shape[1]), int(weight.shape[2])
    elem_bytes = max(1, int(weight.element_size()))
    chunk = max(1, min(n, (64 * 1024 * 1024) // max(1, m * k * elem_bytes)))
    if n <= chunk:
        return torch.bmm(weight.index_select(0, indices), x)
    out = torch.empty((n, m, int(x.shape[2])), dtype=x.dtype, device=x.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        out[s:e] = torch.bmm(weight.index_select(0, indices[s:e]), x[s:e])
    return out


#: the fused ops `CompiledOpResolver` hands to `resolve_fused_op`
FUSED_OP_NAMES = frozenset({"custom::swiglu", "swiglu", "custom::geglu", "geglu", "custom::residual_rms_norm",
                            "residual_rms_norm", "custom::adaln_modulate", "adaln_modulate", "custom::rope_fused",
                            "custom::indexed_bmm", "indexed_bmm"})


#: the fused ops a vendor file may name in `precision.compiled_inductor_fusions`, each its eager function: the name says
#: the arithmetic (GeGLU's two approximations round apart once compiled, so they are named apart)
INDUCTOR_FUSABLE: Dict[str, Callable[..., Any]] = {
    "swiglu": fused_swiglu, "geglu": functools.partial(fused_geglu, approximate="none"),
    "geglu_tanh": functools.partial(fused_geglu, approximate="tanh"),
    "residual_rms_norm": fused_residual_rms_norm, "adaln_modulate": fused_adaln_modulate}

_COMPILED: Dict[str, Callable[..., Any]] = {}


def inductor_fusions(chip: Optional[Tuple[str, str]]) -> FrozenSet[str]:
    """The fused ops this device runs through Inductor (`torch.compile`): the ones its CHIP's vendor profile names in
    `precision.compiled_inductor_fusions`. `chip` is (vendor, vendor profile), the profile Prism resolved for the device
    (`ComponentAllocation.vendor_profile`: an Apple M4 Pro reads apple_m4_pro, never its architecture field, the family
    apple_silicon; a V100 reads volta). Each listed op is measured there BIT-EQUAL to its eager chain and faster (the
    PyTorch branch is the referee the Triton kernels are held to, so a compiled op that rounds otherwise is never
    listed). A listing holds for the torch its file names as measured (the engine's pinned torch, 2.14, carries
    Inductor on every accelerator it lists). An engine placed on no hardware profile, or on the host, runs the eager
    chains; an accelerator with no vendor profile, a profile without the key, or one naming an op that is not fusable,
    is refused by name."""
    from neurobrix.core.config.profile_contract import ACCELERATORS, PLATFORM_OF_VENDOR
    if chip is None or PLATFORM_OF_VENDOR.get(chip[0]) not in ACCELERATORS:
        return frozenset()
    if not chip[1]:
        raise RuntimeError(f"ZERO FALLBACK: the {chip[0]} device names no vendor profile (the chip's vendor file "
                           f"Prism resolves into ComponentAllocation.vendor_profile), so its fused ops' listing "
                           f"(precision.compiled_inductor_fusions) cannot be read; re-plan the run")
    from neurobrix.core.config.loader import get_vendor_config
    precision = get_vendor_config(*chip, side="pytorch").get("precision") or {}
    if "compiled_inductor_fusions" not in precision:
        raise RuntimeError(f"ZERO FALLBACK: the vendor file {chip[0]}/{chip[1]} declares no "
                           f"precision.compiled_inductor_fusions (the fused ops measured bit-equal and faster "
                           f"compiled; an empty list when none is)")
    named = frozenset(precision["compiled_inductor_fusions"] or ())
    unknown = sorted(named - set(INDUCTOR_FUSABLE))
    if unknown:
        raise RuntimeError(f"ZERO FALLBACK: {chip[0]}/{chip[1]} precision.compiled_inductor_fusions names "
                           f"{unknown}, not fused ops ({sorted(INDUCTOR_FUSABLE)})")
    return named


def _fused(name: str, compiled: FrozenSet[str]) -> Callable[..., Any]:
    """The fused op `name`: compiled once per process (dynamic shapes, one graph for every extent) where the device
    lists it, else the eager chain."""
    if name not in compiled:
        return INDUCTOR_FUSABLE[name]
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(INDUCTOR_FUSABLE[name], dynamic=True, fullgraph=True)
    return _COMPILED[name]


def resolve_fused_op(op_name: str, attrs: Dict[str, Any],
                     compiled: FrozenSet[str] = frozenset()) -> Callable[..., Any]:
    """Return the callable implementing a fused custom op for ``CompiledOpResolver``; `compiled` the fused ops this
    device runs through Inductor (`inductor_fusions`)."""
    if op_name in ("custom::swiglu", "swiglu"):
        return _fused("swiglu", compiled)
    if op_name in ("custom::geglu", "geglu"):
        approx = attrs.get("approximate", "none")
        if approx not in ("none", "tanh"):
            raise ValueError(f"Unsupported GeGLU approximation: {approx!r}")
        return _fused("geglu" if approx == "none" else "geglu_tanh", compiled)
    if op_name in ("custom::adaln_modulate", "adaln_modulate"):
        return _fused("adaln_modulate", compiled)
    if op_name == "custom::rope_fused":
        return fused_rope
    if op_name in ("custom::indexed_bmm", "indexed_bmm"):
        return fused_indexed_bmm
    if op_name in ("custom::residual_rms_norm", "residual_rms_norm"):
        eps = float(attrs.get("epsilon", attrs.get("kwargs", {}).get("epsilon", 1e-6)))
        if "residual_rms_norm" not in compiled:
            return lambda x, residual, weight, _e=eps: fused_residual_rms_norm(x, residual, weight, eps=_e)
        f = _fused("residual_rms_norm", compiled)
        return lambda x, residual, weight, _e=eps: f(x, residual, weight, eps=_e)
    raise ValueError(f"Unsupported fused op: {op_name}")


def _is_tensor_tid(tid: Any, tensors: Dict[str, Any]) -> bool:
    return isinstance(tid, str) and tid in tensors


def _add_alpha_is_one(op_data: Dict[str, Any]) -> bool:
    attrs = op_data.get("attributes") or {}
    alpha = attrs.get("alpha")
    if alpha is None:
        alpha = (attrs.get("kwargs") or {}).get("alpha")
    if isinstance(alpha, dict):
        alpha = alpha.get("value")
    if alpha is not None:
        try:
            return float(alpha) == 1.0
        except (TypeError, ValueError):
            return False
    return True


def _gelu_approximate(op_data: Dict[str, Any]) -> Optional[str]:
    attrs = op_data.get("attributes") or {}
    approx = attrs.get("approximate")
    if approx is None:
        approx = (attrs.get("kwargs") or {}).get("approximate", "none")
    if isinstance(approx, dict):
        approx = approx.get("value", "none")
    return approx if approx in ("none", "tanh") else None


def _rms_epsilon(op_data: Dict[str, Any]) -> float:
    attrs = op_data.get("attributes") or {}
    eps = attrs.get("epsilon", (attrs.get("kwargs") or {}).get("epsilon", 1e-6))
    if isinstance(eps, dict):
        eps = eps.get("value", 1e-6)
    try:
        return float(eps)
    except (TypeError, ValueError):
        return 1e-6


def _is_pure_fp32_cast(op_data: Dict[str, Any]) -> bool:
    if op_data.get("op_type") != "aten::_to_copy":
        return False
    in_tids = op_data.get("input_tensor_ids") or ()
    out_tids = op_data.get("output_tensor_ids") or ()
    if len(in_tids) != 1 or len(out_tids) != 1:
        return False
    kwargs = (op_data.get("attributes") or {}).get("kwargs") or {}
    if set(kwargs) - {"dtype"}:
        return False
    dt = kwargs.get("dtype")
    if isinstance(dt, dict):
        dt = dt.get("value")
    return dt in ("torch.float32", "float32")


def _build_consumer_maps(
    execution_order: List[str],
    ops_metadata: Dict[str, Any],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    consumer_count: Dict[str, int] = {}
    first_consumer_pos: Dict[str, int] = {}
    for pos, uid in enumerate(execution_order):
        op_data = ops_metadata.get(uid)
        if not op_data:
            continue
        for tid in op_data.get("input_tensor_ids") or ():
            if isinstance(tid, str):
                consumer_count[tid] = consumer_count.get(tid, 0) + 1
                if tid not in first_consumer_pos:
                    first_consumer_pos[tid] = pos
    return consumer_count, first_consumer_pos


def _is_mutating_op(op_type: str) -> bool:
    base = op_type.split("::", 1)[-1].split(".", 1)[0]
    return base.endswith("_")


def _has_intervening_mutation(
    execution_order: List[str],
    ops_metadata: Dict[str, Any],
    pos: int,
    c_pos: int,
) -> bool:
    for mid_pos in range(pos + 1, c_pos):
        mid_op = ops_metadata.get(execution_order[mid_pos])
        if mid_op and _is_mutating_op(mid_op.get("op_type", "")):
            return True
    return False


def _elide_norm_casts(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    protected: Set[str],
    consumer_count: Dict[str, int],
    first_consumer_pos: Dict[str, int],
    blocked_uids: FrozenSet[str],
    excluded_op_types: FrozenSet[str],
) -> int:
    """Elide single-consumer device-preserving fp32 ``aten::_to_copy`` casts feeding ``custom::rms_norm``."""
    drop_uids: Set[str] = set()
    for pos, uid in enumerate(execution_order):
        if uid in blocked_uids:
            continue
        op_data = ops_metadata.get(uid)
        if not op_data or op_data.get("op_type", "") in excluded_op_types or not _is_pure_fp32_cast(op_data):
            continue
        src_tid = op_data["input_tensor_ids"][0]
        out_tid = op_data["output_tensor_ids"][0]
        if not _is_tensor_tid(src_tid, tensors) or not isinstance(out_tid, str) or out_tid in protected:
            continue
        if consumer_count.get(out_tid, 0) != 1:
            continue
        c_pos = first_consumer_pos.get(out_tid)
        if c_pos is None or c_pos <= pos:
            continue
        c_uid = execution_order[c_pos]
        c_op = ops_metadata.get(c_uid)
        if c_uid in blocked_uids or not c_op or c_op.get("op_type") not in ("custom::rms_norm", "rms_norm"):
            continue
        if c_op.get("op_type", "") in excluded_op_types or _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
            continue
        c_in = c_op.get("input_tensor_ids") or ()
        if len(c_in) != 2 or c_in[0] != out_tid:
            continue
        c_op["input_tensor_ids"] = [src_tid, c_in[1]]
        c_attrs = c_op.get("attributes")
        if isinstance(c_attrs, dict) and isinstance(c_attrs.get("args"), list) and c_attrs["args"]:
            arg0 = c_attrs["args"][0]
            if isinstance(arg0, dict) and arg0.get("tensor_id") == out_tid:
                arg0["tensor_id"] = src_tid
        drop_uids.add(uid)
    if drop_uids:
        execution_order[:] = [uid for uid in execution_order if uid not in drop_uids]
    return len(drop_uids)


def _try_fuse_glu(
    pos: int,
    uid: str,
    op_data: Dict[str, Any],
    out_tid: str,
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    consumer_count: Dict[str, int],
    first_consumer_pos: Dict[str, int],
    blocked_uids: FrozenSet[str],
    excluded_op_types: FrozenSet[str],
    drop_uids: Set[str],
) -> Optional[str]:
    in_tids = op_data.get("input_tensor_ids") or ()
    if len(in_tids) != 1 or consumer_count.get(out_tid, 0) != 1:
        return None
    c_pos = first_consumer_pos.get(out_tid)
    if c_pos is None or c_pos <= pos:
        return None
    c_uid = execution_order[c_pos]
    c_op = ops_metadata.get(c_uid)
    if c_uid in drop_uids or c_uid in blocked_uids or not c_op:
        return None
    if c_op.get("op_type") != "aten::mul" or "aten::mul" in excluded_op_types:
        return None
    if _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
        return None
    c_in = c_op.get("input_tensor_ids") or ()
    if len(c_in) != 2 or not (_is_tensor_tid(c_in[0], tensors) and _is_tensor_tid(c_in[1], tensors)):
        return None
    other = c_in[1] if c_in[0] == out_tid else c_in[0]
    if other == out_tid or not _is_tensor_tid(in_tids[0], tensors):
        return None
    fused_args = [{"type": "tensor", "tensor_id": in_tids[0]}, {"type": "tensor", "tensor_id": other}]
    if op_data.get("op_type") == "aten::silu":
        c_op["op_type"] = "custom::swiglu"
        c_op["attributes"] = {"args": fused_args}
        kind = "swiglu"
    else:
        approx = _gelu_approximate(op_data)
        if approx is None:
            return None
        c_op["op_type"] = "custom::geglu"
        c_op["attributes"] = {"args": fused_args, "approximate": approx}
        kind = "geglu"
    c_op["input_tensor_ids"] = [in_tids[0], other]
    c_op["args"] = []
    drop_uids.add(uid)
    return kind


def _try_fuse_residual_norm(
    pos: int,
    op_data: Dict[str, Any],
    out_tid: str,
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    first_consumer_pos: Dict[str, int],
    blocked_uids: FrozenSet[str],
    excluded_op_types: FrozenSet[str],
    drop_uids: Set[str],
) -> bool:
    in_tids = op_data.get("input_tensor_ids") or ()
    if len(in_tids) != 2 or not (_is_tensor_tid(in_tids[0], tensors) and _is_tensor_tid(in_tids[1], tensors)):
        return False
    if not _add_alpha_is_one(op_data):
        return False
    c_pos = first_consumer_pos.get(out_tid)
    if c_pos is None or c_pos <= pos:
        return False
    c_uid = execution_order[c_pos]
    c_op = ops_metadata.get(c_uid)
    if c_uid in drop_uids or c_uid in blocked_uids or not c_op:
        return False
    if c_op.get("op_type") not in ("custom::rms_norm", "rms_norm") or c_op.get("op_type", "") in excluded_op_types:
        return False
    if _has_intervening_mutation(execution_order, ops_metadata, pos, c_pos):
        return False
    c_in = c_op.get("input_tensor_ids") or ()
    c_out = c_op.get("output_tensor_ids") or ()
    if len(c_in) != 2 or c_in[0] != out_tid or len(c_out) != 1:
        return False
    weight_tid = c_in[1]
    if not isinstance(weight_tid, str) or not weight_tid.startswith("param::"):
        return False
    op_data["op_type"] = "custom::residual_rms_norm"
    op_data["input_tensor_ids"] = [in_tids[0], in_tids[1], weight_tid]
    op_data["output_tensor_ids"] = [c_out[0], out_tid]
    op_data["args"] = []
    op_data["attributes"] = {
        "args": [
            {"type": "tensor", "tensor_id": in_tids[0]},
            {"type": "tensor", "tensor_id": in_tids[1]},
            {"type": "tensor", "tensor_id": weight_tid},
        ],
        "epsilon": _rms_epsilon(c_op),
    }
    drop_uids.add(c_uid)
    return True


def _fuse_glu_and_residual_norm(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    protected: Set[str],
    consumer_count: Dict[str, int],
    first_consumer_pos: Dict[str, int],
    blocked_uids: FrozenSet[str],
    excluded_op_types: FrozenSet[str],
    counts: Dict[str, int],
) -> None:
    drop_uids: Set[str] = set()
    for pos, uid in enumerate(execution_order):
        if uid in drop_uids or uid in blocked_uids:
            continue
        op_data = ops_metadata.get(uid)
        if not op_data:
            continue
        op_type = op_data.get("op_type", "")
        out_tids = op_data.get("output_tensor_ids") or ()
        if op_type in excluded_op_types or len(out_tids) != 1:
            continue
        out_tid = out_tids[0]
        if not isinstance(out_tid, str) or out_tid in protected:
            continue
        if op_type in ("aten::silu", "aten::gelu"):
            kind = _try_fuse_glu(
                pos, uid, op_data, out_tid, tensors, ops_metadata, execution_order,
                consumer_count, first_consumer_pos, blocked_uids, excluded_op_types, drop_uids,
            )
            if kind is not None:
                counts[kind] += 1
        elif op_type == "aten::add":
            if _try_fuse_residual_norm(
                pos, op_data, out_tid, tensors, ops_metadata, execution_order,
                first_consumer_pos, blocked_uids, excluded_op_types, drop_uids,
            ):
                counts["residual_rms_norm"] += 1
    if drop_uids:
        execution_order[:] = [uid for uid in execution_order if uid not in drop_uids]


def _fuse_adaln(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    protected: Set[str],
    blocked_uids: FrozenSet[str],
    excluded_op_types: FrozenSet[str],
) -> int:
    """Rewrite each `x * (scale + 1) + shift` chain into one `custom::adaln_modulate` op (shared matcher)."""
    from neurobrix.core.optim.adaln_match import find_adaln_chains
    if {"aten::add", "aten::mul"} & excluded_op_types:
        return 0
    drop: Set[str] = set()
    chains = find_adaln_chains(tensors, ops_metadata, execution_order, set(blocked_uids), protected)
    for ch in chains:
        last = ops_metadata[ch.shift_add_uid]
        last["op_type"] = "custom::adaln_modulate"
        last["input_tensor_ids"] = [ch.x_tid, ch.scale_tid, ch.shift_tid]
        last["attributes"] = {"args": [{"type": "tensor", "tensor_id": t} for t in last["input_tensor_ids"]]}
        last["args"] = []
        drop.update((ch.scale_add_uid, ch.mul_uid))
    if drop:
        execution_order[:] = [uid for uid in execution_order if uid not in drop]
    return len(chains)


def _empty_fusion_counts() -> Dict[str, int]:
    return {"norm_cast": 0, "swiglu": 0, "geglu": 0, "residual_rms_norm": 0, "adaln_modulate": 0}


def apply_pytorch_fusion_store(
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    graph_output_ids: Set[str],
    fp32_op_uids: FrozenSet[str] = frozenset(),
    excluded_op_uids: FrozenSet[str] = frozenset(),
    excluded_op_types: FrozenSet[str] = frozenset(),
) -> Dict[str, int]:
    """Rewrite redundant norm fp32 casts, SwiGLU, GeGLU, and residual+RMSNorm chains in place."""
    counts = _empty_fusion_counts()
    if os.environ.get("NBX_DISABLE_FUSION") == "1" or not execution_order:
        return counts
    blocked_uids = fp32_op_uids | excluded_op_uids
    protected = set(graph_output_ids) | {
        tid for tid, tmeta in tensors.items() if isinstance(tmeta, dict) and tmeta.get("is_output")
    }
    consumer_count, first_consumer_pos = _build_consumer_maps(execution_order, ops_metadata)
    counts["norm_cast"] = _elide_norm_casts(
        tensors, ops_metadata, execution_order, protected,
        consumer_count, first_consumer_pos, blocked_uids, excluded_op_types,
    )
    if counts["norm_cast"]:
        consumer_count, first_consumer_pos = _build_consumer_maps(execution_order, ops_metadata)
    _fuse_glu_and_residual_norm(
        tensors, ops_metadata, execution_order, protected,
        consumer_count, first_consumer_pos, blocked_uids, excluded_op_types, counts,
    )
    if os.environ.get("NBX_DISABLE_ADALN_FUSION") != "1":
        counts["adaln_modulate"] = _fuse_adaln(tensors, ops_metadata, execution_order, protected, blocked_uids,
                                               excluded_op_types)
    return counts


def apply_sequence_fusion_store(
    dag: Dict[str, Any],
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: FrozenSet[str],
    op_uid_interceptors: Dict[str, Any],
    op_interceptors: Dict[str, Any],
) -> Dict[str, int]:
    """Apply the PyTorch Kernel Fusion Store to a ``CompiledSequence`` during ``compile()``."""
    from neurobrix.core.dtype import calibration as _cal
    if _cal.active_census(dag.get("component_name")) is not None:
        return _empty_fusion_counts()
    counts = apply_pytorch_fusion_store(
        tensors,
        ops_metadata,
        execution_order,
        set(dag.get("output_tensor_ids") or ()),
        fp32_op_uids=fp32_op_uids,
        excluded_op_uids=frozenset(op_uid_interceptors),
        excluded_op_types=frozenset(op_interceptors),
    )
    if any(counts.values()):
        _log.debug(f"[FusionStore:pytorch] {counts}")
    return counts


def apply_sequence_rope_fusion(
    component_name: Optional[str],
    tensors: Dict[str, Any],
    ops_metadata: Dict[str, Any],
    execution_order: List[str],
    fp32_op_uids: FrozenSet[str],
    op_uid_interceptors: Iterable[str],
    op_interceptors: Iterable[str],
    measured: bool = False,
) -> int:
    """THE RoPE fusion rule of the PyTorch branch: fuse the Q/K rotate_half pairs into ``custom::rope_fused``
    (core/optim/passes/rope_fusion.py) unless NBX_DISABLE_ROPE_FUSION=1 or a range census measures the component's
    ops (one active now, or `measured`: one the run will enroll), and never over an op this engine runs otherwise than
    the chain (a vendor fp32 pin, an op intercepted by uid, an op of a type intercepted by type). The compiled
    sequence calls it at compile with what it holds; the plan-time normalizer calls it with what a plan can know
    (`normalize_for_branch`), so the graph Prism cuts and the graph the sequence runs carry the same op ids.
    Returns the number of pairs fused."""
    from neurobrix.core.dtype import calibration as _cal
    from neurobrix.core.optim.passes.rope_fusion import fuse_rope_ops
    if (os.environ.get("NBX_DISABLE_ROPE_FUSION") == "1" or measured
            or _cal.census_exists(component_name)):
        return 0
    typed = frozenset(op_interceptors)
    blocked = (frozenset(fp32_op_uids) | frozenset(op_uid_interceptors)
               | {u for u in execution_order if (ops_metadata.get(u) or {}).get("op_type") in typed})
    return fuse_rope_ops(tensors, ops_metadata, execution_order, blocked)
