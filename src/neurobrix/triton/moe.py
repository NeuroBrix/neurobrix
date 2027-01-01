"""The Triton engine's fused mixture-of-experts call: the engine's switches and diagnostics over the library's op.

The op is nbxtensor's (`nbxtensor.nn.functional.fused_moe`): the routing, the experts' pointer tables, the host experts
promoted for a call, the one-token SIMT bands, the grouped GEMMs, an expert store's slots and the layer split over
several cards. What stays here is the engine's own choice:

  * two kill switches of the int4 one-token band, read at every call: NBX_MOE_VEC=0 sends the token through the
    grouped GEMMs, NBX_MOEV_DSPLIT=0 takes the band's fused down combine instead of the split one;
  * what a diagnostic prints: NBX_MOE_DIAG ("1": every call's intermediate values; any other value: the calls whose
    key contains it), NBX_Z3_TRITON_DIAG=1 (the live device memory around a host promotion);
  * what the engine's expert store does with a call's routing (`triton/expert_store.py`: the routing noted, the next
    layer's experts copied ahead).
"""
import logging
import math
import os

import numpy as np

import nbxtensor as nt
from nbxtensor import DType, Tensor
from nbxtensor.inspect import host_values
from nbxtensor.nn.functional import fused_moe

_log = logging.getLogger(__name__)

# NBX_MOE_DIAG gate, hoisted to import time (C1 hygiene: never read the environ on the per-MoE-op hot path).
# Empty/unset: no dump at all.
_MOE_DIAG_ENV = os.environ.get("NBX_MOE_DIAG", "")
# The two kill switches of the one-token int4 band and the memory log, read at import too (Apple silicon's reread of lot 3):
# NBX_MOE_VEC=0 refuses the band, NBX_MOEV_DSPLIT=0 its split down projection, NBX_Z3_TRITON_DIAG=1 logs the memory.
_INT4_BAND, _SPLIT_DOWN = (os.environ.get(name, "1") != "0" for name in ("NBX_MOE_VEC", "NBX_MOEV_DSPLIT"))
_LOG_MEMORY = os.environ.get("NBX_Z3_TRITON_DIAG") == "1"


def _dump_for(cache_key: str):
    """The call's value dump for the op, None when NBX_MOE_DIAG is unset; a value other than "1" keeps only the calls
    whose key contains it (the NBX_DUMP_TIDS_FILTER idiom)."""
    if not _MOE_DIAG_ENV:
        return None

    def dump(label, tensor):
        if _MOE_DIAG_ENV != "1" and _MOE_DIAG_ENV not in cache_key:
            return
        try:
            vals = host_values(tensor).astype(np.float64)
            _log.debug(f"[MOE_DIAG] {label:20s} shape={list(tensor.shape)} dtype={tensor.dtype} "
                       f"norm={float(np.sqrt(np.dot(vals, vals))):.4f} head10={[round(float(v), 4) for v in vals[:10]]}")
        except Exception as _e:
            _log.debug(f"[MOE_DIAG] {label} failed: {_e}")
    return dump




def _choice_route_numpy(
    logits_np: np.ndarray,
    top_k: int,
    norm_topk_prob: bool,
    choice_routing: dict,
    bias_np=None,
):
    """Pure NumPy fp32 choice-score routing (CPU path, ZERO Torch)."""
    logits = np.asarray(logits_np, dtype=np.float32)
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    T, E = logits.shape

    score_func = choice_routing["score_func"]
    if score_func == "sigmoid":
        scores = (np.float32(1.0) / (np.float32(1.0) + np.exp(-logits))).astype(np.float32)
    elif score_func == "softmax":
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(shifted).astype(np.float32)
        scores = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)
    else:
        raise RuntimeError(
            f"ZERO FALLBACK: unsupported choice_routing score_func={score_func!r}"
        )

    if bias_np is not None:
        bias = np.asarray(bias_np, dtype=np.float32)
        choice_scores = (scores + bias).astype(np.float32)
    else:
        choice_scores = scores

    n_group = int(choice_routing["n_group"])
    topk_group = int(choice_routing["topk_group"])
    group_topk_k = int(choice_routing["group_topk_k"])
    mask_fill_value = float(choice_routing["mask_fill_value"])

    if n_group > 1 and topk_group < n_group:
        if E % n_group != 0:
            raise RuntimeError(
                f"ZERO FALLBACK: choice_routing n_group={n_group} does not divide E={E}"
            )
        group_size = E // n_group
        grouped = choice_scores.reshape(T, n_group, group_size)
        part = np.sort(grouped, axis=-1)[:, :, -group_topk_k:]
        group_scores = np.sum(part, axis=-1, dtype=np.float32)
        group_idx = np.argsort(-group_scores, axis=-1, kind="stable")[:, :topk_group]
        group_mask = np.zeros((T, n_group), dtype=bool)
        np.put_along_axis(group_mask, group_idx, True, axis=1)
        score_mask = np.broadcast_to(group_mask[:, :, None], (T, n_group, group_size)).reshape(T, E)
        choice_scores = np.where(score_mask, choice_scores, np.float32(mask_fill_value))

    indices = np.argsort(-choice_scores, axis=-1, kind="stable")[:, :top_k].astype(np.int64)
    weights = np.take_along_axis(scores, indices, axis=1).astype(np.float32)

    if norm_topk_prob:
        denom = np.sum(weights, axis=-1, keepdims=True, dtype=np.float32)
        norm_eps = float(choice_routing["norm_eps"])
        if norm_eps != 0.0:
            denom = denom + np.float32(norm_eps)
        weights = (weights / denom).astype(np.float32)

    scale = float(choice_routing["routed_scaling_factor"])
    if scale != 1.0:
        weights = (weights * np.float32(scale)).astype(np.float32)

    return weights, indices


def _wrap_host_tensor(arr: np.ndarray, dtype: DType) -> Tensor:
    """Wrap a contiguous NumPy array in a host-backed Tensor via the public CPU door."""
    import nbxtensor
    return nbxtensor.from_numpy(np.ascontiguousarray(arr), device="cpu", dtype=dtype)


def _choice_route_cpu_tensor(gate_scores, top_k, norm_topk_prob, choice_routing, choice_bias):
    """Run choice-score routing on a CPU Tensor via NumPy and wrap results back as CPU Tensors."""
    logits_np = host_values(gate_scores).reshape(gate_scores.shape)
    bias_np = None if choice_bias is None else host_values(choice_bias).reshape(choice_bias.shape)
    w_np, i_np = _choice_route_numpy(logits_np, top_k, norm_topk_prob, choice_routing, bias_np)
    return _wrap_host_tensor(w_np, DType.float32), _wrap_host_tensor(i_np, DType.int64)


def _device_choice_scores(logits, choice_routing: dict, choice_bias, target_device):
    """Compute unbiased routing scores and bias-adjusted choice scores on device."""
    score_func = choice_routing["score_func"]
    if score_func == "sigmoid":
        scores = nt.sigmoid(logits)
    elif score_func == "softmax":
        scores = nt.softmax(logits, dim=-1)
    else:
        raise RuntimeError(f"ZERO FALLBACK: unsupported choice_routing score_func={score_func!r}")
    if choice_bias is None:
        return scores, scores
    bias = choice_bias
    if bias.device != target_device:
        bias = bias.to_device(target_device)
    return scores, nt.add(scores, bias.to(DType.float32))


def choice_route_triton(
    gate_scores,
    top_k: int,
    norm_topk_prob: bool,
    choice_routing: dict,
    choice_bias=None,
):
    """Choice-score MoE routing in fp32 (Triton/nbxtensor twin of `choice_route_torch`, ZERO Torch).

    Runs on-device via `nbxtensor` when `gate_scores` is a device `Tensor`,
    or in pure NumPy fp32 when `gate_scores` is a host/CPU `Tensor` or `np.ndarray`.
    Returns `(weights [T, top_k] fp32, indices [T, top_k] int64)`.
    """
    if isinstance(gate_scores, np.ndarray):
        return _choice_route_numpy(gate_scores, top_k, norm_topk_prob, choice_routing, choice_bias)

    if gate_scores.device.kind == "cpu":
        return _choice_route_cpu_tensor(gate_scores, top_k, norm_topk_prob, choice_routing, choice_bias)

    logits = gate_scores.to(DType.float32)
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    T, E = logits.shape

    scores, choice_scores = _device_choice_scores(logits, choice_routing, choice_bias, logits.device)

    n_group = int(choice_routing["n_group"])
    topk_group = int(choice_routing["topk_group"])
    group_topk_k = int(choice_routing["group_topk_k"])
    mask_fill_value = float(choice_routing["mask_fill_value"])

    if n_group > 1 and topk_group < n_group:
        if E % n_group != 0:
            raise RuntimeError(
                f"ZERO FALLBACK: choice_routing n_group={n_group} does not divide E={E}"
            )
        group_size = E // n_group
        grouped = choice_scores.reshape(T, n_group, group_size)
        group_top_vals, _ = nt.topk(grouped, group_topk_k, dim=-1)
        group_scores = nt.sum(group_top_vals, dim=-1)
        _, group_idx = nt.topk(group_scores, topk_group, dim=-1, largest=True, sorted=False)
        ones = nt.ones(group_idx.shape, dtype=DType.float32, device=logits.device)
        group_mask = nt.scatter(nt.zeros_like(group_scores), 1, group_idx, ones)
        score_mask = group_mask.unsqueeze(-1).expand(T, n_group, group_size).contiguous().reshape(T, E)
        inv_mask = nt.bitwise_not(score_mask.to(DType.bool_))
        choice_scores = nt.fill_where(choice_scores, inv_mask, mask_fill_value)

    _, indices = nt.topk(choice_scores, top_k, dim=-1, largest=True, sorted=False)
    if indices.nbx_dtype != DType.int64:
        indices = indices.to(DType.int64)
    weights = nt.gather(scores, 1, indices)

    if norm_topk_prob:
        denom = nt.sum(weights, dim=-1, keepdim=True)
        norm_eps = float(choice_routing["norm_eps"])
        if norm_eps != 0.0:
            denom = nt.add(denom, norm_eps)
        weights = nt.div(weights, denom)

    scale = float(choice_routing["routed_scaling_factor"])
    if scale != 1.0:
        weights = nt.mul(weights, scale)

    return weights, indices


def execute_moe_fused(
    gate_scores,
    hidden_states,
    gate_weights, up_weights, down_weights,
    top_k: int,
    num_experts: int,
    norm_topk_prob: bool = True,
    cache_key: str = "",
    topk_indices=None,
    topk_weights=None,
    weights_per_call: bool = False,
    expert_store=None,
    expert_layer=None,
    choice_routing=None,
    choice_bias=None,
    *,
    activation: str,
    lookahead_ctx=None,
):
    """One fused MoE op of the Triton engine (`nbxtensor.nn.functional.fused_moe`, whose arguments these are), with
    the engine's switches read and its diagnostics attached. `cache_key` names the call in the diagnostics;
    `expert_store` is the component's `NBXExpertStore`, `expert_layer` the layer it serves (the first gate weight id);
    `topk_indices` / `topk_weights` the multi-gate routing the graph blended (mirror of the compiled engine, R30);
    `choice_routing` / `choice_bias` a choice-score routing cluster (sigmoid/softmax + bias + group mask + scale)."""
    if activation not in ("silu", "gelu", "gelu_tanh"):
        raise ValueError(f"ZERO FALLBACK: unsupported MoE activation {activation!r}")
    if lookahead_ctx is not None and expert_store is not None and expert_layer is not None:
        _prepare_triton_lookahead(lookahead_ctx, expert_store, expert_layer)
    if choice_routing is not None:
        gs_dev = _gpu_dev_index(gate_scores)
        if choice_bias is not None and gs_dev is not None and _gpu_dev_index(choice_bias) != gs_dev:
            from nbxtensor.memory import transfer_tensor as _xfer_cb
            choice_bias = _xfer_cb(choice_bias, gs_dev)
        topk_weights, topk_indices = choice_route_triton(
            gate_scores, top_k=top_k, norm_topk_prob=norm_topk_prob,
            choice_routing=choice_routing, choice_bias=choice_bias,
        )
        _res = fused_moe(
            None, hidden_states, gate_weights, up_weights, down_weights, top_k, num_experts,
            activation=activation,
            norm_topk_prob=False, topk_indices=topk_indices, topk_weights=topk_weights,
            weights_per_call=weights_per_call, store=expert_store, layer=expert_layer,
            int4_band=_INT4_BAND, split_down=_SPLIT_DOWN,
            dump=_dump_for(cache_key), label=cache_key, log_memory=_LOG_MEMORY)
    else:
        eff_norm = False if (gate_scores is None and topk_indices is not None and topk_weights is not None) else norm_topk_prob
        _res = fused_moe(
            gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k, num_experts,
            activation=activation,
            norm_topk_prob=eff_norm, topk_indices=topk_indices, topk_weights=topk_weights,
            weights_per_call=weights_per_call, store=expert_store, layer=expert_layer,
            int4_band=_INT4_BAND, split_down=_SPLIT_DOWN,
            dump=_dump_for(cache_key), label=cache_key, log_memory=_LOG_MEMORY)
    if lookahead_ctx is not None and expert_store is not None and expert_layer is not None:
        _run_triton_lookahead(lookahead_ctx, expert_store, expert_layer, _res)
    return _res


def _gpu_dev_index(t):
    dev = getattr(t, "device", None) if t is not None else None
    if dev is None or isinstance(dev, str) or getattr(dev, "kind", "cpu") == "cpu":
        return None
    return getattr(dev, "index", None)


def run_moe_held_on_card(
    held,
    hs,
    gate_scores,
    topk_indices,
    topk_weights,
    choice_bias,
    *,
    top_k: int,
    num_experts: int,
    norm_topk_prob: bool,
    cache_key: str,
    expert_layer,
    choice_routing,
    restore_dev=None,
    activation: str,
):
    """Run a held-on-peer-card MoE block with full select + select_for_launch sync (#3546)."""
    from nbxtensor import device as _nbx_dev
    from nbxtensor.memory import transfer_tensor as _xfer

    if hs is None:
        raise RuntimeError(f"MoE fused: hidden_states is None ({cache_key})")
    card, home = int(str(held[0]).split(":")[-1]), hs.device.index

    def _to_card(t):
        return t if (t is None or _gpu_dev_index(t) == card) else _xfer(t, card)

    hg, hu, hd = held[1]
    _nbx_dev.select(card)
    _nbx_dev.select_for_launch(card)
    out = execute_moe_fused(
        gate_scores=_to_card(gate_scores),
        hidden_states=_to_card(hs),
        gate_weights=hg, up_weights=hu, down_weights=hd,
        top_k=top_k, num_experts=num_experts, norm_topk_prob=norm_topk_prob,
        cache_key=cache_key,
        topk_indices=_to_card(topk_indices),
        topk_weights=_to_card(topk_weights),
        weights_per_call=False, expert_store=None, expert_layer=expert_layer,
        choice_routing=choice_routing, choice_bias=_to_card(choice_bias),
        activation=activation,
    )
    out_home = out if _gpu_dev_index(out) == home else _xfer(out, home)
    restore = restore_dev if restore_dev is not None else home
    _nbx_dev.select(restore)
    _nbx_dev.select_for_launch(restore)
    return out_home



def _prepare_triton_lookahead(lookahead_ctx, store, layer_key) -> None:
    """Index L+1/L+2 targets once via NeuroTax `weight_residency_tier` and arm `lookahead_driven` BEFORE `fused_moe`
    so `on_enqueued` never fires the legacy t-1 prefetch on the first call."""
    if store.in_place or getattr(store, "device_decode", False):
        return
    dag, _, _ = lookahead_ctx
    if store.lookahead_index is None:
        from neurobrix.core.runtime.expert_residency import index_lookahead_routers
        from neurobrix.triton.neurotax import weight_residency_tier
        skips = getattr(getattr(store, "residency", None), "prefetch_skipped", None)
        store.lookahead_index = index_lookahead_routers(dag, weight_residency_tier, skips=skips)
    store.lookahead_driven = True       # `_run_triton_lookahead` also relays the layers no router looks ahead of


_TRITON_HALF_NAMES = frozenset({"float16", "bfloat16"})


def _dtype_name(dt) -> str:
    return getattr(dt, "name", str(dt)).replace("DType.", "")


def _is_triton_half(dt) -> bool:
    return dt is not None and _dtype_name(dt) in _TRITON_HALF_NAMES


def _resolve_triton_step_dtype(name, held_half, default, on_skip):
    """Map a graph dtype name onto the card's held dtype (keeping fp32/fp64 upcasts, remapping half to `held_half`)."""
    if name is None:
        return default
    if isinstance(name, DType):
        dt = name
    else:
        from nbxtensor.dtype import parse_dtype
        try:
            dt = parse_dtype(str(name))
        except (ValueError, KeyError):
            if on_skip is not None:
                on_skip(f"step_dtype_unknown:{name}")
            return None
    return held_half if (_is_triton_half(dt) and held_half is not None) else dt


def _same_triton_dtype(a, b) -> bool:
    return a == b or _dtype_name(a) == _dtype_name(b)


def _cast_triton(x, target_dt):
    if target_dt is None or _same_triton_dtype(x.nbx_dtype, target_dt):
        return x
    return x.to(dtype=target_dt)


def _triton_rms_norm(x, weight, eps: float, compute_dtype, out_dtype, held_half, on_skip):
    from nbxtensor.nn import functional as _F

    c_dt = _resolve_triton_step_dtype(compute_dtype, held_half, DType.float32, on_skip)
    if c_dt is None:
        return None
    o_dt = _resolve_triton_step_dtype(out_dtype, held_half, weight.nbx_dtype if weight is not None else x.nbx_dtype, on_skip)
    if o_dt is None:
        return None
    xc = _cast_triton(x, c_dt)
    wc = None
    if weight is not None:
        wc = weight if weight.device == xc.device else weight.to_device(xc.device.index)
        wc = _cast_triton(wc, xc.nbx_dtype)
    y = _F.rms_norm(xc, (xc.shape[-1],), weight=wc, eps=eps)
    return _cast_triton(y, o_dt)


def _fetch_triton_card_tensor(tid_to_slot, arena, tid, missing_key: str, cpu_key: str, on_skip):
    slot = tid_to_slot.get(tid) if tid is not None else None
    t = arena[slot] if slot is not None else None
    if not isinstance(t, Tensor):
        if on_skip is not None:
            on_skip(missing_key)
        return None
    if t.device.kind == "cpu":
        if on_skip is not None:
            on_skip(cpu_key)
        return None
    return t


def _apply_triton_one_step(tid_to_slot, arena, step, x, held_half, on_skip):
    kind = step.kind
    if kind == "cast":
        o_dt = _resolve_triton_step_dtype(step.out_dtype, held_half, x.nbx_dtype, on_skip)
        return None if o_dt is None else _cast_triton(x, o_dt)
    if kind == "scale_scalar":
        o_dt = _resolve_triton_step_dtype(step.out_dtype, held_half, x.nbx_dtype, on_skip)
        return None if o_dt is None else _cast_triton(x * float(step.scalar), o_dt)
    if kind == "scale_param":
        p_t = _fetch_triton_card_tensor(tid_to_slot, arena, step.tensor_tid, "step_tensor_missing", "step_tensor_not_on_card", on_skip)
        if p_t is None:
            return None
        if p_t.device != x.device:
            p_t = p_t.to_device(x.device.index)
        tgt_dt = _resolve_triton_step_dtype(step.out_dtype, held_half or (p_t.nbx_dtype if _is_triton_half(p_t.nbx_dtype) else None), p_t.nbx_dtype, on_skip)
        return None if tgt_dt is None else (_cast_triton(x, tgt_dt) * _cast_triton(p_t, tgt_dt))
    if kind == "rms_norm":
        w_t = None
        if step.tensor_tid is not None:
            w_t = _fetch_triton_card_tensor(tid_to_slot, arena, step.tensor_tid, "step_tensor_missing", "step_tensor_not_on_card", on_skip)
            if w_t is None:
                return None
            if tuple(w_t.shape) != (x.shape[-1],):
                if on_skip is not None:
                    on_skip("step_tensor_shape")
                return None
        return _triton_rms_norm(x, w_t, float(step.scalar), step.compute_dtype, step.out_dtype, held_half, on_skip)
    if kind == "add_ready":
        other_t = _fetch_triton_card_tensor(tid_to_slot, arena, step.tensor_tid, "step_tensor_missing", "step_tensor_not_on_card", on_skip)
        if other_t is None:
            return None
        if other_t.shape[-1] != x.shape[-1] or math.prod(other_t.shape) != math.prod(x.shape):
            if on_skip is not None:
                on_skip("step_tensor_shape")
            return None
        if other_t.device != x.device:
            other_t = other_t.to_device(x.device.index)
        tgt_dt = _resolve_triton_step_dtype(step.out_dtype, held_half or (other_t.nbx_dtype if _is_triton_half(other_t.nbx_dtype) else None), other_t.nbx_dtype, on_skip)
        return None if tgt_dt is None else (_cast_triton(other_t.reshape(tuple(x.shape)), tgt_dt) + _cast_triton(x, tgt_dt))
    if on_skip is not None:
        on_skip(f"step_unknown:{kind}")
    return None


def _apply_triton_post_steps(tid_to_slot, arena, post_steps, output, on_skip=None):
    """Execute graph-typed `post_steps` from `custom::moe_fused`'s output to block output `x_out` (zero Torch)."""
    held_half = output.nbx_dtype if _is_triton_half(output.nbx_dtype) else None
    x = output
    for step in post_steps:
        x = _apply_triton_one_step(tid_to_slot, arena, step, x, held_half, on_skip)
        if x is None:
            return None
    return x


def _triton_prepare_router_input(tid_to_slot, arena, target, x, router_w, on_skip):
    held_half = x.nbx_dtype if _is_triton_half(x.nbx_dtype) else (router_w.nbx_dtype if _is_triton_half(router_w.nbx_dtype) else None)
    if x.ndim > 2:
        x = x.reshape((-1, x.shape[-1]))
    if x.device != router_w.device:
        x = x.to_device(router_w.device.index)
    norm_tid, norm_eps = getattr(target, "norm_tid", None), getattr(target, "norm_eps", None)
    if norm_tid is not None or norm_eps is not None:
        norm_w = None
        if norm_tid is not None:
            norm_w = _fetch_triton_card_tensor(tid_to_slot, arena, norm_tid, "norm_missing", "norm_not_on_card", on_skip)
            if norm_w is None:
                return None
            if tuple(norm_w.shape) != (x.shape[-1],):
                if on_skip is not None:
                    on_skip("norm_shape")
                return None
        x = _triton_rms_norm(x, norm_w, float(norm_eps), getattr(target, "norm_compute_dtype", None),
                             getattr(target, "norm_out_dtype", None), held_half, on_skip)
        if x is None:
            return None
    scale_tid = getattr(target, "router_scale_tid", None)
    if scale_tid is not None:
        scale_w = _fetch_triton_card_tensor(tid_to_slot, arena, scale_tid, "scale_missing", "scale_not_on_card", on_skip)
        if scale_w is None:
            return None
        if tuple(scale_w.shape) not in ((), (1,), (x.shape[-1],)):
            if on_skip is not None:
                on_skip("scale_shape")
            return None
        if scale_w.device != x.device:
            scale_w = scale_w.to_device(x.device.index)
        x = x * _cast_triton(scale_w, x.nbx_dtype)
    in_scalar = float(getattr(target, "router_input_scalar", 1.0))
    if in_scalar != 1.0:
        x = x * in_scalar
    return _cast_triton(x, router_w.nbx_dtype)


def _predict_triton_lookahead(tid_to_slot, arena, target, output, on_skip=None) -> list:
    """Evaluate resident L+1/L+2 router (post_steps + upstream norm/scale/projection) on GPU via public nbxtensor API."""
    from nbxtensor.nn import functional as _F
    from neurobrix.core.runtime.expert_residency import PostStep

    def _abort(reason: str) -> list:
        if on_skip is not None:
            on_skip(reason)
        return []

    router_w = _fetch_triton_card_tensor(tid_to_slot, arena, target.router_tid, "router_missing", "router_not_on_card", on_skip)
    if router_w is None:
        return []
    if not isinstance(output, Tensor) or output.device.kind == "cpu":
        return _abort("output_not_on_card")
    post_steps = getattr(target, "post_steps", ()) or ()
    if not post_steps and getattr(target, "residual_tid", None):
        scale = float(getattr(target, "residual_scale", 1.0))
        post_steps = ((PostStep("scale_scalar", scalar=scale),) if scale != 1.0 else ()) + (PostStep("add_ready", tensor_tid=target.residual_tid),)
    if not post_steps:
        return _abort("step_tensor_missing")
    x = _apply_triton_post_steps(tid_to_slot, arena, post_steps, output, on_skip=on_skip)
    if x is None:
        return []
    x = _triton_prepare_router_input(tid_to_slot, arena, target, x, router_w, on_skip)
    if x is None:
        return []
    transposed = bool(getattr(target, "router_transposed", False))
    if router_w.ndim != 2 or (router_w.shape[0] if transposed else router_w.shape[1]) != x.shape[-1]:
        return _abort("router_shape")
    logits = nt.matmul(x, router_w) if transposed else _F.linear(x, router_w)
    bias_w = None
    if target.bias_tid:
        bias_w = _fetch_triton_card_tensor(tid_to_slot, arena, target.bias_tid, "bias_missing", "bias_not_on_card", on_skip)
        if bias_w is None:
            return []
        if tuple(bias_w.shape) != (logits.shape[-1],):
            return _abort("bias_shape")
    k = min(int(target.top_k), int(logits.shape[-1]))
    if target.choice_routing:
        _, top_idx = choice_route_triton(logits, k, False, target.choice_routing, bias_w)
    else:
        if bias_w is not None:
            b_dev = bias_w if bias_w.device == logits.device else bias_w.to_device(logits.device.index)
            logits = logits + _cast_triton(b_dev, logits.nbx_dtype)
        _, top_idx = nt.topk(logits, k, dim=-1)
    return sorted({int(e) for e in np.asarray(host_values(top_idx)).reshape(-1).tolist()})


def _run_triton_lookahead(lookahead_ctx, store, layer_key, output) -> int:
    """Issue gated Triton lookahead prefetch for L+1/L+2 targets already indexed by `_prepare_triton_lookahead`."""
    if store.in_place or getattr(store, "device_decode", False):
        return 0
    _prepare_triton_lookahead(lookahead_ctx, store, layer_key)
    _, tid_to_slot, arena = lookahead_ctx
    targets = (store.lookahead_index or {}).get(layer_key) or ()
    routed = store.residency.last_routed.get(layer_key) or []
    if not targets:
        return store.prefetch_next(layer_key, routed)
    protect = {(layer_key, int(e)) for e in routed}
    on_skip = getattr(getattr(store, "residency", None), "note_lookahead_skip", None)
    preds = []
    for tgt in targets:
        if store.should_lookahead(tgt.target_layer, protect):
            pred_ids = _predict_triton_lookahead(tid_to_slot, arena, tgt, output, on_skip=on_skip)
            if pred_ids:
                preds.append((tgt.target_layer, pred_ids))
    return store.prefetch_lookahead(layer_key, routed, preds) if preds else 0
