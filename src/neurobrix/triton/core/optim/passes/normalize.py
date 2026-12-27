"""The graph as the Triton branch's sequence will actually run it - for anyone who must plan on it (the Triton
branch's Prism, its layer streaming and the census).

Why the graph is normalized before the partition, and why three `normalize.py` exist, is written once in the
branch-neutral half (`core/optim/passes/normalize.py`). This file holds what only the Triton branch can do: the
rewrites `TritonSequence.compile` performs, which import the Triton fusion store.

WHAT IS AND IS NOT APPLIED HERE
-------------------------------
Only the rewrites that are **pure over the graph** - they take `(tensors, ops, order)` and
touch nothing else. Verified by reading it: `_fuse_swiglu_ops` carries no `self.*` reference at
all, and `eliminate_dead_causal_mask_ops` (core/optim/passes/dead_causal_mask.py) and `fuse_rope_ops`
(core/optim/passes/rope_fusion.py) are module functions both branches' sequences call.

The others are deliberately NOT applied, and the reason is not tidiness:

* `_eliminate_weight_transpose_ops` calls `_pretranspose_weights` - it MUTATES WEIGHTS. At
  plan time there are no weights (a census shadow never loads any), so running it here would
  either fail or, worse, quietly plan against a graph the executor cannot reproduce.
* `_eliminate_detach_ops`, `_extract_const_fold_partition`, `_apply_cse_plan` and
  `_lower_fusion_vertical` read `self.dag` or planner annotations that exist only once a
  sequence is built.

ONLY `triton` REWRITES. The rewrites below are performed by `TritonSequence.compile`, which only
mode `triton` builds. `triton_sequential` executes the graph as loaded, op by op - the kernel
oracle - so its plan must cut that graph, not a fused one it never runs.

Two OPT-IN load-time passes rewrite the execution order and are NOT mirrored here:
`NBX_OPTIM_DEAD_CODE` and `NBX_OPTIM_FUSION_HORIZONTAL` (`GraphExecutor`). With either on, the
graph the strategy cuts differs from the one planned and `layer_streaming` refuses at its
fingerprint check - a refusal, not a wrong cut.

That is a real limit and it is stated rather than hidden: a boundary removed by one of those
would still go absent. The measured cases all fall to the swiglu fusion, and the gate asserts
the INVARIANT - every boundary present in the graph that will run - so if one of the others
ever takes a boundary, the gate says so instead of passing.

The env gates of the three rewrites below are honoured exactly as the sequence honours them: a fusion the run will not
perform must not be performed here either, or the two disagree in the other direction.
"""
from __future__ import annotations
import os
from typing import Any, Dict, Optional, Set
from neurobrix.core.optim.passes.normalize import apply_load_fusions, graph_copy, sequence_rewrites_graph  # the branch-neutral half: one object, shared state
from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
#: op types intercepted by Triton's KV cache wrapper (torch-free twin of pytorch/core/runtime/graph/kv_cache_wrapper.py:INTERCEPTED_OPS).
_TRITON_INTERCEPTED_OPS = frozenset({
    "aten::scaled_dot_product_attention",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_flash_attention_for_cpu",
    "aten::_scaled_dot_product_cudnn_attention",
    "aten::arange",
})


def skip_fusion_store_for_component(component_name: Optional[str]) -> bool:
    """Return True when a calibration census is active for `component_name`."""
    from neurobrix.core.dtype import calibration as _cal
    return _cal.census_exists(component_name)


def _triton_pure_passes(fp32_op_uids: Optional[Set[str]] = None, skip_fusion_store: bool = False):
    """The triton branch's graph-pure rewrites, in the order `sequence.py` applies them.

    Imported lazily: `normalize.py` is shared across branches (`pytorch/prism` plans for PyTorch
    modes, `triton/prism` plans for Triton modes), and a module-level import of `neurobrix.triton`
    here would pull the Triton branch onto the compiled path's import graph for no reason.
    """
    from neurobrix.triton.fusion_store import apply_sequence_fusion_passes, apply_sequence_rope_fusion
    passes = [
        # Phase -0.4: the causal-mask chain becomes the attention's causal flag.
        ("dead_causal_mask", lambda _s, t, o, e: eliminate_dead_causal_mask_ops(o, e), None),
    ]
    if not skip_fusion_store:
        # Phase -0.3: the sequence's own call (silu + mul -> custom::swiglu_fused, THE one that takes the
        # boundaries in every case measured so far; adaLN, GeGLU, the norm-cast elision, residual + RMSNorm),
        # each pass behind the gate the sequence reads; the calibration gate is `skip_fusion_store`.
        passes.append(("fusion_store", lambda _s, t, o, e: apply_sequence_fusion_passes({}, t, o, e, fp32_op_uids),
                       None))
    # Phase -0.2: the rotate_half chain -> custom::rope_fused (honouring skip_fusion_store, fp32_op_uids,
    # and the op types Triton's KV cache intercepts).
    passes.append((
        "rope",
        lambda _s, t, o, e: apply_sequence_rope_fusion(
            None, t, o, e,
            fp32_op_uids=fp32_op_uids,
            op_interceptors=_TRITON_INTERCEPTED_OPS,
            skip_fusion_store=skip_fusion_store,
        ),
        "NBX_DISABLE_ROPE_FUSION",
    ))
    return passes


def normalize_for_branch(graph: Dict[str, Any], mode: str, family: str = "",
                         declared_moe: Optional[bool] = None,
                         fp32_op_uids: Optional[Set[str]] = None,
                         skip_fusion_store: bool = False) -> Dict[str, Any]:
    """A COPY of `graph` rewritten the way `mode`'s sequence will rewrite it.

    Never mutates the caller's graph: the container's graph is read by other components and
    by the census, and a plan-time rewrite leaking into it would be a far worse defect than
    the one this exists to fix.

    `family` enables the MoE fusion, which is shared by both modes; without it that rewrite
    is skipped and a MoE model's boundaries will still move. `declared_moe` is the declaration
    a flow makes for a MoE LM packaged under another family (`GraphExecutor.set_moe_config`):
    None when there is none, else the `norm_topk_prob` the fused op carries. The runtime fuses
    such an LM, so a plan for it must cut the fused graph too - and the pieces must be cut from
    it, whatever order the flow declares in (the vlm flows declare AFTER the pieces exist).

    Any mode but `triton` (compiled, sequential, triton_sequential) returns a copy with the MoE fusion applied and nothing else - the compiled branch's two
    transforms both need weights or a built sequence, so there is nothing pure to apply.
    """
    out = graph_copy(graph)

    # FIRST, and in every mode: the two load fusions every mode's executor applies (core: `apply_load_fusions`).
    apply_load_fusions(out, family, declared_moe)

    if not sequence_rewrites_graph(mode):
        return out

    if isinstance(out.get("tensors"), dict) and isinstance(out.get("ops"), dict) \
            and isinstance(out.get("execution_order"), list):
        apply_triton_rewrites(out, fp32_op_uids, skip_fusion_store, f"normalize_for_branch({mode!r})")
    return out                          # another shape is not normalized; the caller plans as before


def apply_triton_rewrites(graph: Dict[str, Any], fp32_op_uids: Optional[Set[str]] = None,
                          skip_fusion_store: bool = False, who: str = "apply_triton_rewrites") -> None:
    """IN PLACE: `graph` rewritten by the Triton sequence's graph-pure rewrites, in its order and behind its gates
    (`_triton_pure_passes`) - for the planner (`normalize_for_branch`) and for the census, which keys the kernels
    the rewritten graph launches. `fp32_op_uids`: the precision contract's islands the fusions leave alone;
    `skip_fusion_store`: the calibration gate (`skip_fusion_store_for_component`). A rewrite that fails is
    refused by name, never answered by the raw graph."""
    tensors, ops, order = graph["tensors"], graph["ops"], graph["execution_order"]
    for name, fn, gate in _triton_pure_passes(fp32_op_uids=fp32_op_uids, skip_fusion_store=skip_fusion_store):
        if gate and os.environ.get(gate) == "1":
            continue                    # the run will not do it, so neither does this graph
        try:
            fn(None, tensors, ops, order)      # unbound: these take no `self`
        except Exception as exc:               # noqa: BLE001
            raise RuntimeError(
                f"{who}: the {name!r} rewrite failed on this graph "
                f"({type(exc).__name__}: {str(exc)[:160]}).\n"
                f"  The graph the sequence runs would differ from this one, which is the defect this pass "
                f"exists to remove - so this is a refusal rather than a silent fallback to the raw graph."
            ) from exc


def normalize_for_container(
    graph: Dict[str, Any],
    mode: str,
    family: str,
    container: Any,
    component_name: str,
    compute_dtype: str = "float16",
    declared_moe: Optional[bool] = None,
) -> Dict[str, Any]:
    """Normalize `graph` for `mode` using declared MoE fusion and `plan_time_contract` fp32 islands when available."""
    already_fused = any(
        op.get("op_type") == "custom::moe_fused"
        for op in (graph.get("ops") or {}).values()
    )
    if declared_moe is None and not already_fused:
        from neurobrix.core.runtime.lm_facts import declared_component_moe_for_container
        declared_moe = declared_component_moe_for_container(container, component_name)
    work = graph
    eff_family = family
    if declared_moe is not None and not already_fused:
        work = graph_copy(graph)
        apply_load_fusions(work, family or "declared", bool(declared_moe))
        eff_family = ""
    fp32_uids = None
    cache_path = getattr(container, "cache_path", None)
    if cache_path:
        from neurobrix.triton.prism.runtime_widths import plan_time_contract

        fp32_uids = plan_time_contract(cache_path, component_name, work, compute_dtype).fp32_op_uids
    from neurobrix.core.runtime.precision_contract import measured_by_this_run
    skip = skip_fusion_store_for_component(component_name) or (
        bool(cache_path) and measured_by_this_run(cache_path, component_name, work, compute_dtype))
    return normalize_for_branch(
        work, mode, eff_family, fp32_op_uids=fp32_uids,
        skip_fusion_store=skip)
