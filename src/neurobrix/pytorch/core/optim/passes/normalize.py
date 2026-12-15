"""The graph as the PyTorch engine will actually run it - for anyone who must plan on it (the PyTorch branch's
Prism and its layer streaming).

Prism partitions the container graph, and a `layer_streaming` segment boundary must name an op the executor
still has: a boundary recomputed at execution on another graph is not the boundary the budget was accepted
under (`solver.py`, the `Plan` dataclass). So the graph is normalized BEFORE the partition, and both sides speak
about the same ops; the strategy cuts `normalize_for_branch(base graph)` and each piece compiles what it receives.

On the PyTorch branch (compiled, sequential) the executor runs the loaded graph with the two fusions every mode
applies at load (`GraphExecutor`): the MoE fusion and the Gated Delta Rule fusion. Both are pure over the graph
and are applied here. Mode `compiled` then applies the two pure rewrites `CompiledSequence.compile` performs, the
dead causal-mask pass (core/optim/passes/dead_causal_mask.py) and the RoPE fusion (core/optim/passes/rope_fusion.py,
under its gate NBX_DISABLE_ROPE_FUSION), the Triton branch's too; `sequential` runs the loaded graph op by op, the
oracle, and gets none. The compiled engine's other transforms (weight pre-transposition, constant folding, CSE,
the fusion store, vertical fusion) need weights, planner annotations or a built sequence, so none is applied: at
plan time there are no weights, and running one would plan against a graph the executor cannot reproduce. A Triton
mode is refused by name: its plan is normalized by the Triton branch's own normalizer.

Two OPT-IN load-time passes rewrite the execution order and are NOT mirrored here:
`NBX_OPTIM_DEAD_CODE` and `NBX_OPTIM_FUSION_HORIZONTAL` (`GraphExecutor`). With either on, the
graph the strategy cuts differs from the one planned and `layer_streaming` refuses at its
fingerprint check - a refusal, not a wrong cut.

That is a real limit and it is stated rather than hidden: a boundary removed by one of those
would still go absent. The gate asserts the INVARIANT - every boundary present in the graph that
will run - so if one of them ever takes a boundary, the gate says so instead of passing.
"""
from __future__ import annotations
import os
from typing import Any, Dict, Optional
from neurobrix import branch_door as _branch_door
from neurobrix.core.optim.passes.normalize import graph_copy  # this file's pure names: one object, shared state
from neurobrix.core.optim.passes.dead_causal_mask import eliminate_dead_causal_mask_ops
from neurobrix.core.optim.passes.rope_fusion import fuse_rope_ops


def normalize_for_branch(graph: Dict[str, Any], mode: str, family: str = "",
                         declared_moe: Optional[bool] = None) -> Dict[str, Any]:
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

    The PyTorch modes (compiled, sequential) get a copy with the MoE and Gated Delta Rule fusions applied; `compiled`
    also gets the dead causal-mask pass and the RoPE fusion its sequence applies, `sequential` nothing more. A Triton
    mode is refused by name: its plan is normalized by the Triton branch's own normalizer.
    """
    if _branch_door.side_of(mode) != "pytorch":
        raise RuntimeError(f"ZERO FALLBACK: the PyTorch branch normalizes a graph for --compiled and --sequential; mode "
                           f"{mode!r} is normalized by the Triton branch's planner (chosen through neurobrix.branch_door)")
    out = graph_copy(graph)

    # FIRST, and in every mode: the MoE fusion. It is not a branch rewrite - the doctrine is
    # that it runs in all modes - and it is by far the largest: measured on
    # DeepSeek-Coder-V2-Lite, 11 722 ops -> 2 678, folding the expert matmuls into 26
    # `custom::moe_fused` ops. `aten.mm::2648`, the boundary the executor could not find once
    # the swiglu fusion was accounted for, is among what it removes. The `Plan` dataclass has
    # named this rewrite as the reason boundaries move since before this pass existed.
    if family:
        try:
            from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
            tokens = _branch_door.names("neurotax", "", "moe_tokens")[0]()
            if declared_moe is None:
                detect_and_fuse_moe(out, family, tokens=tokens)
            else:
                detect_and_fuse_moe(out, family, norm_topk_prob=bool(declared_moe), declared=True, tokens=tokens)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"normalize_for_branch: the MoE fusion failed on this graph "
                f"({type(exc).__name__}: {str(exc)[:160]}).\n"
                f"  Planning on the un-fused graph would hand the executor boundaries it "
                f"cannot find - a refusal rather than a silent fallback."
            ) from exc

    # Gated Delta Rule fusion runs in ALL modes (GraphExecutor.__init__),
    # and is 100% pure over the graph - apply it here so Prism layer cuts
    # and runtime execution see the exact same fused graph.
    from neurobrix.core.runtime.graph.gated_delta_rule_fusion import detect_and_fuse_gated_delta_rule
    detect_and_fuse_gated_delta_rule(out)
    if mode == "compiled" and isinstance(out.get("ops"), dict) and isinstance(out.get("execution_order"), list):
        eliminate_dead_causal_mask_ops(out["ops"], out["execution_order"])
        if os.environ.get("NBX_DISABLE_ROPE_FUSION") != "1":
            fuse_rope_ops(out.get("tensors") or {}, out["ops"], out["execution_order"])
    return out
