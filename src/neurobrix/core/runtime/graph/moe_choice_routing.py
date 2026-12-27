"""Graph-level MoE / gated-delta-rule fusion pipeline (pure, every mode); the fused op's choice-routing slot and the
choice-score routing on the device are the PyTorch branch's (pytorch/core/runtime/graph/moe_choice_routing.py) and
the Triton branch's (triton/moe.choice_route_triton)."""
from __future__ import annotations

from typing import Any, Dict, Optional


def run_moe_and_gdr_fusion(
    dag: Dict[str, Any],
    family,
    norm_topk_prob: bool,
    moe_tokens,
    *,
    declared: bool = False,
    component_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Run MoE fusion followed by Gated Delta Rule fusion on a component DAG."""
    from .moe_fusion import detect_and_fuse_moe
    from .gated_delta_rule_fusion import detect_and_fuse_gated_delta_rule

    try:
        dag = detect_and_fuse_moe(
            dag, family, norm_topk_prob=norm_topk_prob, declared=declared, tokens=moe_tokens
        )
    except RuntimeError as exc:
        comp = component_name or (dag.get("component_name") if isinstance(dag, dict) else None)
        if declared and comp and str(comp) not in str(exc):
            raise RuntimeError(f"{exc} (component={comp!r})") from exc
        raise
    return detect_and_fuse_gated_delta_rule(dag)
