"""Graph-level MoE / gated-delta-rule fusion pipeline (pure, every mode); the fused op's choice-routing slot and the
choice-score routing on the device are the PyTorch branch's (pytorch/core/runtime/graph/moe_choice_routing.py) and
the Triton branch's (triton/moe.choice_route_triton)."""
from __future__ import annotations

from typing import Any, Dict


def run_moe_and_gdr_fusion(dag: Dict[str, Any], family, norm_topk_prob: bool, moe_tokens) -> Dict[str, Any]:
    """Run MoE fusion followed by Gated Delta Rule fusion on a component DAG."""
    from .moe_fusion import detect_and_fuse_moe
    from .gated_delta_rule_fusion import detect_and_fuse_gated_delta_rule

    dag = detect_and_fuse_moe(dag, family, norm_topk_prob=norm_topk_prob, tokens=moe_tokens)
    return detect_and_fuse_gated_delta_rule(dag)
