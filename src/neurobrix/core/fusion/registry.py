"""Fusion pass registry integrated with `neurobrix.core.optim.policy.GateClass`."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

from neurobrix.core.optim.policy import GateClass


@dataclass(frozen=True)
class FusionPassSpec:
    """Policy metadata for a single fusion pass."""

    name: str
    category: str  # "structural" | "horizontal" | "vertical" | "pattern"
    gate_class: GateClass
    provenance: str
    version: int
    default_on: bool
    disable_env: Optional[str] = None
    summary: str = ""


class FusionPassRegistry:
    """Ordered registry of fusion passes with policy versioning and env overrides."""

    def __init__(self, specs: tuple[FusionPassSpec, ...]) -> None:
        self._specs: dict[str, FusionPassSpec] = {s.name: s for s in specs}

    def get(self, name: str) -> Optional[FusionPassSpec]:
        return self._specs.get(name)

    def all(self) -> tuple[FusionPassSpec, ...]:
        return tuple(self._specs.values())

    def is_enabled(self, name: str, env: Optional[Mapping[str, str]] = None) -> bool:
        spec = self._specs.get(name)
        if spec is None:
            return False
        environ = os.environ if env is None else env
        if environ.get("NBX_DISABLE_FUSION") == "1":
            return False
        if environ.get(f"NBX_DISABLE_{spec.name.upper()}") == "1":
            return False
        if spec.disable_env:
            val = environ.get(spec.disable_env)
            if spec.disable_env.startswith("NBX_OPTIM_"):
                return val == "1" if not spec.default_on else (val != "0")
            if spec.disable_env.startswith("NBX_DISABLE_") and val == "1":
                return False
        return spec.default_on

    def enabled_passes(self, env: Optional[Mapping[str, str]] = None) -> tuple[FusionPassSpec, ...]:
        return tuple(s for s in self._specs.values() if self.is_enabled(s.name, env))

    def policy_version(self, env: Optional[Mapping[str, str]] = None) -> str:
        parts = [f"{s.name}:v{s.version}:{1 if self.is_enabled(s.name, env) else 0}" for s in self._specs.values()]
        return "|".join(parts)


FUSION_REGISTRY = FusionPassRegistry((
    FusionPassSpec(
        name="moe",
        category="structural",
        gate_class=GateClass.EXACT,
        provenance="core/runtime/graph/moe_fusion.py",
        version=1,
        default_on=True,
        summary="Structural MoE stacked-expert subgraph fusion.",
    ),
    FusionPassSpec(
        name="moe_choice",
        category="structural",
        gate_class=GateClass.EXACT,
        provenance="core/runtime/graph/moe_choice_fusion.py",
        version=1,
        default_on=True,
        summary="Structural MoE choice-routing fusion.",
    ),
    FusionPassSpec(
        name="gated_delta_rule",
        category="structural",
        gate_class=GateClass.EXACT,
        provenance="core/runtime/graph/gated_delta_rule_fusion.py",
        version=1,
        default_on=True,
        summary="Structural gated-delta-rule recurrence fusion.",
    ),
    FusionPassSpec(
        name="fusion_horizontal",
        category="horizontal",
        gate_class=GateClass.FLOATING,
        provenance="core/optim/passes/fusion_horizontal.py",
        version=2,
        default_on=False,
        disable_env="NBX_OPTIM_FUSION_HORIZONTAL",
        summary="Sibling constant-weight mm/addmm/bmm batching on shared activation input.",
    ),
    FusionPassSpec(
        name="fusion_vertical",
        category="vertical",
        gate_class=GateClass.EXACT,
        provenance="core/optim/passes/fusion_vertical.py",
        version=2,
        default_on=False,
        disable_env="NBX_OPTIM_FUSION_VERTICAL",
        summary="Matmul-class anchor + layout-transparent hops + unary/binary epilogue fusion.",
    ),
    FusionPassSpec(
        name="swiglu",
        category="pattern",
        gate_class=GateClass.EXACT,
        provenance="triton/sequence.py",
        version=1,
        default_on=True,
        disable_env="NBX_DISABLE_SWIGLU_FUSION",
        summary="SiLU + Mul SwiGLU pattern fusion.",
    ),
    FusionPassSpec(
        name="rope",
        category="pattern",
        gate_class=GateClass.EXACT,
        provenance="triton/sequence.py",
        version=1,
        default_on=True,
        disable_env="NBX_DISABLE_ROPE_FUSION",
        summary="HF-Llama rotate_half RoPE pattern fusion.",
    ),
))
