"""Official pure-Python `FusionEngine` sub-engine."""
from neurobrix.core.fusion.engine import FusionEngine
from neurobrix.core.fusion.plan import (
    FUSION_PLAN_KEY,
    FusionPlan,
    HorizontalFusionGroup,
    PatternFusionGroup,
    VerticalFusionGroup,
)
from neurobrix.core.fusion.registry import (
    FUSION_REGISTRY,
    FusionPassRegistry,
    FusionPassSpec,
)

__all__ = [
    "FUSION_PLAN_KEY",
    "FUSION_REGISTRY",
    "FusionEngine",
    "FusionPassRegistry",
    "FusionPassSpec",
    "FusionPlan",
    "HorizontalFusionGroup",
    "PatternFusionGroup",
    "VerticalFusionGroup",
]
