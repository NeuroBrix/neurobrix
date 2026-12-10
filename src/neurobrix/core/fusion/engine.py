"""`FusionEngine` — unified pure-Python fusion planner attached to the DAG."""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

from neurobrix.core.fusion.plan import FUSION_PLAN_KEY, FusionPlan
from neurobrix.core.fusion.planners import (
    plan_horizontal,
    plan_rope,
    plan_swiglu,
    plan_vertical,
)
from neurobrix.core.fusion.registry import FUSION_REGISTRY, FusionPassRegistry
from neurobrix.core.optim.passes.fusion_horizontal import (
    PLAN_KEY as _FH_KEY,
    apply_fusion_horizontal,
    plan_fusion_horizontal,
)
from neurobrix.core.optim.passes.fusion_vertical import PLAN_KEY as _FV_KEY

_log = logging.getLogger(__name__)


class FusionEngine:
    """Produces a serializable `FusionPlan` and stamps compatibility keys onto `dag`."""

    def __init__(self, registry: FusionPassRegistry = FUSION_REGISTRY) -> None:
        self._registry = registry

    def plan(
        self,
        dag: Dict[str, Any],
        *,
        env: Optional[Mapping[str, str]] = None,
        apply_horizontal: bool = True,
    ) -> FusionPlan:
        """Analyze `dag` with enabled passes, optionally apply horizontal mm batching, and stamp `_fusion_plan`."""
        fp = FusionPlan(policy_version=self._registry.policy_version(env))

        if self._registry.is_enabled("fusion_horizontal", env):
            if apply_horizontal:
                mm_plan = plan_fusion_horizontal(dag)
                if mm_plan:
                    fp.applied_horizontal_removed = apply_fusion_horizontal(dag, mm_plan)
                    dag[_FH_KEY] = mm_plan
            fp.horizontal = plan_horizontal(dag)

        if self._registry.is_enabled("fusion_vertical", env):
            fp.vertical = plan_vertical(dag)
            compat = [
                {
                    "anchor_uid": g.anchor_uid,
                    "epilogue_uid": g.epilogue_uid,
                    "epilogue": g.epilogue,
                    "gelu_tanh": g.gelu_tanh,
                    "via_hops": g.via_hops,
                }
                for g in fp.vertical
                if g.anchor_op_type in ("aten::mm", "aten::addmm") and g.epilogue in ("silu", "gelu")
            ]
            if compat:
                dag[_FV_KEY] = {"pass": "fusion_vertical", "groups": compat}

        if self._registry.is_enabled("swiglu", env):
            fp.patterns.extend(plan_swiglu(dag))
        if self._registry.is_enabled("rope", env):
            fp.patterns.extend(plan_rope(dag))

        dag[FUSION_PLAN_KEY] = fp.to_dict()
        return fp
