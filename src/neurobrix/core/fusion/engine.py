"""`FusionEngine` — unified pure-Python fusion pass orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from neurobrix.core.fusion.registry import FUSION_REGISTRY, FusionPassRegistry
from neurobrix.core.optim.passes.fusion_horizontal import (
    PLAN_KEY as _FH_KEY,
    apply_fusion_horizontal,
    plan_fusion_horizontal,
)
from neurobrix.core.optim.passes.fusion_vertical import (
    PLAN_KEY as _FV_KEY,
    plan_fusion_vertical,
)


@dataclass(frozen=True)
class FusionRunSummary:
    """Counts of lowered horizontal/vertical fusion groups for a single `FusionEngine.plan` run."""

    policy_version: str
    applied_horizontal_removed: int = 0
    horizontal_groups: int = 0
    vertical_groups: int = 0


class FusionEngine:
    """Orchestrates enabled fusion passes and writes only the lowered DAG annotations."""

    def __init__(self, registry: FusionPassRegistry = FUSION_REGISTRY) -> None:
        self._registry = registry

    def plan(
        self,
        dag: Dict[str, Any],
        *,
        env: Optional[Mapping[str, str]] = None,
        apply_horizontal: bool = True,
    ) -> FusionRunSummary:
        """Run enabled horizontal/vertical fusion passes on `dag` and clear stale keys when disabled."""
        removed = 0
        h_groups = 0
        v_groups = 0

        if self._registry.is_enabled("fusion_horizontal", env):
            mm_plan = plan_fusion_horizontal(dag)
            if mm_plan:
                h_groups = len(mm_plan.get("groups", ()))
                dag[_FH_KEY] = mm_plan
                if apply_horizontal:
                    removed = apply_fusion_horizontal(dag, mm_plan)
            else:
                dag.pop(_FH_KEY, None)
        else:
            dag.pop(_FH_KEY, None)

        if self._registry.is_enabled("fusion_vertical", env):
            fv_plan = plan_fusion_vertical(dag)
            if fv_plan:
                v_groups = len(fv_plan.get("groups", ()))
                dag[_FV_KEY] = fv_plan
            else:
                dag.pop(_FV_KEY, None)
        else:
            dag.pop(_FV_KEY, None)

        return FusionRunSummary(
            policy_version=self._registry.policy_version(env),
            applied_horizontal_removed=removed,
            horizontal_groups=h_groups,
            vertical_groups=v_groups,
        )
