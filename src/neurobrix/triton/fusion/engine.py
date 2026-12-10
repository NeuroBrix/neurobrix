"""`TritonFusionEngine` — Triton-branch consumer of `FusionPlan` (zero torch, public nbxtensor API only)."""
from __future__ import annotations

import logging
from typing import Any, Dict

from neurobrix.core.fusion.plan import FUSION_PLAN_KEY, FusionPlan

_log = logging.getLogger(__name__)


class TritonFusionEngine:
    """Consumes `FusionPlan` before Phase 4 in `TritonSequence` without importing `torch`."""

    def apply_to_dag(self, dag: Dict[str, Any]) -> Dict[str, int]:
        """Inspect `dag[FUSION_PLAN_KEY]` and report planned vertical/pattern fusion counts."""
        fp = FusionPlan.from_dict(dag.get(FUSION_PLAN_KEY))
        if fp is None:
            return {"vertical_planned": 0, "patterns_planned": 0}
        stats = {
            "vertical_planned": len(fp.vertical),
            "patterns_planned": len(fp.patterns),
        }
        if fp.vertical or fp.patterns:
            _log.debug(f"[TritonFusionEngine] {stats}")
        return stats
