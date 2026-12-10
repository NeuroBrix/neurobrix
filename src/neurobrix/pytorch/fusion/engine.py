"""`PyTorchFusionEngine` — PyTorch-branch consumer of `FusionPlan` (zero nbxtensor, zero triton)."""
from __future__ import annotations

import logging
from typing import Any, Dict

from neurobrix.core.fusion.plan import FUSION_PLAN_KEY, FusionPlan

_log = logging.getLogger(__name__)


class PyTorchFusionEngine:
    """Consumes `FusionPlan` in `CompiledSequence` (vertical lowering stays Triton-only)."""

    def apply_to_dag(self, dag: Dict[str, Any]) -> Dict[str, int]:
        """Inspect `dag[FUSION_PLAN_KEY]` and log planned counts on the PyTorch branch."""
        fp = FusionPlan.from_dict(dag.get(FUSION_PLAN_KEY))
        if fp is None:
            return {"horizontal_planned": 0, "vertical_planned": 0, "patterns_planned": 0}
        stats = {
            "horizontal_planned": len(fp.horizontal),
            "vertical_planned": len(fp.vertical),
            "patterns_planned": len(fp.patterns),
        }
        if fp.horizontal or fp.vertical or fp.patterns:
            _log.debug(f"[PyTorchFusionEngine] {stats}")
        return stats
