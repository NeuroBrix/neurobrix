"""`TritonFusionEngine` — Triton-branch consumer of `FusionPlan` (zero torch, public nbxtensor API only)."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional

import nbxtensor

from neurobrix.core.fusion.plan import FUSION_PLAN_KEY, FusionPlan

_log = logging.getLogger(__name__)


def _public_fused_epilogue_fn(op_type: str, epilogue: str) -> Optional[Callable[..., Any]]:
    """Probe public `nbxtensor.ops` for a fused matmul+epilogue helper (zero `_impl` imports)."""
    ops_mod = getattr(nbxtensor, "ops", None)
    if ops_mod is None:
        return None
    base = op_type.split("::")[-1]
    for cand in (f"{base}_{epilogue}", f"fused_{base}_{epilogue}", f"{base}_epilogue"):
        fn = getattr(ops_mod, cand, None)
        if callable(fn):
            return fn
    return None


class TritonFusionEngine:
    """Consumes `FusionPlan` before Phase 4 in `TritonSequence` without importing `torch` or `nbxtensor._impl`."""

    def supports_vertical(self, anchor_op_type: str, epilogue: str) -> bool:
        """True if public `nbxtensor.ops` exposes a fused helper for `(anchor_op_type, epilogue)`."""
        return _public_fused_epilogue_fn(anchor_op_type, epilogue) is not None

    def apply_to_dag(
        self,
        dag: Dict[str, Any],
        *,
        env: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, int]:
        """Inspect `dag[FUSION_PLAN_KEY]` and report planned vs lowered/fallback counts.

        Groups targeting `custom::mm_epilogue` / `custom::addmm_epilogue` (`silu`/`gelu`) are lowered via
        `_lower_fusion_vertical`; additional vertical groups (`bmm`, `relu`, `tanh`, `sigmoid`, binary `add`/`mul`)
        lower when the pinned `nbxtensor.ops` publicly exposes them, otherwise falling back cleanly to unfused ops.
        """
        fp = FusionPlan.from_dict(dag.get(FUSION_PLAN_KEY))
        if fp is None:
            return {"vertical_planned": 0, "vertical_public_supported": 0, "patterns_planned": 0}
        supported = sum(
            1 for g in fp.vertical if self.supports_vertical(g.anchor_op_type, g.epilogue)
        )
        stats = {
            "vertical_planned": len(fp.vertical),
            "vertical_public_supported": supported,
            "patterns_planned": len(fp.patterns),
        }
        if fp.vertical or fp.patterns:
            _log.debug(f"[TritonFusionEngine] {stats}")
        return stats
