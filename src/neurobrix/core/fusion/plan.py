"""Serializable `FusionPlan` data structures produced by `FusionEngine`."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

FUSION_PLAN_KEY = "_fusion_plan"


@dataclass(frozen=True)
class HorizontalFusionGroup:
    """A group of sibling mm/addmm/bmm ops sharing one activation input."""

    op_type: str
    source_tid: str
    op_uids: tuple[str, ...]
    weight_tids: tuple[str, ...]
    output_tids: tuple[str, ...]
    bias_tids: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerticalFusionGroup:
    """A matmul-class anchor fused with a single-consumer unary or binary epilogue."""

    anchor_uid: str
    anchor_op_type: str
    epilogue_uid: str
    epilogue: str  # silu | gelu | relu | tanh | sigmoid | add | mul
    gelu_tanh: bool = False
    via_hops: int = 0
    other_input_tid: Optional[str] = None


@dataclass(frozen=True)
class PatternFusionGroup:
    """A structural/pattern match (e.g. swiglu, rope)."""

    pattern: str
    anchor_uid: str
    member_uids: tuple[str, ...]
    output_tid: str


@dataclass
class FusionPlan:
    """Complete pure-Python fusion plan attached to a DAG."""

    policy_version: str
    horizontal: List[HorizontalFusionGroup] = field(default_factory=list)
    vertical: List[VerticalFusionGroup] = field(default_factory=list)
    patterns: List[PatternFusionGroup] = field(default_factory=list)
    applied_horizontal_removed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "horizontal": [asdict(g) for g in self.horizontal],
            "vertical": [asdict(g) for g in self.vertical],
            "patterns": [asdict(g) for g in self.patterns],
            "applied_horizontal_removed": self.applied_horizontal_removed,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["FusionPlan"]:
        if not data:
            return None
        return cls(
            policy_version=str(data.get("policy_version", "")),
            horizontal=[
                HorizontalFusionGroup(
                    op_type=g["op_type"],
                    source_tid=g["source_tid"],
                    op_uids=tuple(g["op_uids"]),
                    weight_tids=tuple(g["weight_tids"]),
                    output_tids=tuple(g["output_tids"]),
                    bias_tids=tuple(g.get("bias_tids") or ()),
                )
                for g in data.get("horizontal", ())
            ],
            vertical=[
                VerticalFusionGroup(
                    anchor_uid=g["anchor_uid"],
                    anchor_op_type=g.get("anchor_op_type", "aten::mm"),
                    epilogue_uid=g["epilogue_uid"],
                    epilogue=g["epilogue"],
                    gelu_tanh=bool(g.get("gelu_tanh", False)),
                    via_hops=int(g.get("via_hops", 0)),
                    other_input_tid=g.get("other_input_tid"),
                )
                for g in data.get("vertical", ())
            ],
            patterns=[
                PatternFusionGroup(
                    pattern=g["pattern"],
                    anchor_uid=g["anchor_uid"],
                    member_uids=tuple(g["member_uids"]),
                    output_tid=g["output_tid"],
                )
                for g in data.get("patterns", ())
            ],
            applied_horizontal_removed=int(data.get("applied_horizontal_removed", 0)),
        )
