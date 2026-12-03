"""Shared slow-plan consent contract constants, payload builder, and exception.

Torch-free and door-agnostic: imported by both `neurobrix.cli` and `neurobrix.serving`
to enforce the v1 Slow-Plan Consent Contract without duplicating wire formats.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

EXIT_SLOW_PLAN_CONSENT_REQUIRED: int = 75
SLOW_CONSENT_ERROR_CODE: str = "slow_plan_consent_required"
SLOW_CONSENT_HEADER: str = "X-NeuroBrix-Accept-Slow"
SLOW_CONSENT_WARNING: str = "This may take a very long time."

_TRUTHY_HEADER_VALUES = frozenset({"1", "true", "yes"})


@dataclass(frozen=True)
class SlowPlanSummary:
    """Wire-safe summary of a slow-plan assessment propagated across daemon launch."""

    strategy: str
    strategy_label: str
    estimate_s: Optional[float]
    estimate_rate: Optional[Dict[str, Any]]
    estimate_display: Optional[str]     # None: no estimate (null on the wire)
    requires_slow_consent: bool = True


def header_grants_slow_consent(value: Optional[str]) -> bool:
    """Return True when `X-NeuroBrix-Accept-Slow` carries 1, true, or yes (case-insensitive)."""
    if value is None:
        return False
    return str(value).strip().lower() in _TRUTHY_HEADER_VALUES


def extract_body_slow_consent(body: Dict[str, Any]) -> bool:
    """Pop optional `accept_slow` from a JSON request body and validate it as a boolean."""
    if "accept_slow" not in body:
        return False
    raw = body.pop("accept_slow")
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise ValueError("`accept_slow` must be a boolean")
    return raw


def build_slow_consent_message(
    model: str,
    strategy_label: str,
    estimate_display: Optional[str],
    *,
    for_http: bool = False,
) -> str:
    """Build the human-readable slow-plan warning sentence (a plan without an estimate says "no estimate")."""
    estimate = f"estimated: {estimate_display}" if estimate_display else "no estimate"
    base = f"Loading {model} requires {strategy_label} ({estimate}). {SLOW_CONSENT_WARNING}"
    if for_http:
        return f"{base} Resend with {SLOW_CONSENT_HEADER}: 1 to proceed."
    return base


def build_slow_consent_payload(model: str, assessment: Any) -> Dict[str, Any]:
    """Build the flat JSON response body required for HTTP 409 Conflict."""
    label = str(assessment.strategy_label)
    display = assessment.estimate_display
    return {
        "error": SLOW_CONSENT_ERROR_CODE,
        "model": str(model),
        "strategy": str(assessment.strategy),
        "strategy_label": label,
        "estimate_s": assessment.estimate_s,
        "estimate_display": display,
        "estimate_rate": assessment.estimate_rate,
        "message": build_slow_consent_message(str(model), label, display, for_http=True),
    }


class SlowPlanConsentRequired(RuntimeError):
    """Raised when a slow execution plan requires explicit user consent before running."""

    def __init__(self, model: str, assessment: Any) -> None:
        self.model = str(model)
        self.assessment = assessment
        super().__init__(
            build_slow_consent_message(
                self.model,
                str(assessment.strategy_label),
                assessment.estimate_display,
                for_http=False,
            )
        )

    def payload(self) -> Dict[str, Any]:
        return build_slow_consent_payload(self.model, self.assessment)

    def to_record(self) -> Dict[str, Any]:
        """Serialize consent metadata for the daemon ready pipe/file."""
        return {
            "model": self.model,
            "strategy": str(self.assessment.strategy),
            "strategy_label": str(self.assessment.strategy_label),
            "estimate_s": self.assessment.estimate_s,
            "estimate_rate": self.assessment.estimate_rate,
            "estimate_display": self.assessment.estimate_display,
        }

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "SlowPlanConsentRequired":
        """Reconstruct `SlowPlanConsentRequired` from a daemon ready record."""
        summary = SlowPlanSummary(
            strategy=str(record.get("strategy") or "unknown"),
            strategy_label=str(record.get("strategy_label") or "Slow execution plan"),
            estimate_s=record.get("estimate_s"),
            estimate_rate=record.get("estimate_rate"),
            estimate_display=record.get("estimate_display") or None,
        )
        return cls(str(record.get("model") or "model"), summary)
