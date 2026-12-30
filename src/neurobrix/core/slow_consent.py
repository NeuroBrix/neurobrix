"""Shared slow-plan consent contract constants, payload builder, and exception.

Torch-free and door-agnostic: imported by both `neurobrix.cli` and `neurobrix.serving`
to enforce the v1 Slow-Plan Consent Contract without duplicating wire formats.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

EXIT_SLOW_PLAN_CONSENT_REQUIRED: int = 75
SLOW_CONSENT_ERROR_CODE: str = "slow_plan_consent_required"
SLOW_CONSENT_HEADER: str = "X-NeuroBrix-Accept-Slow"
# the label of a response a slow plan served (the HTTP door's 200, JSON or stream alike): its strategy as the consent names it
SLOW_PLAN_HEADER: str = "X-NeuroBrix-Slow-Plan"
SLOW_CONSENT_WARNING: str = "This may take a very long time."

_TRUTHY_HEADER_VALUES = frozenset({"1", "true", "yes"})

#: an engine's name as a user reads it, and the flag that runs it (the CPU plan of a run the Triton engine has no card
#: plan for is the PyTorch engine's: `CpuPlanUnderPyTorch`)
ENGINE_NAMES: Dict[str, Tuple[str, str]] = {"pytorch": ("PyTorch", "compiled"), "triton": ("Triton", "triton")}


@dataclass(frozen=True)
class SlowPlanSummary:
    """Wire-safe summary of a slow-plan assessment propagated across daemon launch."""

    strategy: str
    strategy_label: str
    estimate_s: Optional[float]
    estimate_rate: Optional[Dict[str, Any]]
    estimate_display: Optional[str]     # None: no estimate (null on the wire)
    requires_slow_consent: bool = True


# one request's consent to a slow plan, on the thread that runs that request (the serving daemon's worker): bound around
# its work only (`request_consent`), so it never reaches the request after it; read with the daemon's own grant by the
# serving engine's re-plan (`InferenceEngine._slow_consented`)
_request = threading.local()


@contextmanager
def request_consent(given: bool) -> Iterator[None]:
    """Bind this request's consent to a slow plan on the current thread for the duration of its work, then restore."""
    before = getattr(_request, "given", False)
    _request.given = bool(given)
    try:
        yield
    finally:
        _request.given = before


def request_consented() -> bool:
    """Whether the request running on this thread consented to a slow plan (`request_consent`)."""
    return bool(getattr(_request, "given", False))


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
    engine: Optional[str] = None,
) -> str:
    """Build the human-readable slow-plan warning sentence; `engine`: the engine the plan runs under when it is not the
    one the run resolved to (`CpuPlanUnderPyTorch`), named. A plan with an estimate says the estimate only; a plan
    without one says "no estimate" and that it may take a very long time (`SLOW_CONSENT_WARNING`) - beside a figure
    of seconds that sentence misled."""
    estimate = f"estimated: {estimate_display}" if estimate_display else "no estimate"
    caveat = "" if estimate_display else f" {SLOW_CONSENT_WARNING}"
    if engine:
        name, flag = ENGINE_NAMES[engine]
        base = (f"Loading {model} requires {strategy_label} under the {name} engine (--{flag}) ({estimate}): no plan "
                f"of the Triton engine fits the memory free on the card.{caveat}")
    else:
        base = f"Loading {model} requires {strategy_label} ({estimate}).{caveat}"
    if for_http:
        return f"{base} Resend with {SLOW_CONSENT_HEADER}: 1 to proceed."
    return base


def build_slow_consent_payload(model: str, assessment: Any, engine: Optional[str] = None) -> Dict[str, Any]:
    """Build the flat JSON response body required for HTTP 409 Conflict."""
    label = str(assessment.strategy_label)
    display = assessment.estimate_display
    out = {
        "error": SLOW_CONSENT_ERROR_CODE,
        "model": str(model),
        "strategy": str(assessment.strategy),
        "strategy_label": label,
        "estimate_s": assessment.estimate_s,
        "estimate_display": display,
        "estimate_rate": assessment.estimate_rate,
        "message": build_slow_consent_message(str(model), label, display, for_http=True, engine=engine),
    }
    if engine:
        out["engine"] = engine          # the plan is another engine's: the answer names it (absent: this engine's)
    return out


class SlowPlanConsentRequired(RuntimeError):
    """Raised when a slow execution plan requires explicit user consent before running. `engine`: the engine that plan
    runs under when it is not the one the run resolved to (None: the run's own), and `refusal` the resolved engine's
    named refusal it answers (`CpuPlanUnderPyTorch`)."""

    def __init__(self, model: str, assessment: Any, engine: Optional[str] = None,
                 refusal: Optional[str] = None) -> None:
        self.model = str(model)
        self.assessment = assessment
        self.engine = engine or None
        self.refusal = refusal
        super().__init__(
            build_slow_consent_message(
                self.model,
                str(assessment.strategy_label),
                assessment.estimate_display,
                for_http=False,
                engine=self.engine,
            )
        )

    def payload(self) -> Dict[str, Any]:
        return build_slow_consent_payload(self.model, self.assessment, engine=self.engine)

    def to_record(self) -> Dict[str, Any]:
        """Serialize consent metadata for the daemon ready pipe/file."""
        rec = {
            "model": self.model,
            "strategy": str(self.assessment.strategy),
            "strategy_label": str(self.assessment.strategy_label),
            "estimate_s": self.assessment.estimate_s,
            "estimate_rate": self.assessment.estimate_rate,
            "estimate_display": self.assessment.estimate_display,
        }
        if self.engine:
            rec.update(engine=self.engine, refusal=self.refusal)
        return rec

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
        return cls(str(record.get("model") or "model"), summary, engine=record.get("engine"),
                   refusal=record.get("refusal"))


def busy_words(held_mb: float) -> Tuple[str, str]:
    """(who holds the memory, what the user can do about it) of a re-plan on the memory free now, `held_mb` being what
    other applications hold. Nothing held, to the MB said: no application is blamed and none is to be closed."""
    if round(held_mb) <= 0:
        return "no other application holds memory there", ""
    return (f"machine busy: {held_mb:.0f} MB taken by other applications",
            "; close an application to get the fast plan back")


class CpuPlanUnderPyTorch(RuntimeError):
    """The Triton engine's named refusal of a plan where none of its plans fits the memory free on the card (each
    computes there, its host rungs included), while the CPU plan exists under the PyTorch engine. Its text is the
    refusal. Raised by Prism; answered at the command's door, never inside a branch: a run that forced `--triton` is
    refused with it, a run on the default engine is asked the slow-plan consent for the PyTorch engine's CPU plan
    (`question`) and, given it, starts again under that engine (`cli/slow_consent.offer_the_cpu_plan`)."""

    engine = "pytorch"

    def __init__(self, refusal: str, *, strategy: str, strategy_label: str,
                 estimate_s: Optional[float] = None, estimate_display: Optional[str] = None) -> None:
        super().__init__(refusal)
        self.strategy, self.strategy_label = strategy, strategy_label
        self.estimate_s, self.estimate_display = estimate_s, estimate_display

    def question(self, model: str, refusal: Optional[str] = None) -> SlowPlanConsentRequired:
        """The slow-plan consent of the CPU plan under the PyTorch engine, naming the engine and the estimate;
        `refusal`: the refusal as the run said it (an outer message carrying this one), else this one's text."""
        summary = SlowPlanSummary(strategy=self.strategy, strategy_label=self.strategy_label,
                                  estimate_s=self.estimate_s, estimate_rate=None,
                                  estimate_display=self.estimate_display)
        return SlowPlanConsentRequired(model, summary, engine=self.engine, refusal=refusal or str(self))


def engine_switch_question(exc: Optional[BaseException], model: str) -> Optional[SlowPlanConsentRequired]:
    """The consent question for another engine's plan that `exc` carries anywhere in its chain: a daemon's
    (`SlowPlanConsentRequired` naming an engine, from its ready record) or Prism's own refusal (`CpuPlanUnderPyTorch`,
    its refusal said as `exc` says it); None when it carries none."""
    from neurobrix.core.runtime.replan import first_in_chain
    found = first_in_chain(exc, lambda e: isinstance(e, CpuPlanUnderPyTorch) or (
        isinstance(e, SlowPlanConsentRequired) and bool(e.engine)))
    if isinstance(found, CpuPlanUnderPyTorch):
        return found.question(model, refusal=str(exc))
    return found
