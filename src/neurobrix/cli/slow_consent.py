"""CLI slow-plan consent gate (`--accept-slow`, TTY prompt, and exit code 75).

Implements section 3 of the v1 Slow-Plan Consent Contract for `neurobrix run`,
`neurobrix chat`, and `neurobrix serve`.
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Callable, Optional

from neurobrix import branch_door as _branch_door
from neurobrix.core.slow_consent import (
    EXIT_SLOW_PLAN_CONSENT_REQUIRED,
    SlowPlanConsentRequired,
    build_slow_consent_message,
)

__all__ = [
    "EXIT_SLOW_PLAN_CONSENT_REQUIRED",
    "SlowPlanConsentRequired",
    "add_accept_slow_argument",
    "enforce_cli_slow_consent",
    "gate_run_plan",
]

_log = logging.getLogger(__name__)


def add_accept_slow_argument(parser: Any) -> None:
    """Register `--accept-slow` on a CLI subcommand parser."""
    parser.add_argument(
        "--accept-slow",
        action="store_true",
        default=False,
        dest="accept_slow",
        help="Proceed without prompting when Prism selects a slow execution plan "
             "(CPU offload, full CPU, or estimated duration >= 1 hour).",
    )


def _is_interactive(stdin: Any) -> bool:
    checker = getattr(stdin, "isatty", None)
    return bool(callable(checker) and checker())


def enforce_cli_slow_consent(
    model: str,
    assessment: Any,
    *,
    accept_slow: bool = False,
    stdin: Any = None,
    stderr: Any = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> None:
    """Enforce the CLI slow-plan consent matrix; exits with code 75 if not consented."""
    if not getattr(assessment, "requires_slow_consent", False):
        return
    warning = build_slow_consent_message(
        str(model),
        str(assessment.strategy_label),
        str(assessment.estimate_display),
        for_http=False,
    )
    if accept_slow:
        _log.warning("[SlowPlan] %s", warning)
        return
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    if _is_interactive(in_stream):
        err_stream.write(f"Warning: {warning}\n")
        err_stream.flush()
        reader = input_fn if input_fn is not None else input
        try:
            answer = reader("Continue? [y/N]: ")
        except (EOFError, KeyboardInterrupt):
            sys.exit(EXIT_SLOW_PLAN_CONSENT_REQUIRED)
        if str(answer).strip().lower() in ("y", "yes"):
            return
        sys.exit(EXIT_SLOW_PLAN_CONSENT_REQUIRED)
    err_stream.write(f"Warning: {warning}\nRe-run with --accept-slow to proceed.\n")
    err_stream.flush()
    sys.exit(EXIT_SLOW_PLAN_CONSENT_REQUIRED)


def gate_run_plan(
    args: Any,
    execution_plan: Any,
    hw_profile: Any,
    *,
    tokens: Optional[int] = None,
    steps: Optional[int] = None,
) -> Any:
    """Stamp slow-plan metadata onto `execution_plan` and enforce CLI consent."""
    stamp_plan = _branch_door.names("prism", "slow_plan", "stamp_plan")[0]
    assessment = stamp_plan(execution_plan, hw_profile, tokens=tokens, steps=steps)
    enforce_cli_slow_consent(
        getattr(args, "model", None) or "model",
        assessment,
        accept_slow=bool(getattr(args, "accept_slow", False)),
    )
    return assessment
