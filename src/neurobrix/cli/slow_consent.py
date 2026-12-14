"""CLI slow-plan consent gate (`--accept-slow`, TTY prompt, and exit code 75).

Implements section 3 of the v1 Slow-Plan Consent Contract for `neurobrix run`,
`neurobrix chat`, `neurobrix serve`, and the engine switch of `neurobrix plan`.
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Dict, Optional

from neurobrix import branch_door as _branch_door
from neurobrix.cli.device_release import given_back
from neurobrix.process_restart import start_again
from neurobrix.core.slow_consent import (
    EXIT_SLOW_PLAN_CONSENT_REQUIRED,
    ENGINE_NAMES,
    SlowPlanConsentRequired,
    build_slow_consent_message,
    engine_switch_question,
)

__all__ = [
    "EXIT_SLOW_PLAN_CONSENT_REQUIRED",
    "SlowPlanConsentRequired",
    "add_accept_slow_argument",
    "enforce_cli_slow_consent",
    "gate_run_plan",
    "offer_the_cpu_plan",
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
             "(CPU offload or full CPU execution).",
    )


def _is_interactive(stdin: Any) -> bool:
    checker = getattr(stdin, "isatty", None)
    return bool(callable(checker) and checker())


def enforce_cli_slow_consent(
    model: str,
    assessment: Any,
    *,
    accept_slow: bool = False,
    engine: Optional[str] = None,
) -> None:
    """Enforce the CLI slow-plan consent matrix on the process's console (`sys.stdin`, `sys.stderr`, `input`); exits
    with code 75 if not consented. `engine`: the engine the plan runs under when it is not the run's (named)."""
    if not getattr(assessment, "requires_slow_consent", False):
        return
    warning = build_slow_consent_message(
        str(model),
        str(assessment.strategy_label),
        assessment.estimate_display,
        for_http=False,
        engine=engine,
    )
    if accept_slow:
        _log.warning("[SlowPlan] %s", warning)
        return
    err_stream = sys.stderr
    if _is_interactive(sys.stdin):
        err_stream.write(f"Warning: {warning}\n")
        err_stream.flush()
        try:
            answer = input("Continue? [y/N]: ")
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
    # a run's plan is solved for this very request: its figure is the request's cost, with or without a work count
    assessment = stamp_plan(execution_plan, hw_profile, tokens=tokens, steps=steps, request_priced=True)
    enforce_cli_slow_consent(
        getattr(args, "model", None) or "model",
        assessment,
        accept_slow=bool(getattr(args, "accept_slow", False)),
    )
    if assessment.requires_slow_consent:
        args.accept_slow = True       # consented (the flag, or a yes at the prompt): the run's consent from now on
    return assessment


def offer_the_cpu_plan(exc: BaseException, *, forced: bool, accept_slow: bool, model: Optional[str],
                       as_data: bool = False) -> Optional[Dict[str, Any]]:
    """A command's door, for a refusal that carries the CPU plan of another engine (`core/slow_consent.
    engine_switch_question`: the Triton engine has no plan that fits the card, the PyTorch engine has the CPU plan).
    Returns None when `exc` carries none. Else it does not return: the engine FORCED by its flag (`forced`), the
    refusal is said once, without a traceback, and the command exits 1; the engine the command resolved by default, the
    slow-plan consent is asked for that plan, naming its engine and its estimate (`--accept-slow`, a yes at the prompt,
    else exit 75), and given it the command starts again under that engine, said in one line - a fresh process, since
    one process runs one branch (`branch_door.choose`); the Triton branch never imports torch, with this process's
    command arguments. `as_data` (a door that asks nothing: a JSON record, an HTTP answer): without the consent,
    nothing is asked and the offer is returned as data (`_offer_record`) for the caller to report; with it, the
    command starts again as above."""
    question = engine_switch_question(exc, str(model or "model"))
    if question is None:
        return None
    if forced:
        _log.error(f"Error: {question.refusal or exc}")
        sys.exit(1)
    if not accept_slow:
        if as_data:
            return _offer_record(question)
        enforce_cli_slow_consent(question.model, question.assessment, accept_slow=False, engine=question.engine)
    name, flag = ENGINE_NAMES[question.engine]
    sys.stderr.write(f"No plan of the Triton engine fits the memory free on the card: running "
                     f"{question.assessment.strategy_label} under the {name} engine (--{flag}), as consented.\n")
    sys.stderr.flush()
    sys.stdout.flush()
    args = sys.argv[1:]
    # the card given back first (`process_restart.start_again`): by the exec, or, where none replaces the process,
    # by the refused run's objects dropped and its devices given back before the child starts
    start_again([sys.executable, "-m", "neurobrix", *args, f"--{flag}",
                 *([] if "--accept-slow" in args else ["--accept-slow"])], release=given_back(exc))


def _offer_record(question: SlowPlanConsentRequired) -> Dict[str, Any]:
    """The engine switch as data: the engine whose plan runs the model and its flag, that plan's strategy and estimate,
    the consent message a console would show, and the resolved engine's refusal it answers."""
    _name, flag = ENGINE_NAMES[question.engine]
    assessment = question.assessment
    return {"engine": question.engine, "flag": f"--{flag}", "strategy": str(assessment.strategy),
            "strategy_label": str(assessment.strategy_label), "estimate_s": assessment.estimate_s,
            "estimate_display": assessment.estimate_display, "message": str(question), "refusal": question.refusal}
