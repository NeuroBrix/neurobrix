"""CLI slow-plan consent gate (`--accept-slow`, TTY prompt, and exit code 75).

Implements section 3 of the v1 Slow-Plan Consent Contract for `neurobrix run`,
`neurobrix chat`, and `neurobrix serve`.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import Any, List, Optional

from neurobrix import branch_door as _branch_door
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
    "start_again",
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
    assessment = stamp_plan(execution_plan, hw_profile, tokens=tokens, steps=steps)
    enforce_cli_slow_consent(
        getattr(args, "model", None) or "model",
        assessment,
        accept_slow=bool(getattr(args, "accept_slow", False)),
    )
    if assessment.requires_slow_consent:
        args.accept_slow = True       # consented (the flag, or a yes at the prompt): the run's consent from now on
    return assessment


def offer_the_cpu_plan(exc: BaseException, *, forced: bool, accept_slow: bool, model: Optional[str],
                       argv: Optional[List[str]] = None) -> None:
    """A command's door, for a refusal that carries the CPU plan of another engine (`core/slow_consent.
    engine_switch_question`: the Triton engine has no plan that fits the card, the PyTorch engine has the CPU plan).
    Returns when `exc` carries none. Else it does not return: the engine FORCED by its flag (`forced`), the refusal is
    said once, without a traceback, and the command exits 1; the engine the command resolved by default, the slow-plan
    consent is asked for that plan, naming its engine and its estimate (`--accept-slow`, a yes at the prompt, else exit
    75), and given it the command starts again under that engine, said in one line — a fresh process, since one
    process runs one branch (`branch_door.choose`); the Triton branch never imports torch. `argv`: the command's
    arguments (default: this process's)."""
    question = engine_switch_question(exc, str(model or "model"))
    if question is None:
        return
    if forced:
        _log.error(f"Error: {question.refusal or exc}")
        sys.exit(1)
    if not accept_slow:
        enforce_cli_slow_consent(question.model, question.assessment, accept_slow=False, engine=question.engine)
    name, flag = ENGINE_NAMES[question.engine]
    sys.stderr.write(f"No plan of the Triton engine fits the memory free on the card: running "
                     f"{question.assessment.strategy_label} under the {name} engine (--{flag}), as consented.\n")
    sys.stderr.flush()
    sys.stdout.flush()
    args = list(sys.argv[1:] if argv is None else argv)
    start_again([sys.executable, "-m", "neurobrix", *args, f"--{flag}",
                 *([] if "--accept-slow" in args else ["--accept-slow"])])


def start_again(cmd: List[str]) -> None:
    """The command started again as `cmd` (its interpreter first) in place of this process, which does not return. The
    card is given back first: the refused engine opened the device (its context, hundreds of MB on a card that had
    little free), and the device driver library opens some of its device files without close-on-exec, so they
    outlived the exec and the context's memory stayed held — the new engine then found no room for its own context.
    Every descriptor but the standard three is made close-on-exec before the exec, so the exec closes all of them, as
    the process's exit would: the driver releases the context when its last handle closes. Windows has no exec that
    replaces the process: the child's status is this one's, and this process, its device context included, lives
    until the child ends."""
    if sys.platform == "win32":
        sys.exit(subprocess.run(cmd).returncode)
    _closed_on_exec()
    os.execv(cmd[0], cmd)


def _closed_on_exec() -> None:
    """Every descriptor of this process above the standard three made close-on-exec (one the listing itself held, gone
    by now, is skipped)."""
    for fd in _open_descriptors():
        if fd > 2:
            try:
                os.set_inheritable(fd, False)
            except OSError:
                pass


def _open_descriptors() -> List[int]:
    """The descriptors this process holds: the kernel's listing (Linux `/proc/self/fd`, macOS and the BSDs `/dev/fd`),
    else every number below the process's limit."""
    for where in ("/proc/self/fd", "/dev/fd"):
        try:
            return [int(name) for name in os.listdir(where)]
        except (OSError, ValueError):
            continue
    import resource
    return list(range(min(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 1 << 16)))
