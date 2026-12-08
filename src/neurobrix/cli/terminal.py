"""CLI logging configuration for `neurobrix` (stdlib `logging`/`os`/`sys`, zero `nbxtensor`).

Configures one stderr stream handler on the root logger (at WARNING for third-party noise) and
sets owned logger roots to DEBUG (`-v`/`-vv` or `NBX_LOG=debug`), INFO (default), WARNING
(`--json` or `NBX_LOG=warning`), or ERROR (`NBX_LOG=error`).
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Mapping, Optional, Sequence, Tuple

ENV = "NBX_LOG"
LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING, "error": logging.ERROR}

_HANDLER: Optional[logging.Handler] = None
_TRACEBACKS = [False]


class LogLevelRefused(ValueError):
    """Raised when `NBX_LOG` names an unknown logging level."""


def _read_env_level(environ: Optional[Mapping[str, str]] = None) -> Optional[int]:
    source = os.environ if environ is None else environ
    raw = source.get(ENV)
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized == "":
        return None
    level = LEVELS.get(normalized)
    if level is None:
        valid = ", ".join(LEVELS)
        raise LogLevelRefused(f"{ENV}={raw!r} is not a level: use one of {valid}")
    return level


def verbosity(argv: Sequence[str]) -> int:
    """Count `-v` / `--verbose` flags in `argv` before `--`."""
    count = 0
    for arg in argv:
        if arg == "--":
            return count
        if arg == "--verbose":
            count += 1
        elif arg.startswith("-") and len(arg) > 1 and all(ch == "v" for ch in arg[1:]):
            count += len(arg) - 1
    return count


def resolve(verbose: int = 0, environ: Optional[Mapping[str, str]] = None, quiet_default: bool = False) -> Tuple[int, bool]:
    """Return `(level, show_tracebacks)` from CLI `-v` count, `NBX_LOG`, or command default."""
    if verbose > 0:
        return (logging.DEBUG, verbose >= 2)
    env_lvl = _read_env_level(environ)
    if env_lvl is not None:
        return (env_lvl, env_lvl <= logging.DEBUG)
    default_lvl = logging.WARNING if quiet_default else logging.INFO
    return (default_lvl, False)


def set_level(level: int, roots: Sequence[str], tracebacks: Optional[bool] = None) -> None:
    """Set `level` on each logger in `roots` and optionally update the traceback flag."""
    if tracebacks is not None:
        _TRACEBACKS[0] = bool(tracebacks)
    for root_name in roots:
        logging.getLogger(root_name).setLevel(level)


def configure(level: int, tracebacks: bool = False, roots: Sequence[str] = ("neurobrix",), stream=None):
    """Attach or rebind the single stderr handler and configure `roots` at `level`."""
    global _HANDLER
    target_stream = sys.stderr if stream is None else stream
    root_logger = logging.getLogger()
    if _HANDLER is not None:
        _HANDLER.setStream(target_stream)
    else:
        handler = logging.StreamHandler(target_stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        root_logger.addHandler(handler)
        _HANDLER = handler
    root_logger.setLevel(logging.WARNING)
    set_level(level, roots, tracebacks=tracebacks)
    return _HANDLER


def tracebacks() -> bool:
    """Return True when `-vv` or `NBX_LOG=debug` enables error tracebacks."""
    return _TRACEBACKS[0]
