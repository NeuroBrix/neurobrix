"""Runtime values come from the request or the container, never a family file (red line 23).

A literal standing in for a runtime dimension or parameter is a silent wrong
answer waiting to happen. It looks like a default and behaves like a claim: the
engine proceeds as if someone had asked for 1024x1024, a batch of 2 or 512
tokens, and every downstream estimate inherits that invention.

Measured 2026-09-17: `cli/commands/run.py` planned the SAME 278 MB for a 448x448
request and a 160x112 one, because height and width fell through to a literal
1024. The per-cell memory gate was fed that number and could refuse nothing; the
cell went on to hold 8408 MB live and take the machine to 127 MB.

So there is exactly one way to obtain such a value, and it refuses by name when
nothing provides it.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence

log = logging.getLogger(__name__)


class MissingRuntimeValue(RuntimeError):
    """A runtime value nobody declared. Carries what was missing and where it
    was looked for, so the fix is a declaration, never a guess."""


#: the batch a request that states none is planned and resolved with (contract 2.8, an engine setting: one item)
ENGINE_BATCH_SIZE = 1

_SENTINEL = object()


def resolve(name: str,
            request: Any = None,
            container: Optional[Mapping[str, Any]] = None,
            *,
            extra: Sequence[tuple] = (),
            default: Any = _SENTINEL,
            why: str = "") -> Any:
    """The request, then `extra`, then the container, then refusal.

    `default` exists only for values that are genuinely OPTIONAL - a dimension
    that does not apply to a model (num_frames on an image model). Passing a
    default for a value the model needs is the very thing this module exists to
    stop, so a default of None means "absent is a legitimate answer", and any
    other default must be justified at the call site.

    `extra` is an ordered sequence of (source_name, value) pairs consulted
    between the request and the container - the place for a value read from the
    request's own payload, such as an input image's dimensions.
    """
    if request is not None:
        v = getattr(request, name, None)
        if v is not None:
            return v
    for src_name, v in extra:
        if v is not None:
            return v
    if container is not None:
        v = container.get(name)
        if v is not None:
            return v
    if default is not _SENTINEL:
        return default
    looked = ", ".join(
        [f"request.{name}"]
        + [s for s, _ in extra]
        + [f"container runtime/defaults.json[{name!r}]"])
    raise MissingRuntimeValue(
        f"{name!r} is required to run this model and nothing declares it. "
        f"Looked in: {looked}."
        + (f" {why}" if why else "")
        + " Declare it in the container's runtime/defaults.json, or pass it "
          "with the request - the engine will not invent a value for it.")


def set_value(given: Mapping[str, Any], name: str) -> Optional[str]:
    """What the command line's `--set name=value` gives `name`, the last one said; None when none does."""
    said = [item.split("=", 1)[1].strip() for item in given.get("set") or () if item.split("=", 1)[0].strip() == name]
    return said[-1] if said else None


def max_tokens_of(request, defaults, open_bound=None):
    """A generation's bound: the request's `global.max_tokens` FIRST, the container's `max_tokens` only when the
    request carries none, else refused by name (`require_max_tokens`). The one order of every flow of both branches.

    `open_bound` is the flow's own window bound (`window_bound`), a zero-argument callable consulted only when the
    container declares `max_tokens: null` (contract 2.7.3, amendment 7: the creator fixes no number and decodes to
    the window). A flow that passes none refuses a null by name.

    The container is asked lazily: `request.get("global.max_tokens", require_max_tokens(defaults))` evaluated the
    default before the lookup, so a container without max_tokens was refused even when the request carried the
    bound - the Triton serve of such a container was refused at its warm-up, which passes `global.max_tokens` 1.
    """
    asked = (request or {}).get("global.max_tokens")
    return asked if asked is not None else require_max_tokens(defaults, open_bound)


def require_max_tokens(defaults, open_bound=None):
    """`max_tokens` from the container - never a literal (a request's own bound is read first: `max_tokens_of`).

    `defaults.get("max_tokens", 512)` stood at five sites and `..., 2048)` at
    four others: two literals disagreeing with each other inside one engine. A
    decode bound nobody declared is not a default, it is a claim - it silently
    truncates a long generation, or reserves a cache nobody asked for.

    Every container on this rack that generates declares it (Kokoro 4096,
    whisper 448, TinyLlama through its lm_config), so the value exists; it was
    simply not read as required.
    """
    if "max_tokens" in (defaults or {}) and defaults["max_tokens"] is None:
        if open_bound is None:
            raise MissingRuntimeValue(
                "ZERO FALLBACK (red line 23): runtime/defaults.json 'max_tokens' is null (the creator decodes to the "
                "window) and this flow declares no window bound for it; pass --max-tokens with the request. The "
                "engine does not write a number in its place.")
        return open_bound()
    return resolve("max_tokens", container=(defaults or {}),
                   why="It bounds this generation.")


def state_the_open_bound(ctx, prompt_length):
    """The bound of a text decode nobody fixes, neither the request nor the creator (`max_tokens: null`), stated as the
    request's once its prompt is read: what sizes the cache and what ends the decode read the same number."""
    resolved, defaults = ctx.variable_resolver.resolved, ctx.pkg.defaults
    if resolved.get("global.score_mode"):                      # a text scored is never answered
        return
    if resolved.get("global.max_tokens") is None and "max_tokens" in defaults and defaults["max_tokens"] is None:
        resolved["global.max_tokens"] = window_bound(defaults, prompt_length, plan=ctx.plan, active_window=resolved.get("global.active_window"))


def window_bound(defaults, prompt_length, times=None, plan=None, *, active_window=None):
    """The bound of a generation whose creator fixes no number (`max_tokens: null`, contract 2.7.3, amendment 7):
    the tokens the LM window `lm_config.max_position_embeddings` leaves after a prompt of `prompt_length` tokens,
    tightened to `times * prompt_length` when the creator also bounds it by the prompt (`max_length_times`,
    VibeVoice `modeling_vibevoice_inference.py:368,371,420`), and to what the cache of the request's `plan` holds: a
    window of 262144 tokens is more than a card keeps. Refused by name when the window is not declared or leaves nothing
    to generate."""
    from neurobrix.core.config.container_contract import read_fact
    where = "runtime/defaults.json lm_config"
    lm_config = read_fact(defaults or {}, "lm_config", where="runtime/defaults.json", kind=dict)
    window = int(active_window) if active_window is not None else read_fact(lm_config, "max_position_embeddings", where=where, kind=int)
    n = int(prompt_length)
    bound = window - n
    if times is not None:
        bound = min(bound, int(times) * n)
    if bound <= 0:
        raise MissingRuntimeValue(
            f"ZERO FALLBACK (red line 23): a prompt of {n} tokens leaves no room in the declared window "
            f"lm_config.max_position_embeddings = {window}" + (f" (max_length_times {times})" if times is not None
                                                              else "") + "; nothing can be generated.")
    held = getattr(getattr(plan, "kv_cache_plan", None), "max_cache_len", None)
    if held is None:
        return bound
    if held <= n:
        raise RuntimeError(f"ZERO FALLBACK: a prompt of {n} tokens fills the {held} positions the plan's cache holds; "
                           f"nothing can be generated.")
    if held - n >= bound:
        return bound
    log.info(f"no --max-tokens: the answer stops after {held - n} tokens at most, what the cache of this plan holds after the "
             f"prompt; pass --max-tokens for a longer one")
    return held - n
