"""Sampling-parameter contract - refuse loudly rather than ignore silently.

Zero imports on purpose: this is a contract check, not compute, so both
engines can call it without either subtree pulling on the other.

=== WHAT IT HOLDS ===

`resolve_sampling` - THE resolution of a decode's four sampling parameters (request > container > refusal), read
by every text, vlm and audio_llm decode of both branches, which then draw with their branch's one `CombinedSampler`
(`CombinedSampler(sampler_config(...))` in each branch, no compute shared; the maintainer 2026-11-02 06:40).
Before it, four flow paths sampled on their own and each implemented a different subset (the vlm and audio_llm decodes
had no top-k; the compiled vlm dropped top-p; audio_llm read the container's temperature whatever the request said).

`enforce_sampling_support` - refuse loudly rather than ignore silently, for the decodes that still sample on their own
(encoder_decoder, tts_llm, dual_ar) and for a parameter no sampler implements (min_p):

    site                      temperature  rep_penalty  top_p  top_k  min_p
    CombinedSampler (both)         yes         yes       yes    yes     no
    encoder_decoder                yes         yes        no     no     no
    tts_llm                        yes          -        yes     no    yes

A user who sets a parameter a path drops gets an error when they asked for it, a one-time warning when it was
inherited from the registry; consolidating those last paths is the rest of P-SAMPLING-CONSOLIDATION.

Neutral values never raise: a parameter at its disabled default is not a
request. `top_k=0`, `top_p=1.0`, `repetition_penalty=1.0`, `min_p=0.0`
all mean "not asked for".
"""

from __future__ import annotations
import logging

# Value at which each parameter is a no-op, i.e. not actually requested.
_NEUTRAL = {
    "temperature": None,        # no neutral value; always implemented
    "top_k": 0,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "min_p": 0.0,
}

_CHANTIER = "P-SAMPLING-CONSOLIDATION"


def _requested(name: str, value) -> bool:
    """True when the caller actually asked for this parameter."""
    if value is None:
        return False
    neutral = _NEUTRAL.get(name, None)
    if neutral is None:
        return False
    try:
        return float(value) != float(neutral)
    except (TypeError, ValueError):
        return False


def enforce_sampling_support(site: str, supported, config,
                             explicit=None) -> None:
    """Refuse or report when `config` asks for something `site` ignores.

    Two cases are deliberately NOT treated the same, because conflating
    them would either brick working models or hide real requests:

    - **explicitly requested** (the user passed `--top-k`, or a serving
      request set it): RAISE. Ignoring what the user just asked for is
      the silent-quality-change class this guard exists to end.
    - **inherited from the registry**: WARN once on stderr. A vendor
      `generation_config` routinely carries fields meant for the model's
      TEXT decoder; the voice or codec path is a different decoder, and
      the field was never about it. MiniCPM-o declares `top_k=20` and
      reaches sampling through `triton/flow/audio_llm.py`, which has no
      top-k. Refusing there would replace a field that does not apply
      with a hard failure of a working model.

    Args:
        site: human-readable path name, used in the message.
        supported: iterable of parameter names this path implements.
        config: mapping of parameter name -> configured value.
        explicit: iterable of parameter names the CALLER set explicitly
            (CLI / request overrides). None means "unknown", which is
            treated as non-explicit - the conservative direction.

    Raises:
        RuntimeError when an explicitly requested parameter is ignored.
    """
    sup = set(supported)
    exp = set(explicit or ())
    ignored = [k for k in _NEUTRAL
               if k not in sup and _requested(k, config.get(k))]
    if not ignored:
        return

    hard = sorted(f"{k}={config.get(k)!r}" for k in ignored if k in exp)
    soft = sorted(f"{k}={config.get(k)!r}" for k in ignored if k not in exp)

    if hard:
        raise RuntimeError(
            f"sampling: {site} does not implement {', '.join(hard)} - you "
            f"asked for it explicitly and this path would ignore it, "
            f"silently changing output quality with no error. Sampling is "
            f"implemented in six places and only the engine's "
            f"CombinedSampler covers the full set; consolidating them is "
            f"{_CHANTIER}. Until then this refuses rather than drop your "
            f"setting. Re-run without it, or on a path that implements it."
        )

    if soft:
        key = (site, tuple(soft))
        if key not in _WARNED:
            _WARNED.add(key)
            logging.getLogger(__name__).warning(f"[NeuroBrix] sampling: {site} ignores {', '.join(soft)} "
                         f"inherited from the model registry - that path does not "
                         f"implement it. Not an error (the value was not requested "
                         f"for this path), but the divergence is real and is "
                         f"tracked as {_CHANTIER}.")


_WARNED = set()


# The parameters every LLM-headed decode samples with, through its branch's ONE sampler (core/module/autoregressive/
# samplers.CombinedSampler, triton/samplers.CombinedSampler): text, vlm and audio_llm decodes of both branches.
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "repetition_penalty")
#: Optional sampling keys (contract 2.7.3: absent from container defaults means the creator advises none -> neutral 0.0).
OPTIONAL_SAMPLING_KEYS = ("presence_penalty",)
#: each key's type in contract 2.7.3 (`runtime/defaults.json`), the cast of a request's value
_CASTS = {"temperature": float, "top_k": int, "top_p": float, "repetition_penalty": float,
          "presence_penalty": float, "min_p": float}
#: What the sampler implements - the contract enforce_sampling_support checks every other configured key against.
SAMPLER_IMPLEMENTS = (*SAMPLING_KEYS, *OPTIONAL_SAMPLING_KEYS)


#: What the decode of each flow (topology.json `flow.type`) samples with; a flow that is not here draws no token by them.
FLOW_SAMPLING = {
    "autoregressive_generation": SAMPLER_IMPLEMENTS, "vlm": SAMPLER_IMPLEMENTS, "audio_llm": SAMPLER_IMPLEMENTS,
    "encoder_decoder": ("temperature", "repetition_penalty"),
    "tts_llm": ("temperature", "top_p", "min_p", "repetition_penalty"),
    "dual_ar": ("temperature", "top_p", "repetition_penalty"),
}


_WITHOUT_THINKING_KEYS = ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "repetition_penalty")


def _effective_defaults(resolved, container_defaults, site: str) -> dict:
    """Container defaults for this request: when `global.enable_thinking` is False and the container declares
    `without_thinking` (Amendment 60), its six creator values replace the root keys (request overrides still win)."""
    defaults = container_defaults or {}
    res = resolved or {}
    eth = res.get("global.enable_thinking")
    if eth is None:
        ctk = res.get("global.chat_template_kwargs")
        if isinstance(ctk, dict) and isinstance(ctk.get("enable_thinking"), bool):
            eth = ctk["enable_thinking"]
    if eth is False and defaults.get("without_thinking") is not None:
        from neurobrix.core.config.container_contract import read_fact
        where = f"sampling: {site} runtime/defaults.json"
        wt = read_fact(defaults, "without_thinking", where=where, kind=dict)
        validated = {k: read_fact(wt, k, where=f"{where} without_thinking", kind=_CASTS[k]) for k in _WITHOUT_THINKING_KEYS}
        return {**defaults, **validated}
    return defaults


def resolve_sampling(resolver, container_defaults, site: str) -> dict:
    """The sampling one decode runs with, resolved ONE way for every text, vlm and audio_llm decode of both branches.

    Order, the first that carries a value wins:
      1. the request - `global.<key>`, set by the CLI flag (`--temperature`, `--top-k`, `--top-p`,
         `--repetition-penalty`, `--presence-penalty`) or a serving request;
      2. the container - its `runtime/defaults.json` (or `without_thinking` when `global.enable_thinking` is False,
         Amendment 60; contract 2.7.3).
    A key the request leaves out is read with the contract's reader (`container_contract.read_fact`): absent, null or
    of the wrong type, it is refused by name - never a literal, never a family file (red line 23).
    """
    resolved = getattr(resolver, "resolved", None) or {}
    effective = _effective_defaults(resolved, container_defaults, site)
    out = {key: sampling_value(resolved, effective, key, site) for key in SAMPLING_KEYS}
    for key in OPTIONAL_SAMPLING_KEYS:
        out[key] = optional_sampling_value(resolved, effective, key, site)
    return out


def optional_sampling_value(resolved, container_defaults, key: str, site: str) -> float:
    """An optional sampling key (contract 2.7.3: `presence_penalty`): request > container > neutral 0.0 when absent
    (creator advises none). Validated finite and in [-2.0, 2.0]."""
    import math
    from neurobrix.core.config.container_contract import read_fact
    value = (resolved or {}).get(f"global.{key}")
    if value is None:
        if key in (container_defaults or {}) and (container_defaults or {})[key] is not None:
            value = read_fact(container_defaults, key, where=f"sampling: {site} runtime/defaults.json", kind=_CASTS[key])
        else:
            return float(_NEUTRAL[key])
    val = float(value)
    if not math.isfinite(val) or val < -2.0 or val > 2.0:
        raise ValueError(f"sampling: {key} = {value!r} must be a finite number in [-2.0, 2.0].")
    return val


def sampling_value(resolved, container_defaults, key: str, site: str):
    """One sampling parameter: the request's `global.<key>`, else the container's `runtime/defaults.json` value read
    with the contract's reader (contract 2.7.3; absent, null or of the wrong type: refused by name). The one reading
    `resolve_sampling` and the decodes that sample with another set of keys (the T3 speech decode's min_p) share."""
    from neurobrix.core.config.container_contract import read_fact
    value = (resolved or {}).get(f"global.{key}")
    if value is None:
        value = read_fact(container_defaults or {}, key, where=f"sampling: {site} runtime/defaults.json",
                          kind=_CASTS[key])
    return _CASTS[key](value)


def sampler_config(resolver, container_defaults, site: str) -> dict:
    """What a decode's CombinedSampler is built from, either branch (`CombinedSampler(sampler_config(...))`): the four
    resolved parameters (resolve_sampling), the top token always kept (min_tokens_to_keep 1, the HF convention: a
    top-p cut never empties the candidate set), and the ids its creator never lets it draw (`suppress_tokens`, contract
    2.7.3, stated by the models that have some)."""
    from neurobrix.core.config.container_contract import read_fact
    never = (read_fact(container_defaults, "suppress_tokens", where=f"sampling: {site} runtime/defaults.json", kind=list)
             if "suppress_tokens" in container_defaults else ())
    return dict(resolve_sampling(resolver, container_defaults, site), min_tokens_to_keep=1,
                suppress_tokens=tuple(int(i) for i in never))


class NoRepeatedRun:
    """`no_repeat_ngram_size` (contract 2.7.3), the rule the container writes for its answers: no run of that many tokens is
    written twice, those of the question counted (the places of an image or a sound are tokens of it). A value absent or
    not above zero is refused by name."""

    def __init__(self, container_defaults, question_ids, site: str):
        from neurobrix.core.config.container_contract import read_count
        self._keep = read_count(container_defaults, "no_repeat_ngram_size", f"sampling: {site} runtime/defaults.json") - 1
        self._read, self._ends = 0, {}
        self._last: tuple = ()
        self._follow(question_ids)

    def _follow(self, ids) -> None:
        for token in ids:
            if len(self._last) == self._keep:
                self._ends.setdefault(self._last, []).append(int(token))
            self._last = (*self._last, int(token))[-self._keep:] if self._keep else ()

    def refused(self, generated_ids) -> list:
        """The tokens that would end, after `generated_ids`, a run already there."""
        self._follow(generated_ids[self._read:])
        self._read = len(generated_ids)
        return self._ends.get(self._last, []) if len(self._last) == self._keep else []
