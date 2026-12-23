"""The sentence an image or video model reads, written around the request's own by the container's `prompt_template`
and optional `motion_score` (contract 2.7.4). One brick for both engines: pure Python, no tensor."""
from __future__ import annotations

import re
from typing import Any, Mapping

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

_WHERE = "runtime/defaults.json"
#: the marks a template may hold, exactly one of them, once: the prompt as given, or with its frame rate said after it
_AS_GIVEN, _WITH_FPS = "{}", "{sentence_with_fps}"
_MOTION_KEYS = frozenset({"default", "strips", "positive", "zero", "negative", "dynamic", "source"})
_ZERO_KEYS = frozenset({"high", "low", "source"})


def _sentence_with_fps(prompt: str, fps: int) -> str:
    """hpcaitech/Open-Sora 7ad6a96a `opensora/utils/inference.py:166-196`, line for line."""
    sentence = prompt.strip()
    if not sentence.endswith("."):
        sentence += "."
    return sentence if re.search(r"\d+ FPS\.$", sentence) else sentence + f" {fps} FPS."


def _join_motion_text(base: str, suffix: str) -> str:
    return suffix.replace("{prompt}", base) if "{prompt}" in suffix else (base + suffix)


def _apply_motion_score(text: str, defaults: Mapping[str, Any], resolved: Mapping[str, Any]) -> str:
    """Apply `generation.motion_score` (Amendment 54 section 4, excluding `dynamic`) after `prompt_template`."""
    ms = defaults.get("motion_score")
    raw = resolved.get("global.motion_score")
    if ms is None:
        if raw is not None:
            raise ContractRefusal("ZERO FALLBACK: container declares no `motion_score` for --motion-score.")
        return text
    w = f"{_WHERE} motion_score"
    if not isinstance(ms, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {w} must be an object, got {type(ms).__name__}.")
    extra = set(ms) - _MOTION_KEYS
    if extra:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): unknown key(s) {sorted(extra)} in {w}.")
    default_score = read_fact(ms, "default", where=w, kind=int)
    strips = read_fact(ms, "strips", where=w, kind=bool)
    positive = read_fact(ms, "positive", where=w, kind=str)
    zero = read_fact(ms, "zero", where=w, kind=dict, nullable=True)
    if zero is not None:
        extra_z = set(zero) - _ZERO_KEYS
        if extra_z:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): unknown key(s) {sorted(extra_z)} in {w}.zero.")
        read_fact(zero, "high", where=f"{w}.zero", kind=str)
        read_fact(zero, "low", where=f"{w}.zero", kind=str)
    negative = read_fact(ms, "negative", where=w, kind=str, nullable=True)
    read_fact(ms, "dynamic", where=w, kind=str, nullable=True)

    base = text.strip() if strips else text
    given = default_score if raw is None else raw
    if isinstance(given, str):
        tok = given.strip().lower()
        if tok == "dynamic":
            raise ValueError("ZERO FALLBACK: --motion-score dynamic is not supported by this engine.")
        if tok in ("high", "low"):
            if zero is None:
                raise ContractRefusal(f"ZERO FALLBACK: {w}.zero is null; --motion-score {tok!r} is not supported.")
            return _join_motion_text(base, zero[tok])
        try:
            score = int(tok)
        except ValueError as exc:
            raise ValueError(f"--motion-score must be an integer or 'high'/'low', got {given!r}") from exc
    elif isinstance(given, int) and not isinstance(given, bool):
        score = int(given)
    else:
        raise ValueError(f"--motion-score must be an integer or 'high'/'low', got {given!r}")

    if score > 0:
        return _join_motion_text(base, positive.format(score=score))
    if score == 0:
        if zero is None:
            raise ContractRefusal(f"ZERO FALLBACK: {w}.zero is null; --motion-score 0 is not supported.")
        return _join_motion_text(base, zero["low"])
    if negative is None:
        raise ContractRefusal(f"ZERO FALLBACK: {w}.negative is null; negative --motion-score {score} is not supported.")
    return _join_motion_text(base, negative)


def written_prompt(prompt: str, defaults: Mapping[str, Any], resolved: Mapping[str, Any]) -> str:
    """`prompt` in the request's own template, else the container's (null: the prompt alone), followed by
    `motion_score` when declared. The negative prompt never comes here: its creator encodes it bare."""
    template = resolved.get("global.prompt_template")
    if template is None:
        template = read_fact(defaults, "prompt_template", where=_WHERE, kind=str, nullable=True)
    if template is None:
        text = prompt
    else:
        marks = re.findall(r"\{[^{}]*\}", template)
        if marks not in ([_AS_GIVEN], [_WITH_FPS]):
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): 'prompt_template' = {template!r} must hold the prompt once, "
                                  f"as {_AS_GIVEN} or {_WITH_FPS}; it holds {marks}.")
        if marks == [_AS_GIVEN]:
            text = template.replace(_AS_GIVEN, prompt)
        else:
            fps = resolved.get("global.fps")
            fps = int(fps) if fps is not None else read_fact(defaults, "fps", where=_WHERE, kind=int)
            text = template.replace(_WITH_FPS, _sentence_with_fps(prompt, fps))
    return _apply_motion_score(text, defaults, resolved)
