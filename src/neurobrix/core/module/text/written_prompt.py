"""The sentence an image or video model reads, written around the request's own by the container's `prompt_template`
(contract 2.7.4). One brick for both engines: pure Python, no tensor."""
from __future__ import annotations

import re
from typing import Any, Mapping

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

_WHERE = "runtime/defaults.json"
#: the marks a template may hold, exactly one of them, once: the prompt as given, or with its frame rate said after it
_AS_GIVEN, _WITH_FPS = "{}", "{sentence_with_fps}"


def _sentence_with_fps(prompt: str, fps: int) -> str:
    """hpcaitech/Open-Sora 7ad6a96a `opensora/utils/inference.py:166-196`, line for line."""
    sentence = prompt.strip()
    if not sentence.endswith("."):
        sentence += "."
    return sentence if re.search(r"\d+ FPS\.$", sentence) else sentence + f" {fps} FPS."


def written_prompt(prompt: str, defaults: Mapping[str, Any], resolved: Mapping[str, Any]) -> str:
    """`prompt` in the request's own template, else the container's (null: the prompt alone). The negative prompt never
    comes here: its creator encodes it bare. A template with no mark, two, or another one is refused by name."""
    template = resolved.get("global.prompt_template")
    if template is None:
        template = read_fact(defaults, "prompt_template", where=_WHERE, kind=str, nullable=True)
    if template is None:
        return prompt
    marks = re.findall(r"\{[^{}]*\}", template)
    if marks not in ([_AS_GIVEN], [_WITH_FPS]):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): 'prompt_template' = {template!r} must hold the prompt once, "
                              f"as {_AS_GIVEN} or {_WITH_FPS}; it holds {marks}.")
    if marks == [_AS_GIVEN]:
        return template.replace(_AS_GIVEN, prompt)
    fps = resolved.get("global.fps")
    fps = int(fps) if fps is not None else read_fact(defaults, "fps", where=_WHERE, kind=int)
    return template.replace(_WITH_FPS, _sentence_with_fps(prompt, fps))
