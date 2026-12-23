"""What a request says of its speech to a model that reads a text by its phonemes, judged before a weight loads, by every
door and by the plan. Pure Python."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional

from neurobrix.core.components.speaking_rate import rate_asked
from neurobrix.core.components.text_to_phonemes import (LANGUAGES, FrontEnd, front_end_of, given_phonemes, language_asked,
                                                        split_pattern_asked, tagger_asked)
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.audio.spoken_voice import is_a_file, voices_named
from neurobrix.core.module.audio.voice_index import VoiceIndex, index_of

log = logging.getLogger(__name__)

#: what such a request may say beside its text, its voice and its language, by the names every door carries it under
OPTIONS = ("speed", "split_pattern", "tagger", "phonemes", "phonemes_only")


def makes_its_sound_in_pieces(topology: Mapping[str, Any], defaults: Mapping[str, Any]) -> bool:
    """Whether a flow gives its sound as it makes it, as its creator does: a segment of the text at a time, a window of the
    audio tokens drawn, or the sound of one token. Every other voice makes its sound at once, after the last token."""
    from neurobrix.core.flow.audio_utils import AUDIO_TOKEN_OUTPUT
    return (reads_by_phonemes(topology) or (topology.get("flow") or {}).get("type") == "next_token_diffusion"
            or defaults.get("audio_output_type") == AUDIO_TOKEN_OUTPUT)


def reads_by_phonemes(topology: Mapping[str, Any]) -> bool:
    return (topology.get("flow") or {}).get("text_front_end") is not None


def language_spoken(asked: Any, voices: VoiceIndex, voice: str, facts: FrontEnd) -> str:
    """The language the text is read in: the request's, else the one `voice`, the first of the request, speaks. A voice
    that learnt a language the model's text brick does not read is refused; one that learnt another than the text's is
    only told."""
    if is_a_file(voice):
        if not asked:
            raise RuntimeError(f"ZERO FALLBACK: the voice {voice!r} is a file, which names no language: pass --language "
                               f"({', '.join(LANGUAGES[known] for known in facts.languages)}).")
        return language_asked(asked, facts)
    own = voices.entry(voice)
    if own.lang_code not in facts.languages:
        raise RuntimeError(f"ZERO FALLBACK: voice {voice!r} speaks {own.language}, a language this model reads no text "
                           f"in; it reads {', '.join(LANGUAGES[known] for known in facts.languages)}.")
    language = language_asked(asked or own.lang_code, facts)
    if own.lang_code != language:
        log.warning(f"the text is read in {LANGUAGES[language]} and voice {voice} speaks {LANGUAGES[own.lang_code]}: "
                    f"--language {LANGUAGES[own.lang_code]} reads it in the voice's language")
    return language


def refused_value(topology: Mapping[str, Any], cache_path: Any, given: Mapping[str, Any]) -> Optional[tuple]:
    """(the option, why) of the first value of `given` this model cannot follow, None when it follows them all."""
    if not reads_by_phonemes(topology):
        return None
    facts, voices = front_end_of(topology, cache_path), index_of(cache_path)

    def voice() -> None:
        for name in voices_named(str(given["speaker"])):
            if voices is not None and not is_a_file(name):
                voices.entry(name)

    checks: Dict[str, Callable[[], Any]] = {
        "speed": lambda: rate_asked(given["speed"]), "split_pattern": lambda: split_pattern_asked(given["split_pattern"]),
        "tagger": lambda: tagger_asked(given["tagger"], facts), "language": lambda: language_asked(given["language"], facts),
        "speaker": voice, "phonemes": lambda: given_phonemes(str(given.get("prompt") or ""), facts)}
    for option, check in checks.items():
        if (value := given.get(option)) is None or value is False or value == "":
            continue
        try:
            check()
        except ContractRefusal:
            raise
        except RuntimeError as why:
            return option, str(why)
    first = voices_named(str(given["speaker"]))[0] if given.get("speaker") else None
    if first and is_a_file(first) and not given.get("language") and not given.get("phonemes"):
        return "language", f"the voice {first!r} is a file, which names no language: pass --language."
    return None
