"""When each word of a spoken text is said, from the frames its phonemes last (container contract
`generation.word_timestamps`, method `predicted_durations`): the creator's own count, hexgrad/kokoro
`kokoro/pipeline.py` `join_timestamps`. Pure Python: no tensor passes here."""
from __future__ import annotations

from typing import Any, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_count, read_fact

WHERE = "runtime/defaults.json word_timestamps"
METHOD = "predicted_durations"


class WordClock(NamedTuple):
    """`samples_per_frame` samples of sound a frame; `lead_frames` taken off the opening mark; the letters of the
    `languages` whose words are timed."""
    samples_per_frame: int
    lead_frames: int
    languages: Tuple[str, ...]

    def seconds(self, half_frames: int, sample_rate: int) -> float:
        return half_frames * self.samples_per_frame / (2 * sample_rate)


def clock_of(defaults: Mapping[str, Any]) -> WordClock:
    block = read_fact(defaults, "word_timestamps", where="runtime/defaults.json", kind=dict)
    read_fact(block, "method", where=WHERE, kind=str, allowed=(METHOD,))
    lead, languages = read_fact(block, "lead_frames", where=WHERE, kind=int), read_fact(block, "languages", where=WHERE, kind=list)
    if lead < 0 or not all(isinstance(letter, str) and letter for letter in languages):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE}: 'lead_frames' = {lead!r} is 0 or more and "
                              f"'languages' = {languages!r} a list of letters.")
    return WordClock(read_count(block, "samples_per_frame", WHERE), lead, tuple(languages))


def word_times(words: Sequence[Tuple[int, bool]], frames: Sequence[int], lead: int) -> List[Optional[Tuple[int, int]]]:
    """(start, end) of each word in half frames, None for a word that has none. `words` are (the number of its phonemes,
    whether a space follows), `frames` those of every token of the segment, its opening and closing marks included. A
    space is shared by the two words it stands between."""
    times: List[Optional[Tuple[int, int]]] = [None] * len(words)
    if len(frames) < 3:
        return times
    left = right = 2 * max(0, frames[0] - lead)
    at = 1
    for i, (phonemes, space) in enumerate(words):
        if at >= len(frames) - 1:
            break
        if not phonemes:
            if space:
                left = right + frames[at + 1]
                right = left + frames[at + 1]
                at += 2
            continue
        after = at + phonemes
        if after >= len(frames):
            break
        blank = frames[after] if space else 0
        start, left = left, right + 2 * sum(frames[at:after]) + blank
        times[i], right = (start, left), left + blank
        at = after + bool(space)
    return times
