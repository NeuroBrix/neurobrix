"""What a request that asks for it is told of its speech beside the sound: each segment's text and phonemes, when it is
said and, in the languages whose words are timed, when each word is (`--word-timestamps`, `--phonemes-only`). Pure
Python: no tensor passes here."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from neurobrix.core.components.text_to_phonemes import Segment
from neurobrix.core.components.word_times import WordClock, word_times

#: the name the flow leaves the report under, and the engine's answer carries it by
VARIABLE, ANSWER = "global.spoken", "spoken"


def said(segment: Segment) -> Dict[str, Any]:
    return {"text": segment.text, "phonemes": segment.phonemes}


def timed(segment: Segment, start: float, end: float, frames: Optional[Sequence[int]], clock: WordClock,
          sample_rate: int) -> Dict[str, Any]:
    """The segment with its times in seconds from the start of the whole sound; `frames`, those of each of its tokens,
    None where its words are not timed."""
    out = {**said(segment), "start": round(start, 4), "end": round(end, 4)}
    if frames is None:
        return out
    times = word_times([(len(w.phonemes), w.space) for w in segment.words], frames, clock.lead_frames)
    at = [None if t is None else [round(start + clock.seconds(half, sample_rate), 4) for half in t] for t in times]
    return {**out, "words": [{"text": word.text, "phonemes": word.phonemes, "start": t and t[0], "end": t and t[1]}
                             for word, t in zip(segment.words, at)]}


def report(segments: List[Dict[str, Any]], sample_rate: Optional[int] = None) -> Dict[str, Any]:
    return {**({} if sample_rate is None else {"sample_rate": sample_rate}), "segments": segments}


def phoneme_lines(spoken: Mapping[str, Any]) -> str:
    """The phonemes alone, a segment a line."""
    return "\n".join(segment["phonemes"] for segment in spoken["segments"])


def write_report(spoken: Mapping[str, Any], path: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spoken, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return str(path)
