"""Speech-to-text output formatters (txt, srt, vtt, tsv, json, verbose_json) - pure Python, zero tensor.

Matches openai/whisper@86098128 (`whisper/utils.py`: `format_timestamp`, `WriteTXT`, `WriteVTT`, `WriteSRT`,
`WriteTSV`, `WriteJSON`) and OpenAI `/v1/audio/transcriptions` `verbose_json`."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

SUPPORTED_CLI_FORMATS = ("txt", "srt", "vtt", "tsv", "json")
SUPPORTED_HTTP_FORMATS = ("json", "text", "verbose_json", "srt", "vtt", "tsv")


def format_timestamp(seconds: float, *, always_include_hours: bool = False, decimal_marker: str = ".") -> str:
    """Format a non-negative timestamp in seconds as `[HH:]MM:SS<marker>mmm` (whisper/utils.py L50-68)."""
    if seconds < 0:
        raise ValueError(f"non-negative timestamp expected, got {seconds}")
    milliseconds = round(float(seconds) * 1000.0)
    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000
    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000
    secs = milliseconds // 1_000
    milliseconds -= secs * 1_000
    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return f"{hours_marker}{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}"


def _iterate_subtitles(
    segments: Sequence[Mapping[str, Any]],
    *,
    always_include_hours: bool,
    decimal_marker: str,
    highlight_words: bool = False,
) -> Iterator[Tuple[str, str, str]]:
    """Yield `(start_str, end_str, text)` subtitle entries matching `whisper/utils.py` `SubtitlesWriter.iterate_result`."""
    def fmt(ts: float) -> str:
        return format_timestamp(ts, always_include_hours=always_include_hours, decimal_marker=decimal_marker)

    if segments and "words" in segments[0] and highlight_words:
        for segment in segments:
            words = segment.get("words") or []
            if not words:
                continue
            subtitle_start = fmt(words[0]["start"])
            subtitle_end = fmt(words[-1]["end"])
            all_words = [w["word"] for w in words]
            subtitle_text = "".join(all_words).strip()
            last = subtitle_start
            for i, this_word in enumerate(words):
                start = fmt(this_word["start"])
                end = fmt(this_word["end"])
                if last != start:
                    yield last, start, subtitle_text
                highlighted = "".join(
                    re.sub(r"^(\s*)(.*)$", r"\1<u>\2</u>", word) if j == i else word
                    for j, word in enumerate(all_words)
                ).strip()
                yield start, end, highlighted
                last = end
            if last != subtitle_end:
                yield last, subtitle_end, subtitle_text
        return

    for segment in segments:
        start_s = fmt(segment["start"])
        end_s = fmt(segment["end"])
        text = str(segment.get("text", "")).strip().replace("-->", "->")
        yield start_s, end_s, text


def format_txt(result: Mapping[str, Any]) -> str:
    """One line per segment (whisper/utils.py `WriteTXT`), or plain text when segments are absent."""
    segments = result.get("segments")
    if segments:
        return "\n".join(str(seg.get("text", "")).strip() for seg in segments) + "\n"
    return str(result.get("text", ""))


def format_vtt(result: Mapping[str, Any], *, highlight_words: bool = False) -> str:
    """WebVTT subtitles (whisper/utils.py `WriteVTT`)."""
    out = ["WEBVTT\n\n"]
    for start, end, text in _iterate_subtitles(
        result.get("segments") or (),
        always_include_hours=False,
        decimal_marker=".",
        highlight_words=highlight_words,
    ):
        out.append(f"{start} --> {end}\n{text}\n\n")
    return "".join(out)


def format_srt(result: Mapping[str, Any], *, highlight_words: bool = False) -> str:
    """SubRip SRT subtitles (whisper/utils.py `WriteSRT`)."""
    out: List[str] = []
    for idx, (start, end, text) in enumerate(
        _iterate_subtitles(
            result.get("segments") or (),
            always_include_hours=True,
            decimal_marker=",",
            highlight_words=highlight_words,
        ),
        start=1,
    ):
        out.append(f"{idx}\n{start} --> {end}\n{text}\n\n")
    return "".join(out)


def format_tsv(result: Mapping[str, Any]) -> str:
    """Tab-separated integer millisecond timestamps and text (whisper/utils.py `WriteTSV`)."""
    lines = ["start\tend\ttext"]
    for segment in result.get("segments") or ():
        start_ms = round(1000.0 * float(segment["start"]))
        end_ms = round(1000.0 * float(segment["end"]))
        text = str(segment.get("text", "")).strip().replace("\t", " ")
        lines.append(f"{start_ms}\t{end_ms}\t{text}")
    return "\n".join(lines) + "\n"


def format_json(result: Mapping[str, Any]) -> str:
    """Structured JSON transcript (whisper/utils.py `WriteJSON`)."""
    payload = {
        "text": str(result.get("text", "")),
        "segments": list(result.get("segments") or ()),
        "language": result.get("language"),
    }
    if result.get("duration") is not None:
        payload["duration"] = result["duration"]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def format_verbose_json(
    result: Mapping[str, Any],
    *,
    task: str = "transcribe",
    timestamp_granularities: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """OpenAI `/v1/audio/transcriptions` `verbose_json` object."""
    granularities = set(timestamp_granularities or ("segment",))
    payload: Dict[str, Any] = {
        "task": task,
        "language": result.get("language") or "",
        "duration": float(result.get("duration") or 0.0),
        "text": str(result.get("text", "")),
    }
    segments = list(result.get("segments") or ())
    if "segment" in granularities:
        payload["segments"] = [
            {k: v for k, v in seg.items() if k != "words"} if "word" not in granularities else dict(seg)
            for seg in segments
        ]
    if "word" in granularities:
        words = list(result.get("words") or ())
        if not words:
            words = [w for seg in segments for w in (seg.get("words") or ())]
        payload["words"] = words
    return payload


def format_transcription(result: Mapping[str, Any], fmt: str, *, highlight_words: bool = False) -> str:
    """Render a transcription result dict in `txt`, `srt`, `vtt`, `tsv`, or `json`."""
    kind = fmt.strip().lower().lstrip(".")
    if kind in ("txt", "text"):
        return format_txt(result)
    if kind == "srt":
        return format_srt(result, highlight_words=highlight_words)
    if kind == "vtt":
        return format_vtt(result, highlight_words=highlight_words)
    if kind == "tsv":
        return format_tsv(result)
    if kind == "json":
        return format_json(result)
    raise ValueError(f"Unsupported transcription format {fmt!r} (expected one of {SUPPORTED_CLI_FORMATS}).")
