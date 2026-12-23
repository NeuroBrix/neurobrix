"""Speech-to-text output formatters (txt, srt, vtt, tsv, json, verbose_json, all) - pure Python, zero tensor.

Matches openai/whisper@86098128 (`whisper/utils.py`: `format_timestamp`, `WriteTXT`, `WriteVTT`, `WriteSRT`,
`WriteTSV`, `WriteJSON`, `SubtitlesWriter.iterate_result`) and OpenAI `/v1/audio/transcriptions` `verbose_json`."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

SUPPORTED_CLI_FORMATS = ("txt", "srt", "vtt", "tsv", "json", "all")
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


def _first_word_start(segments: Sequence[Mapping[str, Any]]) -> float:
    for seg in segments:
        words = seg.get("words") or ()
        if words:
            return float(words[0]["start"])
    return 0.0


def _iter_word_chunks(segments: Sequence[Mapping[str, Any]], eff_words: int) -> Iterator[Tuple[int, Mapping[str, Any]]]:
    for seg in segments:
        words = seg.get("words") or ()
        for start in range(0, len(words), eff_words):
            for idx, orig in enumerate(words[start : start + eff_words]):
                yield idx, orig


def _group_word_subtitles(
    segments: Sequence[Mapping[str, Any]],
    *,
    max_line_width: Optional[int],
    max_line_count: Optional[int],
    max_words_per_line: Optional[int],
) -> Iterator[List[Dict[str, Any]]]:
    preserve = max_line_count is None or max_line_width is None
    eff_width, eff_words = max_line_width or 1000, max_words_per_line or 1000
    line_len, line_count, subtitle, last = 0, 1, [], _first_word_start(segments)
    for i, orig in _iter_word_chunks(segments, eff_words):
        timing = dict(orig)
        long_pause = (not preserve) and (float(timing["start"]) - last > 3.0)
        has_room = line_len + len(str(timing["word"])) <= eff_width
        seg_break = i == 0 and bool(subtitle) and preserve
        if line_len > 0 and has_room and not long_pause and not seg_break:
            line_len += len(str(timing["word"]))
        else:
            timing["word"] = str(timing["word"]).strip()
            if (subtitle and max_line_count is not None and (long_pause or line_count >= max_line_count)) or seg_break:
                yield subtitle
                subtitle, line_count = [], 1
            elif line_len > 0:
                line_count += 1
                timing["word"] = "\n" + timing["word"]
            line_len = len(str(timing["word"]).strip())
        subtitle.append(timing)
        last = float(timing["start"])
    if subtitle:
        yield subtitle


def _highlight_subtitle(sub: Sequence[Mapping[str, Any]], fmt_ts) -> Iterator[Tuple[str, str, str]]:
    last = fmt_ts(sub[0]["start"])
    all_w = [str(w["word"]) for w in sub]
    sub_text = "".join(all_w).replace("-->", "->")
    for i, w in enumerate(sub):
        ws, we = fmt_ts(w["start"]), fmt_ts(w["end"])
        if last != ws:
            yield last, ws, sub_text
        yield ws, we, "".join(
            re.sub(r"^(\s*)(.*)$", r"\1<u>\2</u>", tok) if j == i else tok for j, tok in enumerate(all_w)
        ).replace("-->", "->")
        last = we


def _iterate_subtitles(
    segments: Sequence[Mapping[str, Any]],
    *,
    always_include_hours: bool,
    decimal_marker: str,
    max_line_width: Optional[int] = None,
    max_line_count: Optional[int] = None,
    max_words_per_line: Optional[int] = None,
    highlight_words: bool = False,
) -> Iterator[Tuple[str, str, str]]:
    fmt_ts = lambda s: format_timestamp(s, always_include_hours=always_include_hours, decimal_marker=decimal_marker)
    if not (segments and "words" in segments[0]):
        for seg in segments:
            yield fmt_ts(seg["start"]), fmt_ts(seg["end"]), str(seg.get("text", "")).strip().replace("-->", "->")
        return
    for sub in _group_word_subtitles(segments, max_line_width=max_line_width, max_line_count=max_line_count, max_words_per_line=max_words_per_line):
        if highlight_words:
            yield from _highlight_subtitle(sub, fmt_ts)
        else:
            yield fmt_ts(sub[0]["start"]), fmt_ts(sub[-1]["end"]), "".join(str(w["word"]) for w in sub).replace("-->", "->")


def _require_segments(result: Mapping[str, Any], fmt: str) -> Sequence[Mapping[str, Any]]:
    segments = result.get("segments")
    if not segments:
        raise ValueError(f"Cannot format {fmt!r}: transcription produced no segment timestamps.")
    return segments


def format_txt(result: Mapping[str, Any]) -> str:
    segments = result.get("segments")
    if segments:
        return "\n".join(str(seg.get("text", "")).strip() for seg in segments) + "\n"
    return str(result.get("text", "")) + "\n"


def format_vtt(
    result: Mapping[str, Any],
    *,
    max_line_width: Optional[int] = None,
    max_line_count: Optional[int] = None,
    max_words_per_line: Optional[int] = None,
    highlight_words: bool = False,
) -> str:
    segs = _require_segments(result, "vtt")
    out = ["WEBVTT\n\n"]
    for start, end, text in _iterate_subtitles(
        segs, always_include_hours=False, decimal_marker=".",
        max_line_width=max_line_width, max_line_count=max_line_count,
        max_words_per_line=max_words_per_line, highlight_words=highlight_words,
    ):
        out.append(f"{start} --> {end}\n{text}\n\n")
    return "".join(out)


def format_srt(
    result: Mapping[str, Any],
    *,
    max_line_width: Optional[int] = None,
    max_line_count: Optional[int] = None,
    max_words_per_line: Optional[int] = None,
    highlight_words: bool = False,
) -> str:
    segs = _require_segments(result, "srt")
    out: List[str] = []
    for idx, (start, end, text) in enumerate(
        _iterate_subtitles(
            segs, always_include_hours=True, decimal_marker=",",
            max_line_width=max_line_width, max_line_count=max_line_count,
            max_words_per_line=max_words_per_line, highlight_words=highlight_words,
        ),
        start=1,
    ):
        out.append(f"{idx}\n{start} --> {end}\n{text}\n\n")
    return "".join(out)


def format_tsv(result: Mapping[str, Any]) -> str:
    segs = _require_segments(result, "tsv")
    lines = ["start\tend\ttext"]
    for segment in segs:
        start_ms, end_ms = round(1000.0 * float(segment["start"])), round(1000.0 * float(segment["end"]))
        lines.append(f"{start_ms}\t{end_ms}\t{str(segment.get('text', '')).strip().replace(chr(9), ' ')}")
    return "\n".join(lines) + "\n"


def format_json(result: Mapping[str, Any]) -> str:
    payload = {
        "text": str(result.get("text", "")),
        "segments": list(result.get("segments") or ()),
        "language": result.get("language"),
    }
    if result.get("duration") is not None:
        payload["duration"] = result["duration"]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def format_verbose_json(
    result: Mapping[str, Any], *, task: str = "transcribe", timestamp_granularities: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    granularities = set(timestamp_granularities or ("segment",))
    payload: Dict[str, Any] = {
        "task": task, "language": result.get("language") or "",
        "duration": float(result.get("duration") or 0.0), "text": str(result.get("text", "")),
    }
    segments = list(result.get("segments") or ())
    if "segment" in granularities:
        payload["segments"] = [
            {k: v for k, v in seg.items() if k != "words"} if "word" not in granularities else dict(seg)
            for seg in segments
        ]
    if "word" in granularities:
        words = result.get("words")
        if words is None:
            words = [w for seg in segments for w in seg.get("words", ())]
        payload["words"] = list(words)
    return payload


def format_transcription(
    result: Mapping[str, Any],
    fmt: str,
    *,
    max_line_width: Optional[int] = None,
    max_line_count: Optional[int] = None,
    max_words_per_line: Optional[int] = None,
    highlight_words: bool = False,
) -> str:
    key = fmt.strip().lower()
    if key == "txt":
        return format_txt(result)
    if key == "vtt":
        return format_vtt(result, max_line_width=max_line_width, max_line_count=max_line_count,
                          max_words_per_line=max_words_per_line, highlight_words=highlight_words)
    if key == "srt":
        return format_srt(result, max_line_width=max_line_width, max_line_count=max_line_count,
                          max_words_per_line=max_words_per_line, highlight_words=highlight_words)
    if key == "tsv":
        return format_tsv(result)
    if key == "json":
        return format_json(result)
    raise ValueError(f"Unsupported transcription output format {fmt!r} (expected one of {SUPPORTED_CLI_FORMATS}).")
