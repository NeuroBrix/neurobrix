"""FFmpeg media I/O brick and CLI I/O helpers for full-duplex audio and video streaming sessions.

Branch-neutral (core/, zero torch import) and strictly backed by the bundled
FFmpeg binary from `neurobrix.core.components.ffmpeg.ffmpeg_library()`.
All sample rates and unit durations are passed explicitly from the container
contract (zero hardcoded rates).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Mapping, Sequence
import wave

import numpy as np

from neurobrix.core.components.ffmpeg import ffmpeg_library

_VIDEO_STREAM_RE = re.compile(r"Stream #[^\n]*: Video:(?![^\n]*attached pic)")
_INT16_MAX = 32767.0
_DEFAULT_VIDEO_FPS = 1.0


@dataclass
class DuplexMediaChunk:
    """One full-duplex streaming unit of mono audio and optional video frames."""

    index: int
    audio: np.ndarray
    frames: list[Any]
    duration_s: float


def resolve_duplex_io(args) -> tuple[str, str]:
    """Validate and resolve `(duplex_input, duplex_output)` for a `--duplex` run."""
    raw_video = getattr(args, "input_video", None)
    raw_audio = getattr(args, "audio", None)
    if isinstance(raw_video, list):
        if len(raw_video) != 1:
            raise ValueError("--duplex accepts one --input-video file at a time.")
        raw_video = raw_video[0]
    if isinstance(raw_audio, list):
        if len(raw_audio) != 1:
            raise ValueError("--duplex accepts one --audio file at a time.")
        raw_audio = raw_audio[0]
    if raw_video and raw_audio:
        raise ValueError("--duplex accepts either --input-video or --audio, not both.")
    if not raw_video and not raw_audio:
        raise ValueError("--duplex requires an input media file (--input-video <video> or --audio <audio>).")
    duplex_input = str(raw_video or raw_audio)
    out = getattr(args, "output", None)
    if out:
        ext = Path(out).suffix.lower()
        if ext not in (".wav", ".mp4"):
            raise ValueError(f"--duplex --output {out!r} must have extension .wav or .mp4 (got {ext!r}).")
        duplex_output = str(out)
    else:
        duplex_output = "duplex_output.mp4" if raw_video else "duplex_output.wav"
    return duplex_input, duplex_output


def bind_duplex_inputs(args, inputs: dict) -> None:
    """Bind full-duplex request keys into `inputs` for the VLM duplex flow."""
    if not getattr(args, "duplex", False):
        return
    duplex_input, duplex_output = resolve_duplex_io(args)
    inputs["duplex"] = inputs["global.duplex"] = True
    if getattr(args, "duplex_window", None) is not None:
        inputs["duplex_window"] = inputs["global.duplex_window"] = args.duplex_window
    inputs["duplex_input"] = inputs["global.duplex_input"] = duplex_input
    inputs["duplex_output"] = inputs["global.duplex_output"] = duplex_output
    if getattr(args, "reference_audio", None) is not None:
        inputs["reference_audio"] = inputs["global.reference_audio"] = args.reference_audio


def prepare_warm_duplex_kwargs(args, kwargs: dict) -> bool:
    """Populate warm-daemon kwargs when `--duplex` is requested; return True if duplex."""
    if not getattr(args, "duplex", False):
        return False
    duplex_input, duplex_output = resolve_duplex_io(args)
    kwargs["duplex"] = True
    kwargs["duplex_input"] = str(Path(duplex_input).resolve())
    kwargs["duplex_output"] = str(Path(duplex_output).resolve())
    kwargs["output_path"] = kwargs["duplex_output"]
    return True


def finish_duplex_run(outputs: dict, logger=None) -> int:
    """Print a clean summary of a completed `--duplex` run (.wav/.mp4 + .duplex.json)."""
    res = outputs.get("global.duplex_result") or outputs.get("duplex_result") or {}
    if not isinstance(res, Mapping):
        res = {}
    out_path = res.get("output_path") or outputs.get("global.duplex_output") or outputs.get("duplex_output") or outputs.get("output_path")
    json_path = res.get("sidecar_path") or outputs.get("global.duplex_json") or outputs.get("duplex_json")
    if out_path:
        print(f"SAVED: {out_path}")
    if json_path:
        print(f"SAVED: {json_path}")
    units = res.get("units") or outputs.get("global.duplex_units") or outputs.get("duplex_units") or []
    if units and logger is not None:
        spoken_n = sum(1 for u in units if not u.get("is_listen", False) and str(u.get("text") or "").strip())
        logger.info(f"[Duplex] {len(units)} unit(s) processed ({spoken_n} spoken)")
    text = outputs.get("global.transcription") or outputs.get("global.text") or outputs.get("text")
    if text:
        print(text)
    return 0


def _require_existing_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {path!r}")
    return resolved


def _require_positive_int(value: int, name: str) -> int:
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return ival


def _has_video_stream(media_path: Path) -> bool:
    ffmpeg_exe = ffmpeg_library().get_ffmpeg_exe()
    probe = subprocess.run(
        [
            ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-protocol_whitelist",
            "file",
            "-i",
            os.path.abspath(str(media_path)),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )
    stderr = probe.stderr.decode("utf-8", errors="replace")
    return _VIDEO_STREAM_RE.search(stderr) is not None


def load_audio_mono_via_ffmpeg(
    audio_path: str | Path,
    *,
    sample_rate: int,
) -> np.ndarray:
    """Decode any media file (.wav, .mp4, .flac, .mp3, ...) into 1D float32 mono PCM in [-1, 1]."""
    src = _require_existing_file(audio_path, "Audio/media input")
    sr = _require_positive_int(sample_rate, "sample_rate")
    ffmpeg_exe = ffmpeg_library().get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-threads",
        "0",
        "-protocol_whitelist",
        "file",
        "-i",
        os.path.abspath(str(src)),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if done.returncode != 0:
        err = done.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(
            f"ZERO FALLBACK: ffmpeg failed to decode audio from {src} "
            f"(exit {done.returncode}): {err}"
        )
    if not done.stdout:
        return np.zeros((0,), dtype=np.float32)
    return np.frombuffer(done.stdout, dtype="<f4").astype(np.float32, copy=True)


def _extract_video_frames_rgb(video_path: Path) -> list[Any]:
    from PIL import Image

    ff_lib = ffmpeg_library()
    stream = ff_lib.read_frames(
        os.path.abspath(str(video_path)),
        output_params=["-vf", f"fps={_DEFAULT_VIDEO_FPS:g}"],
    )
    frames: list[Any] = []
    try:
        meta = next(stream)
        width, height = int(meta["size"][0]), int(meta["size"][1])
        expected_bytes = width * height * 3
        for raw in stream:
            if len(raw) < expected_bytes:
                continue
            frames.append(Image.frombytes("RGB", (width, height), raw[:expected_bytes]).copy())
    except StopIteration:
        return []
    finally:
        stream.close()
    return frames


def extract_duplex_media_chunks(
    input_path: str | Path,
    *,
    sample_rate: int,
    first_unit_ms: int,
    unit_ms: int,
) -> tuple[list[DuplexMediaChunk], bool]:
    """Decode audio (and optional 1 Hz video frames) from `input_path` and slice into duplex units."""
    src = _require_existing_file(input_path, "Duplex media input")
    sr = _require_positive_int(sample_rate, "sample_rate")
    first_ms = _require_positive_int(first_unit_ms, "first_unit_ms")
    step_ms = _require_positive_int(unit_ms, "unit_ms")
    fps = _DEFAULT_VIDEO_FPS

    has_video = _has_video_stream(src)
    audio = load_audio_mono_via_ffmpeg(src, sample_rate=sr)

    first_samples = max(1, int(round(sr * first_ms / 1000.0)))
    unit_samples = max(1, int(round(sr * step_ms / 1000.0)))

    audio_slices: list[np.ndarray] = []
    pos = 0
    total = int(audio.shape[0])
    idx = 0
    while pos < total:
        target = first_samples if idx == 0 else unit_samples
        seg = audio[pos : pos + target]
        if seg.shape[0] < target:
            padded = np.zeros((target,), dtype=np.float32)
            padded[: seg.shape[0]] = seg
            seg = padded
        else:
            seg = np.ascontiguousarray(seg, dtype=np.float32)
        audio_slices.append(seg)
        pos += target
        idx += 1

    video_frames: list[Any] = _extract_video_frames_rgb(src) if has_video else []

    chunks: list[DuplexMediaChunk] = []
    frame_cursor = 0
    for i, seg in enumerate(audio_slices):
        dur_s = float(seg.shape[0]) / float(sr)
        if has_video and video_frames:
            n_frames = max(1, int(round(dur_s * fps)))
            chunk_frames = video_frames[frame_cursor : frame_cursor + n_frames] or [video_frames[-1]]
            frame_cursor += n_frames
        else:
            chunk_frames = []
        chunks.append(DuplexMediaChunk(index=i, audio=seg, frames=chunk_frames, duration_s=dur_s))

    return chunks, has_video


def _write_pcm16_wav(wav_path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    sr = _require_positive_int(sample_rate, "sample_rate")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * _INT16_MAX).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return wav_path


def _normalize_unit_record(
    unit: Mapping[str, Any],
    fallback_index: int,
    *,
    first_unit_ms: int | None = None,
    unit_ms: int | None = None,
) -> dict[str, Any]:
    idx = int(unit.get("index", fallback_index))
    if "start_s" in unit and unit["start_s"] is not None:
        start_s = float(unit["start_s"])
    elif "t_start" in unit and unit["t_start"] is not None:
        start_s = float(unit["t_start"])
    elif first_unit_ms is not None and unit_ms is not None:
        start_s = 0.0 if idx == 0 else (first_unit_ms + (idx - 1) * unit_ms) / 1000.0
    else:
        start_s = float(idx)

    if "end_s" in unit and unit["end_s"] is not None:
        end_s = float(unit["end_s"])
    elif "t_end" in unit and unit["t_end"] is not None:
        end_s = float(unit["t_end"])
    elif first_unit_ms is not None and unit_ms is not None:
        dur_ms = first_unit_ms if idx == 0 else unit_ms
        end_s = start_s + dur_ms / 1000.0
    else:
        end_s = start_s

    return {
        "index": idx,
        "start_s": round(start_s, 6),
        "end_s": round(end_s, 6),
        "is_listen": bool(unit.get("is_listen", False)),
        "end_of_turn": bool(unit.get("end_of_turn", False)),
        "text": str(unit.get("text") or ""),
    }


def _duplex_json_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.duplex.json")


def _write_duplex_json(
    output_path: Path,
    *,
    sample_rate: int,
    units: Sequence[Mapping[str, Any]],
    first_unit_ms: int | None = None,
    unit_ms: int | None = None,
) -> Path:
    json_path = _duplex_json_path(output_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = [
        _normalize_unit_record(u, i, first_unit_ms=first_unit_ms, unit_ms=unit_ms)
        for i, u in enumerate(units)
    ]
    payload = {"sample_rate": int(sample_rate), "units": normalized}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return json_path


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _build_srt_content(
    units: Sequence[Mapping[str, Any]],
    *,
    first_unit_ms: int,
    unit_ms: int,
) -> str:
    blocks: list[str] = []
    cue_idx = 1
    for i, raw in enumerate(units):
        rec = _normalize_unit_record(raw, i, first_unit_ms=first_unit_ms, unit_ms=unit_ms)
        text = rec["text"].strip()
        if rec["is_listen"] or not text:
            continue
        start_s = rec["start_s"]
        end_s = max(rec["end_s"], start_s + 0.05)
        blocks.append(
            f"{cue_idx}\n"
            f"{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n"
            f"{text}\n"
        )
        cue_idx += 1
    return "\n".join(blocks)


def write_duplex_wav_output(
    output_path: str | Path,
    *,
    audio: np.ndarray,
    sample_rate: int,
    units: list[dict[str, Any]],
    unit_ms: int | None = None,
    first_unit_ms: int | None = None,
) -> tuple[Path, Path]:
    """Write a mono PCM16 WAV file and its timestamped `<stem>.duplex.json` sidecar."""
    out = Path(output_path).expanduser().resolve()
    sr = _require_positive_int(sample_rate, "sample_rate")
    wav_path = _write_pcm16_wav(out, audio, sr)
    json_path = _write_duplex_json(out, sample_rate=sr, units=units, first_unit_ms=first_unit_ms, unit_ms=unit_ms)
    return wav_path, json_path


def _build_mp4_mux_cmd(
    ffmpeg_exe: str,
    src_video: Path,
    wav_tmp: Path,
    out: Path,
    *,
    srt_tmp: Path | None = None,
    burn_subs: bool = False,
) -> list[str]:
    cmd = [ffmpeg_exe, "-nostdin", "-y", "-i", os.path.abspath(str(src_video)), "-i", os.path.abspath(str(wav_tmp))]
    if srt_tmp is not None:
        cmd.extend(["-i", os.path.abspath(str(srt_tmp))])
    if burn_subs:
        cmd.extend(["-vf", "subtitles=subs.srt"])
    cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
    if srt_tmp is not None:
        cmd.extend(["-map", "2:s:0"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"] if burn_subs else ["-c:v", "copy"])
    cmd.extend(["-c:a", "aac"])
    if srt_tmp is not None:
        cmd.extend(["-c:s", "mov_text"])
    cmd.append(os.path.abspath(str(out)))
    return cmd


_FFMPEG_MUX_TIMEOUT_S = 120.0


def _run_ffmpeg_mux(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_FFMPEG_MUX_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"ZERO FALLBACK: ffmpeg mux timed out after {_FFMPEG_MUX_TIMEOUT_S:.0f}s: {cmd}"
        ) from exc


def _assemble_mp4(ffmpeg_exe: str, src_video: Path, wav_tmp: Path, out: Path, srt_text: str, tmp: Path) -> None:
    if srt_text:
        srt_tmp = tmp / "subs.srt"
        srt_tmp.write_text(srt_text, encoding="utf-8")
        done = _run_ffmpeg_mux(_build_mp4_mux_cmd(ffmpeg_exe, src_video, wav_tmp, out, srt_tmp=srt_tmp, burn_subs=True), tmp)
        if done.returncode == 0:
            return
        done = _run_ffmpeg_mux(_build_mp4_mux_cmd(ffmpeg_exe, src_video, wav_tmp, out, srt_tmp=srt_tmp, burn_subs=False), tmp)
    else:
        done = _run_ffmpeg_mux(_build_mp4_mux_cmd(ffmpeg_exe, src_video, wav_tmp, out), tmp)
    if done.returncode != 0:
        err = done.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"ZERO FALLBACK: ffmpeg failed to assemble duplex MP4 {out} (exit {done.returncode}): {err}")


def write_duplex_mp4_output(
    output_path: str | Path,
    *,
    source_video_path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    units: list[dict[str, Any]],
    unit_ms: int,
    first_unit_ms: int,
) -> tuple[Path, Path]:
    """Mux `source_video_path` with response audio and timed subtitles into an MP4 + `.duplex.json`."""
    src_video = _require_existing_file(source_video_path, "Source video")
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sr = _require_positive_int(sample_rate, "sample_rate")
    first_ms = _require_positive_int(first_unit_ms, "first_unit_ms")
    step_ms = _require_positive_int(unit_ms, "unit_ms")
    ffmpeg_exe = ffmpeg_library().get_ffmpeg_exe()
    srt_text = _build_srt_content(units, first_unit_ms=first_ms, unit_ms=step_ms)

    with tempfile.TemporaryDirectory(prefix="nbx_duplex_") as tmpdir:
        tmp = Path(tmpdir)
        wav_tmp = _write_pcm16_wav(tmp / "response.wav", audio, sr)
        _assemble_mp4(ffmpeg_exe, src_video, wav_tmp, out, srt_text, tmp)

    json_path = _write_duplex_json(out, sample_rate=sr, units=units, first_unit_ms=first_ms, unit_ms=step_ms)
    return out, json_path
