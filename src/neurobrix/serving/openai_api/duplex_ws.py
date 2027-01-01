"""Bidirectional RFC 6455 WebSocket door for live full-duplex conversations (`/v1/duplex/ws`)
and half-duplex `/v1/chat/completions` handling.

Pure Python stdlib framing (zero external WebSocket dependency, zero torch import).
Single-user invariant (`MOTEUR.md` sub-engine 17): only one duplex session may be active
at a time; a second connection attempt while one is active is refused with HTTP 409
before the WebSocket upgrade.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import io
import json
import logging
import shutil
import socket
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurobrix.serving.openai_api import errors

_log = logging.getLogger(__name__)

WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONTINUATION = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA

_PREPARE_OVERRIDE_KEYS = frozenset({
    "generate_audio",
    "ls_mode",
    "end_of_unit",
    "decode_mode",
    "mode",
    "temperature",
    "top_k",
    "top_p",
    "listen_prob_scale",
    "listen_scale",
    "listen_top_k",
    "force_listen_count",
    "text_repetition_penalty",
    "repetition_penalty",
    "text_repetition_window",
    "text_repetition_window_size",
    "repetition_window",
    "max_new_speak_tokens_per_chunk",
    "max_tokens_per_unit",
    "tts_temperature",
    "tts_repetition_penalty",
    "n_timesteps",
    "window",
    "duplex_window",
    "window_mode",
    "window_high_tokens",
    "window_low_tokens",
    "window_max_units",
    "window_previous_max_tokens",
    "context_previous_max_tokens",
    "unit_ms",
    "first_unit_ms",
    "extra_frames",
    "max_slice_nums",
    "stack_frames",
    "unit_text",
    "text",
})

_PUSH_RESERVED_KEYS = frozenset({
    "type",
    "audio_b64",
    "frames_b64",
    "text_list",
    "text",
    "binary_audio",
})

HALF_DUPLEX_KEYS = (
    "session_id", "duplex_mode", "reset_session", "reset_token2wav_cache", "is_last_chunk",
    "generate_audio", "length_penalty", "audio_chunk_tokens", "window", "window_high_tokens",
    "window_low_tokens", "window_enabled", "do_sample", "use_tts_template", "omni_mode",
    "teacher_forcing", "enable_speculative_snapshot", "restore_speculative_snapshot",
    "max_slice_nums", "stack_frames",
)

_HALF_DUPLEX_TRIGGER_KEYS = (
    "session_id", "duplex_mode", "reset_session", "is_last_chunk", "omni_mode",
    "audio_chunk_tokens", "use_tts_template", "teacher_forcing",
    "enable_speculative_snapshot", "restore_speculative_snapshot",
)

_HALF_DUPLEX_GEN_KEYS = (
    "length_penalty", "audio_chunk_tokens", "repetition_penalty", "window",
    "window_high_tokens", "window_low_tokens", "window_enabled", "do_sample",
    "temperature", "top_k", "top_p", "enable_thinking", "use_tts_template",
    "omni_mode", "teacher_forcing", "enable_speculative_snapshot",
    "restore_speculative_snapshot", "reset_token2wav_cache",
    "max_slice_nums", "stack_frames",
)


class WebSocketClosed(Exception):
    """Raised when the peer closes the WebSocket connection."""


class WebSocketProtocolError(Exception):
    """Raised on a malformed RFC 6455 frame."""


@dataclass
class _WsSessionState:
    door: Any
    engine: Any
    sock: socket.socket
    send_lock: threading.Lock
    spool_dir: Path
    runner: Any = None
    runner_closed: bool = False
    binary_audio_default: bool = False
    input_sample_rate: Optional[int] = None


def compute_accept_key(ws_key: str) -> str:
    """RFC 6455 Sec-WebSocket-Accept value for a client Sec-WebSocket-Key."""
    digest = hashlib.sha1((ws_key.strip() + WEBSOCKET_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _unmask(data: bytes, mask_key: bytes) -> bytes:
    if not data:
        return b""
    arr = np.frombuffer(data, dtype=np.uint8).copy()
    key = np.frombuffer(mask_key, dtype=np.uint8)
    arr ^= key[np.arange(arr.size) & 3]
    return arr.tobytes()


def encode_frame(opcode: int, payload: bytes = b"") -> bytes:
    """Encode one unmasked final RFC 6455 WebSocket server frame."""
    first = 0x80 | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, length)
    elif length < 65536:
        header = struct.pack("!BBH", first, 126, length)
    else:
        header = struct.pack("!BBQ", first, 127, length)
    return header + payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise WebSocketClosed("EOF while reading WebSocket frame")
        buf.extend(chunk)
    return bytes(buf)


def _read_single_frame(sock: socket.socket, max_payload_bytes: int) -> Tuple[bool, int, bytes]:
    b1, b2 = _recv_exact(sock, 2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", _recv_exact(sock, 2))
    elif length == 127:
        (length,) = struct.unpack("!Q", _recv_exact(sock, 8))
    if length > max_payload_bytes:
        raise WebSocketProtocolError(
            f"WebSocket frame payload ({length} bytes) exceeds limit ({max_payload_bytes} bytes)"
        )
    mask_key = _recv_exact(sock, 4) if masked else None
    data = _recv_exact(sock, length)
    if mask_key is not None:
        data = _unmask(data, mask_key)
    return fin, opcode, data


def recv_message(
    sock: socket.socket,
    send_lock: threading.Lock,
    max_payload_bytes: int,
) -> Tuple[int, bytes]:
    """Read one complete WebSocket message (reassembling fragments, answering pings)."""
    frag_opcode: Optional[int] = None
    fragments = bytearray()
    while True:
        fin, opcode, data = _read_single_frame(sock, max_payload_bytes)
        if opcode == OP_PING:
            send_frame(sock, send_lock, OP_PONG, data)
            continue
        if opcode == OP_PONG:
            continue
        if opcode == OP_CLOSE:
            try:
                send_frame(sock, send_lock, OP_CLOSE, data[:2] if len(data) >= 2 else struct.pack("!H", 1000))
            except OSError:
                pass
            raise WebSocketClosed("Peer sent close frame")
        if opcode in (OP_TEXT, OP_BINARY):
            if frag_opcode is not None:
                raise WebSocketProtocolError("Received new data frame while fragmented message is in progress")
            if fin:
                return opcode, data
            frag_opcode = opcode
            fragments.extend(data)
            if len(fragments) > max_payload_bytes:
                raise WebSocketProtocolError("Fragmented WebSocket message exceeds size limit")
        elif opcode == OP_CONTINUATION:
            if frag_opcode is None:
                raise WebSocketProtocolError("Received continuation frame without initial fragment")
            fragments.extend(data)
            if len(fragments) > max_payload_bytes:
                raise WebSocketProtocolError("Fragmented WebSocket message exceeds size limit")
            if fin:
                return frag_opcode, bytes(fragments)
        else:
            raise WebSocketProtocolError(f"Unsupported WebSocket opcode 0x{opcode:x}")


def send_frame(sock: socket.socket, send_lock: threading.Lock, opcode: int, payload: bytes = b"") -> None:
    frame = encode_frame(opcode, payload)
    with send_lock:
        sock.sendall(frame)


def send_json(sock: socket.socket, send_lock: threading.Lock, obj: Mapping[str, Any]) -> None:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    send_frame(sock, send_lock, OP_TEXT, raw)


def send_binary(sock: socket.socket, send_lock: threading.Lock, data: bytes) -> None:
    send_frame(sock, send_lock, OP_BINARY, data)


def send_close(sock: socket.socket, send_lock: threading.Lock, code: int = 1000, reason: str = "") -> None:
    payload = struct.pack("!H", code) + reason.encode("utf-8")[:123]
    try:
        send_frame(sock, send_lock, OP_CLOSE, payload)
    except OSError:
        pass


# -- Audio & image encoding/decoding helpers (shared with half-duplex routes) --

def decode_base64_bytes(b64_str: str) -> bytes:
    """Decode base64 string, stripping any `data:...;base64,` prefix."""
    text = b64_str.strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    return base64.b64decode(text)


def decode_audio_payload(raw: bytes) -> Tuple[np.ndarray, Optional[int]]:
    """Decode WAV bytes or raw little-endian PCM16 bytes into float32 mono waveform in [-1, 1]."""
    if not raw:
        return np.zeros((0,), dtype=np.float32), None
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)
        return arr.astype(np.float32, copy=False), int(sr)
    if len(raw) % 2 != 0:
        raw = raw[:-1]
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr, None


def audio_to_pcm16_bytes(audio: Any) -> bytes:
    """Convert float waveform array or raw bytes to little-endian signed 16-bit PCM bytes."""
    if audio is None:
        return b""
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return bytes(audio)
    arr = np.asarray(audio)
    if arr.size == 0:
        return b""
    if arr.dtype == np.int16:
        return arr.astype("<i2", copy=False).tobytes()
    arr_f = np.asarray(arr, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr_f, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def decode_frames_b64(frames_b64: Sequence[str]) -> list:
    """Decode a list of base64 JPEG/PNG images into RGB PIL.Image objects."""
    from PIL import Image
    out = []
    for item in frames_b64:
        if not isinstance(item, str) or not item.strip():
            continue
        raw = decode_base64_bytes(item)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        out.append(img)
    return out


def _engine_package(engine: Any) -> Any:
    for attr in ("package", "pkg", "_pkg"):
        pkg = getattr(engine, attr, None)
        if pkg is not None:
            return pkg
    return None


def _first_present(*candidates: Any) -> Any:
    for val in candidates:
        if val is not None:
            return val
    return None


def _read_preprocessor_audio_block(cache_path: Any) -> Optional[Mapping[str, Any]]:
    if cache_path is None:
        return None
    preproc_path = Path(cache_path) / "modules" / "processor" / "preprocessor_config.json"
    if not preproc_path.is_file():
        return None
    from neurobrix.core.config.container_contract import read_fact, read_member
    cfg = read_member(preproc_path)
    return read_fact(cfg, "audio", where="preprocessor_config.json", kind=dict)


def _read_preprocessor_input_sample_rate(cache_path: Any) -> Optional[int]:
    audio = _read_preprocessor_audio_block(cache_path)
    if audio is None:
        return None
    from neurobrix.core.config.container_contract import read_fact
    return read_fact(audio, "sample_rate", where="preprocessor_config.json audio", kind=int)


def resolve_duplex_sample_rate(runner: Any, engine: Any, result: Any = None) -> Optional[int]:
    """Read output sample rate from result, runner, or container contract (never hardcoded)."""
    if isinstance(result, Mapping):
        for key in ("output_sample_rate", "sample_rate"):
            if result.get(key) is not None:
                return int(result[key])
    if result is not None:
        for attr in ("output_sample_rate", "sample_rate"):
            val = getattr(result, attr, None)
            if val is not None:
                return int(val)
    for attr in ("output_sample_rate", "sample_rate"):
        val = getattr(runner, attr, None)
        if val is not None:
            return int(val)
    contract = getattr(runner, "contract", None)
    if contract is not None:
        sr = getattr(contract, "output_sample_rate", None)
        if sr is not None:
            return int(sr)
        if getattr(contract, "voice", None) is not None:
            sr = getattr(contract.voice, "sample_rate", None)
            if sr is not None:
                return int(sr)
    pkg = _engine_package(engine)
    topo = getattr(pkg, "topology", None) if pkg is not None else None
    if topo:
        from neurobrix.core.config.duplex_contract import has_duplex_contract, read_duplex_contract
        if has_duplex_contract(topo):
            return int(read_duplex_contract(topo).output_sample_rate)
    return None


def _engine_duplex_contract(pkg: Any) -> Any:
    topo = getattr(pkg, "topology", None) if pkg is not None else None
    if not topo:
        return None
    from neurobrix.core.config.duplex_contract import has_duplex_contract, read_duplex_contract
    return read_duplex_contract(topo) if has_duplex_contract(topo) else None


def _runner_cache_path(runner: Any, pkg: Any) -> Any:
    cache_path = getattr(runner, "cache_path", None)
    if cache_path is None and pkg is not None:
        cache_path = getattr(pkg, "cache_path", None) or getattr(pkg, "path", None)
    return cache_path


def _raw_session_facts(runner: Any, engine: Any, res_map: Mapping[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    session_opts = getattr(getattr(runner, "_session", None), "options", None)
    contract = getattr(runner, "contract", None)
    hearing = getattr(contract, "hearing", None)
    pkg = _engine_package(engine)
    topo_contract = _engine_duplex_contract(pkg)
    topo_hearing = getattr(topo_contract, "hearing", None)
    raw_in_sr = _first_present(res_map.get("input_sample_rate"), getattr(runner, "input_sample_rate", None))
    if raw_in_sr is None:
        raw_in_sr = _read_preprocessor_input_sample_rate(_runner_cache_path(runner, pkg))
    raw_out_sr = _first_present(
        res_map.get("output_sample_rate"), res_map.get("sample_rate"),
        getattr(runner, "output_sample_rate", None), getattr(runner, "sample_rate", None),
        getattr(contract, "output_sample_rate", None),
        getattr(getattr(contract, "voice", None), "sample_rate", None),
        getattr(topo_contract, "output_sample_rate", None),
    )
    raw_unit_ms = _first_present(
        res_map.get("unit_ms"), getattr(session_opts, "unit_ms", None), getattr(runner, "unit_ms", None),
        getattr(hearing, "unit_ms", None), getattr(topo_hearing, "unit_ms", None),
    )
    raw_first_ms = _first_present(
        res_map.get("first_unit_ms"), getattr(session_opts, "first_unit_ms", None),
        getattr(runner, "first_unit_ms", None), getattr(hearing, "first_unit_ms", None),
        getattr(topo_hearing, "first_unit_ms", None),
    )
    return (
        ("input_sample_rate", raw_in_sr),
        ("output_sample_rate", raw_out_sr),
        ("unit_ms", raw_unit_ms),
        ("first_unit_ms", raw_first_ms),
    )


def resolve_duplex_session_facts(
    runner: Any,
    engine: Any,
    prep_res: Any = None,
) -> Dict[str, int]:
    """Resolve and validate the four audio/cadence facts for `session.ready`
    (`input_sample_rate`, `output_sample_rate`, `unit_ms`, `first_unit_ms`) from
    `prep_res`, `runner` (`_session.options`, `contract`), and the container contract
    / audio preprocessor. Refuses missing or non-positive values (ZERO FALLBACK).
    """
    res_map = prep_res if isinstance(prep_res, Mapping) else {}
    facts: Dict[str, int] = {}
    for name, raw in _raw_session_facts(runner, engine, res_map):
        if raw is None or isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise RuntimeError(
                f"ZERO FALLBACK (red line 23): duplex session.ready requires positive integer {name!r} "
                f"from the container contract or runner.prepare(), got {raw!r}."
            )
        facts[name] = int(raw)
    return facts


def _spool_b64_audio(b64_str: str, spool_dir: Path, stem: str) -> Any:
    """Spool WAV base64 to a file path, or decode raw PCM16 to a float32 numpy array."""
    raw = decode_base64_bytes(b64_str)
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        spool_dir.mkdir(parents=True, exist_ok=True)
        path = spool_dir / f"{stem}.wav"
        path.write_bytes(raw)
        return str(path)
    arr, _ = decode_audio_payload(raw)
    return arr


def _extract_result_fields(res: Any, runner: Any, engine: Any) -> Tuple[str, bool, bool, bytes, Optional[int]]:
    if isinstance(res, Mapping):
        text = str(res.get("text") or "")
        token_ids = res.get("token_ids")
        is_listen = bool(res.get("is_listen", False))
        end_of_turn = bool(res.get("end_of_turn", False))
        audio = res.get("audio_waveform")
        if audio is None:
            audio = res.get("audio")
        if audio is None:
            audio = res.get("audio_pcm16")
    else:
        text = str(getattr(res, "text", "") or "")
        token_ids = getattr(res, "token_ids", None)
        is_listen = bool(getattr(res, "is_listen", False))
        end_of_turn = bool(getattr(res, "end_of_turn", False))
        audio = getattr(res, "audio_waveform", None)
        if audio is None:
            audio = getattr(res, "audio", None)
        if audio is None:
            audio = getattr(res, "audio_pcm16", None)
    if not text and token_ids and runner is not None and callable(getattr(runner, "decode_ids", None)):
        text = str(runner.decode_ids(token_ids) or "")
    pcm16 = audio_to_pcm16_bytes(audio)
    sr = resolve_duplex_sample_rate(runner, engine, res)
    return text, is_listen, end_of_turn, pcm16, sr


def _validate_upgrade_headers(handler) -> str:
    upgrade = (handler.headers.get("Upgrade") or "").strip().lower()
    connection = (handler.headers.get("Connection") or "").lower()
    ws_key = (handler.headers.get("Sec-WebSocket-Key") or "").strip()
    ws_ver = (handler.headers.get("Sec-WebSocket-Version") or "").strip()
    if upgrade != "websocket" or "upgrade" not in connection or not ws_key:
        raise errors.ApiError(
            400,
            "GET /v1/duplex/ws requires WebSocket upgrade headers (Upgrade: websocket, Connection: Upgrade, Sec-WebSocket-Key).",
            code="websocket_upgrade_required",
        )
    if ws_ver and ws_ver != "13":
        raise errors.ApiError(
            400,
            f"Unsupported Sec-WebSocket-Version {ws_ver!r}; RFC 6455 version 13 is required.",
            code="websocket_version_unsupported",
        )
    return ws_key


def _send_handshake(handler, ws_key: str) -> None:
    accept = compute_accept_key(ws_key)
    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "\r\n"
    ).encode("ascii")
    handler.wfile.write(response)
    handler.wfile.flush()
    handler.close_connection = True


def _build_prepare_kwargs(msg: Mapping[str, Any], spool_dir: Path) -> Tuple[Dict[str, Any], Optional[str]]:
    overrides: Dict[str, Any] = {}
    raw_ov = msg.get("overrides")
    if isinstance(raw_ov, Mapping):
        overrides.update(raw_ov)
    for k in _PREPARE_OVERRIDE_KEYS:
        if k in msg and msg[k] is not None and k not in overrides:
            overrides[k] = msg[k]

    kwargs: Dict[str, Any] = {}
    if msg.get("system_prompt") is not None:
        kwargs["system_prompt"] = msg["system_prompt"]
    if msg.get("ref_audio_path") is not None:
        kwargs["ref_audio_path"] = msg["ref_audio_path"]
    elif msg.get("ref_audio_b64") is not None:
        val = _spool_b64_audio(str(msg["ref_audio_b64"]), spool_dir, "ref_audio")
        kwargs["ref_audio_path" if isinstance(val, str) else "ref_audio_pcm"] = val
        if not isinstance(val, str) and msg.get("ref_audio_sr") is not None:
            kwargs["ref_audio_sr"] = int(msg["ref_audio_sr"])
    if msg.get("vocoder_ref_audio_path") is not None:
        kwargs["vocoder_ref_audio_path"] = msg["vocoder_ref_audio_path"]
    elif msg.get("vocoder_ref_audio_b64") is not None:
        val = _spool_b64_audio(str(msg["vocoder_ref_audio_b64"]), spool_dir, "vocoder_ref_audio")
        kwargs["vocoder_ref_audio_path" if isinstance(val, str) else "vocoder_ref_audio_pcm"] = val
        if not isinstance(val, str) and msg.get("vocoder_ref_audio_sr") is not None:
            kwargs["vocoder_ref_audio_sr"] = int(msg["vocoder_ref_audio_sr"])
    if msg.get("seed") is not None:
        kwargs["seed"] = int(msg["seed"])
    if overrides:
        kwargs["overrides"] = overrides

    duplex_window = overrides.get("duplex_window") or overrides.get("window_mode")
    if duplex_window is None and isinstance(overrides.get("window"), str):
        duplex_window = overrides["window"]
    return kwargs, (str(duplex_window) if duplex_window is not None else None)


def _call_worker(door, fn, name: str):
    daemon = door.daemon
    call_fn = getattr(daemon, "call_on_worker", None)
    if callable(call_fn):
        return call_fn(fn, name)
    worker = getattr(daemon, "_worker", None)
    if worker is not None and callable(getattr(worker, "call", None)):
        return worker.call(fn, name)
    return fn()


def _has_duplex_support(door, engine) -> bool:
    daemon = door.daemon
    if callable(getattr(daemon, "has_duplex_support", None)):
        return bool(daemon.has_duplex_support())
    return bool(engine.has_duplex_support())


def _acquire_duplex_lock(door) -> None:
    if not door.duplex_lock.acquire(blocking=False):
        raise errors.ApiError(
            409,
            "A duplex session is already active; only one duplex session is supported at a time.",
            code="duplex_session_active",
        )


def _release_duplex_lock(door) -> None:
    try:
        door.duplex_lock.release()
    except RuntimeError:
        pass


def _send_unit_result(state: _WsSessionState, res: Any, want_binary: bool) -> None:
    text, is_listen, end_of_turn, pcm16, sr = _extract_result_fields(res, state.runner, state.engine)
    out: Dict[str, Any] = {
        "type": "unit.result",
        "text": text,
        "is_listen": is_listen,
        "end_of_turn": end_of_turn,
        "audio_pcm16_b64": base64.b64encode(pcm16).decode("ascii") if pcm16 else "",
        "sample_rate": sr,
    }
    send_json(state.sock, state.send_lock, out)
    if want_binary and pcm16:
        send_binary(state.sock, state.send_lock, pcm16)


def _normalize_ws_audio_rate(
    state: _WsSessionState,
    audio_arr: np.ndarray,
    wav_sr: Optional[int],
) -> Optional[np.ndarray]:
    """Ensure a decoded WAV chunk matches `input_sample_rate`: resample via the container
    resampler (`sound_loading.resampler`, non-ffmpeg) when declared, or refuse with a
    WebSocket JSON `error` frame (`code: "sample_rate_mismatch"`). Raw PCM16 (`wav_sr is None`)
    is passed through at the announced `input_sample_rate`.
    """
    if wav_sr is None:
        return audio_arr
    runner_in_sr = getattr(state.runner, "input_sample_rate", None)
    if runner_in_sr is None:
        runner_in_sr = state.input_sample_rate
    if runner_in_sr is None or int(wav_sr) == int(runner_in_sr):
        return audio_arr

    cache_path = _runner_cache_path(state.runner, _engine_package(state.engine))
    audio_block = _read_preprocessor_audio_block(cache_path)
    if audio_block is not None and "sound_loading" in audio_block and audio_block["sound_loading"] is not None:
        from neurobrix.core.module.audio.sound_loading import resampled
        from neurobrix.core.module.audio.vlm_sound import loading_of
        loading, _ = loading_of(cache_path)
        if loading.resampler is not None and loading.resampler.get("tool") != "ffmpeg":
            return np.ascontiguousarray(
                resampled(audio_arr, int(wav_sr), int(runner_in_sr), loading.resampler, "duplex_ws"),
                dtype=np.float32,
            )

    send_json(state.sock, state.send_lock, {
        "type": "error",
        "code": "sample_rate_mismatch",
        "message": (
            f"WAV input sample rate {int(wav_sr)} Hz does not match model input_sample_rate "
            f"{int(runner_in_sr)} Hz and no container resampler is declared."
        ),
    })
    return None


def _handle_ws_binary(state: _WsSessionState, payload: bytes) -> None:
    if state.runner is None:
        send_json(state.sock, state.send_lock, {
            "type": "error",
            "code": "session_not_prepared",
            "message": "Send session.prepare before pushing binary audio.",
        })
        return
    audio_arr, wav_sr = decode_audio_payload(payload)
    audio_arr = _normalize_ws_audio_rate(state, audio_arr, wav_sr)
    if audio_arr is None:
        return
    res = _call_worker(state.door, lambda: state.runner.push_unit(audio_waveform=audio_arr), "duplex.push_unit")
    _send_unit_result(state, res, state.binary_audio_default)


def _handle_ws_prepare(state: _WsSessionState, msg: Mapping[str, Any]) -> None:
    state.binary_audio_default = bool(msg.get("binary_audio", False))
    prep_kwargs, duplex_window = _build_prepare_kwargs(msg, state.spool_dir)
    state.runner = _call_worker(
        state.door,
        lambda: state.engine.get_duplex_runner(duplex_window=duplex_window),
        "duplex.get_runner",
    )
    state.runner_closed = False
    prep_res = _call_worker(state.door, lambda: state.runner.prepare(**prep_kwargs), "duplex.prepare")
    facts = resolve_duplex_session_facts(state.runner, state.engine, prep_res)
    state.input_sample_rate = facts["input_sample_rate"]
    ready: Dict[str, Any] = {
        "type": "session.ready",
        "input_sample_rate": facts["input_sample_rate"],
        "output_sample_rate": facts["output_sample_rate"],
        "sample_rate": facts["output_sample_rate"],
        "unit_ms": facts["unit_ms"],
        "first_unit_ms": facts["first_unit_ms"],
    }
    if isinstance(prep_res, Mapping):
        for k, v in prep_res.items():
            if k not in ready and isinstance(v, (str, int, float, bool, type(None), list, dict)):
                ready[k] = v
    send_json(state.sock, state.send_lock, ready)


def _handle_ws_unit_push(state: _WsSessionState, msg: Mapping[str, Any]) -> None:
    if state.runner is None:
        send_json(state.sock, state.send_lock, {
            "type": "error",
            "code": "session_not_prepared",
            "message": "Send session.prepare before unit.push.",
        })
        return
    push_kwargs: Dict[str, Any] = {}
    if msg.get("audio_b64"):
        audio_arr, wav_sr = decode_audio_payload(decode_base64_bytes(str(msg["audio_b64"])))
        audio_arr = _normalize_ws_audio_rate(state, audio_arr, wav_sr)
        if audio_arr is None:
            return
        push_kwargs["audio_waveform"] = audio_arr
    if msg.get("frames_b64"):
        push_kwargs["frame_list"] = decode_frames_b64(msg["frames_b64"])
    if msg.get("text_list") is not None:
        push_kwargs["text_list"] = list(msg["text_list"])
    elif msg.get("text") is not None:
        push_kwargs["text_list"] = [str(msg["text"])]
    direct_keys = ("max_slice_nums", "stack_frames", "generate_audio")
    overrides: Dict[str, Any] = {}
    raw_ov = msg.get("overrides")
    if isinstance(raw_ov, Mapping):
        overrides.update(raw_ov)
    for k, v in msg.items():
        if k in _PUSH_RESERVED_KEYS or k == "overrides" or v is None:
            continue
        if k in direct_keys:
            push_kwargs[k] = v
        else:
            overrides[k] = v
    if overrides:
        push_kwargs["overrides"] = overrides
    res = _call_worker(state.door, lambda: state.runner.push_unit(**push_kwargs), "duplex.push_unit")
    _send_unit_result(state, res, bool(msg.get("binary_audio", state.binary_audio_default)))


def _handle_ws_control(state: _WsSessionState, mtype: str, msg: Mapping[str, Any]) -> bool:
    if mtype == "session.break":
        if state.runner is not None:
            state.runner.set_break_event()
        send_json(state.sock, state.send_lock, {"type": "session.ack", "action": "break"})
        return False
    if mtype == "session.resume":
        if state.runner is not None:
            state.runner.clear_break_event()
        send_json(state.sock, state.send_lock, {"type": "session.ack", "action": "resume"})
        return False
    if mtype == "session.stop":
        if state.runner is not None:
            state.runner.set_session_stop()
        send_json(state.sock, state.send_lock, {"type": "session.ack", "action": "stop"})
        return False
    if mtype == "session.reset":
        if state.runner is None:
            send_json(state.sock, state.send_lock, {
                "type": "error", "code": "session_not_prepared",
                "message": "Send session.prepare before session.reset.",
            })
            return False
        reset_t2w = bool(msg.get("reset_token2wav_cache", True))
        _call_worker(state.door, lambda: state.runner.reset(reset_token2wav_cache=reset_t2w), "duplex.reset")
        send_json(state.sock, state.send_lock, {"type": "session.ack", "action": "reset"})
        return False
    if mtype == "session.close":
        if state.runner is not None and not state.runner_closed:
            _call_worker(state.door, state.runner.close, "duplex.close")
            state.runner_closed = True
        send_json(state.sock, state.send_lock, {"type": "session.closed"})
        send_close(state.sock, state.send_lock, 1000, "session closed")
        return True
    send_json(state.sock, state.send_lock, {
        "type": "error", "code": "unknown_message_type",
        "message": f"Unknown duplex WebSocket message type: {mtype!r}",
    })
    return False


def _dispatch_ws_json(state: _WsSessionState, payload: bytes) -> bool:
    try:
        msg = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        send_json(state.sock, state.send_lock, {"type": "error", "code": "invalid_json", "message": str(exc)})
        return False
    if not isinstance(msg, dict):
        send_json(state.sock, state.send_lock, {"type": "error", "code": "invalid_message", "message": "Expected JSON object."})
        return False
    mtype = str(msg.get("type") or "")
    try:
        if mtype == "session.prepare":
            _handle_ws_prepare(state, msg)
            return False
        if mtype == "unit.push":
            _handle_ws_unit_push(state, msg)
            return False
        return _handle_ws_control(state, mtype, msg)
    except Exception as exc:
        _log.exception("[WS] duplex message %s failed", mtype)
        send_json(state.sock, state.send_lock, {
            "type": "error", "code": "duplex_error", "message": f"{type(exc).__name__}: {exc}",
        })
        return False


def handle_duplex_ws(door, handler) -> None:
    """Upgrade `GET /v1/duplex/ws` and drive one full-duplex session until close."""
    ws_key = _validate_upgrade_headers(handler)
    daemon = door.daemon
    engine = daemon.duplex_engine
    if not _has_duplex_support(door, engine):
        raise errors.ApiError(
            422,
            f"Model {daemon.served_name()!r} does not declare flow.duplex in its container topology.",
            code="duplex_not_supported",
        )
    _acquire_duplex_lock(door)

    state = _WsSessionState(
        door=door,
        engine=engine,
        sock=handler.connection,
        send_lock=threading.Lock(),
        spool_dir=door.spool_root / f"duplex-{int(time.time() * 1e6)}",
    )
    max_frame_bytes = max(64 * 1024 * 1024, int(door.settings.get("http_max_body_mb", 64)) * 1024 * 1024)
    try:
        _send_handshake(handler, ws_key)
        while True:
            opcode, payload = recv_message(state.sock, state.send_lock, max_frame_bytes)
            if opcode == OP_BINARY:
                _handle_ws_binary(state, payload)
            elif _dispatch_ws_json(state, payload):
                break
    except WebSocketClosed:
        _log.debug("[WS] duplex client closed connection")
    except WebSocketProtocolError as exc:
        _log.warning("[WS] protocol error: %s", exc)
        send_close(state.sock, state.send_lock, 1002, str(exc))
    except OSError as exc:
        _log.debug("[WS] connection lost: %s", exc)
    finally:
        if state.runner is not None and not state.runner_closed:
            try:
                _call_worker(door, state.runner.close, "duplex.close")
            except Exception:
                _log.debug("[WS] runner.close() during cleanup failed", exc_info=True)
        shutil.rmtree(state.spool_dir, ignore_errors=True)
        _release_duplex_lock(door)


# -- Half-duplex `/v1/chat/completions` handling --------------------------

def is_half_duplex_request(body: Dict[str, Any]) -> bool:
    if body.get("duplex_mode") is not None:
        return True
    return any(body.get(k) is not None for k in _HALF_DUPLEX_TRIGGER_KEYS)


def _parse_reset_session(body: Dict[str, Any]) -> Tuple[bool, bool]:
    raw = body.get("reset_session")
    default_t2w = bool(body.get("reset_token2wav_cache", True))
    if isinstance(raw, dict):
        return True, bool(raw.get("reset_token2wav_cache", default_t2w))
    return bool(raw), default_t2w


def _extract_half_duplex_chunk(item: Any, runner: Any, engine: Any):
    if isinstance(item, dict):
        text = str(item.get("text") or "")
        audio = item.get("audio")
        if audio is None:
            audio = item.get("audio_pcm16")
        finish_reason = item.get("finish_reason")
    else:
        text = str(getattr(item, "text", "") or "")
        audio = getattr(item, "audio", None)
        if audio is None:
            audio = getattr(item, "audio_pcm16", None)
        finish_reason = getattr(item, "finish_reason", None)
    pcm16 = audio_to_pcm16_bytes(audio)
    sr = resolve_duplex_sample_rate(runner, engine, item)
    return text, pcm16, sr, finish_reason


def _prefill_half_duplex(door, runner, body: Dict[str, Any], session_id: str, spool: Path, parts_of) -> None:
    raw_messages = body.get("messages")
    if not (isinstance(raw_messages, list) and raw_messages):
        return
    text_list: List[str] = []
    frame_list: List[Any] = []
    audio_chunks: List[np.ndarray] = []
    for i, m in enumerate(raw_messages):
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise errors.ApiError(400, f"messages[{i}] needs a valid role", param="messages")
        for part in parts_of(m.get("content"), spool, str(i)):
            ptype = part.get("type") if isinstance(part, Mapping) else None
            if ptype == "text" and part.get("text"):
                text_list.append(str(part["text"]))
            elif ptype == "image" and part.get("path"):
                from PIL import Image
                with Image.open(str(part["path"])) as im:
                    frame_list.append(im.convert("RGB"))
            elif ptype == "audio" and part.get("path"):
                arr, _ = decode_audio_payload(Path(str(part["path"])).read_bytes())
                if arr.size > 0:
                    audio_chunks.append(arr)
    prefill_kwargs: Dict[str, Any] = {
        "session_id": session_id,
        "is_last_chunk": bool(body.get("is_last_chunk", True)),
    }
    if text_list:
        prefill_kwargs["text_list"] = text_list
    if frame_list:
        prefill_kwargs["frame_list"] = frame_list
    if audio_chunks:
        prefill_kwargs["audio_waveform"] = np.concatenate(audio_chunks) if len(audio_chunks) > 1 else audio_chunks[0]
    for k in ("max_slice_nums", "stack_frames", "omni_mode", "use_tts_template", "enable_thinking"):
        if body.get(k) is not None:
            prefill_kwargs[k] = body[k]
    _call_worker(door, lambda: runner.half_duplex_prefill(**prefill_kwargs), "half_duplex.prefill")


def _prefill_only_reply(handler, stream: bool, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if stream:
        sse = handler.start_sse()
        sse.send({
            **meta, "object": "chat.completion.chunk", "prefilled": True,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        })
        sse.done()
        return None
    return {
        **meta, "object": "chat.completion", "prefilled": True,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }


def _build_half_duplex_gen_kwargs(body: Dict[str, Any], session_id: str, want_audio: bool, number_fn) -> Dict[str, Any]:
    gen_kwargs: Dict[str, Any] = {"session_id": session_id, "generate_audio": want_audio}
    overrides: Dict[str, Any] = {}
    max_tokens = number_fn(body, "max_completion_tokens", int, 1) or number_fn(body, "max_tokens", int, 1)
    if max_tokens is not None:
        overrides["max_tokens"] = max_tokens
    if body.get("teacher_forcing") is not None:
        gen_kwargs["teacher_forcing_text"] = str(body["teacher_forcing"])
    if body.get("enable_speculative_snapshot") is not None:
        gen_kwargs["enable_speculative_snapshot"] = bool(body["enable_speculative_snapshot"])
    if body.get("restore_speculative_snapshot") is not None:
        gen_kwargs["restore_speculative_snapshot"] = bool(body["restore_speculative_snapshot"])
    skip = {"teacher_forcing", "enable_speculative_snapshot", "restore_speculative_snapshot", "reset_token2wav_cache", "max_slice_nums", "stack_frames"}
    for k in _HALF_DUPLEX_GEN_KEYS:
        if k not in skip and body.get(k) is not None:
            overrides[k] = body[k]
    if overrides:
        gen_kwargs["overrides"] = overrides
    return gen_kwargs


def _stream_half_duplex(door, handler, runner, engine, gen_kwargs: Dict[str, Any], meta: Dict[str, Any], want_audio: bool) -> None:
    sse = handler.start_sse()
    sse.send({
        **meta, "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    })
    last_finish = "stop"

    def _stream_on_worker():
        nonlocal last_finish
        for item in runner.half_duplex_generate(**gen_kwargs):
            text, pcm16, sr, finish_reason = _extract_half_duplex_chunk(item, runner, engine)
            if finish_reason:
                last_finish = str(finish_reason)
            delta: Dict[str, Any] = {}
            if text:
                delta["content"] = text
            if want_audio and pcm16:
                delta["audio"] = {"data": base64.b64encode(pcm16).decode("ascii"), "sample_rate": sr, "format": "pcm16"}
            if delta:
                sse.send({
                    **meta, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

    _call_worker(door, _stream_on_worker, "half_duplex.generate")
    sse.send({
        **meta, "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": last_finish}],
    })
    sse.done()


def _collect_half_duplex(door, runner, engine, gen_kwargs: Dict[str, Any], meta: Dict[str, Any], want_audio: bool) -> Dict[str, Any]:
    texts: List[str] = []
    audio_parts: List[bytes] = []
    sample_rate: Optional[int] = None
    last_finish = "stop"

    def _collect_on_worker():
        nonlocal sample_rate, last_finish
        for item in runner.half_duplex_generate(**gen_kwargs):
            text, pcm16, sr, finish_reason = _extract_half_duplex_chunk(item, runner, engine)
            if text:
                texts.append(text)
            if want_audio and pcm16:
                audio_parts.append(pcm16)
            if sr is not None:
                sample_rate = sr
            if finish_reason:
                last_finish = str(finish_reason)

    _call_worker(door, _collect_on_worker, "half_duplex.generate")
    message: Dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
    if want_audio and audio_parts:
        message["audio"] = {
            "data": base64.b64encode(b"".join(audio_parts)).decode("ascii"),
            "sample_rate": sample_rate,
            "format": "pcm16",
        }
    return {
        **meta, "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": last_finish}],
    }


def half_duplex_chat_completions(
    door,
    handler,
    body: Dict[str, Any],
    model: str,
    engine,
    *,
    parts_of,
    spool_fn,
    number_fn,
) -> Optional[Dict[str, Any]]:
    duplex_mode = body.get("duplex_mode")
    if duplex_mode is not None and duplex_mode != "half_duplex":
        raise errors.ApiError(
            400,
            f"duplex_mode={duplex_mode!r} is not supported on /v1/chat/completions; use 'half_duplex' here or WebSocket /v1/duplex/ws for full-duplex.",
            param="duplex_mode",
        )
    if not _has_duplex_support(door, engine):
        raise errors.ApiError(
            422,
            f"Model {model!r} does not declare flow.duplex in its container topology.",
            code="duplex_not_supported",
        )
    _acquire_duplex_lock(door)

    session_id = str(body.get("session_id") or "default")
    meta = {"id": f"chatcmpl-hd-{int(time.time() * 1e6)}", "created": int(time.time()), "model": model, "session_id": session_id}
    stream = bool(body.get("stream"))
    do_reset, reset_t2w = _parse_reset_session(body)
    want_audio = bool(body.get("generate_audio", True))
    spool = spool_fn(door, f"hd-{int(time.time() * 1e6)}")

    try:
        runner = _call_worker(door, lambda: engine.get_duplex_runner(), "half_duplex.get_runner")
        if do_reset:
            _call_worker(door, lambda: runner.half_duplex_reset(session_id=session_id, reset_token2wav_cache=reset_t2w), "half_duplex.reset")
        _prefill_half_duplex(door, runner, body, session_id, spool, parts_of)
        if body.get("is_last_chunk") is False:
            return _prefill_only_reply(handler, stream, meta)
        gen_kwargs = _build_half_duplex_gen_kwargs(body, session_id, want_audio, number_fn)
        if stream:
            _stream_half_duplex(door, handler, runner, engine, gen_kwargs, meta, want_audio)
            return None
        return _collect_half_duplex(door, runner, engine, gen_kwargs, meta, want_audio)
    finally:
        shutil.rmtree(spool, ignore_errors=True)
        _release_duplex_lock(door)
