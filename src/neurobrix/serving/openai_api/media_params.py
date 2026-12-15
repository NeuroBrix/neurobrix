"""Pure-Python HTTP media-payload decoding and capability validation helpers for serving/openai_api."""
from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any, Dict, Optional

from neurobrix.core.runtime.capabilities import describe_container_capabilities
from neurobrix.serving.openai_api import errors


def served_capabilities(door) -> Dict[str, Any]:
    """Build the capability descriptor for the currently served container."""
    engine = getattr(door.daemon, "_engine", None)
    pkg = getattr(engine, "package", None)
    if pkg is None and callable(getattr(door.daemon, "served_package", None)):
        pkg = door.daemon.served_package()
    cache_path = getattr(pkg, "cache_path", None) or getattr(pkg, "path", None) or "."
    manifest = getattr(pkg, "manifest", None)
    topology = getattr(pkg, "topology", None)
    defaults = getattr(pkg, "defaults", None)
    tpl = engine.chat_template_text() if callable(getattr(engine, "chat_template_text", None)) else None
    tok = getattr(engine, "_tokenizer", None)
    if tok is None and pkg is not None:
        tok = (getattr(pkg, "modules", None) or {}).get("tokenizer")
    return describe_container_capabilities(
        cache_path,
        manifest=manifest,
        topology=topology,
        defaults=defaults,
        chat_template_text=tpl,
        tokenizer=tok,
    )


def merge_enable_thinking(body: Dict[str, Any]) -> Dict[str, Any]:
    """Merge top-level `enable_thinking` into `chat_template_kwargs` with conflict checking."""
    if "enable_thinking" not in body or body["enable_thinking"] is None:
        return body
    et = body["enable_thinking"]
    if not isinstance(et, bool):
        raise errors.ApiError(400, "`enable_thinking` must be a boolean", param="enable_thinking")
    raw_ctk = body.get("chat_template_kwargs")
    if raw_ctk is not None and not isinstance(raw_ctk, dict):
        raise errors.ApiError(400, "`chat_template_kwargs` must be an object", param="chat_template_kwargs")
    merged_ctk = dict(raw_ctk or {})
    if "enable_thinking" in merged_ctk and merged_ctk["enable_thinking"] != et:
        raise errors.ApiError(
            400,
            "`enable_thinking` disagrees with `chat_template_kwargs.enable_thinking`",
            param="enable_thinking",
        )
    merged_ctk["enable_thinking"] = et
    out = dict(body)
    out["chat_template_kwargs"] = merged_ctk
    return out


def spool_data_url(url: Any, spool: Path, *, kind: str, param: str, default_ext: str) -> Path:
    """Decode a `data:<kind>/...;base64,...` URL and write it into `spool`."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise errors.unsupported(param, f"only a data URL (data:{kind}/...;base64,...) is accepted")
    head, _, payload = url.partition(",")
    if ";base64" not in head:
        raise errors.ApiError(400, f"`{param}` data URL must be base64-encoded", param=param)
    mime_sub = head[5:].split(";")[0].split("/")[-1].strip()
    suffix = "." + mime_sub if mime_sub and mime_sub.isalnum() else default_ext
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise errors.ApiError(400, f"`{param}` is not valid base64", param=param)
    path = spool / f"{param}{suffix}"
    path.write_bytes(raw)
    return path


def spool_audio_payload(val: Any, spool: Path, *, param: str = "reference_audio") -> Path:
    """Decode an audio data URL or `{data, format}` dict and write it into `spool`."""
    if isinstance(val, str):
        return spool_data_url(val, spool, kind="audio", param=param, default_ext=".wav")
    if isinstance(val, dict):
        payload, fmt = val.get("data"), val.get("format")
        if not isinstance(payload, str) or not isinstance(fmt, str) or not fmt.isalnum():
            raise errors.ApiError(400, f"`{param}` needs `data` (base64) and `format` (e.g. wav)", param=param)
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            raise errors.ApiError(400, f"`{param}` is not valid base64", param=param)
        path = spool / f"{param}.{fmt}"
        path.write_bytes(raw)
        return path
    raise errors.ApiError(400, f"`{param}` must be a data URL or {{data, format}} object", param=param)


def validate_strength(body: Dict[str, Any], caps: Dict[str, Any]) -> Optional[float]:
    """Validate optional `strength` in (0.0, 1.0] against container capabilities."""
    val = body.get("strength")
    if val is None:
        return None
    if not (caps.get("controls", {}).get("strength", {}).get("supported")):
        raise errors.unsupported("strength", "this container has no vae_encoder for strength-controlled editing")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise errors.ApiError(400, "`strength` must be a number in (0.0, 1.0]", param="strength")
    f = float(val)
    if not (0.0 < f <= 1.0):
        raise errors.ApiError(400, "`strength` must be in (0.0, 1.0]", param="strength")
    return f


def validate_stt_params(language: Optional[str], task: Optional[str], caps: Dict[str, Any]) -> None:
    """Enforce ZERO FALLBACK HTTP 400 when STT language or translate task is unsupported."""
    stt = caps.get("controls", {}).get("stt") or {}
    if language:
        lang_norm = language.strip().lower()
        if lang_norm == "auto":
            if not stt.get("supports_auto_language"):
                raise errors.unsupported("language", "this container does not declare multilingual language tokens")
        else:
            langs = stt.get("languages") or []
            if not langs or lang_norm not in langs:
                raise errors.unsupported("language", f"language {language!r} is not declared by this container")
    if task:
        task_norm = task.strip().lower()
        if task_norm not in ("transcribe", "translate"):
            raise errors.ApiError(400, "`task` must be transcribe or translate", param="task")
        tasks = stt.get("tasks") or ["transcribe"]
        if task_norm not in tasks:
            raise errors.unsupported("task", f"this container does not declare task {task_norm!r}")
