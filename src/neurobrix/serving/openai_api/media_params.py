"""Pure-Python HTTP media-payload decoding and capability validation helpers for serving/openai_api."""
from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any, Dict, Optional

from neurobrix.core.runtime.capabilities import describe_container_capabilities
from neurobrix.serving.openai_api import errors


def served_package(door) -> Any:
    """The served container's package: the loaded engine's, else the one the daemon serves (None before either)."""
    pkg = getattr(getattr(door.daemon, "_engine", None), "package", None)
    if pkg is None and callable(getattr(door.daemon, "served_package", None)):
        pkg = door.daemon.served_package()
    return pkg


def served_capabilities(door) -> Dict[str, Any]:
    """Return cached capability descriptor for the currently served container."""
    engine = getattr(door.daemon, "_engine", None)
    if engine is not None and callable(getattr(engine, "capabilities", None)):
        return engine.capabilities()
    pkg = served_package(door)
    cache_path = getattr(pkg, "cache_path", None) or getattr(pkg, "path", None) or "."
    tpl = engine.chat_template_text() if callable(getattr(engine, "chat_template_text", None)) else None
    tok = getattr(engine, "_tokenizer", None)
    if tok is None and pkg is not None:
        tok = (getattr(pkg, "modules", None) or {}).get("tokenizer")
    return describe_container_capabilities(
        cache_path,
        manifest=getattr(pkg, "manifest", None),
        topology=getattr(pkg, "topology", None),
        defaults=getattr(pkg, "defaults", None),
        chat_template_text=tpl,
        tokenizer=tok,
    )


def spool_data_url(url: Any, spool: Path, *, kind: str, param: str, default_ext: str,
                   name: Optional[str] = None) -> Path:
    """Decode a `data:<kind>/...;base64,...` URL (or `{data, format}` dict for audio) into `spool`, as the file
    `name` (None: the parameter's own)."""
    if kind == "audio" and isinstance(url, dict):
        payload, fmt = url.get("data"), url.get("format")
        if not isinstance(payload, str) or not isinstance(fmt, str) or not fmt.isalnum():
            raise errors.ApiError(400, f"`{param}` needs `data` (base64) and `format` (e.g. wav)", param=param)
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            raise errors.ApiError(400, f"`{param}` is not valid base64", param=param)
        path = spool / f"{name or param}.{fmt}"
        path.write_bytes(raw)
        return path
    if not isinstance(url, str) or not url.startswith("data:"):
        raise errors.unsupported(param, f"only a data URL (data:{kind}/...;base64,...) is accepted")
    head, _, payload = url.partition(",")
    if ";base64" not in head:
        raise errors.ApiError(400, f"`{param}` data URL must be base64-encoded", param=param)
    mime = head[5:].split(";")[0].strip().lower()
    mime_kind, _, mime_sub = mime.partition("/")
    _MIME_EXTS = {
        "x-matroska": ".mkv", "quicktime": ".mov", "x-msvideo": ".avi",
        "x-ms-wmv": ".wmv", "svg+xml": ".svg", "jpeg": ".jpg",
    }
    if mime_sub in _MIME_EXTS:
        suffix = _MIME_EXTS[mime_sub]
    elif mime_sub and mime_sub.isalnum():
        suffix = "." + mime_sub
    elif mime_kind == "video":
        suffix = ".mp4"
    else:
        suffix = default_ext
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise errors.ApiError(400, f"`{param}` is not valid base64", param=param)
    path = spool / f"{name or param}{suffix}"
    path.write_bytes(raw)
    return path


def check_strength(door, params: Dict[str, Any]) -> None:
    """A `strength` the served model reads is a number within its bounds (`latent_conditioning.validate_strength`)."""
    from neurobrix.core.flow.latent_conditioning import validate_strength
    from neurobrix.core.flow.picture_start import zero_is_a_strength
    if params.get("strength") is None:
        return
    pkg = served_package(door)
    zero = zero_is_a_strength(pkg.cache_path, pkg.topology, pkg.manifest["model_name"])
    try:
        params["strength"] = validate_strength(params["strength"], zero=zero)
    except ValueError as exc:
        raise errors.ApiError(400, f"`strength`: {exc}", param="strength") from exc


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
        tasks = stt.get("tasks") or []
        if task_norm not in tasks:
            raise errors.unsupported("task", f"this container does not declare task {task_norm!r}")


def parse_image_edit_params(body: dict, params: dict, number_fn) -> None:
    """Parse Amendment 62 reference-image editing fields from an image generation HTTP body."""
    img_cfg = number_fn(body, "image_guidance_scale", float, 0)
    if img_cfg is not None:
        params["image_cfg"] = img_cfg
    if body.get("reference_guidance") not in (None, ""):
        params["reference_guidance"] = str(body["reference_guidance"])
    if body.get("translate_prompt") is not None:
        val = body["translate_prompt"]
        if not isinstance(val, bool):
            from neurobrix.serving.openai_api import errors
            raise errors.ApiError(400, "`translate_prompt` must be a boolean", param="translate_prompt")
        params["translate_prompt"] = val


def parse_video_multi_n(body: dict, fmt: str, number_fn) -> int:
    """Validate `n` on `/v1/videos/generations` and refuse binary `mp4` with `n > 1` before execution."""
    n = number_fn(body, "n", int, 1) or 1
    if fmt == "mp4" and n > 1:
        from neurobrix.serving.openai_api import errors
        raise errors.ApiError(
            400,
            "`response_format` 'mp4' returns a single binary video and cannot be combined with `n > 1`; use 'b64_json'",
            param="response_format",
        )
    return n


def render_video_generations(door, handler, served, mode, params: dict, fmt: str, n: int, binary_fn, now_fn=None):
    """Render `n` videos from one shared seed (request > container defaults > clock) and return mp4 or b64_json list."""
    import base64
    import time
    from neurobrix.core.runtime.request_options import shared_multi_seed

    pkg = getattr(served, "package", None)
    pkg_defaults = getattr(pkg, "defaults", None) if pkg is not None else None
    if n > 1:
        params["num_images"] = n
        params["seed"] = shared_multi_seed(params.get("seed"), pkg_defaults)
    data = []
    mp4 = b""
    for i in range(n):
        one = {**params, "batch_image_index": i} if n > 1 else dict(params)
        mp4 = binary_fn(door, handler, "/v1/videos/generations", mode, one, ".mp4")
        if fmt != "mp4":
            data.append({"b64_json": base64.b64encode(mp4).decode("ascii"), "mime_type": "video/mp4"})
    if fmt == "mp4":
        return mp4
    return {"created": int((now_fn or time.time)()), "data": data}
