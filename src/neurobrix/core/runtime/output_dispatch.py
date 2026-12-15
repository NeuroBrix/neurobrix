"""
Universal output dispatch - data-driven save/extract based on family YAML.

ONE source of truth for both:
- CLI cold path (cli/commands/run.py)
- Serving warm path (serving/engine.py + serving/server.py)

ZERO HARDCODE: All format/extension decisions read from
config/families/<family>.yml output_processing.output_format and
output.default_extension_per_mode.

ZERO FALLBACK: Unknown family or missing output_format raises explicit
error so a model with malformed family can never silently produce a
wrong-modality file (e.g. .png from STT).
"""

from typing import Any, Dict, Optional
from pathlib import Path

from neurobrix.core.config import get_family_config, get_output_processing
import logging
_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Family format introspection
# ---------------------------------------------------------------------------


def get_output_format(family: str) -> str:
    """
    Resolve canonical output format string for a family.

    Reads `output_processing.output_format` from the family YAML.

    For families where the format depends on runtime mode (e.g.
    multimodal text vs image), the YAML declares
    `output_format: "mode_dependent"` and the caller must pass `mode`
    to `default_extension_for_mode()` instead.

    Returns:
        One of: "txt", "wav", "png", "mp4", "mode_dependent"

    Raises:
        RuntimeError: family unknown or output_format missing
    """
    op = get_output_processing(family)
    fmt = op.get("output_format")
    if not fmt:
        raise RuntimeError(
            f"ZERO FALLBACK: family '{family}' has no output_processing.output_format. "
            f"Add it to config/families/{family}.yml."
        )
    return fmt


#: What each save path below holds on the host per element of the final tensor, read from its code:
#: png / jpg / mp4 - `final_as_array` (float32), then `processor.process_array` / `np.clip` rebinding it,
#: and the `* 255` float32 temporary beside it before `.astype` to 8 (or 16) bits: two float32 copies and
#: the integer image (save_image, save_video); wav - the float32 waveform and its normalised copy, then
#: soundfile's PCM_16 (AudioOutputProcessor.save_waveform); txt - tokens, nothing proportional to a tensor.
_SAVE_FLOAT_COPIES = 2


def host_bytes_per_output_element(family: str) -> int:
    """Host bytes the output boundary holds per element of the run's final tensor, for `family`'s declared
    output format - Prism prices the run's output from it (pytorch/prism/host_footprint.py). A family whose
    format depends on the mode is priced at the dearest of its formats, never a guess at the mode."""
    fmt = get_output_format(family)
    bit_depth = int(get_output_processing(family).get("bit_depth", 8))
    image = _SAVE_FLOAT_COPIES * 4 + max(1, bit_depth // 8)
    per_format = {"txt": 0, "json": 4, "wav": _SAVE_FLOAT_COPIES * 4 + 2, "png": image, "jpg": image, "jpeg": image,
                  "mp4": _SAVE_FLOAT_COPIES * 4 + 1}
    if fmt == "mode_dependent":
        return max(per_format.values())
    if fmt not in per_format:
        raise RuntimeError(f"ZERO FALLBACK: no host pricing for output format {fmt!r} (family {family!r}).")
    return per_format[fmt]


def default_extension_for_mode(family: str, mode: Optional[str] = None) -> str:
    """
    Resolve canonical extension for (family, mode).

    Reads `output.default_extension_per_mode[mode]`. If `mode` is None,
    falls back to `modes.default` then to a derivation from `output_format`.

    Returns:
        Extension WITH leading dot (e.g. ".png", ".wav", ".txt")
    """
    cfg = get_family_config(family)
    ext_map = cfg.get("output", {}).get("default_extension_per_mode", {})
    if mode is None:
        mode = cfg.get("modes", {}).get("default")
    if mode and mode in ext_map:
        return ext_map[mode]
    fmt = get_output_format(family)
    if fmt and fmt != "mode_dependent":
        return f".{fmt}"
    raise RuntimeError(
        f"ZERO FALLBACK: cannot resolve extension for family '{family}' mode '{mode}'. "
        f"Update config/families/{family}.yml output.default_extension_per_mode."
    )


def family_uses_text_warmup(family: str) -> bool:
    """
    Whether a text-only warmup prompt ('warmup', max_tokens=1) is meaningful
    for this family.

    Only LLM benefits from text warmup. Every other family either needs an
    actual modality input (audio for stt/audio_llm, image for vlm/upscaler)
    or has a different runtime path that doesn't respond to a tiny text
    prompt (image/video diffusion, tts, multimodal-strict).
    """
    return family == "llm"


# ---------------------------------------------------------------------------
# Data-driven input validation - replaces hardcoded checks in run.py
# ---------------------------------------------------------------------------


def validate_required_inputs(family: str, args, waived: tuple = ()) -> None:
    """
    Validate that all required CLI flags for the family are provided.

    Reads `inputs.required` from the family YAML. Each entry is a CLI flag
    string (e.g. "--audio", "--prompt", "--input-image"), or a list of flags
    of which one must be given (["--prompt", "--turns"]: a single prompt, or a
    session of turns). The argparse Namespace `args` is checked: dest is
    derived from the flag (--input-image → args.input_image), and the value
    must be non-None and non-empty. An entry naming a flag of `waived` is not
    asked (a prompt-less --explain-plan plans a language model at its context
    window: the prompt's words are not needed to plan it).

    Raises:
        RuntimeError: required flag missing
    """
    cfg = get_family_config(family)
    required = cfg.get("inputs", {}).get("required", [])
    _turns_gate(family, cfg.get("inputs", {}), args)
    for entry in required:
        flags = list(entry) if isinstance(entry, (list, tuple)) else [entry]
        if any(f in waived for f in flags):
            continue
        if not any(getattr(args, _flag_to_dest(f), None) not in (None, "") for f in flags):
            raise RuntimeError(
                f"ZERO FALLBACK: family '{family}' requires {' or '.join(flags)}. "
                f"Provide it on the command line."
            )


def _turns_gate(family: str, inputs: Dict[str, Any], args) -> None:
    """The family's acceptance of --turns, read before its required inputs: a session of turns is the chat path of a
    language model; a family whose YAML names no --turns among its inputs (audio_llm: one request, its audio and a
    prompt; vlm, multimodal) refuses it by name, saying what the family runs on. A --prompt beside the turns is the
    command line's alone to refuse, before the container loads (cli/commands/run.load_turns)."""
    if getattr(args, "turns", None) is None:
        return
    named = []
    for entry in inputs.get("required", []):
        named.extend(entry if isinstance(entry, (list, tuple)) else [entry])
    named.extend(o.get("flag") for o in inputs.get("optional", []) if isinstance(o, dict))
    if "--turns" not in named:
        required = [e if isinstance(e, str) else " or ".join(e) for e in inputs.get("required", [])]
        give = f": give {' and '.join(required)}" if required else ""
        raise RuntimeError(f"ZERO FALLBACK: --turns is the chat path of a language model; family '{family}' runs one "
                           f"request{give}.")


def resolve_mode(family: str, args) -> Optional[str]:
    """
    Resolve runtime mode for the family.

    Cascade:
      1. Explicit --mode (if provided)
      2. Auto-deduce from optional flags via inputs.optional[].triggers_mode
      3. modes.default

    For multimodal_strict families, --mode MUST be explicit (raises if missing).
    """
    cfg = get_family_config(family)
    modes_cfg = cfg.get("modes", {})
    supported = modes_cfg.get("supported", [])
    strict = modes_cfg.get("multimodal_strict", False)
    default = modes_cfg.get("default")

    explicit = getattr(args, "mode", None)
    if explicit and explicit != "auto":
        if explicit == family and supported and explicit not in supported and default:
            # Redundant family-level mode (e.g. --mode image on image family, --mode video on video family):
            # fall through to optional-flag deduction or family default instead of refusing.
            explicit = None
        else:
            if supported and explicit not in supported:
                raise RuntimeError(
                    f"ZERO FALLBACK: --mode '{explicit}' not supported for family '{family}'. "
                    f"Supported: {supported}"
                )
            return explicit

    # Auto-deduce from optional flags
    optional = cfg.get("inputs", {}).get("optional", [])
    for entry in optional:
        if not isinstance(entry, dict):
            continue
        trig = entry.get("triggers_mode")
        if not trig:
            continue
        flag = entry.get("flag")
        if flag and getattr(args, _flag_to_dest(flag), None):
            return trig

    if strict and not default:
        raise RuntimeError(
            f"ZERO FALLBACK: --mode is required for family '{family}'. "
            f"Choices: {supported}."
        )
    return default


def _flag_to_dest(flag: str) -> str:
    """Convert '--input-image' → 'input_image' (argparse dest convention)."""
    return flag.lstrip("-").replace("-", "_")


_FILE_INPUT_FLAGS = ("--audio", "--input-image", "--input-video", "--video", "--reference-audio")
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"})
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})
_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".pcm"})
_REF_AUDIO_ENCODER_HINTS = ("speaker_encoder", "voice_encoder", "reference_audio_encoder", "campplus", "speech_encoder")


def has_reference_audio_encoder(topology: Optional[Dict[str, Any]]) -> bool:
    """Whether a container topology declares a runtime reference-audio / speaker-conditioning encoder component."""
    if not isinstance(topology, dict):
        return False
    flow = topology.get("flow") or {}
    speech = flow.get("speech") if isinstance(flow, dict) else None
    if isinstance(speech, dict):
        if speech.get("reference_audio_encoder") or speech.get("speaker_encoder"):
            return True
    components = topology.get("components")
    if isinstance(components, dict):
        for name, spec in components.items():
            low = str(name).lower()
            role = str((spec or {}).get("role", "")).lower() if isinstance(spec, dict) else ""
            if any(h in low or h in role for h in _REF_AUDIO_ENCODER_HINTS):
                return True
    return False


def _container_supports_image_input(family: str, topology: Optional[Dict[str, Any]]) -> bool:
    """Whether a container of `family` declares image input capability (data-driven from topology)."""
    if family in ("upscaler", "vlm", "multimodal"):
        return True
    if not isinstance(topology, dict):
        return True
    flow = topology.get("flow") or {}
    if isinstance(flow, dict):
        if any(k in flow for k in ("image_input", "img2img", "i2v", "vlm", "conditioning_image")):
            return True
        if isinstance(flow.get("conditioning"), dict) and any(
            k in flow["conditioning"] for k in ("image", "input_image", "image_encoder")
        ):
            return True
    components = topology.get("components")
    if isinstance(components, dict):
        for name in components:
            low = str(name).lower()
            if any(k in low for k in ("image_encoder", "vae_encoder", "vision", "clip_vision")):
                return True
    return False


def route_generic_input(family: str, args, topology: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Route `--input <path>` strictly by the family's declared inputs and the container's topology capabilities
    (zero model-name hardcode). Binds the target flag attribute on `args` and returns the resolved flag name, or None
    when `--input` was not given. Refuses by name on conflict with a specific file flag or unsupported modality."""
    raw = getattr(args, "input", None)
    if not raw:
        return None
    conflicts = [f for f in _FILE_INPUT_FLAGS if getattr(args, _flag_to_dest(f), None)]
    if conflicts:
        raise RuntimeError(
            f"ZERO FALLBACK: --input cannot be combined with {conflicts[0]}; pass one input flag."
        )
    cfg = get_family_config(family)
    inp_cfg = cfg.get("inputs") or {}
    req_flags = []
    for item in inp_cfg.get("required") or []:
        if isinstance(item, str) and item in _FILE_INPUT_FLAGS:
            req_flags.append(item)
        elif isinstance(item, list):
            for alt in item:
                if alt in _FILE_INPUT_FLAGS:
                    req_flags.append(alt)
    opt_flags = [
        entry["flag"] for entry in (inp_cfg.get("optional") or [])
        if isinstance(entry, dict) and entry.get("flag") in _FILE_INPUT_FLAGS
    ]
    candidates = list(dict.fromkeys(req_flags + opt_flags))
    if not candidates:
        raise RuntimeError(
            f"ZERO FALLBACK: --input '{raw}' is not accepted by family '{family}' (no file input declared)."
        )

    # Filter candidates by container capability when topology is available
    eligible = []
    for flag in candidates:
        if flag == "--reference-audio":
            if topology is not None and not has_reference_audio_encoder(topology):
                continue
        elif flag == "--input-image":
            if not _container_supports_image_input(family, topology):
                continue
        elif flag == "--video":
            if getattr(args, "mode", None) != "v2v" and family == "video":
                if not isinstance(topology, dict) or "v2v" not in (topology.get("flow") or {}):
                    continue
        eligible.append(flag)

    if not eligible:
        if "--reference-audio" in candidates:
            raise RuntimeError(
                f"ZERO FALLBACK: --input '{raw}' cannot bind to --reference-audio: this container declares no "
                f"runtime reference-audio encoder (use --voice / --speaker for preset voices)."
            )
        raise RuntimeError(
            f"ZERO FALLBACK: --input '{raw}' is not accepted by this container (family '{family}' "
            f"declares no matching runtime input capability in its topology)."
        )

    target = None
    if len(eligible) == 1:
        target = eligible[0]
    else:
        # Disambiguate multi-modality families (e.g. vlm / multimodal) by explicit mode or file extension
        ext = Path(str(raw)).suffix.lower()
        mode = getattr(args, "mode", None)
        if mode == "audio" and "--audio" in eligible:
            target = "--audio"
        elif ext in _AUDIO_EXTS and "--audio" in eligible:
            target = "--audio"
        elif ext in _VIDEO_EXTS and "--input-video" in eligible:
            target = "--input-video"
        elif ext in _VIDEO_EXTS and "--video" in eligible:
            target = "--video"
        elif ext in _IMAGE_EXTS and "--input-image" in eligible:
            target = "--input-image"
        elif req_flags and req_flags[0] in eligible:
            target = req_flags[0]
        else:
            raise RuntimeError(
                f"ZERO FALLBACK: --input '{raw}' is ambiguous for family '{family}' (accepts {eligible}); "
                f"use a specific flag ({', '.join(eligible)})."
            )

    setattr(args, _flag_to_dest(target), raw)
    return target


# ---------------------------------------------------------------------------
# Save dispatch - used by CLI cold path AND serving warm path
# ---------------------------------------------------------------------------


def resolve_output_path(
    user_output: Optional[str],
    model_name: str,
    family: str,
    mode: Optional[str] = None,
) -> str:
    """
    Resolve final output path with auto-extension and strict mismatch check.

    - If `user_output` is None: auto-name `output_<model>.<ext>`.
    - If `user_output` has the right extension: keep as-is.
    - If `user_output` has a different extension: raise RuntimeError with a
      clear message (Q1 doctrine).
    """
    expected_ext = default_extension_for_mode(family, mode)
    if user_output is None:
        return f"output_{model_name}{expected_ext}"

    # Device sinks (/dev/null, /dev/stdout…) are pass-through: suffixing
    # an extension turns them into unwritable paths ('/dev/null.txt').
    if user_output.startswith("/dev/"):
        return user_output

    p = Path(user_output)
    actual_ext = p.suffix.lower()
    if actual_ext and actual_ext != expected_ext.lower():
        raise RuntimeError(
            f"ZERO FALLBACK: output extension '{actual_ext}' incompatible "
            f"with family '{family}' mode '{mode or 'default'}'. "
            f"Expected '{expected_ext}' (or omit --output for auto extension)."
        )
    if not actual_ext:
        return str(p) + expected_ext
    return user_output


def save_text(
    outputs: Dict[str, Any],
    output_path: str,
    executor,
) -> str:
    """Save text output (LLM, VLM, multimodal-text, audio_llm, stt)."""
    text = extract_text(outputs, executor)
    if text is None:
        raise RuntimeError(
            f"ZERO FALLBACK: no text output to save (no global.transcription, "
            f"no output_tokens). Available keys: {list(outputs.keys())}"
        )
    if output_path.endswith(".json"):
        import json
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"text": text}, f, ensure_ascii=False, indent=2)
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
    return output_path


def container_upscale_factor(pkg):
    """The container's declared scale factor: topology extracted values
    first (the pth route emits it), then the manifest. None when the
    container declares neither - the caller then saves uncropped."""
    for _vals in ((pkg.topology or {}).get("extracted_values")
                  or {}).values():
        if isinstance(_vals, dict) and isinstance(_vals.get("upscale"), int):
            return _vals["upscale"]
    for _k in ("upscale", "scale"):
        _v = (pkg.manifest or {}).get(_k)
        if isinstance(_v, int) and _v > 0:
            return _v
    return None


def png_save_kwargs(family: str, output_path: str) -> Dict[str, Any]:
    """PIL save kwargs for an image file: the PNG zlib level from the family
    config (`output.png_compress_level`), nothing for other formats."""
    if not str(output_path).lower().endswith(".png"):
        return {}
    level = (get_family_config(family).get("output") or {}).get("png_compress_level")
    return {"compress_level": int(level)} if level is not None else {}


def say_frames_delivered(pkg, executor, delivered: int) -> None:
    """Say it out loud when a video carries a different number of frames than
    the request asked for.

    A video model's temporal grid is not the integers: a VAE with temporal
    stride `r` represents `r*k + 1` frames, so a request for 8 on a stride-4
    model becomes 2 latent frames and comes back as 5. Nothing lied - the
    container's own shape contract did the arithmetic - but nothing said it
    either, and a file with five frames answers a question about eight
    (measured 2026-09-16, vitrine: `--num-frames 8` on Wan2.1-T2V-1.3B wrote
    five, in silence). The engine delivers what the grid allows and NAMES the
    difference; it never rewrites the request.
    """
    try:
        asked = (executor.variable_resolver.resolved.get("global.num_frames")
                 if getattr(executor, "variable_resolver", None) is not None else None)
        if asked is None:
            asked = pkg.defaults.get("num_frames")
        asked = int(asked) if asked is not None else None
    except (TypeError, ValueError, AttributeError):
        asked = None
    if asked is not None and delivered != asked:
        _log.warning(f"   [Output] {delivered} frames written, {asked} asked for: this model's VAE "
                   f"represents frames on a temporal grid, and {asked} is not on it. The nearest "
                   f"counts below and above are what it can hold; ask for one of those to get "
                   f"exactly what you asked for.")


EMBEDDING_KEYS = ("output", "pooling", "normalize", "dimension")


def embedding_declaration(executor) -> Dict[str, Any]:
    """The container's own pooling (runtime/defaults.json `embedding`): output, mask (optional), pooling, normalize,
    dimension. Missing or incomplete: refused by name - the engine never chooses a model's pooling."""
    decl = (getattr(executor.pkg, "defaults", None) or {}).get("embedding")
    missing = [k for k in EMBEDDING_KEYS if not isinstance(decl, dict) or k not in decl]
    if missing:
        raise RuntimeError(f"ZERO FALLBACK: this embedding container declares no {', '.join(missing)} in "
                           f"runtime/defaults.json `embedding` - its pooling is the model's, never the engine's")
    return decl


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_tokens(outputs: Dict[str, Any]):
    """Lookup output tokens without booleanising tensors (`or` would fail)."""
    tokens = outputs.get("output_tokens")
    if tokens is None:
        tokens = outputs.get("global.output_tokens")
    return tokens


def extract_text(outputs: Dict[str, Any], executor) -> Optional[str]:
    """Decode tokens to text via executor.modules['tokenizer'], or pass through transcription."""
    transcription = outputs.get("global.transcription")
    if transcription:
        return transcription

    tokens = _get_tokens(outputs)
    if tokens is None:
        return None

    if executor is not None and "tokenizer" in getattr(executor, "modules", {}):
        tokenizer = executor.modules["tokenizer"]
        if hasattr(tokenizer, "decode"):
            ids = tokens if isinstance(tokens, list) else tokens.flatten().tolist()
            text = tokenizer.decode(ids, skip_special_tokens=True)
            # A reply to a prompt the chat template rendered starts after the template's own gap
            # (core/runtime/reply_boundary): the request's chat mode, else the container's, as the processor reads it.
            resolver = getattr(executor, "variable_resolver", None)
            from neurobrix.core.runtime.prompt_length import declared_chat_mode
            if declared_chat_mode(getattr(getattr(executor, "pkg", None), "defaults", None),
                                  resolver.resolved.get("global.chat_mode") if resolver is not None else None):
                from neurobrix.core.runtime.reply_boundary import reply_gap, without_reply_gap
                text = without_reply_gap(text, reply_gap(tokenizer))
            return text

    return str(tokens if isinstance(tokens, list) else tokens.flatten().tolist())


def extract_token_count(outputs: Dict[str, Any]) -> int:
    tokens = _get_tokens(outputs)
    if tokens is None:
        return 0
    if isinstance(tokens, list):
        return len(tokens)
    return int(tokens.shape[-1])


def dump_decoded_frames(frames_uint8, output_path: str) -> None:
    """Write the decoded frames to `NBX_DUMP_DECODED_FRAMES=<dir>`, if armed.

    The last gap between "our compute" and "our output path". A video family's
    frames reach the vendor-correctness cell only through an H.264 file, so a
    disagreement measured on frame 0 could in principle be the writer rather
    than the decode. The encode was already exonerated by argument - both clips
    are h264 at the same size and fps, ours at `-crf 18 -preset medium` against
    the vendor clip's imageio default, and ours is the LARGER file - but an
    argument is not a measurement. This makes the frames themselves available,
    lossless, so the comparison can be taken before any codec touches them.

    Diagnostic, default off. It writes what the engine already computed and
    changes nothing about the run.
    """
    import os
    d = os.environ.get("NBX_DUMP_DECODED_FRAMES")
    if not d:
        return
    import numpy as np
    os.makedirs(d, exist_ok=True)
    stem = os.path.splitext(os.path.basename(output_path))[0]
    npy = os.path.join(d, f"{stem}.frames.npy")
    np.save(npy, np.ascontiguousarray(frames_uint8))
    written = [npy]
    try:                                        # PNG is file I/O at the boundary (R34)
        from PIL import Image
        for i, fr in enumerate(frames_uint8):
            png = os.path.join(d, f"{stem}.frame{i:03d}.png")
            Image.fromarray(fr).save(png)
            written.append(png)
    except Exception as exc:
        _log.debug(f"[decoded-frames] PNGs not written ({exc}); the .npy holds them all")
    _log.debug(f"[decoded-frames] {frames_uint8.shape} {frames_uint8.dtype} -> {d} "
               f"({len(written)} file(s))")


def write_video_h264(output_path: str, frames_uint8, fps: float) -> None:
    """Write video as H.264/mp4 using ffmpeg."""
    import os
    import subprocess
    from neurobrix.core.components.runtime_deps import resolve_ffmpeg_exe

    T, H, W, _ = frames_uint8.shape
    if T <= 0 or H <= 0 or W <= 0:
        raise RuntimeError(
            f"ZERO FALLBACK: cannot encode empty video {output_path!r} "
            f"(shape={tuple(frames_uint8.shape)}, fps={fps})"
        )
    ffmpeg_exe = resolve_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        output_path,
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    _, stderr = proc.communicate(input=frames_uint8.tobytes())
    if proc.returncode != 0:
        err_text = (stderr or b"").decode("utf-8", errors="replace").strip()
        tail = err_text[-600:] if len(err_text) > 600 else err_text
        raise RuntimeError(
            f"ZERO FALLBACK: ffmpeg failed (rc={proc.returncode}) writing {output_path!r} "
            f"({T} frames, {W}x{H}, fps={fps}): {tail}"
        )
    if not str(output_path).startswith("/dev/"):
        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(
                f"ZERO FALLBACK: ffmpeg exited rc=0 but wrote an empty file {output_path!r} "
                f"({T} frames, {W}x{H}, fps={fps})"
            )
