"""
Universal output dispatch — data-driven save/extract based on family YAML.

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
#: png / jpg / mp4 — `final_as_array` (float32), then `processor.process_array` / `np.clip` rebinding it,
#: and the `* 255` float32 temporary beside it before `.astype` to 8 (or 16) bits: two float32 copies and
#: the integer image (save_image, save_video); wav — the float32 waveform and its normalised copy, then
#: soundfile's PCM_16 (AudioOutputProcessor.save_waveform); txt — tokens, nothing proportional to a tensor.
_SAVE_FLOAT_COPIES = 2


def host_bytes_per_output_element(family: str) -> int:
    """Host bytes the output boundary holds per element of the run's final tensor, for `family`'s declared
    output format — Prism prices the run's output from it (pytorch/prism/host_footprint.py). A family whose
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
# Data-driven input validation — replaces hardcoded checks in run.py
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


# ---------------------------------------------------------------------------
# Save dispatch — used by CLI cold path AND serving warm path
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
    text = _extract_text(outputs, executor)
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


def save_audio(
    outputs: Dict[str, Any],
    output_path: str,
    pkg,
) -> str:
    """Save audio waveform (TTS) or transcription text (STT — falls back to save_text).

    Precedence: a produced WAVEFORM wins. Omni speech requests carry BOTH
    a text transcription (the thinker's answer) and global.output_audio —
    the STT text fallthrough only applies when no waveform exists."""
    waveform = outputs.get("global.output_audio")
    if waveform is None:
        transcription = outputs.get("global.transcription")
        if transcription:
            return save_text(outputs, output_path, executor=None)
    if waveform is None:
        raise RuntimeError(
            f"ZERO FALLBACK: no audio output to save (no global.output_audio). "
            f"Available keys: {list(outputs.keys())}"
        )

    from neurobrix.core.module.audio.output_processor import AudioOutputProcessor

    audio_cfg = get_output_processing("tts")
    _flow = pkg.topology.get("flow", {})
    flow_sr = (
        _flow.get("audio", {}).get("sample_rate")
        # Generative-speech contract (omni lineage): the vocoder's rate
        # is declared in topology.flow.speech.vocoder — same data-driven
        # source, different flow block.
        or _flow.get("speech", {}).get("vocoder", {}).get("sample_rate")
    )
    sample_rate = (
        flow_sr
        or pkg.defaults.get("sample_rate")
        or audio_cfg.get("sample_rate")
        or 24000
    )
    AudioOutputProcessor.save_waveform(waveform, output_path, sample_rate)
    return output_path


def _container_upscale_factor(pkg):
    """The container's declared scale factor: topology extracted values
    first (the pth route emits it), then the manifest. None when the
    container declares neither — the caller then saves uncropped."""
    for _vals in ((pkg.topology or {}).get("extracted_values")
                  or {}).values():
        if isinstance(_vals, dict) and isinstance(_vals.get("upscale"), int):
            return _vals["upscale"]
    for _k in ("upscale", "scale"):
        _v = (pkg.manifest or {}).get(_k)
        if isinstance(_v, int) and _v > 0:
            return _v
    return None


def final_as_array(final, batch_axis: Optional[int]):
    """The engine's final tensor as a float32 array with the batch axis
    selected (None: the whole batch kept) — the output boundary's container:
    a torch tensor (ATen branch) through .cpu(), an NBXTensor (Triton branch)
    through its own numpy(), an array as is. Never imports torch on the Triton
    branch (R33)."""
    import numpy as np
    from neurobrix.core.runtime.tensor_compat import is_torch_tensor
    if is_torch_tensor(final):
        import torch
        t = (final if batch_axis is None else torch.select(final, batch_axis, 0)).detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return np.ascontiguousarray(t.numpy(), dtype=np.float32)
    if hasattr(final, "nbx_dtype"):
        from nbxtensor.dtype.nbx_dtype import NBXDtype
        arr = final.to(NBXDtype.float32).numpy() if final.nbx_dtype != NBXDtype.float32 else final.numpy()
    else:
        arr = np.asarray(final)
    return np.ascontiguousarray(arr if batch_axis is None else np.take(arr, 0, axis=batch_axis), dtype=np.float32)


def save_image(
    outputs: Dict[str, Any],
    output_path: str,
    family: str,
    executor,
    pkg,
    orig_hw=None,
) -> str:
    """Save image tensor (image, multimodal-image, upscaler, vlm-with-image-out).

    ``orig_hw=(H, W)``: the ORIGINAL input size, before window padding.
    The upscaler contract is input x scale exactly; the input processor
    reflect-pads to the model's window alignment, and without the crop
    the pad's mirrored rows shipped in the user's image whenever the
    input was not window-aligned (invisible at the 448 gate size where
    the pad is zero — 2026-08-29 odd-size smoke: 300x200 through HAT
    returned 1216x832, not 1200x800). The scale lookup and the crop
    live HERE, the single point both entry points share
    (D-UPSCALE-SERVING-CROP: the first cut put the scale lookup in the
    CLI, and the warm path shipped padded output while cold cropped).
    Callers pass the orig size they already own; None saves untouched.
    """
    import numpy as np
    from PIL import Image

    from neurobrix.core.module.output_processor import OutputProcessor

    final = executor.get_final_output(outputs)
    if final is None:
        raise RuntimeError(
            f"ZERO FALLBACK: no image tensor output. Available: "
            f"{[k for k, v in outputs.items() if hasattr(v, 'shape')]}"
        )

    output_cfg = get_output_processing(family)
    output_range = pkg.defaults.get("output_range", output_cfg.get("output_range", [-1.0, 1.0]))
    batch_axis = output_cfg.get("batch_axis", 0)
    channel_axis = output_cfg.get("channel_axis", 1)
    valid_channels = output_cfg.get("valid_channels", [1, 3, 4])
    bit_depth = output_cfg.get("bit_depth", 8)
    layout = output_cfg.get("layout", "CHW")

    processor = OutputProcessor.from_package(pkg)
    tensor = final_as_array(final, batch_axis)
    if orig_hw is not None and tensor.ndim == 3:
        _scale = _container_upscale_factor(pkg)
        if _scale:
            _ch, _cw = int(orig_hw[0]) * _scale, int(orig_hw[1]) * _scale
            if tensor.shape[-2] >= _ch and tensor.shape[-1] >= _cw:
                tensor = tensor[..., :_ch, :_cw]
    tensor = processor.process_array(tensor, output_range)
    tensor = np.clip(tensor, 0, 1)

    # save_image only fires when we've already picked image as the output
    # modality, so a "mode_dependent" layout means CHW here.
    if layout in ("CHW", "mode_dependent") and tensor.ndim == 3:
        actual_channel_axis = channel_axis - 1 if batch_axis < channel_axis else channel_axis
        if tensor.shape[actual_channel_axis] in valid_channels:
            tensor = tensor.transpose(1, 2, 0)

    if bit_depth == 16:
        img_np = (tensor * np.float32(65535)).astype(np.uint16)
    else:
        img_np = (tensor * np.float32(255)).astype(np.uint8)

    if img_np.shape[-1] == 1:
        img_np = img_np.squeeze(-1)

    # PNG is lossless at every level; the level trades encoder time for file
    # size (1024² RGB on this host: level 6 = 379 ms / 1.36 MB, level 1 =
    # 99 ms / 1.49 MB, 2026-09-05). Read from the family config — a product
    # default, never a constant here.
    Image.fromarray(img_np).save(output_path, **png_save_kwargs(family, output_path))
    return output_path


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
    model becomes 2 latent frames and comes back as 5. Nothing lied — the
    container's own shape contract did the arithmetic — but nothing said it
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


def save_video(
    outputs: Dict[str, Any],
    output_path: str,
    family: str,
    executor,
    pkg,
) -> str:
    """Save video tensor as H.264/mp4."""
    import numpy as np

    from neurobrix.core.module.output_processor import OutputProcessor

    final = executor.get_final_output(outputs)
    if final is None:
        raise RuntimeError(
            f"ZERO FALLBACK: no video tensor output. Available: "
            f"{[k for k, v in outputs.items() if hasattr(v, 'shape')]}"
        )

    output_cfg = get_output_processing(family)
    output_range = pkg.defaults.get("output_range", output_cfg.get("output_range", [-1.0, 1.0]))
    batch_axis = output_cfg.get("batch_axis", 0)
    layout = output_cfg.get("layout", "CTHW")
    # The frame rate is the model's: the request's (`--fps`), else the container's; the family file holds none, and a
    # container that declares none is refused by name here, where the file is written.
    from neurobrix.core.runtime_values import resolve as _resolve_runtime
    _asked_fps = (executor.variable_resolver.resolved.get("global.fps")
                  if getattr(executor, "variable_resolver", None) is not None else None)
    fps = _resolve_runtime(
        "fps", container=pkg.defaults,
        extra=[("request --fps", _asked_fps)],
        why=f"It sets the frame rate of the {family} video written for container "
            f"{pkg.manifest.get('model_name') or '?'!r}.")

    processor = OutputProcessor.from_package(pkg)
    tensor = final_as_array(final, batch_axis)
    tensor = processor.process_array(tensor, output_range)
    tensor = np.clip(tensor, 0, 1)

    if layout == "CTHW":
        frames = tensor.transpose(1, 2, 3, 0)
    elif layout == "TCHW":
        frames = tensor.transpose(0, 2, 3, 1)
    else:
        frames = tensor.transpose(1, 2, 3, 0)

    frames_uint8 = (frames * np.float32(255)).astype(np.uint8)
    say_frames_delivered(pkg, executor, int(frames_uint8.shape[0]))
    _dump_decoded_frames(frames_uint8, output_path)
    _write_video_h264(output_path, frames_uint8, fps)
    return output_path


def save_output(
    outputs: Dict[str, Any],
    output_path: str,
    family: str,
    executor,
    pkg,
    mode: Optional[str] = None,
    orig_hw=None,
) -> str:
    """
    Universal save entry point. Dispatches based on family output_format.

    Used by both CLI cold path and serving warm path.
    """
    fmt = get_output_format(family)
    if fmt == "mode_dependent":
        ext = default_extension_for_mode(family, mode)
        fmt = ext.lstrip(".")

    if fmt == "json":
        return save_embeddings(outputs, output_path, executor)
    if fmt == "txt":
        return save_text(outputs, output_path, executor)
    if fmt == "wav":
        return save_audio(outputs, output_path, pkg)
    if fmt in ("png", "jpg", "jpeg"):
        return save_image(outputs, output_path, family, executor, pkg,
                          orig_hw=orig_hw)
    if fmt == "mp4":
        return save_video(outputs, output_path, family, executor, pkg)

    raise RuntimeError(
        f"ZERO FALLBACK: unknown output_format '{fmt}' for family '{family}'."
    )


# ---------------------------------------------------------------------------
# Result extraction — for serving JSON-RPC response
# ---------------------------------------------------------------------------


def extract_result(
    outputs: Dict[str, Any],
    family: str,
    executor,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build serialization-friendly result dict from raw executor outputs.

    For text-output families (llm, vlm, multimodal-text, audio_llm, stt):
    returns {text, tokens}. For wav-output families (tts): returns
    {waveform_present: True} (caller then calls save_output to file).
    For image/video: returns {outputs} (caller saves to file).

    `mode`: the request's generation mode for mode_dependent
    (multimodal) families — the serving path threads it (same value as
    global.mode). A text-mode multimodal answer goes through the txt
    extraction like any vlm; without it the serving result carried no
    text at all (raw passthrough), which left multimodal-family VLM
    answers invisible to warm clients (Qwen3-VL class, found by the
    2026-08-10 R29 answer-artifact export).
    """
    fmt = get_output_format(family)
    if fmt == "mode_dependent":
        if mode == "text":
            text = _extract_text(outputs, executor)
            tokens = _extract_token_count(outputs)
            return {"text": text or "", "tokens": tokens}
        if mode is None:
            # No explicit mode (bench/legacy warm clients — the
            # multimodal family declares default: null by design): if
            # the run produced a text surface it WAS a text-mode run;
            # extract it. Media-mode runs have no text surface, so
            # this stays a strict no-op for them.
            text = _extract_text(outputs, executor)
            if text:
                return {"text": text,
                        "tokens": _extract_token_count(outputs)}
        # Media modes: raw passthrough — save_output handles them.
        return {"outputs": outputs}

    if fmt == "txt":
        text = _extract_text(outputs, executor)
        tokens = _extract_token_count(outputs)
        return {"text": text or "", "tokens": tokens}
    if fmt == "json":
        return extract_embeddings(outputs, executor)
    if fmt == "wav":
        transcription = outputs.get("global.transcription")
        if transcription:
            return {"transcription": transcription}
        waveform = outputs.get("global.output_audio")
        if waveform is not None:
            return {"outputs": outputs, "waveform_present": True}
        return {"outputs": outputs}
    # image, video, etc. — raw passthrough, caller saves
    return {"outputs": outputs}


EMBEDDING_KEYS = ("output", "pooling", "normalize", "dimension")


def embedding_declaration(executor) -> Dict[str, Any]:
    """The container's own pooling (runtime/defaults.json `embedding`): output, mask (optional), pooling, normalize,
    dimension. Missing or incomplete: refused by name — the engine never chooses a model's pooling."""
    decl = (getattr(executor.pkg, "defaults", None) or {}).get("embedding")
    missing = [k for k in EMBEDDING_KEYS if not isinstance(decl, dict) or k not in decl]
    if missing:
        raise RuntimeError(f"ZERO FALLBACK: this embedding container declares no {', '.join(missing)} in "
                           f"runtime/defaults.json `embedding` — its pooling is the model's, never the engine's")
    return decl


def extract_embeddings(outputs: Dict[str, Any], executor) -> Dict[str, Any]:
    """{embeddings: [[float] per input], dimension, tokens}: the flow's hidden states pooled as the container declares
    (nbxtensor ops/embedding_pool, host math, both engines hand their tensor to the host the same way)."""
    import numpy as np
    from nbxtensor.ops.embedding_pool import l2_normalize, pool_hidden
    decl = embedding_declaration(executor)
    if decl["output"] not in outputs:
        raise RuntimeError(f"ZERO FALLBACK: the flow left no {decl['output']!r} (the container's embedding output); "
                           f"it left {sorted(outputs)[:12]}")
    hidden = final_as_array(outputs[decl["output"]], None)
    if hidden.ndim != 3 or hidden.shape[-1] != int(decl["dimension"]):
        raise RuntimeError(f"ZERO FALLBACK: {decl['output']} is {list(hidden.shape)}, not [B, T, "
                           f"{decl['dimension']}] (the container's dimension)")
    mask = (final_as_array(outputs[decl["mask"]], None) if decl.get("mask") else np.ones(hidden.shape[:2], dtype=np.float32))
    vectors = pool_hidden(hidden, mask, decl["pooling"])
    if decl["normalize"]:
        vectors = l2_normalize(vectors)
    return {"embeddings": vectors.tolist(), "dimension": int(decl["dimension"]),
            "tokens": int(np.asarray(mask).astype(bool).sum())}


def save_embeddings(outputs: Dict[str, Any], output_path: str, executor) -> str:
    import json
    result = extract_embeddings(outputs, executor)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result), encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_tokens(outputs: Dict[str, Any]):
    """Lookup output tokens without booleanising tensors (`or` would fail)."""
    tokens = outputs.get("output_tokens")
    if tokens is None:
        tokens = outputs.get("global.output_tokens")
    return tokens


def _extract_text(outputs: Dict[str, Any], executor) -> Optional[str]:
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


def _extract_token_count(outputs: Dict[str, Any]) -> int:
    tokens = _get_tokens(outputs)
    if tokens is None:
        return 0
    if isinstance(tokens, list):
        return len(tokens)
    return int(tokens.shape[-1])


def _dump_decoded_frames(frames_uint8, output_path: str) -> None:
    """Write the decoded frames to `NBX_DUMP_DECODED_FRAMES=<dir>`, if armed.

    The last gap between "our compute" and "our output path". A video family's
    frames reach the vendor-correctness cell only through an H.264 file, so a
    disagreement measured on frame 0 could in principle be the writer rather
    than the decode. The encode was already exonerated by argument — both clips
    are h264 at the same size and fps, ours at `-crf 18 -preset medium` against
    the vendor clip's imageio default, and ours is the LARGER file — but an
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


def _write_video_h264(output_path: str, frames_uint8, fps: float) -> None:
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
