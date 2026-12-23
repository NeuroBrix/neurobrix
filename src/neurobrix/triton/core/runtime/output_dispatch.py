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
from neurobrix.core.config import get_output_processing
from neurobrix.core.runtime.output_dispatch import container_upscale_factor, upscale_crop, dump_decoded_frames, extract_text, extract_token_count, write_video_h264, default_extension_for_mode, embedding_declaration, get_output_format, png_save_kwargs, save_text, say_frames_delivered  # this file's pure names: one object, shared state


def save_audio(
    outputs: Dict[str, Any],
    output_path: str,
    pkg,
) -> str:
    """Save audio waveform (TTS) or transcription text (STT - falls back to save_text).

    Precedence: a produced WAVEFORM wins. Omni speech requests carry BOTH
    a text transcription (the thinker's answer) and global.output_audio -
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

    from neurobrix.triton.core.module.audio.output_processor import AudioOutputProcessor

    # contract 2.7 (row sample_rate, families tts and multimodal audio output): the written rate is the container's
    # runtime/defaults.json `sample_rate`, refused by name when absent - no flow block rate, no family rate, no literal
    from neurobrix.core.config.container_contract import read_fact
    sample_rate = read_fact(pkg.defaults or {}, "sample_rate", kind=int,
                            where=f"{pkg.manifest.get('model_name') or '?'} runtime/defaults.json")
    AudioOutputProcessor.save_waveform(waveform, output_path, sample_rate)
    return output_path


def final_as_array(final, batch_axis: Optional[int]):
    """The engine's final tensor as a float32 array with the batch axis
    selected (None: the whole batch kept) - the output boundary's container on
    the Triton branch: a library tensor through its own numpy(), an array as is.
    A torch tensor never reaches it (the PyTorch branch's copy reads those) and
    is refused by name."""
    import numpy as np
    from neurobrix.core.runtime.tensor_compat import is_nbx_tensor, is_torch_tensor
    if is_torch_tensor(final):
        raise TypeError("ZERO FALLBACK: a torch tensor reached the Triton branch's output boundary")
    if is_nbx_tensor(final):
        from nbxtensor import DType
        arr = final.to(DType.float32).numpy() if final.nbx_dtype != DType.float32 else final.numpy()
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
    the pad is zero - 2026-08-29 odd-size smoke: 300x200 through HAT
    returned 1216x832, not 1200x800). The scale lookup and the crop
    live HERE, the single point both entry points share
    (D-UPSCALE-SERVING-CROP: the first cut put the scale lookup in the
    CLI, and the warm path shipped padded output while cold cropped).
    Callers pass the orig size they already own; None saves untouched.
    """
    from PIL import Image

    from neurobrix.core.module.output_processor import OutputProcessor

    final = executor.get_final_output(outputs)
    if final is None:
        raise RuntimeError(
            f"ZERO FALLBACK: no image tensor output. Available: "
            f"{[k for k, v in outputs.items() if hasattr(v, 'shape')]}"
        )

    output_cfg = get_output_processing(family)
    batch_axis = output_cfg.get("batch_axis", 0)
    channel_axis = output_cfg.get("channel_axis", 1)
    valid_channels = output_cfg.get("valid_channels", [1, 3, 4])
    bit_depth = output_cfg.get("bit_depth", 8)
    layout = output_cfg.get("layout", "CHW")

    processor = OutputProcessor.from_package(pkg)
    tensor = final_as_array(final, batch_axis)
    if orig_hw is not None:
        tensor = upscale_crop(tensor, orig_hw, container_upscale_factor(pkg))
    tensor = processor.process_array(tensor)

    # save_image only fires when we've already picked image as the output
    # modality, so a "mode_dependent" layout means CHW here.
    if layout in ("CHW", "mode_dependent") and tensor.ndim == 3:
        actual_channel_axis = channel_axis - 1 if batch_axis < channel_axis else channel_axis
        if tensor.shape[actual_channel_axis] in valid_channels:
            tensor = tensor.transpose(1, 2, 0)

    img_np = processor.to_integers(tensor, bit_depth)

    if img_np.shape[-1] == 1:
        img_np = img_np.squeeze(-1)

    # PNG is lossless at every level; the level trades encoder time for file
    # size (1024² RGB on this host: level 6 = 379 ms / 1.36 MB, level 1 =
    # 99 ms / 1.49 MB, 2026-09-05). Read from the family config - a product
    # default, never a constant here.
    Image.fromarray(img_np).save(output_path, **png_save_kwargs(family, output_path))
    return output_path


def save_video(
    outputs: Dict[str, Any],
    output_path: str,
    family: str,
    executor,
    pkg,
) -> str:
    """Save video tensor as H.264/mp4."""

    from neurobrix.core.module.output_processor import OutputProcessor

    final = executor.get_final_output(outputs)
    if final is None:
        raise RuntimeError(
            f"ZERO FALLBACK: no video tensor output. Available: "
            f"{[k for k, v in outputs.items() if hasattr(v, 'shape')]}"
        )

    output_cfg = get_output_processing(family)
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
    tensor = processor.process_array(tensor)

    if layout == "CTHW":
        frames = tensor.transpose(1, 2, 3, 0)
    elif layout == "TCHW":
        frames = tensor.transpose(0, 2, 3, 1)
    else:
        frames = tensor.transpose(1, 2, 3, 0)

    frames_uint8 = processor.to_integers(frames, 8)
    say_frames_delivered(pkg, executor, int(frames_uint8.shape[0]))
    dump_decoded_frames(frames_uint8, output_path)
    write_video_h264(output_path, frames_uint8, fps)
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
    if family == "restorer" or "global.restored_image" in outputs:
        import cv2
        img = outputs.get("global.restored_image")
        if img is None:
            raise RuntimeError("ZERO FALLBACK: restorer produced no global.restored_image to save.")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img)
        return str(output_path)
    if family == "preparer" or "global.prepared_frames" in outputs:
        from neurobrix.core.module.vision.picture_preparation import write_preparation_media
        frames = outputs.get("global.prepared_frames")
        if frames is None:
            raise RuntimeError("ZERO FALLBACK: preparer produced no global.prepared_frames to save.")
        is_video = bool(outputs.get("global.preparation_is_video", False))
        fps = outputs.get("global.preparation_fps")
        return str(write_preparation_media(frames, output_path, fps=fps, is_video=is_video))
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
# Result extraction - for serving JSON-RPC response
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
    (multimodal) families - the serving path threads it (same value as
    global.mode). A text-mode multimodal answer goes through the txt
    extraction like any vlm; without it the serving result carried no
    text at all (raw passthrough), which left multimodal-family VLM
    answers invisible to warm clients (Qwen3-VL class, found by the
    2026-08-10 R29 answer-artifact export).
    """
    fmt = get_output_format(family)
    if fmt == "mode_dependent":
        if mode == "text":
            text = extract_text(outputs, executor)
            tokens = extract_token_count(outputs)
            return {"text": text or "", "tokens": tokens}
        if mode is None:
            # No explicit mode (bench/legacy warm clients - the
            # multimodal family declares default: null by design): if
            # the run produced a text surface it WAS a text-mode run;
            # extract it. Media-mode runs have no text surface, so
            # this stays a strict no-op for them.
            text = extract_text(outputs, executor)
            if text:
                return {"text": text,
                        "tokens": extract_token_count(outputs)}
        # Media modes: raw passthrough - save_output handles them.
        return {"outputs": outputs}

    if fmt == "txt":
        text = extract_text(outputs, executor)
        tokens = extract_token_count(outputs)
        out = {"text": text or "", "tokens": tokens}
        if "global.segments" in outputs:
            out["segments"] = outputs["global.segments"]
        if "global.words" in outputs:
            out["words"] = outputs["global.words"]
        if outputs.get("global.language_detected") is not None:
            out["language"] = outputs["global.language_detected"]
        if outputs.get("global.duration") is not None:
            out["duration"] = outputs["global.duration"]
        return out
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
    # image, video, etc. - raw passthrough, caller saves
    return {"outputs": outputs}


def extract_embeddings(outputs: Dict[str, Any], executor) -> Dict[str, Any]:
    """{embeddings: [[float] per input], dimension, tokens}: the flow's hidden states pooled as the container declares
    (nbxtensor ops/embedding_pool, host math, both engines hand their tensor to the host the same way)."""
    import numpy as np
    from nbxtensor.nn.functional import l2_normalize, pool_hidden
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
