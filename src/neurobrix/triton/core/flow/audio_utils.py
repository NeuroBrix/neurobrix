"""
Audio Flow Utilities — Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations
import nbxtensor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from neurobrix.core.flow.base import FlowContext
from neurobrix.core.flow.audio_utils import log, crop_waveform_to_content_ratio  # this file's pure names: one object, shared state


def preprocess_text_input(ctx: FlowContext) -> None:
    """Tokenize text prompt for TTS/LLM-audio models."""
    prompt = ctx.variable_resolver.resolved.get("global.prompt")
    if prompt is None:
        raise RuntimeError(
            "ZERO FALLBACK: TTS model requires global.prompt.\n"
            "Use --prompt <text> to provide text input."
        )

    # Apply TTS prompt template if configured
    tts_template = ctx.pkg.defaults.get("tts_prompt_template")
    if tts_template and "{text}" in tts_template:
        prompt = tts_template.format(text=prompt)

    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: TTS model requires tokenizer module.")

    device = ctx.primary_device

    # LLM-style tokenization
    add_special = tts_template is None
    import numpy as np
    from neurobrix.core.runtime.resolution.variable_resolver import to_engine_container
    try:
        ids = tokenizer.encode(prompt, add_special_tokens=add_special)
    except TypeError:
        ids = tokenizer.encode(prompt)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]

    # A library tensor on the primary device (the PyTorch branch's copy places a the vendor reference one).
    def _place(arr):
        t = to_engine_container(np.ascontiguousarray(arr), ctx.mode)
        if isinstance(device, str) and ":" in device:
            idx = int(device.split(":")[1])
            if t.device.kind == "cpu" or idx != t.device.index:
                t = t.to_device(idx)
        return t
    ids_arr = np.asarray([ids], dtype=np.int64)
    input_ids = _place(ids_arr)
    attention_mask = _place(np.ones_like(ids_arr))

    ctx.variable_resolver.resolved["global.input_ids"] = input_ids
    ctx.variable_resolver.resolved["input_ids"] = input_ids
    ctx.variable_resolver.resolved["global.attention_mask"] = attention_mask
    ctx.variable_resolver.resolved["attention_mask"] = attention_mask


def postprocess_text_output(ctx: FlowContext) -> None:
    """Decode generated token IDs to text."""
    generated_ids = ctx.variable_resolver.resolved.get("global.generated_token_ids")
    if generated_ids is None:
        return

    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is not None:
        from neurobrix.triton.core.module.audio.output_processor import AudioOutputProcessor
        text = AudioOutputProcessor.decode_tokens(generated_ids, tokenizer)
    else:
        text = str(generated_ids)

    ctx.variable_resolver.resolved["global.transcription"] = text
    log.debug(f"   [Output] Transcription: {text[:100]}{'...' if len(text) > 100 else ''}")


def postprocess_audio_output(ctx: FlowContext) -> None:
    """Process TTS output: decode audio tokens or store raw waveform."""
    defaults = ctx.pkg.defaults
    audio_output_type = defaults.get("audio_output_type")
    generated_ids = ctx.variable_resolver.resolved.get("global.generated_token_ids")

    # Read-and-clear the per-request content fraction so a stale ratio cannot
    # crop a later warm-mode request routed through a different model (R30:
    # the kokoro stage sets this in both modes; both must consume it).
    content_ratio = ctx.variable_resolver.resolved.pop("global.audio_content_ratio", None)

    if audio_output_type == "snac_tokens" and generated_ids and isinstance(generated_ids, list):
        audio_token_start = defaults.get("audio_token_start")
        if audio_token_start is None:
            raise RuntimeError("ZERO FALLBACK: audio_token_start missing from defaults.json.")
        vocab_size = defaults.get("vocab_size")
        if vocab_size is None:
            raise RuntimeError("ZERO FALLBACK: vocab_size missing from defaults.json.")

        # Zero Outsider (ZO-0): if the SNAC codec is BUILT into the .nbx as a
        # `codec.decoder` component, the flow handler runs it as a proper stage
        # (via _execute_component — needed for symbolic-shape + in-graph randn
        # setup). Skip the vendor `snac` decode here; the flow binds global.output_audio.
        if "codec.decoder" in ctx.executors:
            return

        # The vendor SNAC package is a the vendor reference model: the Triton branch never runs it.
        raise RuntimeError(
            "ZERO FALLBACK: this container declares SNAC audio tokens but carries no `codec.decoder` component; the "
            "Triton branch decodes audio tokens only with the codec built into the container. Remedy: the corrected "
            "container with its codec built in, or run this one with --compiled.")

    # Raw waveform output: the decoder's library tensor, kept as it is (the output
    # boundary reads it). Shape is read WITHOUT converting, so only the matching
    # waveform is materialised — non-waveform outputs are never copied.
    def _wave_shape(val):
        return tuple(getattr(val, "shape", ()) or ())

    def _engine_wave(val):
        from neurobrix.core.runtime.tensor_compat import is_tensor
        if is_tensor(val):
            return val
        return None

    waveform = None
    resolved = ctx.variable_resolver.resolved
    for key in ["codec.decoder.output_0", "decoder.output_0", "global.output_audio"]:
        val = resolved.get(key)
        sh = _wave_shape(val)
        if len(sh) >= 2 and sh[-1] > 1000:
            waveform = _engine_wave(val)
            if waveform is not None:
                break

    if waveform is None:
        for val in resolved.values():
            sh = _wave_shape(val)
            if len(sh) == 3 and sh[1] == 1 and sh[2] > 1000:
                waveform = _engine_wave(val)
                if waveform is not None:
                    break

    if waveform is not None:
        waveform = crop_waveform_to_content_ratio(waveform, content_ratio)
        # CLI handles the actual save — see comment in SNAC branch above.
        ctx.variable_resolver.resolved["global.output_audio"] = waveform


def find_model_config_path(ctx: FlowContext) -> Path:
    """Find model config path from NBX container.

    Prioritizes modules/processor (has preprocessor_config.json for audio models)
    over modules/tokenizer.
    """
    nbx_path = Path(ctx.nbx_path_str)
    # Processor first (has preprocessor_config.json for mel extraction)
    for subdir in ["modules/processor", "modules/tokenizer"]:
        candidate = nbx_path / subdir
        if candidate.exists():
            return candidate
    # Removed: legacy absolute-path fallback to `topology.components.path`.
    # That field held the build-host absolute snapshot location and is no
    # longer present in correctly-built containers. Audio models without
    # an embedded `modules/processor` directory must be re-imported with
    # the current builder which embeds `preprocessor_config.json`.
    raise RuntimeError(
        "Cannot find model config path. Expected `modules/processor/` "
        "or `modules/tokenizer/` inside the .nbx. Re-import the model "
        "with the current builder which embeds these directories."
    )


def get_component_input_shape(
    ctx: FlowContext, comp_name: Optional[str],
) -> Optional[Tuple[int, ...]]:
    """Read first input tensor shape from component's graph (DATA-DRIVEN)."""
    if comp_name is None:
        return None
    executor = ctx.executors.get(comp_name)
    if executor is None:
        return None
    dag = getattr(executor, '_dag', None)
    if dag is None:
        return None
    for tid, spec in dag.get("tensors", {}).items():
        is_input = (
            spec.get("type") == "input"
            or spec.get("input_name") is not None
            or tid.startswith("input::")
        )
        if is_input:
            shape = spec.get("shape", [])
            resolved = []
            for dim in shape:
                if isinstance(dim, dict):
                    resolved.append(dim.get("trace_value", dim.get("trace", 0)))
                elif isinstance(dim, int):
                    resolved.append(dim)
                else:
                    resolved.append(0)
            return tuple(resolved)
    return None


def get_embed_weight(ctx: FlowContext, comp_name: str) -> Optional[nbxtensor.Tensor]:
    """Get embedding weight for weight-tied logits or text→embedding conversion."""
    executor = ctx.executors.get(comp_name)
    if executor is not None:
        for key in executor._weights:
            if "token_embed" in key or "embed" in key:  # NeuroTax standard
                return executor._weights[key]
    embed_executor = ctx.executors.get("embed_tokens")
    if embed_executor is not None:
        for key in embed_executor._weights:
            if "weight" in key or "embed" in key:
                return embed_executor._weights[key]
    return None
