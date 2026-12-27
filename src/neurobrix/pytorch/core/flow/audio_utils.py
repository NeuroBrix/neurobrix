"""
Audio Flow Utilities - Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional
from neurobrix.core.flow.base import FlowContext
from neurobrix.core.flow.conversation import sounds_of
from neurobrix.core.flow.audio_utils import log, get_component_input_shape, model_config_path  # this file's pure names: one object, shared state
from neurobrix.core.module.audio import mel_dsp


def fit_features_to_build(feats, input_shape, preprocessing: str):
    """Audio features zero-padded on the time axis where the first stage's graph freezes it
    (`mel_dsp.frozen_dim_padding`: a symbolic dim keeps the input's length, a longer input than a frozen
    dim or a feature axis that differs from the graph's is refused)."""
    import torch
    for dim_idx, pad in enumerate(mel_dsp.frozen_dim_padding(tuple(feats.shape), input_shape, preprocessing) or ()):
        if pad:
            pad_shape = list(feats.shape)
            pad_shape[dim_idx] = pad
            feats = torch.cat([feats, torch.zeros(pad_shape, device=feats.device, dtype=feats.dtype)], dim=dim_idx)
    return feats


def _extract_audio_features(ctx: FlowContext, audio_path, front: dict, input_shape, device, dtype):
    """Extract single-window or chunked long-form audio features fitted to `input_shape`, by the container's
    front end `front` (`mel_dsp.audio_front_end`)."""
    import os as _os_sw
    import numpy as _np_sw
    import torch
    preprocessing = front["type"]

    def _to_device(feats_np):
        return torch.from_numpy(_np_sw.ascontiguousarray(feats_np)).to(device=device, dtype=dtype)

    ctx._audio_windows = None
    features = valid = None
    flow_type = ctx.pkg.topology.get("flow", {}).get("type")
    # Audio-LLM long-form (D-AUDIOLLM-LONGFORM): the whisper-class encoder
    # of an audio_llm flow sees every fixed 30 s window of the recording;
    # the flow runs encoder + projector per window and concatenates the
    # embeddings in order (the vendor contract, one BEGIN_AUDIO). The
    # windows live on `ctx._audio_windows`; window 0 is bound below as
    # the classic single-window input.
    if preprocessing == "whisper_mel" and flow_type == "audio_llm" and _os_sw.environ.get("NBX_DISABLE_STT_CHUNKING") != "1":
        wins = mel_dsp.fixed_window_mels(str(audio_path), front)
        if wins is not None:
            ctx._audio_windows = [fit_features_to_build(_to_device(w[None]), input_shape, preprocessing) for w in wins]
            features = ctx._audio_windows[0]
    if features is None:
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        feats_np, valid = mel_dsp.extract_features_np(front, str(audio_path), input_shape)
        features = _to_device(feats_np)
    features = fit_features_to_build(features, input_shape, preprocessing)
    return features, mel_dsp.time_extent(features.shape, preprocessing) if valid is None else valid


def preprocess_audio_input(
    ctx: FlowContext, audio_config: Dict, stages: List[Dict], sound: Optional[str] = None,
) -> None:
    """Load the `sound` (None: the request's one, `--audio`) and extract features. Input shape read from graph (DATA-DRIVEN)."""
    import torch  # the ATen branch's flows are the callers
    input_config = audio_config.get("input", {})
    audio_path = sound or ctx.variable_resolver.resolved.get("global.audio_path")
    if audio_path is None:
        raise RuntimeError(
            "ZERO FALLBACK: Audio model requires global.audio_path.\n"
            "Use --audio <path> to provide an audio file."
        )

    variable = input_config.get("variable", "global.input_features")
    device = torch.device(ctx.primary_device)

    # Read expected input shape from first stage's graph (DATA-DRIVEN)
    first_comp = stages[0]["component"] if stages else None
    dtype = ctx.compute_dtype(first_comp)   # the features are the first stage's input
    input_shape = get_component_input_shape(ctx, first_comp)
    front = mel_dsp.front_end_for(model_config_path(ctx.nbx_path_str), sounds_of(ctx.variable_resolver.resolved))
    preprocessing = front["type"]

    log.debug(f"   [Audio] Loading: {audio_path}")
    if input_shape:
        log.debug(f"   [Audio] Expected input shape: {input_shape}")

    features, valid_extent = _extract_audio_features(ctx, audio_path, front, input_shape, device, dtype)

    log.debug("%s", f"   [Audio] Features: {features.shape} ({preprocessing})"
                     + (f" (long-form: {len(ctx._audio_windows)} fixed windows)" if getattr(ctx, "_audio_windows", None) else ""))

    # Bind to variable resolver
    ctx.variable_resolver.resolved[variable] = features
    short_key = variable.split(".")[-1] if "." in variable else variable
    ctx.variable_resolver.resolved[short_key] = features

    # Bind audio length for models that need it
    length_tensor = torch.tensor([valid_extent], dtype=torch.long, device=features.device)
    for key in ["global.audio_signal_length", "audio_signal_length", "global.length", "length"]:
        ctx.variable_resolver.resolved[key] = length_tensor


def preprocess_text_input(ctx: FlowContext) -> None:
    """Tokenize text prompt for TTS/LLM-audio models."""
    prompt = ctx.variable_resolver.resolved.get("global.prompt")
    if prompt is None:
        raise RuntimeError(
            "ZERO FALLBACK: TTS model requires global.prompt.\n"
            "Use --prompt <text> to provide text input."
        )

    # Apply TTS prompt template if configured
    from neurobrix.core.config.container_contract import read_fact
    tts_template = (
        read_fact(ctx.pkg.defaults, "tts_prompt_template", where="runtime/defaults.json", kind=str)
        if "tts_prompt_template" in ctx.pkg.defaults else None
    )
    from neurobrix.core.flow.audio_utils import apply_tts_template, request_voice_from_resolved
    prompt = apply_tts_template(
        prompt, tts_template,
        voice=request_voice_from_resolved(ctx.variable_resolver.resolved),
        defaults=ctx.pkg.defaults,
    )

    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: TTS model requires tokenizer module.")

    device = ctx.primary_device

    # LLM-style tokenization
    add_special = tts_template is None
    import numpy as np
    from neurobrix.core.runtime.resolution.variable_resolver import to_engine_container
    ids = tokenizer.encode(prompt, padding=False, add_special_tokens=add_special)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]

    def _place(arr):
        return to_engine_container(np.ascontiguousarray(arr), ctx.mode).to(device)
    ids_arr = np.asarray([ids], dtype=np.int64)
    input_ids = _place(ids_arr)
    attention_mask = _place(np.ones_like(ids_arr))

    ctx.variable_resolver.resolved["global.input_ids"] = input_ids
    ctx.variable_resolver.resolved["input_ids"] = input_ids
    ctx.variable_resolver.resolved["global.attention_mask"] = attention_mask
    ctx.variable_resolver.resolved["attention_mask"] = attention_mask


def postprocess_text_output(ctx: FlowContext, *, keep_tokens: bool = False) -> None:
    """Decode generated token IDs to text.

    `keep_tokens`: True when the decoded text is a language-model reply (the `vlm` flow) whose raw token IDs must
    travel with it for reasoning/tool-call parsing, stop/bound checks and `usage`; False for true transcriptions
    (transducer / encoder-decoder) that carry no reply token IDs.
    """
    generated_ids = ctx.variable_resolver.resolved.get("global.generated_token_ids")
    if generated_ids is None:
        return

    tokenizer = ctx.modules.get("tokenizer")
    if tokenizer is None:
        raise RuntimeError("ZERO FALLBACK: the container holds no tokenizer to write the text of the tokens with.")
    from neurobrix.pytorch.core.module.audio.output_processor import AudioOutputProcessor
    text = AudioOutputProcessor.decode_tokens(generated_ids, tokenizer)

    resolved = ctx.variable_resolver.resolved
    resolved["global.transcription"] = text
    from neurobrix.core.runtime.output_dispatch import TEXT_FROM_TOKENS
    if keep_tokens or resolved.get(TEXT_FROM_TOKENS):
        ids = [int(t) for t in (generated_ids if isinstance(generated_ids, list) else generated_ids.flatten().tolist())]
        resolved["global.output_tokens"] = ids
        resolved["output_tokens"] = ids
        resolved[TEXT_FROM_TOKENS] = True
    log.debug(f"   [Output] Transcription: {text[:100]}{'...' if len(text) > 100 else ''}")
