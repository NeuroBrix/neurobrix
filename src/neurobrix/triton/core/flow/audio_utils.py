"""
Audio Flow Utilities - Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations
from neurobrix.core.flow.base import FlowContext
from neurobrix.core.flow.audio_utils import log  # this file's pure names: one object, shared state


def preprocess_text_input(ctx: FlowContext) -> None:
    """Tokenize text prompt for TTS/LLM-audio models."""
    prompt = ctx.variable_resolver.resolved.get("global.prompt")
    if prompt is None:
        raise RuntimeError(
            "ZERO FALLBACK: TTS model requires global.prompt.\n"
            "Use --prompt <text> to provide text input."
        )

    # Apply TTS prompt template if configured (with optional {voice} from --voice/--speaker)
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

    # A library tensor on the primary device (the PyTorch branch's copy places a torch one).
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
    from neurobrix.triton.core.module.audio.output_processor import AudioOutputProcessor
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
