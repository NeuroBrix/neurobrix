"""
Audio Flow Utilities — Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from neurobrix.core.runtime.tensor_compat import is_torch_tensor

if TYPE_CHECKING:  # R33: the ATen branch imports it; the Triton flows share two functions of this module
    import torch
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import FlowContext
import logging
_log = logging.getLogger(__name__)


def preprocess_audio_input(
    ctx: FlowContext, audio_config: Dict, stages: List[Dict],
) -> None:
    """Load audio file and extract features. Input shape read from graph (DATA-DRIVEN)."""
    import torch  # the ATen branch's flows are the callers
    input_config = audio_config.get("input", {})
    audio_path = ctx.variable_resolver.resolved.get("global.audio_path")
    if audio_path is None:
        raise RuntimeError(
            "ZERO FALLBACK: Audio model requires global.audio_path.\n"
            "Use --audio <path> to provide an audio file."
        )

    preprocessing = input_config.get("preprocessing")
    if preprocessing is None:
        raise RuntimeError(
            "ZERO FALLBACK: topology.flow.audio.input.preprocessing is required.\n"
            "Types: mel_spectrogram, nemo_mel, conformer, raw_waveform, dac_codec, text_only"
        )

    variable = input_config.get("variable", "global.input_features")
    device = torch.device(ctx.primary_device)
    dtype = get_compute_dtype(ctx)

    # Read expected input shape from first stage's graph (DATA-DRIVEN)
    first_comp = stages[0]["component"] if stages else None
    input_shape = get_component_input_shape(ctx, first_comp)

    # Auto-correct preprocessing type from graph input shape
    if input_shape and len(input_shape) >= 3:
        dim1, dim2 = input_shape[1], input_shape[2]
        if preprocessing == "raw_waveform":
            if dim1 in (40, 64, 80, 128) and dim2 > dim1:
                preprocessing = "mel_spectrogram"
            elif dim2 in (40, 64, 80, 128, 160, 256) and dim1 > dim2:
                preprocessing = "conformer"

    _log.debug(f"   [Audio] Loading: {audio_path}")
    if input_shape:
        _log.debug(f"   [Audio] Expected input shape: {input_shape}")

    from neurobrix.pytorch.core.module.audio.input_processor import AudioInputProcessor
    # Long-form (D-STT-LONGFORM-CHUNKING, 2026-09-02): audio longer than
    # the whisper-class window runs the vendor's timestamp-seek
    # algorithm (rules in core/module/audio/stt_longform.py, shared with
    # the triton mirror); the flow builds each window's mel on demand
    # from this context. One window == the exact pre-change path
    # (byte-identical short clips). NBX_DISABLE_STT_CHUNKING=1 restores
    # the truncating path for diagnosis.
    import os as _os_sw
    def _fit_to_build(feats):  # noqa: E306 (defined before first use below)
        if input_shape and len(input_shape) == len(feats.shape) and len(input_shape) >= 3:
            for dim_idx in range(1, len(input_shape)):
                build_size = input_shape[dim_idx]
                actual_size = feats.shape[dim_idx]
                if actual_size != build_size:
                    if actual_size > build_size:
                        slices = [slice(None)] * len(feats.shape)
                        slices[dim_idx] = slice(None, build_size)
                        feats = feats[tuple(slices)]
                    else:
                        pad_shape = list(feats.shape)
                        pad_shape[dim_idx] = build_size - actual_size
                        pad = torch.zeros(pad_shape, device=feats.device, dtype=feats.dtype)
                        feats = torch.cat([feats, pad], dim=dim_idx)
        return feats

    ctx._stt_seek = None
    features = None
    # Only the encoder_decoder flow consumes the seek context (the
    # audio/audio_llm flows still truncate: D-AUDIOLLM-LONGFORM).
    _flow_type = ctx.pkg.topology.get("flow", {}).get("type")
    if (preprocessing == "mel_spectrogram" and _flow_type == "encoder_decoder"
            and _os_sw.environ.get("NBX_DISABLE_STT_CHUNKING") != "1"):
        from neurobrix.core.module.audio import mel_dsp as _mel_dsp
        import numpy as _np_sw
        _seek = _mel_dsp.whisper_seek_context(
            str(audio_path), find_model_config_path(ctx), input_shape)
        if _seek is not None:
            _seek["build"] = (lambda mel_np: _fit_to_build(
                torch.from_numpy(_np_sw.ascontiguousarray(mel_np)).to(
                    device=device, dtype=dtype)))
            ctx._stt_seek = _seek
            features = torch.from_numpy(_np_sw.ascontiguousarray(
                _mel_dsp.whisper_window_mel(_seek, 0))).to(
                    device=device, dtype=dtype)
    # Audio-LLM long-form (D-AUDIOLLM-LONGFORM): the whisper-class encoder
    # of an audio_llm flow sees every fixed 30 s window of the recording;
    # the flow runs encoder + projector per window and concatenates the
    # embeddings in order (the vendor contract, one BEGIN_AUDIO). The
    # windows live on `ctx._audio_windows`; window 0 is bound below as
    # the classic single-window input.
    ctx._audio_windows = None
    if (features is None and preprocessing == "mel_spectrogram"
            and _flow_type == "audio_llm"
            and _os_sw.environ.get("NBX_DISABLE_STT_CHUNKING") != "1"):
        from neurobrix.core.module.audio import mel_dsp as _mel_dsp
        import numpy as _np_sw
        _wins = _mel_dsp.fixed_window_mels(
            str(audio_path), find_model_config_path(ctx), input_shape)
        if _wins is not None:
            ctx._audio_windows = [
                _fit_to_build(torch.from_numpy(_np_sw.ascontiguousarray(w[None])).to(
                    device=device, dtype=dtype)) for w in _wins]
            features = ctx._audio_windows[0]
    if features is None:
        features = AudioInputProcessor.process(
            preprocessing_type=preprocessing,
            audio_path=str(audio_path),
            model_path=find_model_config_path(ctx),
            device=device,
            dtype=dtype,
            input_shape=input_shape,
        )

    # Pad/truncate to match build-time dimensions
    features = _fit_to_build(features)

    _log.debug("%s", f"   [Audio] Features: {features.shape} ({preprocessing})"
                     + (" (long-form: timestamp seek)" if ctx._stt_seek else "")
                     + (f" (long-form: {len(ctx._audio_windows)} fixed windows)" if getattr(ctx, "_audio_windows", None) else ""))

    # Bind to variable resolver
    ctx.variable_resolver.resolved[variable] = features
    short_key = variable.split(".")[-1] if "." in variable else variable
    ctx.variable_resolver.resolved[short_key] = features

    # Bind audio length for models that need it
    actual_frames = features.shape[-1] if preprocessing in ("mel_spectrogram", "nemo_mel") else features.shape[1]
    length_tensor = torch.tensor([actual_frames], dtype=torch.long, device=features.device)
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

    # The engine's container, on the primary device: torch on the ATen
    # branch, NBXTensor on the Triton branch (R33: shared by both flows).
    def _place(arr):
        t = to_engine_container(np.ascontiguousarray(arr), ctx.mode)
        if is_torch_tensor(t):
            return t.to(device)
        if isinstance(device, str) and ":" in device:
            idx = int(device.split(":")[1])
            if idx != t._device_idx:
                t = t.to_cuda(idx)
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
        from neurobrix.core.module.audio.output_processor import AudioOutputProcessor
        text = AudioOutputProcessor.decode_tokens(generated_ids, tokenizer)
    else:
        text = str(generated_ids)

    ctx.variable_resolver.resolved["global.transcription"] = text
    _log.debug(f"   [Output] Transcription: {text[:100]}{'...' if len(text) > 100 else ''}")


def apply_tts_template(prompt: str, tts_template: Optional[str]) -> str:
    """The container's `tts_prompt_template` around the prompt (its `{text}` slot), or the prompt."""
    return tts_template.format(text=prompt) if tts_template and "{text}" in tts_template else prompt


def tts_llm_token_ids(tokenizer, text: str, templated: bool) -> List[int]:
    """The token ids of a TTS prompt on the LLM tokenization path: a templated text carries its own
    special tokens, so the tokenizer adds none; a bare prompt takes the tokenizer's own. The
    Triton audio flow and the derived census call it."""
    try:
        ids = tokenizer.encode(text, add_special_tokens=not templated)
    except TypeError:
        ids = tokenizer.encode(text)
    ids = ids.get("input_ids", ids) if isinstance(ids, dict) else ids
    return [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else list(ids))]


def dual_ar_prompt_ids(input_ids: List[int], bos_id, interleave_id, tokenizer) -> List[int]:
    """The dual-AR slow model's prompt column ids (fish_speech ContentSequence.encode_for_inference,
    verified by the flows): the text ids without a leading BOS, after <|interleave|> and the TEXT
    subwords of "<|speaker:0|>" (not a special token). Both dual-AR flows and the derived census
    call it — the census's grid starts at its length."""
    ids = [int(x) for x in input_ids]
    if bos_id is not None and ids and ids[0] == bos_id:
        ids = ids[1:]
    speaker = []
    if tokenizer is not None:
        try:
            s = tokenizer.encode("<|speaker:0|>", add_special_tokens=False)
        except TypeError:
            s = tokenizer.encode("<|speaker:0|>")
        speaker = [int(x) for x in (s.tolist() if hasattr(s, "tolist") else s)]
    return ([interleave_id] if interleave_id is not None else []) + speaker + ids


_SNAC_CODEBOOK_SIZE = 4096   # each of the SNAC codec's three codebooks (Orpheus' 24 kHz SNAC)


def redistribute_snac_codes(generated_ids, audio_token_start, vocab_size):
    """Zero Outsider (ZO-0): redistribute an orpheus SNAC token stream (7 tokens
    per frame) into the 3 SNAC codebooks. PURE python (no torch, no `snac`):
    c0=[0], c1=[1,4], c2=[2,3,5,6] per frame, each modulo _SNAC_CODEBOOK_SIZE. Returns
    (c0, c1, c2) lists or None if there are no full frames. The neural decode of
    these codes runs through the BUILT codec.decoder component (in the .nbx)."""
    at = [t - audio_token_start for t in generated_ids
          if audio_token_start <= t < vocab_size]
    n = len(at) // 7
    if n == 0:
        return None
    at = at[:n * 7]
    c0, c1, c2 = [], [], []
    for i in range(n):
        b = i * 7
        c0.append(at[b] % _SNAC_CODEBOOK_SIZE)
        c1.append(at[b + 1] % _SNAC_CODEBOOK_SIZE); c1.append(at[b + 4] % _SNAC_CODEBOOK_SIZE)
        c2.append(at[b + 2] % _SNAC_CODEBOOK_SIZE); c2.append(at[b + 3] % _SNAC_CODEBOOK_SIZE)
        c2.append(at[b + 5] % _SNAC_CODEBOOK_SIZE); c2.append(at[b + 6] % _SNAC_CODEBOOK_SIZE)
    return c0, c1, c2


def postprocess_audio_output(ctx: FlowContext) -> None:
    """Process TTS output: decode audio tokens or store raw waveform."""
    device = ctx.primary_device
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

        from neurobrix.core.module.audio.output_processor import AudioOutputProcessor
        waveform = AudioOutputProcessor.decode_snac_tokens(
            generated_ids, vocab_size=vocab_size, device=device,
        )
        if waveform.numel() > 1:
            # Output saving is the CLI's responsibility via
            # `output_dispatch.save_audio` — it reads
            # `global.output_audio` from outputs and writes to
            # args.output / family-aware default. The flow handler
            # must NOT write directly (that produced a stray
            # `output_<model>.wav` in cwd regardless of --output).
            ctx.variable_resolver.resolved["global.output_audio"] = waveform
            return

    # Raw waveform output. Triton mode stores the decoder output as an NBXTensor;
    # convert the chosen candidate to torch at this mode boundary (R33: NBX→torch
    # only at the boundary) so the CLI save / crop see a torch waveform. Shape is
    # read WITHOUT converting (NBXTensor exposes `.shape`), so only the matching
    # waveform is materialised — non-waveform NBX outputs are never copied.
    def _wave_shape(val):
        return tuple(getattr(val, "shape", ()) or ())

    def _to_torch_wave(val):
        # The engine's own waveform stays what it is: a torch tensor on the
        # ATen branch, an NBXTensor on the Triton branch (the output boundary
        # reads either — R33: no NBX→torch round trip here any more).
        if is_torch_tensor(val) or hasattr(val, "nbx_dtype"):
            return val
        return None

    waveform = None
    resolved = ctx.variable_resolver.resolved
    for key in ["codec.decoder.output_0", "decoder.output_0", "global.output_audio"]:
        val = resolved.get(key)
        sh = _wave_shape(val)
        if len(sh) >= 2 and sh[-1] > 1000:
            waveform = _to_torch_wave(val)
            if waveform is not None:
                break

    if waveform is None:
        for val in resolved.values():
            sh = _wave_shape(val)
            if len(sh) == 3 and sh[1] == 1 and sh[2] > 1000:
                waveform = _to_torch_wave(val)
                if waveform is not None:
                    break

    if waveform is not None:
        waveform = crop_waveform_to_content_ratio(waveform, content_ratio)
        # CLI handles the actual save — see comment in SNAC branch above.
        ctx.variable_resolver.resolved["global.output_audio"] = waveform


# ─── Shared helpers ──────────────────────────────────────────────────────────

def crop_waveform_to_content_ratio(waveform, ratio):
    """Crop a synthesised waveform to the spoken-content fraction.

    A stage that fed a fixed-window decoder a partially-filled input (e.g. the
    Kokoro predictor, whose asr/F0/N tail is zero) sets the per-request float
    `global.audio_content_ratio`; this crops the synthesised silent tail to
    `ratio` of the sample length. No-op when `ratio` is absent or >= 1.0.

    Shared by the compiled (`AudioEngine`) and triton output paths so the crop
    is symmetric across modes (R30). Works for both `torch.Tensor` and
    `NBXTensor` — only `.shape` and a trailing-axis slice are used.
    """
    if not isinstance(ratio, (int, float)) or not (0.0 < ratio < 1.0):
        return waveform
    crop_len = max(1, int(waveform.shape[-1] * ratio))
    if crop_len >= waveform.shape[-1]:
        return waveform
    _log.debug(f"   [Output] Cropped to spoken content: {crop_len} samples "
               f"(ratio={ratio:.3f})")
    return waveform[..., :crop_len]


def get_compute_dtype(ctx: FlowContext) -> torch.dtype:
    """Get compute dtype from the Prism-resolved plan (FlowContext.compute_dtype)."""
    return ctx.compute_dtype()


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


def get_embed_weight(ctx: FlowContext, comp_name: str) -> Optional[torch.Tensor]:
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


def shipped_voices(nbx_path) -> Tuple[Path, List[str]]:
    """The container's voicepacks folder and its voices, sorted; refused by name when the folder is absent (returning
    used to let the decoder and predictor run with no style bound at all)."""
    vdir = Path(nbx_path) / "modules" / "voices"
    if not vdir.exists():
        raise RuntimeError(f"ZERO FALLBACK: this model's flow binds a voice style, but '{vdir}' does not exist.")
    return vdir, sorted(p.stem for p in vdir.glob("*.pt"))


def declared_voice(defaults):
    """What the container's `runtime/defaults.json` declares as its voice: ("name", voice) for a voice name,
    ("clip_required", None) for `{"reference_clip_required": true}` (a model that speaks only in a voice cloned from a
    reference clip: builder 1237), (None, None) when it declares none. Any other value is refused by name: a voice is
    never read from a value the engine does not understand (a dict read as truthy passed as a voice, review finding-3)."""
    value = defaults.get("voice")
    if value is None or value == "":
        return None, None
    if isinstance(value, str):
        return "name", value
    if value == {"reference_clip_required": True}:
        return "clip_required", None
    raise RuntimeError(f"ZERO FALLBACK: runtime/defaults.json declares voice {value!r}: neither a voice name nor "
                       f'{{"reference_clip_required": true}}, so no voice is read from it')


def refuses_a_cloned_voice_without_its_clip(execute):
    """A flow's `execute`, preceded by `refuse_without_reference_clip` on its container's defaults (one line at each
    audio flow that can meet such a container: the dual-AR pair and the next-token diffusion)."""
    import functools

    @functools.wraps(execute)
    def run(self, *a, **k):
        refuse_without_reference_clip(self.ctx.pkg.defaults)      # a cloned voice and no clip: refused by name
        return execute(self, *a, **k)
    return run


def refuse_without_reference_clip(defaults) -> None:
    """The run of a container that declares its voice is cloned from a reference clip, refused by name: this version
    takes no clip (`--reference-audio` is refused at the command line, cli/utils.UNREAD_FLAGS), and the model has no
    voice of its own to speak in — nothing is invented in its place (maintainer 23/11 08:00, order B)."""
    if declared_voice(defaults)[0] == "clip_required":
        raise RuntimeError("ZERO FALLBACK: this model speaks only in a voice cloned from a reference recording "
                           '(runtime/defaults.json: voice {"reference_clip_required": true}), and cloning from a '
                           "recording (--reference-audio) is not wired in this version: it cannot run yet")


def voices_to_choose(cache_path, defaults) -> List[str]:
    """The voices a request must choose from — the container ships them and declares no default — else []: what
    `requested_voice` would refuse inside the run, known before it (a served request missing `voice` is a 400)."""
    vdir = Path(cache_path) / "modules" / "voices"
    return [] if declared_voice(defaults)[0] == "name" or not vdir.is_dir() else shipped_voices(cache_path)[1]


def requested_voice(engine, available) -> str:
    """Which voice this run asked for.

    The voice is a run parameter, like the prompt. It is read, in order, from
    the run's own request (`--speaker`, bound as `global.speaker` by
    cli/commands/run.py) and then from the artefact's runtime defaults. It is
    NOT chosen here: `defaults.get("voice", "af_heart")` picked one of the 54
    voicepacks this artefact ships by a literal in the code, on every run,
    without a word — and if that one was missing it silently substituted
    another. Asking for one voice and getting another is a wrong answer.
    """
    resolved = getattr(engine.ctx.variable_resolver, "resolved", {}) or {}
    for key in ("global.speaker", "speaker", "global.voice", "voice"):
        value = resolved.get(key)
        if value:
            return str(value)

    kind, declared = declared_voice(engine.ctx.pkg.defaults)
    if kind == "name":
        return declared

    raise RuntimeError(
        f"ZERO FALLBACK: this artefact ships {len(available)} voices and "
        f"declares none as its default (`voice` is absent from "
        f"runtime/defaults.json, where `phoneme_lang` is present). Choose one "
        f"with --speaker: {', '.join(available)}.")
