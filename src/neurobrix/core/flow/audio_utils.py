"""
Audio Flow Utilities - Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import logging

from neurobrix.core.runtime import symexpr

log = logging.getLogger(__name__)


def _input_dim(dim) -> Optional[int]:
    """One dim of a graph input in the symbolic vocabulary (`symexpr`): None for a symbol (a dict leaf, an
    expression node or a bare string id), the int for a literal (a bare int, or one wrapped in a dict)."""
    if isinstance(dim, str) or symexpr.is_symbolic(dim):
        return None
    return symexpr.evaluate(dim, _no_symbol, symexpr.SHAPE)


def _no_symbol(sid, node):
    raise symexpr.ExpressionError(f"a literal dim cannot name a symbol ({sid!r}): {node!r}")


def get_component_input_shape(ctx, comp_name: Optional[str]) -> Optional[Tuple[Optional[int], ...]]:
    """First input tensor shape of the component's graph (DATA-DRIVEN, both branches read it): an int per dim
    the graph freezes, None per dim it declares symbolic (a variable extent, whatever its trace value)."""
    if comp_name is None:
        return None
    executor = ctx.executors.get(comp_name)
    dag = getattr(executor, "_dag", None) if executor is not None else None
    if dag is None:
        return None
    for tid, spec in dag.get("tensors", {}).items():
        if spec.get("type") == "input" or spec.get("input_name") is not None or tid.startswith("input::"):
            dims = (spec.get("symbolic_shape") or {}).get("dims") or spec.get("shape", [])
            return tuple(_input_dim(dim) for dim in dims)
    return None


def _request_voice_from_resolved(resolved: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(resolved, dict):
        return None
    for key in ("global.speaker", "speaker", "global.voice", "voice"):
        val = resolved.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def validate_declared_voice(voice: Optional[str], defaults: Optional[Dict[str, Any]],
                            *, required: bool = False) -> Optional[str]:
    """Resolve and validate a prompt/tag voice against `defaults.voices` and `defaults.voice`.
    Returns the canonical voice string, or None when no voice is needed or declared."""
    d = defaults or {}
    declared_list = d.get("voices")
    allowed = [str(v) for v in declared_list] if isinstance(declared_list, (list, tuple)) and declared_list else []
    chosen = str(voice).strip() if (voice is not None and str(voice).strip()) else None
    if chosen is None:
        kind, dv = declared_voice(d)
        if kind == "name":
            chosen = dv
        elif d.get("default_speaker") is not None and str(d.get("default_speaker")).strip():
            chosen = str(d["default_speaker"]).strip()
    if chosen is None:
        if required:
            hint = f" Choose one with --voice/--speaker: {', '.join(allowed)}." if allowed else ""
            raise RuntimeError(
                f"ZERO FALLBACK: this container requires a voice name (tts_prompt_template uses {{voice}} "
                f"and no default voice is declared).{hint}"
            )
        return None
    if allowed:
        if chosen in allowed:
            return chosen
        lower_map = {v.lower(): v for v in allowed}
        if chosen.lower() in lower_map:
            return lower_map[chosen.lower()]
        raise RuntimeError(
            f"ZERO FALLBACK: unknown voice {chosen!r} for this container "
            f"(available voices: {', '.join(allowed)})."
        )
    return chosen


def apply_tts_template(prompt: str, tts_template: Optional[str], *,
                       voice: Optional[str] = None,
                       defaults: Optional[Dict[str, Any]] = None) -> str:
    """Format the container's `tts_prompt_template` with `{text}` and optional `{voice}`,
    validating `voice` against `defaults.voices` when declared and refusing an explicit
    `--voice`/`--speaker` when the container declares neither `voices` nor `{voice}`."""
    needs_voice = bool(tts_template and "{voice}" in tts_template)
    d = defaults or {}
    if voice is not None and str(voice).strip() and not needs_voice and not d.get("voices"):
        raise RuntimeError(
            f"ZERO FALLBACK: --voice/--speaker {str(voice).strip()!r} was requested, but this container "
            "declares no 'voices' list in runtime/defaults.json and no '{voice}' slot in tts_prompt_template. "
            "Omit --voice or rebuild the container with voice declarations."
        )
    resolved_voice = validate_declared_voice(voice, defaults, required=needs_voice)
    if not tts_template:
        return prompt
    if "{text}" in tts_template and "{voice}" in tts_template:
        return tts_template.format(text=prompt, voice=resolved_voice)
    if "{text}" in tts_template:
        return tts_template.format(text=prompt)
    return prompt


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


def dual_ar_prompt_ids(input_ids: List[int], bos_id, interleave_id, tokenizer, *,
                       voice: Optional[str] = None,
                       defaults: Optional[Dict[str, Any]] = None) -> List[int]:
    """The dual-AR slow model's prompt column ids: text ids without a leading BOS, after
    `<|interleave|>` and the text subwords of the container's `speaker_tag_template`
    (default `<|speaker:{voice}|>`, with `{voice}` resolved from `--voice`/`--speaker`,
    container default, or `0`). Both dual-AR flows and the derived census call it."""
    ids = [int(x) for x in input_ids]
    if bos_id is not None and ids and ids[0] == bos_id:
        ids = ids[1:]
    d = defaults or {}
    resolved_voice = validate_declared_voice(voice, d, required=False)
    tag_tpl = str(d.get("speaker_tag_template") or "<|speaker:{voice}|>")
    tag = tag_tpl.format(voice=resolved_voice if resolved_voice is not None else "0") if "{voice}" in tag_tpl else tag_tpl
    speaker = []
    if tokenizer is not None:
        try:
            s = tokenizer.encode(tag, add_special_tokens=False)
        except TypeError:
            s = tokenizer.encode(tag)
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


# ─── Shared helpers ──────────────────────────────────────────────────────────

def crop_waveform_to_content_ratio(waveform, ratio):
    """Crop a synthesised waveform to the spoken-content fraction.

    A stage that fed a fixed-window decoder a partially-filled input (e.g. the
    Kokoro predictor, whose asr/F0/N tail is zero) sets the per-request float
    `global.audio_content_ratio`; this crops the synthesised silent tail to
    `ratio` of the sample length. No-op when `ratio` is absent or >= 1.0.

    Shared by the compiled (`AudioEngine`) and triton output paths so the crop
    is symmetric across modes (R30). Works for both `torch.Tensor` and
    `NBXTensor` - only `.shape` and a trailing-axis slice are used.
    """
    if not isinstance(ratio, (int, float)) or not (0.0 < ratio < 1.0):
        return waveform
    crop_len = max(1, int(waveform.shape[-1] * ratio))
    if crop_len >= waveform.shape[-1]:
        return waveform
    log.debug(f"   [Output] Cropped to spoken content: {crop_len} samples "
               f"(ratio={ratio:.3f})")
    return waveform[..., :crop_len]


def shipped_voices(nbx_path) -> Tuple[Path, List[str]]:
    """The container's voices folder and its voices, sorted: the ones its voice index lists
    (`core/module/audio/voice_index`), else one per `<voice>.pt` file (the older layout); refused by name when the
    folder is absent (returning used to let the decoder and predictor run with no style bound at all)."""
    from neurobrix.core.module.audio.voice_index import index_of
    vdir = Path(nbx_path) / "modules" / "voices"
    if not vdir.exists():
        raise RuntimeError(f"ZERO FALLBACK: this model's flow binds a voice style, but '{vdir}' does not exist.")
    index = index_of(nbx_path)
    return vdir, index.names if index is not None else sorted(p.stem for p in vdir.glob("*.pt"))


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


def reference_audio_path(resolved: Optional[Dict[str, Any]]) -> Optional[str]:
    """The user-supplied reference audio path (`--reference-audio`), or None."""
    if not isinstance(resolved, dict):
        return None
    for key in ("global.reference_audio", "reference_audio", "global.reference_audio_path"):
        val = resolved.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def refuses_a_cloned_voice_without_its_clip(execute):
    """A flow's `execute`, preceded by `refuse_without_reference_clip` on its container's defaults (one line at each
    audio flow that can meet such a container: the dual-AR pair and the next-token diffusion)."""
    import functools

    @functools.wraps(execute)
    def run(self, *a, **k):
        resolved = getattr(getattr(self.ctx, "variable_resolver", None), "resolved", None)
        refuse_without_reference_clip(self.ctx.pkg.defaults, resolved=resolved)
        return execute(self, *a, **k)
    return run


def refuse_without_reference_clip(defaults, resolved: Optional[Dict[str, Any]] = None) -> None:
    """Refuse a container declaring `{"reference_clip_required": true}` when no `--reference-audio` clip is supplied."""
    if declared_voice(defaults)[0] == "clip_required" and reference_audio_path(resolved) is None:
        raise RuntimeError(
            "ZERO FALLBACK: this model speaks only in a voice cloned from a reference recording "
            '(runtime/defaults.json: voice {"reference_clip_required": true}): pass --reference-audio <wav>.'
        )


def refuse_reference_audio_on_preset_only(resolved: Optional[Dict[str, Any]], flow_name: str) -> None:
    """Honesty gate for preset-only TTS containers that declare no reference-audio encoder."""
    ref = reference_audio_path(resolved)
    if ref is not None:
        raise RuntimeError(
            f"ZERO FALLBACK: --reference-audio ({ref!r}) is not supported by this {flow_name} container "
            f"(no reference-audio encoder component declared in topology.json); choose a preset voice with --voice / --speaker."
        )


def check_reference_audio_component(resolved: Optional[Dict[str, Any]], available_components,
                                    *, required_components: Tuple[str, ...],
                                    flow_name: str,
                                    topology: Optional[Dict[str, Any]] = None) -> Optional[Tuple[str, str]]:
    """Check whether `--reference-audio` can run on a container declaring one of `required_components`.
    Returns `(ref_path, encoder_name)` when present and declared with reference conditioning,
    None when `--reference-audio` was not passed, or raises ZERO FALLBACK naming the missing encoder."""
    ref = reference_audio_path(resolved)
    if ref is None:
        return None
    avail = set(available_components or ())
    ref_cfg = ((topology or {}).get("flow") or {}).get("reference_audio")
    for comp in required_components:
        if comp in avail and isinstance(ref_cfg, dict) and ref_cfg.get("conditioning_input"):
            return ref, comp
    missing_reason = (
        "no declared reference_audio conditioning contract in topology.json"
        if any(c in avail for c in required_components)
        else f"none of {list(required_components)} is packed in this container"
    )
    raise RuntimeError(
        f"ZERO FALLBACK: --reference-audio ({ref!r}) on {flow_name} cannot run because {missing_reason}. "
        f"Rebuild the container with a declared {required_components[0]} reference-audio encoder."
    )


def voices_to_choose(cache_path, defaults) -> List[str]:
    """The voices a request must choose from - the container ships them and declares no default - else []: what
    `requested_voice` would refuse inside the run, known before it (a served request missing `voice` is a 400)."""
    from neurobrix.core.module.audio.voice_index import index_of
    vdir = Path(cache_path) / "modules" / "voices"
    if declared_voice(defaults)[0] == "name":
        return []
    if not vdir.is_dir():
        d_voices = (defaults or {}).get("voices")
        if isinstance(d_voices, (list, tuple)) and d_voices:
            return [str(v) for v in d_voices]
        return []
    index = index_of(cache_path)
    return [] if index is not None and index.default else shipped_voices(cache_path)[1]


def voice_listing(nbx_path, defaults) -> Optional[Dict[str, Any]]:
    """The voices a container offers, as a client is shown them (`neurobrix inspect --json`, `GET /v1/audio/voices`):
    `{"default": <voice or None>, "voices": [{"id", "language", "espeak", "gender"}, ...]}` - each read from its voice
    index (`core/module/audio/voice_index`), only the ids for the older one-file-per-voice layout; the default is the
    container's `runtime/defaults.json` voice, else its index's. None for a container that ships no voices (no voices
    folder, or one holding neither an index nor a voice file). A `runtime/defaults.json` voice the index does not list
    is refused by name: it is never advertised, nor replaced by the index's default."""
    from neurobrix.core.module.audio.voice_index import index_of
    if not (Path(nbx_path) / "modules" / "voices").is_dir():
        d_voices = (defaults or {}).get("voices")
        if isinstance(d_voices, (list, tuple)) and d_voices:
            kind, declared = declared_voice(defaults or {})
            names = [str(v) for v in d_voices]
            if kind == "name" and declared not in names:
                raise RuntimeError(
                    f"ZERO FALLBACK: runtime/defaults.json declares voice {declared!r} as the default, "
                    f"and defaults.voices lists no such voice ({', '.join(names)})"
                )
            return {"default": declared if kind == "name" else None,
                    "voices": [{"id": v} for v in names]}
        return None
    kind, declared = declared_voice(defaults or {})
    index = index_of(nbx_path)
    if index is None:
        voices = shipped_voices(nbx_path)[1]
        if not voices:
            return None
        return {"default": declared if kind == "name" else None, "voices": [{"id": v} for v in voices]}
    if kind == "name" and declared not in index.entries:
        raise RuntimeError(f"ZERO FALLBACK: runtime/defaults.json declares voice {declared!r} as the default, and the "
                           f"voice index lists no such voice ({', '.join(index.names)}): the container is malformed "
                           f"(rebuild it)")
    return {"default": declared if kind == "name" else index.default,
            "voices": [{"id": e.id, "language": e.language, "espeak": e.espeak, "gender": e.gender}
                       for e in (index.entries[n] for n in index.names)]}


def requested_voice(engine, available) -> str:
    """Which voice this run asked for.

    The voice is a run parameter, like the prompt. It is read, in order, from
    the run's own request (`--speaker`, bound as `global.speaker` by
    cli/commands/run.py) and then from the artefact's runtime defaults. It is
    NOT chosen here: `defaults.get("voice", "af_heart")` picked one of the 54
    voicepacks this artefact ships by a literal in the code, on every run,
    without a word - and if that one was missing it silently substituted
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
    from neurobrix.core.module.audio.voice_index import index_of
    index = index_of(engine.ctx.nbx_path_str)
    if index is not None and index.default:
        return index.default

    raise RuntimeError(
        f"ZERO FALLBACK: this artefact ships {len(available)} voices and "
        f"declares none as its default (`voice` is absent from "
        f"runtime/defaults.json, where `phoneme_lang` is present). Choose one "
        f"with --speaker: {', '.join(available)}.")


def _encode_no_special(tokenizer, text: str) -> List[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    ids = ids.get("input_ids", ids) if isinstance(ids, dict) else ids
    return [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else list(ids))]


def resolve_audio_llm_prompt_ids(resolved: Dict[str, Any], defaults: Dict[str, Any],
                                 tokenizer) -> Tuple[List[int], List[int]]:
    """Resolve (prefix_ids, suffix_ids) surrounding projected audio embeddings in audio_llm flows.

    Uses the container's embedded `stt_prefix_ids` / `stt_suffix_ids` when no custom user prompt,
    system prompt, or language override is requested. When the user supplies `--prompt`, `--system`,
    or `--language`, encodes the user instruction around the audio embeddings via the container's
    declared `audio_prompt_template`, chat template (with `audio_placeholder`), or `stt_prefix_ids`
    plus tokenized instruction suffix. Zero model names; refuses if no tokenizer is present."""
    default_prefix = [int(x) for x in defaults.get("stt_prefix_ids", [1])]
    default_suffix = [int(x) for x in defaults.get("stt_suffix_ids", [])]

    user_prompt = str(resolved.get("global.prompt") or resolved.get("prompt") or "").strip()
    system_prompt = str(resolved.get("global.system") or resolved.get("system") or "").strip()
    language = str(resolved.get("global.language") or resolved.get("language") or "").strip()
    default_prompt = str(defaults.get("default_prompt") or "").strip()

    has_custom_prompt = bool(user_prompt) and user_prompt != default_prompt
    if not has_custom_prompt and not system_prompt and not language:
        return default_prefix, default_suffix

    if tokenizer is None:
        raise RuntimeError(
            "ZERO FALLBACK: custom --prompt/--system/--language on audio_llm requires the "
            "container's embedded tokenizer module, but none is loaded."
        )

    effective_prompt = user_prompt or default_prompt or "Transcribe the audio."
    if language and language.lower() != "auto":
        if has_custom_prompt:
            effective_prompt = f"{effective_prompt} (Language: {language})"
        else:
            effective_prompt = f"Transcribe the audio in {language}."

    tpl = defaults.get("audio_prompt_template")
    if isinstance(tpl, str) and "{audio}" in tpl:
        rendered = tpl.format(audio="{audio}", prompt=effective_prompt, system=system_prompt, language=language)
        pre_txt, post_txt = rendered.split("{audio}", 1)
        return _encode_no_special(tokenizer, pre_txt), _encode_no_special(tokenizer, post_txt)

    placeholder = defaults.get("audio_placeholder")
    if (isinstance(placeholder, str) and placeholder
            and callable(getattr(tokenizer, "apply_chat_template", None))
            and getattr(tokenizer, "chat_template", None)):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": f"{placeholder}\n{effective_prompt}"})
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if placeholder in rendered:
            pre_txt, post_txt = rendered.split(placeholder, 1)
            return _encode_no_special(tokenizer, pre_txt), _encode_no_special(tokenizer, post_txt)

    prefix_ids = list(default_prefix)
    if system_prompt:
        prefix_ids = prefix_ids + _encode_no_special(tokenizer, f"{system_prompt}\n")
    suffix_ids = _encode_no_special(tokenizer, f"\n{effective_prompt}\n")
    tail = defaults.get("stt_suffix_tail_ids")
    if isinstance(tail, list) and tail:
        suffix_ids = suffix_ids + [int(x) for x in tail]
    return prefix_ids, suffix_ids
