"""
Audio Flow Utilities - Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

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


def declared_dims(spec: Mapping[str, Any]) -> Tuple[Optional[int], ...]:
    """The dims a graph declares for one tensor: an int where it freezes the axis, None where it leaves it open."""
    return tuple(_input_dim(dim) for dim in (spec.get("symbolic_shape") or {}).get("dims") or spec["shape"])


def get_component_input_shape(ctx, comp_name: Optional[str]) -> Optional[Tuple[Optional[int], ...]]:
    """First input tensor shape of the component's graph (DATA-DRIVEN, both branches read it): an int per dim
    the graph freezes, None per dim it declares symbolic (a variable extent, whatever its trace value)."""
    if comp_name is None:
        return None
    executor = ctx.executors.get(comp_name)
    dag = getattr(executor, "_dag", None) if executor is not None else None
    return None if dag is None else first_input_dims(dag)


def first_input_dims(dag: Mapping[str, Any]) -> Tuple[Optional[int], ...]:
    """`declared_dims` of the graph's first input, the one a front end feeds."""
    return declared_dims(dag["tensors"][dag["input_tensor_ids"][0]])


def request_voice_from_resolved(resolved: Optional[Dict[str, Any]]) -> Optional[str]:
    """Return the requested `--voice`/`--speaker` value from resolved inputs, or None."""
    if not isinstance(resolved, dict):
        return None
    for key in ("global.speaker", "speaker"):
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
                       defaults: Optional[Dict[str, Any]] = None,
                       has_voicepack: bool = False) -> str:
    """Format the container's `tts_prompt_template` with `{text}` and optional `{voice}`,
    validating `voice` against `defaults.voices` when declared and refusing an explicit
    `--voice`/`--speaker` when the container declares neither `voices`, `{voice}`, nor voicepacks."""
    needs_voice = bool(tts_template and "{voice}" in tts_template)
    d = defaults or {}
    if voice is not None and str(voice).strip() and not needs_voice and not d.get("voices") and not has_voicepack:
        raise RuntimeError(
            f"ZERO FALLBACK: --voice/--speaker {str(voice).strip()!r} was requested, but this container "
            "declares no 'voices' list in runtime/defaults.json, no '{voice}' slot in tts_prompt_template, "
            "and no modules/voices/ voicepacks. Omit --voice or rebuild the container with voice declarations."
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


def dual_ar_prompt_ids(input_ids: List[int], bos_id, modality_id: int, tokenizer, *,
                       voice: Optional[str] = None,
                       defaults: Optional[Dict[str, Any]] = None) -> List[int]:
    """The dual-AR slow model's prompt column ids: text ids without a leading BOS, after
    the creator's modality id (`dual_ar_ids`, s1-mini `<|interleave|>`) and the text subwords of the container's `speaker_tag_template`
    (contract 2.7.5: required, a literal when the creator varies no speaker - amendment 7, s1-mini `<|speaker:0|>`;
    a `{voice}` in it takes `--voice`/`--speaker` or the container's voice, refused by name when neither names
    one). Both dual-AR flows and the derived census call it."""
    from neurobrix.core.config.container_contract import read_fact
    ids = [int(x) for x in input_ids]
    if bos_id is not None and ids and ids[0] == bos_id:
        ids = ids[1:]
    d = defaults or {}
    tag_tpl = read_fact(d, "speaker_tag_template", where="dual_ar runtime/defaults.json", kind=str)
    if "{voice}" in tag_tpl:
        resolved_voice = validate_declared_voice(voice, d, required=False)
        if resolved_voice is None:
            raise RuntimeError(
                f"ZERO FALLBACK (red line 23): the speaker tag {tag_tpl!r} names a voice and neither the request "
                f"nor the container names one; the engine does not choose a speaker.")
        tag = tag_tpl.replace("{voice}", str(resolved_voice))
    else:
        tag = tag_tpl
    speaker = []
    if tokenizer is not None:
        try:
            s = tokenizer.encode(tag, add_special_tokens=False)
        except TypeError:
            s = tokenizer.encode(tag)
        speaker = [int(x) for x in (s.tolist() if hasattr(s, "tolist") else s)]
    return [int(modality_id)] + speaker + ids


def dual_ar_ids(topology: Optional[Dict[str, Any]], defaults: Optional[Dict[str, Any]],
                model: str = "dual_ar") -> Tuple[int, int, Tuple[int, ...]]:
    """The dual-AR decode's control ids, creator facts of the model, one reader for both branches and the census
    (contract 2.6 and 2.7.3, amendment 15): `topology.flow.dual_ar.semantic_begin_id` (the first semantic id: the
    slow model draws only `[semantic_begin_id, semantic_begin_id + codebook_size)` or a stop id, and an acoustic
    code is the token minus it - fish-speech `tokenizer.py:94`, `inference.py:140`), `flow.dual_ar.modality_id`
    (the id the creator puts first in the prompt to say its modality, `inference.py:429`) and the stop ids
    `runtime/defaults.json` `stop_token_ids` (the turn end, `inference.py:224`). Each refused by name when absent;
    the engine reads no token name from the tokenizer's table."""
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    flow = read_fact(topology or {}, "flow", where=f"{model} topology.json", kind=dict)
    block = read_fact(flow, "dual_ar", where=f"{model} topology.json flow", kind=dict)
    where = f"{model} topology.json flow.dual_ar"
    semantic_begin_id = int(read_fact(block, "semantic_begin_id", where=where, kind=int))
    modality_id = int(read_fact(block, "modality_id", where=where, kind=int))
    stops = read_fact(defaults or {}, "stop_token_ids", where=f"{model} runtime/defaults.json", kind=list)
    if not stops or not all(isinstance(x, int) and not isinstance(x, bool) for x in stops):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {model} runtime/defaults.json stop_token_ids is {stops!r}; "
                              f"the dual-AR slow model stops on the ids it lists (contract 2.7.3), at least one.")
    return semantic_begin_id, modality_id, tuple(int(x) for x in stops)


def ends_turn(token: int, stop_ids: Tuple[int, ...]) -> bool:
    """Whether the dual-AR slow model's `token` ends its turn: any of the declared `stop_token_ids` (contract 2.7.3,
    `dual_ar_ids`), each one, never only the first. One predicate for both branches."""
    return int(token) in stop_ids


def dual_ar_sampling(resolved: Optional[Dict[str, Any]], defaults, where: str = "dual_ar runtime/defaults.json"
                     ) -> Dict[str, Any]:
    """What the dual-AR decode samples with, one reader for both branches: `temperature`, `top_p` and
    `repetition_penalty` the request's (`global.<key>`, a user choice) else the container's (contract 2.7.3); the
    penalty's `repetition_window`, the semantic `codebook_size` and the `residual_codebook_size` the container's
    (contract 2.7.5, amendment 7, fish-speech `inference.py:151,197`). Each refused by name when absent."""
    from neurobrix.core.config.container_contract import read_fact
    d, req = defaults or {}, resolved or {}
    out: Dict[str, Any] = {}
    for key in ("temperature", "top_p", "repetition_penalty"):
        asked = req.get(f"global.{key}")
        out[key] = float(asked) if asked is not None else float(read_fact(d, key, where=where, kind=float))
    for key in ("repetition_window", "codebook_size", "residual_codebook_size"):
        out[key] = int(read_fact(d, key, where=where, kind=int))
    return out


def creator_penalty_window(history: List[int], window: int) -> List[int]:
    """The ids one dual-AR repetition penalty sees, as the creator's decode loop builds them (fish-speech
    `inference.py:194-199`): the last `window` steps of that codebook; before `window` steps the creator reads the
    first `window` columns of its zero-filled `previous_tokens`, so the id 0 is in the window too."""
    if len(history) < window:
        return list(history) + [0]
    return list(history[-window:])


# Contract 2.7.5 (amendment 7): the speech-diffusion LM's control ids, creator facts of the model (VibeVoice
# `modular_vibevoice_text_tokenizer.py:175-177`), never token names the engine spells.
SPEECH_DIFFUSION_ID_KEYS = ("speech_start_id", "speech_end_id", "speech_diffusion_id")


def speech_diffusion_ids(defaults, where: str) -> Tuple[int, int, int]:
    """(speech start, speech end, speech diffusion) ids as the container declares them; refused by name when one is
    not. Both next-token-diffusion flows and the derived census call it."""
    from neurobrix.core.config.container_contract import read_fact
    start, end, diffusion = (read_fact(defaults or {}, k, where=where, kind=int) for k in SPEECH_DIFFUSION_ID_KEYS)
    return start, end, diffusion


def speech_diffusion_prompt_ids(encode, defaults, prompt: str, where: str) -> List[int]:
    """The speech-diffusion LM's prompt for one speaker, as the creator's processor builds it (VibeVoice
    `vibevoice_processor.py:258,271,275,280,597,611`): the system prompt WITH the tokenizer's special tokens, then
    the text header, the speaker line (`{speaker}` 0, `{text}` stripped) and the speech header without them, closed
    by the speech start id. Every text is the container's (contract 2.7.5, amendment 7). `encode(text, add_special)`
    is the branch's own tokenizer call."""
    from neurobrix.core.config.container_contract import read_fact
    d = defaults or {}
    system, text_header, speaker_line, speech_header = (
        read_fact(d, k, where=where, kind=str)
        for k in ("tts_system_prompt", "tts_text_header", "tts_speaker_line", "tts_speech_header"))
    if "{text}" not in speaker_line:
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {where} 'tts_speaker_line' = {speaker_line!r} has no "
                           f"{{text}} place; the prompt text cannot be written into it.")
    start, _, _ = speech_diffusion_ids(d, where)
    line = speaker_line.replace("{speaker}", "0").replace("{text}", prompt.strip())
    ids: List[int] = []
    ids += [int(x) for x in encode(system, True)]
    ids += [int(x) for x in encode(text_header, False)]
    ids += [int(x) for x in encode(line, False)]
    ids += [int(x) for x in encode(speech_header, False)]
    ids.append(int(start))
    return ids


AUDIO_TOKEN_OUTPUT = "snac_codec"     # the one audio token output the contract types (2.7.5)


class AudioTokenCodec(NamedTuple):
    """How a container's audio tokens become codec codes: the facts of its codec stage (`audio_codes`)."""
    component: str
    token_start: int
    codebook_size: int
    layout: Dict[str, List[int]]      # codec graph input -> its places inside one frame of tokens
    window_frames: int
    keep_samples: Tuple[int, int]     # the samples kept of each decoded window

    @property
    def frame_tokens(self) -> int:
        return sum(len(places) for places in self.layout.values())


def auxiliary_weights(executor, stage: Mapping[str, Any]) -> Dict[str, Any]:
    """The weights a flow reads beside the graph of `stage`'s component, by the names the stage declares for them
    (`auxiliary_weights`: name -> key of the component's store, contract 2.7.5). A declared weight the component's
    `executor` does not hold is refused by name: a flow that went on without it would compute another model."""
    from neurobrix.core.config.container_contract import read_fact
    where = f"topology.json flow.audio.stages['{stage['component']}']"
    declared = read_fact(stage, "auxiliary_weights", where=where, kind=dict)
    held = {name: executor.held_weight(key) for name, key in declared.items()}
    missing = {name: declared[name] for name, weight in held.items() if weight is None}
    if missing:
        raise RuntimeError(f"ZERO FALLBACK: {where} declares auxiliary weights its component does not hold: {missing}.")
    return held


def speech_start_positions(defaults, where: str) -> List[int]:
    """The position of each speech start token written after the text, in order (contract, amendment 28)."""
    from neurobrix.core.config.container_contract import read_fact
    positions = read_fact(defaults or {}, "speech_start_positions", kind=list, where=where)
    if not positions or not all(isinstance(p, int) and not isinstance(p, bool) and p >= 0 for p in positions):
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {where} 'speech_start_positions' = {positions!r} is not a list "
                           f"of positions, one per start token.")
    return positions


def audio_code_stages(flow) -> List[Dict[str, Any]]:
    """The stages of a flow that decode audio tokens: those that carry `audio_codes` (contract, amendment 28)."""
    return [s for s in (flow.get("audio") or {}).get("stages") or [] if "audio_codes" in s]


def audio_token_codec(defaults, topology, components, where: str) -> Optional[AudioTokenCodec]:
    """The codec that decodes this container's generated tokens to sound, None when it generates no audio token.

    `audio_output_type` and `audio_token_start` come from runtime/defaults.json, the codec and its `audio_codes` from
    the stage of the flow that carries them. Each fact is refused by name when absent, and so is a codec that is not
    one of the container's `components`: only the container's own codec decodes its tokens, never a vendor package."""
    from neurobrix.core.config.container_contract import read_fact
    d = defaults or {}
    if d.get("audio_output_type") is None:
        return None
    read_fact(d, "audio_output_type", kind=str, allowed=(AUDIO_TOKEN_OUTPUT,), where=f"{where} runtime/defaults.json")
    stages = audio_code_stages((topology or {}).get("flow") or {})
    if len(stages) != 1:
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {where} generates audio tokens and {len(stages)} stage(s) of its "
                           f"flow carry 'audio_codes'; exactly one, its codec, must say how the tokens are laid out.")
    component = read_fact(stages[0], "component", kind=str, where=f"{where} topology.json flow.audio.stages")
    if component not in components:
        raise RuntimeError(f"ZERO FALLBACK: {where} generates audio tokens but carries no {component!r} component; the "
                           f"tokens are decoded only by the codec built into the container. Remedy: the corrected "
                           f"container with its codec built in.")
    at = f"{where} topology.json flow.audio.stages[{component}].audio_codes"
    codes = stages[0]["audio_codes"]
    layout = {name: [int(p) for p in places] for name, places in read_fact(codes, "layout", kind=dict, where=at).items()}
    keep = read_fact(codes, "keep_samples", kind=list, where=at)
    codec = AudioTokenCodec(component, read_fact(d, "audio_token_start", kind=int, where=f"{where} runtime/defaults.json"),
                            read_fact(codes, "codebook_size", kind=int, where=at), layout,
                            read_fact(codes, "window_frames", kind=int, where=at), tuple(keep))
    if sorted(p for places in layout.values() for p in places) != list(range(codec.frame_tokens)) or not layout:
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {at} 'layout' = {layout} does not name each place of a frame "
                           f"exactly once.")
    if len(keep) != 2 or not 0 <= keep[0] < keep[1] or codec.window_frames < 1 or codec.codebook_size < 1:
        raise RuntimeError(f"ZERO FALLBACK (red line 23): {at} states an impossible window: {codes}.")
    return codec


def audio_code_windows(token_ids, codec: AudioTokenCodec) -> List[Dict[str, List[int]]]:
    """The codec's inputs, one entry per window it decodes, from the generated ids. Pure Python.

    The creator's reading of its own stream: a token at place p of its frame holds `id - token_start - p *
    codebook_size`, and p counts the KEPT tokens alone; a code that is not above zero is dropped (every text id is).
    Each complete frame closes a window of the last `window_frames` frames; the tokens of an unfinished frame are not
    spoken. A window holding a code past the table is not decoded, as the creator's is not."""
    frame, size = codec.frame_tokens, codec.codebook_size
    kept: List[int] = []
    for token in token_ids:
        code = int(token) - codec.token_start - (len(kept) % frame) * size
        if code > 0:
            kept.append(code)
    windows = []
    for end in range(codec.window_frames * frame, len(kept) + 1, frame):
        codes = kept[end - codec.window_frames * frame:end]
        if max(codes) > size:
            continue
        if max(codes) == size:
            raise RuntimeError(f"ZERO FALLBACK: the generated tokens hold the audio code {size}, one past the codec's "
                               f"{size} rows; its creator reads no value there.")
        windows.append({name: [codes[f * frame + p] for f in range(codec.window_frames) for p in places]
                        for name, places in codec.layout.items()})
    return windows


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


def has_shipped_voicepack(nbx_path) -> bool:
    """True when the container ships a non-empty `modules/voices` voicepack directory.

    Unlike `shipped_voices`, returns False rather than raising when `modules/voices` is
    absent, so prompt-templated TTS flows (speaker-tag / dual_ar models) can query
    voicepack presence without crashing while voice-style frontends keep strict checks.
    """
    vdir = Path(nbx_path) / "modules" / "voices"
    return vdir.is_dir() and bool(shipped_voices(nbx_path)[1])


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
        check_reference_audio_component(
            resolved, getattr(self.ctx, "executors", None),
            required_components=("codec.encoder", "reference_encoder", "acoustic_tokenizer", "voice_encoder"),
            flow_name=type(self).__name__, topology=self.ctx.pkg.topology,
        )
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
                                    topology: Optional[Dict[str, Any]] = None) -> None:
    """Refuse `--reference-audio` by name on flows without a wired runtime reference encoder."""
    ref = reference_audio_path(resolved)
    if ref is None:
        return
    avail = set(available_components or ())
    found = next((c for c in required_components if c in avail), None)
    if found is None:
        raise RuntimeError(
            f"ZERO FALLBACK: --reference-audio ({ref!r}) is not supported by this {flow_name} container "
            f"(none of {chr(44).join(required_components)} is packed in components/)."
        )
    raise RuntimeError(
        f"ZERO FALLBACK: --reference-audio ({ref!r}) is not wired in {flow_name} runtime yet "
        f"(component {found!r} is packed, but this flow does not execute a runtime reference-audio encoder)."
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
    ids = None
    for kwargs in (
        {"add_special_tokens": False, "padding": False},
        {"padding": False},
        {"add_special_tokens": False},
        {},
    ):
        try:
            ids = tokenizer.encode(text, **kwargs)
            break
        except TypeError:
            continue
    if ids is None:
        ids = tokenizer.encode(text)
    ids = ids.get("input_ids", ids) if isinstance(ids, dict) else ids
    return [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else list(ids))]


def validate_audio_speech_request_flags(
    family: Optional[str],
    *,
    language: Optional[str] = None,
    task: Optional[str] = None,
    reference_audio: Optional[str] = None,
    mode: Optional[str] = None,
) -> None:
    """Refuse audio/speech request flags (`--language`, `--task`, `--reference-audio`)
    on families or modes that never read them (ZERO FALLBACK, shared by cold CLI,
    warm CLI, and InferenceEngine)."""
    fam = str(family or "").lower()
    if language is not None and fam not in ("stt", "audio_llm"):
        raise RuntimeError(f"ZERO FALLBACK: --language {language!r} is not read by family {fam!r}.")
    if task is not None and fam != "stt":
        raise RuntimeError(f"ZERO FALLBACK: --task {task!r} is not read by family {fam!r}.")
    if reference_audio is not None:
        if fam == "multimodal":
            m = str(mode or "").strip().lower()
            if m not in ("speech", "omni", "audio", "tts"):
                raise RuntimeError(
                    f"ZERO FALLBACK: --reference-audio {reference_audio!r} is not read by "
                    f"multimodal mode {(m or 'text')!r} (only speech-output modes read it)."
                )
        elif fam not in ("tts", "audio"):
            raise RuntimeError(f"ZERO FALLBACK: --reference-audio {reference_audio!r} is not read by family {fam!r}.")


def _render_audio_prompt_template(
    tpl: str, tokenizer, user_prompt: str, default_prompt: str, system_prompt: str, language: str,
) -> Tuple[List[int], List[int]]:
    if language and "{language}" not in tpl:
        raise RuntimeError(
            f"ZERO FALLBACK: --language {language!r} is not supported by this audio_llm container "
            "(audio_prompt_template declares no {language} slot)."
        )
    rendered = tpl.format(audio="{audio}", prompt=user_prompt or default_prompt, system=system_prompt, language=language)
    pre_txt, post_txt = rendered.split("{audio}", 1)
    return _encode_no_special(tokenizer, pre_txt), _encode_no_special(tokenizer, post_txt)


def _render_audio_chat_template(
    placeholder: str, tokenizer, user_prompt: str, system_prompt: str,
) -> Optional[Tuple[List[int], List[int]]]:
    has_ct_fn = getattr(tokenizer, "has_chat_template", None)
    has_ct = bool(has_ct_fn()) if callable(has_ct_fn) else bool(getattr(tokenizer, "chat_template_text", None))
    if not (callable(getattr(tokenizer, "apply_chat_template", None)) and has_ct):
        return None
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    content = f"{placeholder}\n{user_prompt}" if user_prompt else placeholder
    messages.append({"role": "user", "content": content})
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if placeholder not in rendered:
        return None
    pre_txt, post_txt = rendered.split(placeholder, 1)
    return _encode_no_special(tokenizer, pre_txt), _encode_no_special(tokenizer, post_txt)


def resolve_audio_llm_prompt_ids(
    resolved: Dict[str, Any], defaults: Dict[str, Any], tokenizer=None,
) -> Tuple[List[int], List[int]]:
    """Return `(prefix_ids, suffix_ids)` for an `audio_llm` run (shared by both branches).

    Preserves the container's `stt_prefix_ids`/`stt_suffix_ids` when no custom prompt, language,
    or system prompt is requested. Refuses `--task` and refuses `--language` unless
    `audio_prompt_template` declares `{language}`."""
    from neurobrix.core.config.container_contract import read_fact
    default_prefix = [int(x) for x in read_fact(defaults, "stt_prefix_ids", where="audio_llm runtime/defaults.json",
                                                kind=list)]
    default_suffix = [int(x) for x in read_fact(defaults, "stt_suffix_ids", where="audio_llm runtime/defaults.json",
                                                kind=list)]
    task = str(resolved.get("global.task") or resolved.get("task") or "").strip().lower()
    if task:
        raise RuntimeError(
            f"ZERO FALLBACK: --task {task!r} is not supported by audio_llm containers "
            "(use --prompt to give a natural-language instruction instead)."
        )
    user_prompt = str(resolved.get("global.prompt") or resolved.get("prompt") or "").strip()
    system_prompt = str(resolved.get("global.system") or resolved.get("system") or "").strip()
    language = str(resolved.get("global.language") or resolved.get("language") or "").strip()
    default_prompt = str(defaults.get("default_prompt") or "").strip()
    if not (bool(user_prompt) and user_prompt != default_prompt) and not system_prompt and not language:
        return default_prefix, default_suffix
    if tokenizer is None:
        raise RuntimeError(
            "ZERO FALLBACK: custom --prompt/--system/--language on audio_llm requires the "
            "container's embedded tokenizer module, but none is loaded."
        )
    tpl = defaults.get("audio_prompt_template")
    if isinstance(tpl, str) and "{audio}" in tpl:
        return _render_audio_prompt_template(tpl, tokenizer, user_prompt, default_prompt, system_prompt, language)
    if language and language.lower() != "auto":
        raise RuntimeError(
            f"ZERO FALLBACK: --language {language!r} is not supported by this audio_llm container "
            "(no audio_prompt_template with {language} declared in runtime/defaults.json)."
        )
    placeholder = defaults.get("audio_placeholder")
    if isinstance(placeholder, str) and placeholder:
        chat_res = _render_audio_chat_template(placeholder, tokenizer, user_prompt, system_prompt)
        if chat_res is not None:
            return chat_res
    if not default_suffix:
        raise RuntimeError(
            "ZERO FALLBACK: this audio_llm container declares no audio_prompt_template, "
            "no audio_placeholder chat template, and no stt_suffix_ids turn marker to frame a custom prompt."
        )
    prefix_ids = default_prefix + (_encode_no_special(tokenizer, system_prompt) if system_prompt else [])
    prompt_ids = _encode_no_special(tokenizer, user_prompt) if user_prompt else []
    tail = defaults.get("stt_suffix_tail_ids")
    turn_suffix = [int(x) for x in tail] if isinstance(tail, list) and tail else _custom_prompt_turn_suffix(tokenizer, default_suffix)
    return prefix_ids, prompt_ids + turn_suffix


def _custom_prompt_turn_suffix(tokenizer, default_suffix: List[int]) -> List[int]:
    """Keep the container's turn-closing suffix for custom audio_llm prompts while stripping
    trailing STT-only command tokens (e.g. `lang:en` after `[/INST]`)."""
    if len(default_suffix) <= 1 or not callable(getattr(tokenizer, "decode", None)):
        return list(default_suffix)
    try:
        rest_text = tokenizer.decode(default_suffix[1:], skip_special_tokens=True).strip().lower()
    except TypeError:
        rest_text = tokenizer.decode(default_suffix[1:]).strip().lower()
    if rest_text.startswith("lang:"):
        return [default_suffix[0]]
    return list(default_suffix)


def has_reference_audio_cloning(topology: Dict[str, Any], components) -> bool:
    """Single non-raising predicate: True only when the container declares a complete
    reference-audio cloning path (`speaker_encoder` + `speech_tokenizer` in `topology.flow.speech.components`)."""
    comp_set = set(components or ())
    flow = (topology or {}).get("flow") or {}
    speech = flow.get("speech") or {}
    sp_comps = speech.get("components") or {}
    has_sp = any(sp_comps.get(k) and str(sp_comps.get(k)) in comp_set for k in ("speaker_encoder", "voice_encoder", "ve"))
    has_st = any(sp_comps.get(k) and str(sp_comps.get(k)) in comp_set for k in ("speech_tokenizer", "prompt_encoder", "s3_encoder"))
    return bool(has_sp and has_st)
