"""
Audio Flow Utilities - Shared preprocessing and postprocessing.

Used by encoder_decoder, audio_llm, dual_ar, and audio flows.

ZERO SEMANTIC: No model knowledge. All config from topology/defaults.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import logging

from neurobrix.core.runtime.input_extents import first_input_dims

log = logging.getLogger(__name__)


def get_component_input_shape(ctx, comp_name: Optional[str]) -> Optional[Tuple[Optional[int], ...]]:
    """First input tensor shape of the component's graph (DATA-DRIVEN, both branches read it): an int per dim
    the graph freezes, None per dim it declares symbolic (a variable extent, whatever its build-time value)."""
    if comp_name is None:
        return None
    executor = ctx.executors.get(comp_name)
    dag = getattr(executor, "_dag", None) if executor is not None else None
    return None if dag is None else first_input_dims(dag)


def model_config_path(nbx_path: str) -> Path:
    """The container's folder of the front end's configuration: `modules/processor`, else `modules/tokenizer`."""
    for folder in ("modules/processor", "modules/tokenizer"):
        if (Path(nbx_path) / folder).exists():
            return Path(nbx_path) / folder
    raise RuntimeError(f"ZERO FALLBACK: {nbx_path} holds neither modules/processor/ nor modules/tokenizer/, where the "
                       f"configuration of an audio front end is.")


def pooled_frames_shape(src_shape, target_feat: int) -> Optional[List[int]]:
    """The frame pooling between an audio tower and a projector that expects `target_feat`
    features: [B, T, D] -> [B, T // p, D * p] with p = target_feat / D (the tail frames that do
    not fill a group dropped), or None when the widths already agree or do not divide. The flow
    reshapes by it; the plan and the derived census bind the projector with it."""
    if len(src_shape) != 3:
        return None
    B, T, D = src_shape
    if target_feat <= D or target_feat % D:
        return None
    return [B, T // (target_feat // D), target_feat]


def bind_waveform(resolved: Dict[str, Any], component: str) -> None:
    """The sound a request answers with: the primary output of the component that ends its flow."""
    wave = resolved.get(f"{component}.output_0")
    if wave is None:
        raise RuntimeError(f"ZERO FALLBACK: {component!r} ends the flow and gave no sound.")
    resolved["global.output_audio"] = wave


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
        chosen = declared_voice(d)
        if chosen is None and d.get("default_speaker") is not None and str(d.get("default_speaker")).strip():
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


#: the voice of a request that names none on purpose, unless one of the container's bears this name
NO_VOICE = "none"


def _without_its_voice(tts_template: str) -> str:
    """The template as its creator writes it with no voice: the text alone between the marks, what introduces the voice
    left out with it."""
    before, _, after = tts_template.partition("{voice}")
    if "{text}" not in after:
        raise RuntimeError(f"ZERO FALLBACK: --speaker {NO_VOICE}: the container writes its voice after the text "
                           f"({tts_template!r}): name one.")
    return before + after[after.index("{text}"):]


def apply_tts_template(prompt: str, tts_template: Optional[str], *,
                       voice: Optional[str] = None,
                       defaults: Optional[Dict[str, Any]] = None) -> str:
    """Format the container's `tts_prompt_template` with `{text}` and optional `{voice}`,
    validating `voice` against `defaults.voices` when declared; `NO_VOICE` writes the text without one."""
    needs_voice = bool(tts_template and "{voice}" in tts_template)
    if needs_voice and str(voice or "").strip().lower() == NO_VOICE and NO_VOICE not in (v.lower() for v in _declared_names(defaults)):
        tts_template, needs_voice, voice = _without_its_voice(tts_template), False, None
    resolved_voice = validate_declared_voice(voice, defaults, required=needs_voice)
    if not tts_template:
        return prompt
    if "{text}" in tts_template and "{voice}" in tts_template:
        return tts_template.format(text=prompt, voice=resolved_voice)
    if "{text}" in tts_template:
        return tts_template.format(text=prompt)
    return prompt


def words_to_say(prompt: str, defaults: Dict[str, Any], asked: Mapping[str, Any]) -> str:
    """The text a language model that speaks is given for `prompt`: its container's template around it, in the voice the
    request (`asked`, its variables) names; the prompt itself where the container has neither template nor voices."""
    return apply_tts_template(prompt, defaults.get("tts_prompt_template"), voice=request_voice_from_resolved(asked),
                              defaults=defaults)


def tts_llm_token_ids(tokenizer, text: str, templated: bool) -> List[int]:
    """The token ids of a TTS prompt on the LLM tokenization path: a templated text carries its own
    special tokens, so the tokenizer adds none; a bare prompt takes the tokenizer's own. The
    derived census calls it."""
    ids = tokenizer.encode(text, padding=False, add_special_tokens=not templated)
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
    ids = [int(x) for x in input_ids]
    if bos_id is not None and ids and ids[0] == bos_id:
        ids = ids[1:]
    return [int(modality_id)] + speaker_tag_ids(tokenizer, voice, defaults) + ids


def speaker_tag_ids(tokenizer, voice: Optional[str], defaults: Optional[Dict[str, Any]]) -> List[int]:
    """The ids of the container's `speaker_tag_template`, which opens each turn of a dual-AR prompt."""
    from neurobrix.core.config.container_contract import read_fact
    d = defaults or {}
    tag = read_fact(d, "speaker_tag_template", where="dual_ar runtime/defaults.json", kind=str)
    if "{voice}" in tag:
        named = validate_declared_voice(voice, d, required=False)
        if named is None:
            raise RuntimeError(
                f"ZERO FALLBACK (red line 23): the speaker tag {tag!r} names a voice and neither the request "
                f"nor the container names one; the engine does not choose a speaker.")
        tag = tag.replace("{voice}", str(named))
    return [] if tokenizer is None else encode_no_special(tokenizer, tag)


def dual_ar_ids(topology: Optional[Dict[str, Any]], defaults: Optional[Dict[str, Any]],
                model: str = "dual_ar") -> Tuple[int, int, Tuple[int, ...]]:
    """The dual-AR decode's control ids, creator facts of the model, one reader for both branches and the census
    (contract 2.6 and 2.7.3, amendment 15): `topology.flow.dual_ar.semantic_begin_id` (the first semantic id: an
    acoustic code is `max(0, token - semantic_begin_id)` - fish-speech `tokenizer.py:94`, `inference.py:140-141`),
    `flow.dual_ar.modality_id` (the id the creator puts first in the prompt to say its modality, `inference.py:429`)
    and the stop ids `runtime/defaults.json` `stop_token_ids` (the turn end, `inference.py:224`). Each refused by
    name when absent; the engine reads no token name from the tokenizer's table."""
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


def dual_ar_sampling(resolved: Optional[Dict[str, Any]], defaults) -> Dict[str, Any]:
    """What the dual-AR decode samples with, one reader for both branches: `temperature`, `top_p` and
    `repetition_penalty` the request's (`global.<key>`, a user choice) else the container's (contract 2.7.3); the
    penalty's `repetition_window` and `residual_codebook_size` the container's
    (contract 2.7.5, amendment 7, fish-speech `inference.py:151,197`). Each refused by name when absent."""
    from neurobrix.core.config.container_contract import read_fact
    d, req, where = defaults or {}, resolved or {}, "dual_ar runtime/defaults.json"
    out: Dict[str, Any] = {}
    for key in ("temperature", "top_p", "repetition_penalty"):
        asked = req.get(f"global.{key}")
        out[key] = float(asked) if asked is not None else float(read_fact(d, key, where=where, kind=float))
    for key in ("repetition_window", "residual_codebook_size"):
        out[key] = int(read_fact(d, key, where=where, kind=int))
    return out


def creator_penalty_window(history: List[int], window: int) -> List[int]:
    """The ids one residual codebook's repetition penalty sees during post-prefill decode, as the creator's
    `decode_n_tokens` builds them (`fish_speech/models/text2semantic/inference.py:160,198-201`):
    `previous_tokens[codebook_idx + 1]` over the active `window` columns. Before `window` post-prefill steps,
    the remaining columns are still zero, so 0 is in the window too; from `window` steps on, the last `window`
    drawn codes. The prefill step (`previous_tokens=None`) is never penalized and never enters `history`."""
    if len(history) < window:
        return list(history) + [0]
    return list(history[-window:])


def creator_slow_penalty_window(frames: List[List[int]], window: int) -> List[int]:
    """The ids the dual-AR slow head's repetition penalty sees during post-prefill decode, as the creator's
    `decode_one_token_ar` and `decode_n_tokens` build them (`fish_speech/models/text2semantic/inference.py:127,198-201`):
    `window[:, 0]`, the first column of the active `window` (that step's slow token plus its raw acoustic codes
    taken as token ids). At the first post-prefill step (`frames` empty), column 0 is all zeros (`[0]`); before
    `window` post-prefill steps it stays column 0 (`frames[0]`); from `window` steps on it is column `i - window`
    (`frames[-window]`). The prefill step (`previous_tokens=None`) is never penalized and never enters `frames`."""
    if not frames:
        return [0]
    if len(frames) < window:
        return list(frames[0])
    return list(frames[-window])


def creator_nucleus_mask(logits, top_p: float):
    """Mask 1-D already-penalized logits outside the creator's top-p nucleus before temperature scaling
    (`fish_speech/models/text2semantic/inference.py:66-74`): sort descending, compute softmax without temperature,
    remove every candidate with `cum_probs > top_p` while always keeping index 0 (the highest logit), and fill
    removed entries with `-inf`. Pass the result to `draw_from_probabilities(..., top_p=1.0)` so temperature
    scaling and the final softmax happen after the nucleus cut, and temperature 0 remains argmax."""
    import numpy as np
    z = np.array(logits, dtype=np.float64, copy=True)
    if z.size == 0 or top_p >= 1.0:
        return z
    order = np.argsort(-z, kind="stable")
    sorted_z = z[order]
    exp_z = np.exp(sorted_z - sorted_z[0])
    cum_probs = np.cumsum(exp_z / exp_z.sum())
    remove = cum_probs > float(top_p)
    remove[0] = False
    z[order[remove]] = -np.inf
    return z


# Contract 2.7.5 (amendment 7): the speech-diffusion LM's control ids, creator facts of the model (VibeVoice
# `modular_vibevoice_text_tokenizer.py:175-177`), never token names the engine spells.
SPEECH_DIFFUSION_ID_KEYS = ("speech_start_id", "speech_end_id", "speech_diffusion_id")


def speech_diffusion_ids(defaults, where: str) -> Tuple[int, int, int]:
    """(speech start, speech end, speech diffusion) ids as the container declares them; refused by name when one is
    not. Both next-token-diffusion flows and the derived census call it."""
    from neurobrix.core.config.container_contract import read_fact
    start, end, diffusion = (read_fact(defaults or {}, k, where=where, kind=int) for k in SPEECH_DIFFUSION_ID_KEYS)
    return start, end, diffusion


def most_spoken_steps(request, defaults, prompt_length: int, *, plan=None) -> int:
    """The most tokens a next-token diffusion draws after a prompt of `prompt_length`: the request's bound, else the
    container's; where its creator fixes none (`max_tokens` null), the window the prompt leaves, tightened by its
    `max_length_times` (contract 2.7.3 and 2.7.5, amendment 7)."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.runtime_values import max_tokens_of, window_bound
    return int(max_tokens_of(request, defaults, open_bound=lambda: window_bound(
        defaults, prompt_length, times=read_fact(defaults, "max_length_times", where="runtime/defaults.json", kind=int),
        plan=plan, active_window=(request or {}).get("global.active_window"))))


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
    reader = CodeReader(codec)
    return [window for window in map(reader.push, token_ids) if window is not None]


class CodeReader:
    """`audio_code_windows`, one token at a time: `push` gives the window the token closes, None where it closes none."""

    def __init__(self, codec: AudioTokenCodec) -> None:
        self._codec, self._last, self._kept = codec, [], 0      # the codes of the window under way, the count of all

    def push(self, token: int) -> Optional[Dict[str, List[int]]]:
        codec, frame, size = self._codec, self._codec.frame_tokens, self._codec.codebook_size
        code = int(token) - codec.token_start - (self._kept % frame) * size
        if code <= 0:
            return None
        self._kept += 1
        self._last = codes = [*self._last, code][-codec.window_frames * frame:]
        if self._kept % frame or len(codes) < codec.window_frames * frame or max(codes) > size:
            return None
        if max(codes) == size:
            raise RuntimeError(f"ZERO FALLBACK: the generated tokens hold the audio code {size}, one past the codec's "
                               f"{size} rows; its creator reads no value there.")
        return {name: [codes[f * frame + p] for f in range(codec.window_frames) for p in places]
                for name, places in codec.layout.items()}


# ─── Shared helpers ──────────────────────────────────────────────────────────

def has_shipped_voicepack(nbx_path) -> bool:
    """True when the container holds voices: a voice index lists them."""
    from neurobrix.core.module.audio.voice_index import index_of
    return index_of(nbx_path) is not None


def declared_voice(defaults) -> Optional[str]:
    """The voice the container's `runtime/defaults.json` gives a request that names none, None when it declares none. Any
    value that is no name is refused: a voice is never read from one the engine does not understand."""
    value = defaults.get("voice")
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    raise RuntimeError(f"ZERO FALLBACK: runtime/defaults.json declares voice {value!r}, which is no voice name")


def reference_audio_path(resolved: Optional[Dict[str, Any]]) -> Optional[str]:
    """The user-supplied reference audio path (`--reference-audio`), or None."""
    if not isinstance(resolved, dict):
        return None
    for key in ("global.reference_audio", "reference_audio", "global.reference_audio_path"):
        val = resolved.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def _declared_names(defaults) -> List[str]:
    """The voices a container without a voice index names in its `runtime/defaults.json` (its prompt carries them)."""
    named = (defaults or {}).get("voices")
    return [str(v) for v in named] if isinstance(named, (list, tuple)) else []


def voices_to_choose(cache_path, defaults) -> List[str]:
    """The voices a request must choose from - the container holds them and declares no default - else []: what
    `requested_voice` would refuse inside the run, known before it (a served request missing `voice` is a 400)."""
    from neurobrix.core.module.audio.voice_index import index_of
    if declared_voice(defaults) is not None:
        return []
    index = index_of(cache_path)
    if index is None:
        return _declared_names(defaults)
    return [] if index.default else index.names


def _constant_speaker_names(nbx_path, topology=None) -> List[str]:
    """Named voices stored in `runtime/speech_constants.safetensors` under `<flow.speech.speaker_constants>.<voice>.*`."""
    root = Path(nbx_path)
    topo = topology
    if topo is None:
        topo_path = root / "topology.json"
        if topo_path.is_file():
            import json
            try:
                topo = json.loads(topo_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                topo = None
    if not isinstance(topo, dict):
        return []
    speech = (topo.get("flow") or {}).get("speech") or {}
    prefix = speech.get("speaker_constants")
    if not prefix:
        return []
    const_path = root / "runtime" / "speech_constants.safetensors"
    if not const_path.is_file():
        return []
    from neurobrix.nbx.weight_presence import read_safetensors_header
    header, _ = read_safetensors_header(str(const_path))
    declared = sorted({k.split(".")[1] for k in header if k.startswith(f"{prefix}.") and "." in k})
    return declared if declared and declared != ["default"] else []


def voice_listing(nbx_path, defaults, topology=None) -> Optional[Dict[str, Any]]:
    """The voices a container offers, as a client is shown them (`neurobrix inspect --json`, `GET /v1/audio/voices`):
    `{"default": <voice or None>, "voices": [{"id", "language", "espeak", "gender"}, ...]}`, read from its voice index
    (`core/module/audio/voice_index`), `runtime/defaults.json` voices, or `runtime/speech_constants.safetensors`; the
    default is the container's `runtime/defaults.json` voice, else its index's. None for a container that has no voices.
    A `runtime/defaults.json` voice that is not listed is refused by name: it is never advertised, nor replaced."""
    from neurobrix.core.module.audio.voice_index import index_of
    declared = declared_voice(defaults)
    index = index_of(nbx_path)
    source_where = "the voice index"
    if index is not None:
        names = index.names
    else:
        names = _declared_names(defaults)
        source_where = "defaults.voices"
        if not names:
            names = _constant_speaker_names(nbx_path, topology=topology)
            source_where = "runtime/speech_constants.safetensors"
    if not names:
        return None
    if declared is not None and declared not in names:
        raise RuntimeError(f"ZERO FALLBACK: runtime/defaults.json declares voice {declared!r} as the default, and {source_where} "
                           f"lists no such voice ({', '.join(names)}): the container is malformed (rebuild it)")
    return {"default": declared if declared is not None or index is None else index.default,
            "voices": [{"id": v} for v in names] if index is None else
                      [{"id": e.id, "language": e.language, "espeak": e.espeak, "gender": e.gender}
                       for e in (index.entries[n] for n in names)]}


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

    declared = declared_voice(engine.ctx.pkg.defaults)
    if declared is not None:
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


def encode_no_special(tokenizer, text: str) -> List[int]:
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


def has_reference_audio_cloning(topology: Dict[str, Any], components) -> bool:
    """Single non-raising predicate: True only when the container declares a complete
    reference-audio cloning path: `speaker_encoder` + `speech_tokenizer` in `topology.flow.speech.components`, the
    encoder of a dual-AR prompt's reference turns (`topology.flow.dual_ar.reference.component`), or the one of the voices
    of a next-token diffusion (`topology.flow.next_token_diffusion.components.acoustic_encoder`)."""
    comp_set = set(components or ())
    flow = (topology or {}).get("flow") or {}
    if ((flow.get("dual_ar") or {}).get("reference") or {}).get("component") in comp_set:
        return True
    if flow.get("next_token_diffusion", {}).get("components", {}).get("acoustic_encoder") in comp_set:
        return True
    speech = flow.get("speech") or {}
    sp_comps = speech.get("components") or {}
    has_sp = any(sp_comps.get(k) and str(sp_comps.get(k)) in comp_set for k in ("speaker_encoder", "voice_encoder", "ve"))
    has_st = any(sp_comps.get(k) and str(sp_comps.get(k)) in comp_set for k in ("speech_tokenizer", "prompt_encoder", "s3_encoder"))
    return bool(has_sp and has_st)
