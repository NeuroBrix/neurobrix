"""The OpenAI endpoints, each mapped to the loaded family's own flow.

Which endpoint a model serves is read from its FAMILY's declaration (config/families/<family>.yml: `modes.supported`,
`modes.multimodal_strict`, `inputs.required`, `output.default_extension_per_mode`), never from a model name:

  * /v1/chat/completions - a family declaring the `agent` mode: the caller's messages through the chat template
    (`complete_turn`), tools included; a family declaring `chat` (or a multimodal family's `text` mode) without
    `agent`: the whole conversation, each image and sound where its message holds it, through `generate`;
  * /v1/completions - a family declaring `agent`: the raw prompt, no template (`generate`, chat_mode off);
  * /v1/images/generations - a family with a prompt-only mode whose output is a `.png`;
  * /v1/audio/speech - a family with a prompt-only mode whose output is a `.wav`;
  * /v1/audio/transcriptions - a family with a `.txt` mode that requires `--audio`;
  * /v1/embeddings - a family declaring an `embedding` mode (config/families/embedding.yml; none in the catalogue today:
    refused by name for every other family), pooled as the container declares.

Every work request is one operation of the daemon (`ServingDaemon.run_operation`), on the one inference worker,
behind every request of both doors.
"""

from __future__ import annotations

import base64
import math
import json
import logging
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from neurobrix.core.module.vision.visual_detail import DETAIL
from neurobrix.core.runtime.capabilities import declared_flags
from neurobrix.core.runtime.reply_marks import reply_marks
from neurobrix.core.runtime.request_options import RefusedInput
from neurobrix.serving.openai_api import constraint_policy as policy, errors
from neurobrix.serving.openai_api.spoken_reply import SpokenReply, asks_a_sound, audio_part, read_audio, why_not_spoken, words_of
from neurobrix.serving.worker import Work, request_prefix_key

_log = logging.getLogger(__name__)
from neurobrix.serving.openai_api.turn import TurnReader, marks_of_a_request, opens_in_reasoning, reasoning_gap, typed_arguments

# -- what each endpoint reads -------------------------------------------------------------------------------
#: Parameters read by each endpoint. A key outside its set is refused by name; a key of `_NEUTRAL` is accepted
#: only at the value that asks for nothing (what the engine does anyway), refused by name at any other.
_SAID_ALOUD = ("audio", "reference_audio", "task", "language")       # what a chat request says of the voice of its reply
_CHAT_KEYS = {"model", "messages", "response_format", "stream", "stream_options", "max_tokens", "max_completion_tokens",
              "temperature", "top_p", "top_k", "repetition_penalty", "presence_penalty", "seed", "tools", "tool_choice",
              "parallel_tool_calls", "stop", "chat_template_kwargs", "enable_thinking", "reasoning_effort", "documents", "rope_factor", *DETAIL, "user",
              "modalities", *_SAID_ALOUD}
_COMPLETION_KEYS = {"model", "prompt", "stream", "stream_options", "max_tokens", "temperature", "top_p", "top_k",
                    "repetition_penalty", "presence_penalty", "rope_factor", "seed", "stop", "user"}
_IMAGE_KEYS = {"model", "prompt", "negative_prompt", "input_image", "mask_image", "reference_image", "input_video", "strength",
               "n", "size", "response_format", "user", "seed", "steps", "guidance_scale", "output_format", "quality",
               "pag_scale", "guidance_mode", "decoder", "scheduler", "flow_shift", "style", "cfg_normalization",
               "cfg_truncation", "interval_guidance", "outscale", "alpha_upsampler", "ext", "tile", "tile_pad",
               "tile_overlap", "pre_pad", "patches_size", "padding", "pad_size", "fps"}
_VIDEO_KEYS = {"model", "prompt", "negative_prompt", "input_image", "last_image", "input_video", "video", "mask_image",
               "input_video_at", "input_video_frames", "strength", "size", "num_frames",
               "fps", "steps", "guidance_scale", "guidance_scale_2", "image_guidance_scale", "control_scale", "seed",
               "reference_images", "reference_image", "scheduler", "flow_shift", "guidance_type", "apg_mode", "stg_scale", "stg_layers", "step_spacing", "response_format", "output_format", "user"}
_SPEECH_KEYS = {"model", "input", "input_audio", "input_type", "exaggeration", "tts_model", "text_reading", "top_p", "top_k", "min_p",
                "repetition_penalty", "max_tokens", "speed", "split_pattern", "tagger", "phonemes_only", "word_timestamps", "stream", "voice", "no_voice", "reference_audio", "reference_text", "steps", "guidance_scale",
                "language", "response_format", "seed", "temperature"}
_EMBEDDING_KEYS = {"model", "input", "encoding_format", "dimensions", "user"}
_STT_EXTRA_KEYS = {"timestamp_granularities", "timestamp_granularities[]", "word_timestamps", "beam_size", "best_of", "patience", "length_penalty", "condition_on_previous_text", "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold", "clip_timestamps", "hallucination_silence_threshold", "suppress_tokens", "carry_initial_prompt", "max_tokens", "prepend_punctuations", "append_punctuations", "decoding_strategy", "score_norm", "softmax_temperature", "maes_num_steps", "maes_prefix_alpha", "maes_expansion_gamma", "maes_expansion_beta", "segment_gap_threshold", "ngram_lm_model", "ngram_lm_alpha", "temperature_increment_on_fallback", "max_line_width", "max_line_count", "max_words_per_line", "highlight_words"}
_TRANSCRIPTION_KEYS = {"model", "file", "prompt", "language", "task", "response_format", "temperature"} | _STT_EXTRA_KEYS
_TRANSLATION_KEYS = {"model", "file", "prompt", "response_format", "temperature"} | _STT_EXTRA_KEYS

_NEUTRAL = {
    "n": (1,), "logprobs": (False, None), "top_logprobs": (None, 0), "echo": (False,),
    "suffix": (None,), "best_of": (1, None), "frequency_penalty": (0, 0.0, None),
    "logit_bias": (None,), "response_format": (None,), "store": (False, None),
    "metadata": (None,), "service_tier": (None, "auto"), "reasoning_effort": (None,),
}
_WHY = {
    "n": "one choice per request; send n requests",
    "logprobs": "the decode does not return log-probabilities",
    "top_logprobs": "the decode does not return log-probabilities",
    "echo": "the prompt is not echoed",
    "suffix": "no insertion mode",
    "best_of": "one sample per request",
    "frequency_penalty": "not a sampling control of the engine (it reads repetition_penalty)",
    "logit_bias": "the decode takes no logit bias",
    "store": "nothing is stored",
    "metadata": "nothing is stored",
    "service_tier": "one tier",
    "reasoning_effort": "a chat template reads it, and a completion has none",
}


def _refusal(e) -> errors.ApiError:
    """The HTTP answer of a constraint the policy refuses (constraint_policy.ConstraintRefused): the policy names the
    kind and the parameter, the status is this door's."""
    if e.kind == "unsupported":
        return errors.unsupported(e.param, e.why)
    return errors.ApiError(400, e.why, param=e.param)


#: what a compile failure of each kind of constraint is answered with: (the request field said in the message, the
#: param of a 400 - the grammar engine cannot enforce it -, the param of a 501 - the engine is not installed). A forced
#: call's envelope is built from `tools`, and it is `tool_choice` that asked for a grammar at all.
_COMPILE_ANSWERS = {"answer": ("response_format", "response_format", "response_format"),
                    "call": ("tools", "tools", "tool_choice")}


def _compiled(want, tokenizer, kind: str):
    """The grammar of what the policy decided (core/state/constraint.compile_constraint): what the grammar engine
    cannot enforce answers 400 naming it; the engine absent on this machine is refused by name, never a 500."""
    from neurobrix.serving.openai_api.constraint_policy import compile_constraint
    said, invalid_param, missing_param = _COMPILE_ANSWERS[kind]
    try:
        return compile_constraint(want, tokenizer)
    except ValueError as e:
        raise errors.ApiError(400, f"{said}: {e}", param=invalid_param) from e
    except RuntimeError as e:
        raise errors.ApiError(501, f"constrained decoding is not installed on this machine ({e})", type_="server_error",
                              param=missing_param, code="constrained_decoding_not_installed") from e


def _decided(decide, *facts):
    """A decision of the constraint policy, its refusal answered as this door answers."""
    try:
        return decide(*facts)
    except policy.ConstraintRefused as e:
        raise _refusal(e) from e


def _constrained(body, tokenizer, forced, tools, parser, named, reasoning):
    """The grammar a chat request's decode follows, or None: decided by the policy (constraint_policy), compiled by the
    execution seam. The answer's schema is compiled before the tools are weighed against it; a forced call's
    envelope (the template's own, point 9a) after. `reasoning`: the pair the prompt opens inside (None: none); the
    answer then starts after its end and the text the template writes there (turn.reasoning_gap)."""
    reasoning_end, gap = (reasoning[1], reasoning_gap(tokenizer, reasoning)) if reasoning else (None, None)
    want = _decided(policy.answer_constraint, body.get("response_format"), reasoning_end, gap)
    grammar = _compiled(want, tokenizer, "answer")
    call = _decided(policy.with_tools, want, forced, tools, parser, named, body.get("parallel_tool_calls"),
                    reasoning_end, gap)
    return grammar if call is want else _compiled(call, tokenizer, "call")


def _retried(body, tokenizer, tools, parser, reasoning, turn):
    """The grammar of the one retry of an unconstrained turn that wrote a call block its dialect could not read (the
    call forced, as tool_choice required: constraint_policy.retry_an_unparsed_call), or None: no retry."""
    reasoning_end, gap = (reasoning[1], reasoning_gap(tokenizer, reasoning)) if reasoning else (None, None)
    want = policy.retry_an_unparsed_call(turn, tools, parser, body.get("parallel_tool_calls"), reasoning_end, gap)
    return None if want is None else _compiled(want, tokenizer, "call")


def _is_neutral(key: str, value: Any) -> bool:
    if key == "response_format" and isinstance(value, dict):
        return value == {"type": "text"}
    return any(value is a or (type(value) is type(a) and value == a) for a in _NEUTRAL[key])


def _check_keys(body: Dict[str, Any], allowed: set, endpoint: str) -> None:
    for key, value in body.items():
        if key in allowed:
            continue
        if key in _NEUTRAL and _is_neutral(key, value):
            continue
        raise errors.unsupported(key, _WHY.get(key, f"{endpoint} does not read it"))


def _number(body, key, kind=float, low=None, high=None):
    if key not in body or body[key] is None:
        return None
    v = body[key]
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) if kind is float else \
        isinstance(v, int) and not isinstance(v, bool)
    if not ok or (low is not None and v < low) or (high is not None and v > high):
        raise errors.ApiError(400, f"`{key}` must be a {'number' if kind is float else 'integer'}"
                             f"{f' >= {low}' if low is not None else ''}"
                             f"{f' <= {high}' if high is not None else ''}, got {v!r}", param=key)
    return v


def _visual_detail(body) -> Dict[str, Any]:
    """How finely the request asks its images and videos to be read (`core/module/vision/visual_detail`)."""
    out = {}
    for name, option in DETAIL.items():
        if option.kind is str:
            value = body.get(name)
            if value is not None and not isinstance(value, str):
                raise errors.ApiError(400, f"`{name}` is the name of a way of reading, got {value!r}", param=name)
        elif option.kind is bool:
            value = body.get(name)
            if value is not None and not isinstance(value, bool):
                raise errors.ApiError(400, f"`{name}` is true or false, got {value!r}", param=name)
        else:
            value = _number(body, name, option.kind, 1 if option.kind is int else 0)
            if value == 0:
                raise errors.ApiError(400, f"`{name}` is more than 0", param=name)
        if value is not None:
            out[name] = value
    return out


def _sampling(body) -> Dict[str, Any]:
    out = {}
    for key, kind, low, high in (("temperature", float, 0, None), ("top_p", float, 0, 1),
                                 ("top_k", int, 0, None), ("repetition_penalty", float, 0, None),
                                 ("presence_penalty", float, -2.0, 2.0), ("seed", int, None, None)):
        v = _number(body, key, kind, low, high)
        if v is not None:
            out[key] = v
    if body.get("rope_factor") is not None:
        from neurobrix.core.runtime.long_context import validate_rope_factor
        try:
            out["rope_factor"] = validate_rope_factor(body["rope_factor"])
        except ValueError as exc:
            raise errors.ApiError(400, str(exc), param="rope_factor") from exc
    return out


# -- the family's declaration ---------------------------------------------------------------------------------
class Served:
    """What the loaded model's family declares, read once per request (the YAML is cached by the config layer)."""

    def __init__(self, engine) -> None:
        from neurobrix.core.config import get_family_config
        self.family, self._engine = engine.family or "", engine
        cfg = get_family_config(self.family)
        modes = cfg.get("modes") or {}
        self.supported: List[str] = list(modes.get("supported") or [])
        self.default_mode = modes.get("default")
        self.strict = bool(modes.get("multimodal_strict"))
        #: the mode a conversation runs in, None for a family that holds none; what it may call is its chat template's to say
        self.converses_in = next((m for m in ("agent", "chat", *(["text"] if self.strict else [])) if m in self.supported), None)
        self.required: list = list((cfg.get("inputs") or {}).get("required") or [])     # a list: one of its flags
        self.ext: Dict[str, str] = dict((cfg.get("output") or {}).get("default_extension_per_mode") or {})

    package = property(lambda self: self._engine.package, doc="The loaded container (its cache path, defaults).")

    def mode_with(self, ext: str, prompt_only: bool) -> Optional[str]:
        """The mode whose output has `ext` (the default mode first), when the family's required inputs allow a
        request carrying only a prompt (`prompt_only`); None when the family serves no such mode."""
        if prompt_only and any("--prompt" not in declared_flags(entry) for entry in self.required):
            return None
        modes = [m for m in self.supported if self.ext.get(m) == ext]
        if not modes:
            return None
        return self.default_mode if self.default_mode in modes else modes[0]

    def refusal(self, mode: Optional[str]) -> Optional[str]:
        """Why this BUILD does not serve `mode` (`build_refuses_mode`, the rule `run` applies), or None."""
        from neurobrix.core.runtime.build_modes import build_refuses_mode
        return build_refuses_mode(getattr(self.package, "topology", None) or {}, mode) if mode else None

    def mode_arg(self, mode: Optional[str]) -> Dict[str, Any]:
        """The `mode` input of a multimodal-strict family (the others resolve their own)."""
        return {"mode": mode} if (self.strict and mode is not None) else {}


# -- helpers shared by the endpoints ---------------------------------------------------------------------------
def _model(door, body) -> str:
    served = door.daemon.served_name()
    if "model" not in body:
        raise errors.ApiError(400, "`model` is required", param="model")
    if body["model"] != served:
        raise errors.model_not_found(body["model"], served)
    return served



def _parse_stop(body: Dict[str, Any]) -> List[str]:
    raw = body.get("stop")
    if raw is None:
        return []
    if isinstance(raw, str):
        if not raw:
            raise errors.ApiError(400, "`stop` strings must be non-empty", param="stop")
        return [raw]
    if isinstance(raw, list):
        if len(raw) > 4:
            raise errors.ApiError(400, "`stop` accepts at most 4 sequences", param="stop")
        out: List[str] = []
        for item in raw:
            if not isinstance(item, str) or not item:
                raise errors.ApiError(400, "`stop` must be a non-empty string or list of non-empty strings", param="stop")
            out.append(item)
        return out
    raise errors.ApiError(400, "`stop` must be a string or a list of strings", param="stop")


_MAX_CHAT_TEMPLATE_KWARGS_KEYS = 16
_MAX_CHAT_TEMPLATE_KWARGS_BYTES = 4096


def _parse_chat_template_kwargs(body: Dict[str, Any], template_text: Optional[str], *, notes_out: Optional[List[str]] = None,
                                defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from neurobrix.core.module.tokenizer.chat_template import (BUILTIN_TEMPLATE_VARS, TemplateNotAnalysable,
                                                               declared_kwargs, template_uses_documents)
    raw = body.get("chat_template_kwargs")
    top_think = body.get("enable_thinking")
    if top_think is not None and not isinstance(top_think, bool):
        raise errors.ApiError(400, "`enable_thinking` must be a boolean", param="enable_thinking")
    effort = body.get("reasoning_effort")
    if effort is not None and not isinstance(effort, str):
        raise errors.ApiError(400, "`reasoning_effort` must be a string", param="reasoning_effort")
    if raw is None and top_think is None and effort is None:
        return {}
    if raw is not None and not isinstance(raw, dict):
        raise errors.ApiError(400, "`chat_template_kwargs` must be an object", param="chat_template_kwargs")
    raw = dict(raw or {})
    if top_think is not None:
        if "enable_thinking" in raw and raw["enable_thinking"] != top_think:
            raise errors.ApiError(400, "`enable_thinking` conflicts with `chat_template_kwargs.enable_thinking`",
                                  param="enable_thinking")
        raw["enable_thinking"] = top_think
    if effort is not None and raw.setdefault("reasoning_effort", effort) != effort:
        raise errors.ApiError(400, "`reasoning_effort` conflicts with `chat_template_kwargs.reasoning_effort`", param="reasoning_effort")
    if len(raw) > _MAX_CHAT_TEMPLATE_KWARGS_KEYS:
        raise errors.ApiError(400, f"`chat_template_kwargs` accepts at most {_MAX_CHAT_TEMPLATE_KWARGS_KEYS} keys", param="chat_template_kwargs")
    try:
        if len(json.dumps(raw).encode("utf-8")) > _MAX_CHAT_TEMPLATE_KWARGS_BYTES:
            raise errors.ApiError(400, f"`chat_template_kwargs` exceeds {_MAX_CHAT_TEMPLATE_KWARGS_BYTES} bytes", param="chat_template_kwargs")
    except (TypeError, ValueError):
        raise errors.ApiError(400, "`chat_template_kwargs` values must be JSON-serializable", param="chat_template_kwargs")
    try:
        allowed_set = set(declared_kwargs(template_text, strict=True))
    except TemplateNotAnalysable as exc:
        raise errors.ApiError(500, f"this model's chat template cannot be analysed, so `chat_template_kwargs` cannot "
                                   f"be checked against it ({exc})", param="chat_template_kwargs")
    if isinstance(defaults, dict) and isinstance(defaults.get("chat_template_options"), dict):
        allowed_set.update(k for k in defaults["chat_template_options"] if k not in BUILTIN_TEMPLATE_VARS)
    if template_text and template_uses_documents(template_text):
        allowed_set.add("documents")
    allowed = frozenset(allowed_set)
    notes: List[str] = []
    for name in ("enable_thinking", "reasoning_effort"):
        if body.get(name) is not None and name not in allowed and name not in (body.get("chat_template_kwargs") or {}):
            _msg = f"{name} is not read by this model's chat template: ignored"
            _log.info(_msg)
            notes.append(_msg)
            del raw[name]
    cleaned: Dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k:
            raise errors.ApiError(400, "`chat_template_kwargs` keys must be non-empty strings", param="chat_template_kwargs")
        if k in BUILTIN_TEMPLATE_VARS:
            raise errors.ApiError(400, f"`chat_template_kwargs` cannot override reserved template parameter '{k}'", param="chat_template_kwargs")
        if k not in allowed:
            _msg = f"chat_template_kwargs '{k}' is not read by this model's chat template: ignored"
            _log.info(_msg)
            notes.append(_msg)
            continue
        cleaned[k] = v
    if notes_out is not None:
        notes_out.extend(notes)
    return cleaned


def _run(door, handler, method: str, work, deliver=None, on_op=None, *, prefix_key=None, hear=None) -> Tuple[Any, Dict[str, Any]]:
    """One operation of the daemon for this HTTP request: admitted under the queue bound, run on the worker,
    watched for a vanished client; returns (op, the result) or raises the OpenAI error."""
    daemon = door.daemon
    from neurobrix.serving.operations import ServerBusy
    try:
        op = daemon._ops.open(method, handler.requested_op_id(), max_queued=door.settings["http_max_queued"])
    except ServerBusy as e:
        raise errors.ApiError(429, str(e), "server_busy", code="server_busy")
    except ValueError as e:
        raise errors.ApiError(400, str(e), code="op_id")
    handler.op_id = op.op_id
    op.accept_slow = handler.accept_slow      # this request's consent to a slow plan, for its own work only
    if on_op is not None:
        on_op(op)
    door.watch(handler, op)
    state, result = daemon.run_operation(op, work, deliver, prefix_key=prefix_key, **({} if hear is None else {"hear": hear}))
    snap = daemon._ops.snapshot(op)
    if snap["state"] == "failed":
        if snap.get("slow_consent"):    # a slower plan asked mid-request: the structured slow-plan answer (409)
            from neurobrix.core.slow_consent import SlowPlanConsentRequired
            asked = SlowPlanConsentRequired.from_record(snap["slow_consent"])
            raise errors.SlowConsentApiError(asked.model, asked.assessment)
        if snap.get("api_code"):        # refused during the work for the request's own fault: the same 400 as before it
            raise errors.ApiError(400, snap.get("detail") or "the request was refused",
                                  param=None if snap["api_code"] == RefusedInput.api_code else "messages", code=snap["api_code"])
        raise errors.ApiError(500, snap.get("detail") or "the request failed", "server_error", code="engine_error")
    if snap["state"] in ("stopped",):
        raise errors.ApiError(503, "the daemon is shutting down; the request was stopped", "server_error",
                              None, "shutting_down")
    return op, dict(result or {})


def _spool(door, op_hint: str) -> Path:
    path = door.spool_root / op_hint
    path.mkdir(parents=True, exist_ok=False)
    return path


#: the parts of a message that are not text: the sense each is for, and the extension of a file whose type names none
_MEDIA_PARTS = {"image_url": ("image", ".png"), "input_audio": ("audio", ".wav"),
                "video_url": ("video", ".mp4"), "input_video": ("video", ".mp4")}


def _media_part(part: Dict[str, Any], spool: Path, where: str) -> Dict[str, str]:
    """An image or a video (a data URL: the server fetches nothing from the network) or a sound (base64 and its format) as
    the turn's own part ({type, path}), written to the request's spool under `where` it stands in the conversation."""
    from neurobrix.serving.openai_api.media_params import spool_data_url
    kind = part.get("type")
    if kind not in _MEDIA_PARTS:
        raise errors.unsupported(f"content part type {kind!r}", f"a part is text, {', '.join(_MEDIA_PARTS)}")
    sense, extension = _MEDIA_PARTS[kind]
    given = part.get(kind)
    if sense != "audio" and isinstance(given, dict):
        given = given.get("url")
    elif sense == "audio" and not isinstance(given, dict):
        given = {}
    return {"type": sense, "path": str(spool_data_url(given, spool, kind=sense, param=kind, default_ext=extension, name=where))}


def _text_of(content) -> Tuple[str, List[Dict[str, Any]]]:
    """A message's text and its non-text parts."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise errors.ApiError(400, "a message's `content` is a string or a list of parts", param="messages")
    texts, media = [], []
    for part in content:
        if not isinstance(part, dict):
            raise errors.ApiError(400, "a content part is an object", param="messages")
        if part.get("type") == "text":
            texts.append(str(part.get("text", "")))
        else:
            media.append(part)
    return "".join(texts), media


def _parts_of(content, spool: Path, message: str):
    """What a message says, as a turn of the conversation holds it: its text, or its parts in the order the caller wrote
    them, the media written to `spool`."""
    if not isinstance(content, list):
        return _text_of(content)[0]
    _text_of(content)                                                       # each part is an object
    return [{"type": "text", "text": str(part.get("text", ""))} if part.get("type") == "text" else
            _media_part(part, spool, f"{message}-{i}") for i, part in enumerate(content)]


def _text_alone(content, message: str) -> str:
    text, media = _text_of(content)
    if media:
        raise errors.unsupported(f"messages[{message}].content", "this model's family reads text only")
    return text


def _copy_message_extras(m: Dict[str, Any], msg: Dict[str, Any], idx: int) -> None:
    """Copy past-turn reasoning_content (null = absent, non-str = 400) and tool_call_id / name."""
    if msg["role"] == "assistant":
        rc = m.get("reasoning_content") if m.get("reasoning_content") is not None else m.get("reasoning")
        if rc is not None:
            if not isinstance(rc, str):
                raise errors.ApiError(400, f"messages[{idx}].reasoning_content must be a string", param="messages")
            msg["reasoning_content"] = rc
    for key in ("tool_call_id", "name"):
        if key in m:
            msg[key] = m[key]


def _apply_documents_and_controls(raw_docs: Any, template: str, ctk: Dict[str, Any]) -> List[str]:
    """Validate `documents` and `controls` against `template`, attaching them to `ctk` and returning client notes."""
    from neurobrix.core.module.tokenizer.chat_template import apply_document_kwargs
    raw_controls = ctk.pop("controls", None)
    try:
        return apply_document_kwargs(ctk, raw_docs, raw_controls, template)
    except ValueError as exc:
        raise errors.ApiError(400, str(exc), param="documents") from exc


def _template_kwargs_and_notes(body: Dict[str, Any], template: str,
                               defaults: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[str]]:
    raw_docs = body.get("documents")
    parse_body = body
    raw_ctk = body.get("chat_template_kwargs")
    if isinstance(raw_ctk, dict) and "documents" in raw_ctk:
        ctk_docs = raw_ctk["documents"]
        if raw_docs is not None and ctk_docs is not None:
            raise errors.ApiError(400, "`documents` conflicts with `chat_template_kwargs.documents`", param="documents")
        if raw_docs is None:
            raw_docs = ctk_docs
        parse_body = {**body, "chat_template_kwargs": {k: v for k, v in raw_ctk.items() if k != "documents"}}
    ctk_notes: List[str] = []
    ctk = _parse_chat_template_kwargs(parse_body, template, notes_out=ctk_notes, defaults=defaults)
    return ctk, [*ctk_notes, *_apply_documents_and_controls(raw_docs, template, ctk)]


def _template_messages(messages, template: str, family: str, content_of=_text_alone) -> List[Dict[str, Any]]:
    """The caller's OpenAI messages as the chat template reads them (the transformers convention): `content_of` each,
    an assistant's tool calls with their arguments as an object, each tool result answering an earlier call where
    the template has no tool-call format of its own (_results_answered)."""
    if not isinstance(messages, list) or not messages:
        raise errors.ApiError(400, "`messages` must be a non-empty list", param="messages")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise errors.ApiError(400, f"messages[{i}] needs a role among system, developer, user, assistant, tool", param="messages")
        role = "system" if m["role"] == "developer" else m["role"]
        msg: Dict[str, Any] = {"role": role, "content": content_of(words_of(m, str(i)), str(i))}
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = (c or {}).get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        raise errors.ApiError(400, f"messages[{i}].tool_calls: arguments is not JSON", param="messages")
                calls.append({"id": c.get("id"), "type": "function",
                              "function": {"name": fn.get("name"), "arguments": args}})
            msg["tool_calls"] = calls
        _copy_message_extras(m, msg, i)
        out.append(msg)
    return _results_answered(out, template, family)


def _results_answered(messages, template: str, family: str) -> List[Dict[str, Any]]:
    """`messages`, once the history the family's declared format writes for a template without a tool-call format
    (parsers.select_parser) holds: a tool result that answers no earlier call is the request's fault, a 400 naming
    its tool_call_id. A template with its own format writes its history itself."""
    from neurobrix.serving.tool_calls.parsers import UnansweredToolResult, select_parser
    parser = select_parser(template, family) if any(m["role"] == "tool" for m in messages) else None
    if parser is not None and parser.declared is not None:
        try:
            parser.with_declared_tools(messages, None)
        except UnansweredToolResult as e:
            raise errors.ApiError(400, str(e), param=f"messages[{e.index}].tool_call_id") from e
    return messages


def _call_record(op_id: str, index: int, call, tools) -> Dict[str, Any]:
    arguments = typed_arguments(call.arguments, call.name, tools)
    return {"id": call.call_id(op_id, index), "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


# -- endpoints ------------------------------------------------------------------------------------------------
def models(door) -> Dict[str, Any]:
    return {"object": "list", "data": [model_record(door)]}


def _engine_template_loaded(engine) -> bool:
    loaded = getattr(engine, "is_loaded", True)
    if callable(loaded):
        loaded = loaded()
    if not loaded:
        return False
    if hasattr(engine, "_executor") and getattr(engine, "_executor") is None:
        return False
    return True


def held_tool_choices(engine, template: str) -> List[str]:
    """The `tool_choice` values chat_completions holds for the loaded model, read from what it checks: tools need the
    family's agent mode and a tool-call dialect, the chat template's own or, for a template that declares none, the
    one its family declares (else refused by name); a forced call (`required` or a named function) also needs the
    grammar engine on this machine (else 501), and so does `auto` in the family's declared format (a call or its
    reply form, both shaped by the grammar). `[]`: tools are refused."""
    from neurobrix.core.state.constraint import grammar_engine_installed
    from neurobrix.serving.tool_calls.parsers import select_parser
    served = Served(engine)
    parser = select_parser(template, served.family) if served.converses_in else None
    if parser is None:
        return []
    grammar = grammar_engine_installed()
    return [*(["auto"] if parser.declared is None or grammar else []), "none", *(["required"] if grammar else [])]


#: why a `tool_choice` the model's tool format allows is not held: the one thing it lacks (held_tool_choices)
_WITHOUT_GRAMMAR = ("the grammar engine cannot be imported on this machine (not installed, or installed and failing to "
                    "import): nbxgrammar, a dependency of neurobrix (pip install nbxgrammar), shapes this choice")


def withheld_tool_choices(held: Optional[List[str]]) -> Optional[Dict[str, str]]:
    """The `tool_choice` values the model's tool format allows and the door does not hold, each with why: once a model
    takes tools, every choice it does not hold is one the grammar engine shapes (held_tool_choices), so a client reads
    the missing dependency by name instead of a silent `auto` (a Linux capture ran an agent on `auto` and the model
    wrote its calls as a fenced JSON block, 2026-12-20). None before the model is loaded, {} when nothing is withheld."""
    if held is None:
        return None
    return {c: _WITHOUT_GRAMMAR for c in ("auto", "none", "required") if held and c not in held}


def model_record(door) -> Dict[str, Any]:
    from neurobrix.core.module.tokenizer.chat_template import declared_kwargs
    from neurobrix.serving.openai_api.media_params import served_capabilities
    engine = door.daemon._engine
    if _engine_template_loaded(engine):
        template = engine.chat_template_text() if callable(getattr(engine, "chat_template_text", None)) else ""
        ctk: Optional[List[str]] = declared_kwargs(template)
        choices: Optional[List[str]] = held_tool_choices(engine, template)
    else:
        ctk, choices = None, None
    return {
        "id": door.daemon.served_name(),
        "object": "model",
        "created": door.started,
        "owned_by": "neurobrix",
        "chat_template_kwargs": ctk,
        "context_length": _context_length(engine),
        "tool_choice": choices,
        "tool_choice_withheld": withheld_tool_choices(choices),
        "neurobrix": {
            "family": engine.family,
            "warm_serving": bool(getattr(engine, "_warm_serving", False)),
            "capabilities": served_capabilities(door) if getattr(engine, "package", None) is not None else None,
        },
    }


def capabilities(door) -> Dict[str, Any]:
    """`GET /v1/capabilities`: container-driven capabilities of the served model."""
    from neurobrix.core.runtime.capabilities import container_specialties
    from neurobrix.serving.openai_api.media_params import served_capabilities, served_package
    model = door.daemon.served_name()
    return {
        "object": "neurobrix.capabilities",
        "model": model,
        "family": getattr(getattr(door.daemon, "_engine", None), "family", ""),
        "specialties": container_specialties(getattr(served_package(door), "manifest", None), model),
        "capabilities": served_capabilities(door),
    }


def _context_length(engine) -> Optional[int]:
    """The positions a served session of the model holds (InferenceEngine.session_reach: the container's context
    window as the plan serves it), for a client to display; None before the model is loaded, and None for a model
    that holds no decode session (an image model whose text encoder carries a chat template has no KV cache plan: it
    has no context to state). The server trims a max_tokens past it to the context end: no client clamps."""
    reach = getattr(engine, "session_reach", None)
    if not callable(reach) or not _engine_template_loaded(engine):
        return None
    if not engine.holds_decode_session():
        return None
    return int(reach()[0])


def _turn_reader(tokenizer, parser, marks, opens, hold_unparsed=False) -> TurnReader:
    """The reader of one chat turn, told the gap the template writes before a reply (core/runtime/reply_boundary);
    `hold_unparsed`: the turn may be decoded once more, so an unparsed call block is kept back until released."""
    from neurobrix.core.runtime.reply_boundary import reply_gap
    return TurnReader(tokenizer, parser=parser, reasoning=marks and marks.reasoning, answer=marks and marks.answer,
                      opens_in_reasoning=opens, gap=reply_gap(tokenizer), hold_unparsed=hold_unparsed)


def _creators_order(package) -> Optional[List[str]]:
    """The order the container of a model that converses puts a prompt and its media in (`prompt_order`); None where it
    has no chat template, or states none: its one form takes them in whatever order they were written."""
    from neurobrix.core.module.tokenizer.chat_template import has_a_chat_template
    flow = (getattr(package, "topology", None) or {}).get("flow") or {}
    order = (flow.get("vlm") or flow).get("prompt_order")
    return order if order and has_a_chat_template(package.cache_path) else None


def _one_question(turns, order: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """The request of a conversation that one prompt and one of each medium say: a single message of the user, after a
    system text or none, whose parts are one text and one image and one sound at most, in the `order` the model's creator
    puts them in; None for any other (a video among them), which keeps its turns as they were written."""
    system = turns[0]["content"] if turns[0]["role"] == "system" else None
    asked = turns[1:] if system is not None else turns
    if [turn["role"] for turn in asked] != ["user"]:
        return None
    parts = asked[0]["content"]
    parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts
    kinds = [part["type"] for part in parts]
    if "video" in kinds or len(set(kinds)) != len(kinds) or (order and [name for name in order if name in kinds] != kinds):
        return None
    text, media = _text_of(parts)
    if not isinstance(system or "", str):
        system, of_system = _text_of(system)
        if of_system:
            return None
    names = {"image": "image_path", "audio": "audio_path"}
    return {"prompt": text, **({"system": system} if system else {}), **{names[part["type"]]: part["path"] for part in media}}


def _calls_of(served, model, body, template, tools, choice):
    """(the tools a conversation about images and sounds states, the reader of their calls, the function it must call): what
    the family's chat template writes and reads, else a refusal by name."""
    from neurobrix.serving.tool_calls.parsers import select_parser
    parser = select_parser(template, served.family) if tools else None
    if tools and parser is None:
        raise errors.not_served("/v1/chat/completions with tools", model, served.family, "its chat template declares no tool-call format")
    if choice == "none":
        parser = None
    return tools, parser, choice["function"]["name"] if isinstance(choice, dict) else None


def _marks_of(served, tokenizer, params) -> Tuple[Any, bool]:
    """(the marks of the replies of a model that sees or hears, None for one that reasons with none, whether the reply to
    this request starts inside its reasoning)."""
    from neurobrix.core.flow.conversation import ConversationRefused
    asked = {f"global.{name}": params[name] for name in ("prompt", "system", "messages", "tools", "enable_thinking",
                                                         "chat_template_kwargs", "audio_path") if params.get(name) is not None}
    try:
        return marks_of_a_request(served.package, tokenizer, asked, ["image"] if params.get("image_path") else [])
    except ConversationRefused as exc:
        raise errors.ApiError(400, str(exc), param="messages", code=exc.api_code) from exc


def _asked_aloud(served, model: str, body, params: Dict[str, Any], spool: Path) -> Optional[SpokenReply]:
    """The reply asked aloud (None: in text alone), `params` given what the request says of its voice and the mode that
    speaks."""
    from neurobrix.serving.openai_api.media_params import spool_data_url
    audio = read_audio(body)
    if audio.get("voice") is not None:
        params["speaker"] = _voice_asked(audio["voice"], spool)
    for key in ("task", "language"):
        if body.get(key) is not None:
            params[key] = str(body[key])
    if body.get("reference_audio") is not None:
        params["reference_audio"] = str(spool_data_url(body["reference_audio"], spool, kind="audio", param="reference_audio",
                                                       default_ext=".wav", name="voice"))
    if not asks_a_sound(body):
        return None
    why = why_not_spoken(served.supported, served.package.topology)
    if why:
        raise errors.not_served("/v1/chat/completions with audio", model, served.family, why)
    params.update(served.mode_arg("audio"))
    return SpokenReply(spool / "reply.wav", audio.get("format") or "wav")


def _prepare_non_agent_chat(door, served, model, body, decode, tools, tokenizer, template, ctk):
    mode = served.converses_in
    if mode is None or served.refusal(mode):
        raise errors.not_served("/v1/chat/completions", model, served.family,
                                served.refusal(mode) or "its family declares no chat or text-answer mode")
    choice = body.get("tool_choice")
    tools, parser, named = _calls_of(served, model, body, template, tools, choice)
    enable_thinking = ctk.pop("enable_thinking", None)
    spool = _spool(door, f"{int(time.time() * 1e6)}")
    try:
        turns = _template_messages(body.get("messages"), template, served.family, lambda said, where: _parts_of(said, spool, where))
        params: Dict[str, Any] = {**(_one_question(turns, _creators_order(served.package)) or {"messages": turns}), **decode, **served.mode_arg(mode)}
        for name, value in (("tools", tools), ("enable_thinking", enable_thinking), ("chat_template_kwargs", ctk or None)):
            if value is not None:
                params[name] = value
        spoken = _asked_aloud(served, model, body, params, spool)
        _what_the_model_reads(door, params)
        if spoken is not None:
            params["output_path"] = str(spoken.path)
        marks, opens = _marks_of(served, tokenizer, params)
        grammar = _constrained(body, tokenizer, choice == "required" or named is not None, tools, parser, named,
                               marks.reasoning if opens else None)
        if grammar is not None:
            params["grammar"] = grammar
    except Exception:
        shutil.rmtree(spool, ignore_errors=True)
        raise
    work = lambda **call: door.daemon._call_engine("generate", {**params, **call})   # noqa: E731
    again = _retry_of(grammar is not None, body, tokenizer, tools, parser, marks, opens, work)
    reader = _turn_reader(tokenizer, parser, marks, opens, hold_unparsed=again is not None) if tokenizer is not None else None
    return spool, reader, work, tools, again, spoken


def _tools(body) -> Optional[list]:
    """The request's `tools` (None: none), each an object with type "function" and a function name: anything else is
    the client's error, answered 400 naming the field (its index for an entry)."""
    tools = body.get("tools") or None
    if tools is not None and not isinstance(tools, list):
        raise errors.ApiError(400, "`tools` is a list of {type: function, function: {name, ...}}", param="tools")
    for i, t in enumerate(tools or []):
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(t, dict) or t.get("type") != "function" or not isinstance(fn, dict) or \
                not isinstance(fn.get("name"), str) or not fn["name"]:
            raise errors.ApiError(400, f'tools[{i}] must be an object with type "function" and a function name',
                                  param=f"tools[{i}]")
    return tools


def _tools_and_choice(body) -> Tuple[Optional[list], Any, Optional[str]]:
    """(the request's `tools`, its `tool_choice`, the function that choice names), a choice no request can make refused."""
    tools = _tools(body)
    choice = body.get("tool_choice")
    named = (choice.get("function") or {}).get("name") if isinstance(choice, dict) else None
    if isinstance(choice, dict) and (choice.get("type") != "function" or not isinstance(named, str)):
        raise errors.ApiError(400, "tool_choice names a function as {type: function, function: {name}}", param="tool_choice")
    if not isinstance(choice, dict) and choice not in (None, "auto", "none", "required"):
        raise errors.ApiError(400, f"tool_choice {choice!r}: auto, none, required or a named function", param="tool_choice")
    forced = choice == "required" or named is not None
    if forced and not tools:
        raise errors.ApiError(400, "tool_choice forces a call and the request declares no tools", param="tool_choice")
    _decided(policy.single_call_needs_a_forced_call, body.get("parallel_tool_calls"), forced)
    return tools, choice, named


def chat_completions(door, handler, body) -> Optional[Dict[str, Any]]:
    _check_keys(body, _CHAT_KEYS, "/v1/chat/completions")
    model = _model(door, body)
    engine = door.daemon._engine
    served = Served(engine)
    stream = bool(body.get("stream"))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage")) if stream else False
    max_tokens = _number(body, "max_completion_tokens", int, 1)
    if max_tokens is None:
        max_tokens = _number(body, "max_tokens", int, 1)
    decode = _sampling(body)
    if max_tokens is not None:
        decode["max_tokens"] = max_tokens
    detail = _visual_detail(body)
    tools, choice, named = _tools_and_choice(body)
    forced = choice == "required" or named is not None
    stops = _parse_stop(body)
    tokenizer = engine.tokenizer
    template = engine.chat_template_text()
    ctk, notes = _template_kwargs_and_notes(body, template, defaults=getattr(engine, "defaults", None))
    spoken = None
    if "agent" in served.supported:
        if asks_a_sound(body):
            raise errors.not_served("/v1/chat/completions with audio", model, served.family, why_not_spoken(served.supported, None))
        notes += [f"`{name}` is not read by this model, which sees nothing: ignored" for name in detail]
        notes += [f"`{name}` is not read by this model, which answers in text: ignored" for name in _SAID_ALOUD if name in body]
        messages = _template_messages(body.get("messages"), template, served.family)
        parser = None
        if tools:
            from neurobrix.serving.tool_calls.parsers import select_parser
            parser = select_parser(template, served.family)
            if parser is None:
                raise errors.not_served("/v1/chat/completions with tools", model, served.family,
                                        "no chat template, nor a tool-call format declared for it")
            if choice == "none":     # a format the engine declares is written only for the call it forces
                tools, parser = (tools if parser.declared is None else None), None
        marks, opens = reply_marks(tokenizer), False
        if marks is not None:
            kwargs = dict(ctk)
            if tools:
                kwargs["tools"] = tools
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
            opens = opens_in_reasoning(prompt, marks)
        grammar = _constrained(body, tokenizer, forced, tools, parser, named, marks.reasoning if opens else None)
        again = _retry_of(grammar is not None, body, tokenizer, tools, parser, marks, opens, lambda **call: engine.complete_turn(
            messages, tools=tools, chat_template_kwargs=ctk or None, **call, **decode))
        reader = _turn_reader(tokenizer, parser, marks, opens, hold_unparsed=again is not None)
        extra = {"grammar": grammar} if grammar is not None else {}
        from neurobrix.core.runtime.prompt_length import ContextLengthExceeded, ConversationNotKept
        try:          # a prompt that alone fills what a served session holds: refused before it runs (OpenAI's code)
            handler.note = "; ".join(n for n in (*notes, engine.check_context(messages, tools=tools, chat_template_kwargs=ctk or None, **decode)) if n) or None
        except (ContextLengthExceeded, ConversationNotKept) as e:    # the request's fault: a 400 naming it
            raise errors.ApiError(400, str(e), param="messages", code=e.api_code) from e
        work = _agent_work(door, engine, messages, tools, ctk, extra, decode)
        spool = None
    else:
        handler.note, (spool, reader, work, tools, again, spoken) = "; ".join(notes) or None, _prepare_non_agent_chat(
            door, served, model, body, {**decode, **detail}, tools, tokenizer, template, ctk)

    created = int(time.time())
    method = "complete" if "agent" in served.supported else "generate"
    try:
        if stream:
            return _stream_chat(door, handler, method, model, created, reader, work, tools, include_usage, stops, again, prefix_key=request_prefix_key(method, body), spoken=spoken)
        op, result, turn, stopper = _run_nonstream(door, handler, method, reader, work, stops, again, prefix_key=request_prefix_key(method, body))
        return _finalize_nonstream_chat(op, result, turn, stopper, tools, created, model, spoken)
    finally:
        if spool is not None:
            shutil.rmtree(spool, ignore_errors=True)


def _agent_work(door, engine, messages, tools, ctk, extra, decode) -> Work:
    """The agent turn as work: its call, and - when this daemon interleaves requests and this one may run beside others
    (`engine.batchable`) - the same turn as units that keep no session."""
    steps = None
    if door.daemon.batches_requests() and engine.batchable("complete", {**extra, **decode}):
        steps = lambda: engine.complete_turn_steps(messages, tools=tools, chat_template_kwargs=ctk or None, **decode)   # noqa: E731
    return Work(lambda: engine.complete_turn(messages, tools=tools, chat_template_kwargs=ctk or None, **extra, **decode), steps)


def _retry_of(constrained, body, tokenizer, tools, parser, marks, opens, decoded):
    """The one retry of a turn whose call block did not parse: the turn -> the reader and the work of the same request
    decoded again with the call forced by the grammar (`decoded` runs it), or None (no retry for that turn); None for
    a request whose turn is never retried (constraint_policy.an_unparsed_call_is_retried)."""
    if not policy.an_unparsed_call_is_retried(constrained, tools, parser):
        return None

    def again(turn):
        forced_call = _retried(body, tokenizer, tools, parser, marks.reasoning if opens else None, turn)
        if forced_call is None:
            return None
        return _turn_reader(tokenizer, parser, marks, opens), lambda: decoded(grammar=forced_call)
    return again


def _run_nonstream(door, handler, method, reader, work, stops, again, *, prefix_key=None):
    """A non-streamed chat operation, its caller stops matched as it runs, then its turn read; a turn `again` retries
    (an unparsed call block) runs once more. Returns (op, result, turn, stop matcher)."""
    from neurobrix.serving.openai_api.stop_buffer import make_nonstream_stopper
    stopper, stop_deliver, on_op = make_nonstream_stopper(stops, reader)
    op, result = _run(door, handler, method, work, deliver=stop_deliver, on_op=on_op, prefix_key=prefix_key)
    turn = _read_turn(reader, result, stop_deliver)
    retried = again(turn) if (again is not None and turn is not None and not stopper.stopped and not _at_its_bound(result)) else None
    if retried is not None:                     # the unparsed block is not the answer: the turn, once more, forced
        reader, work = retried
        stopper, stop_deliver, on_op = make_nonstream_stopper(stops, reader)
        op, result = _run(door, handler, method, work, deliver=stop_deliver, on_op=on_op, prefix_key=prefix_key)
        turn = _read_turn(reader, result, stop_deliver)
    return op, result, turn, stopper


def _read_turn(reader, result, stop_deliver):
    """The finished turn of a non-streamed result (its ids pushed here unless the stop matcher pushed them while it
    ran), or None when there is no reader or no ids (the text is the answer)."""
    ids = result.get("token_ids")
    if reader is None or ids is None:
        return None
    if stop_deliver is None:
        for t in ids:
            reader.push(t)
    reader.finish()
    return reader.turn


def _finalize_nonstream_chat(op, result, turn, stopper, tools, created, model, spoken=None):
    from neurobrix.serving.openai_api.stop_buffer import apply_stop_to_content
    ids = result.get("token_ids")
    if turn is not None:
        content, reasoning_text, calls = turn.content, turn.reasoning, turn.calls
    else:
        content, reasoning_text, calls = result.get("text", ""), "", []
    content, hit_stop = apply_stop_to_content(stopper, content)
    message: Dict[str, Any] = {"role": "assistant", "content": content if (content or not calls) else None}
    if reasoning_text:
        message["reasoning_content"] = reasoning_text
    if calls:
        message["tool_calls"] = [_call_record(op.op_id, i, c, tools) for i, c in enumerate(calls)]
    if spoken is not None:
        message["audio"] = audio_part(op.op_id, created, spoken.sound(), content)
    out = {"id": f"chatcmpl-{op.op_id}", "object": "chat.completion", "created": created, "model": model,
           "choices": [{"index": 0, "message": message,
                        "finish_reason": "stop" if hit_stop else _finish(result, calls, turn.malformed if turn else ())}]}
    usage = _usage(result, ids)
    if usage is not None:
        out["usage"] = usage
    if result.get("compaction"):            # the history was compacted before the ceiling (serving/session.py): said
        out["compaction"] = result["compaction"]
    return out


def _finish(result, calls, unparsed=()) -> str:
    """Why a turn ended; `unparsed`: the call blocks it wrote that did not parse, the last of which a bound may have cut."""
    if _at_its_bound(result) and (unparsed or not calls):
        return "length"
    return "tool_calls" if calls else "stop"


def _at_its_bound(result) -> bool:
    """Whether the reply holds as many tokens as it could: its last words may be missing."""
    bound, ids = result.get("max_tokens"), result.get("token_ids")
    return bound is not None and ids is not None and len(ids) >= int(bound)


def _usage(result, ids) -> Optional[Dict[str, int]]:
    if result.get("prompt_tokens") is None or ids is None:
        return None
    p, c = int(result["prompt_tokens"]), len(ids)
    out = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
    if result.get("cached_tokens") is not None:          # held on the card or restored from the host tier
        out["prompt_tokens_details"] = {"cached_tokens": int(result["cached_tokens"])}
    return out


def _emit_stream_deltas(sse, chunk, handler, state, tools, stopper, deltas):
    for d in deltas:
        if stopper.stopped:
            return
        if d.channel == "content":
            emit, hit = stopper.push(d.text)
            if emit:
                sse.send(chunk({"content": emit}))
            if hit:
                if state["op"] is not None:
                    state["op"].stop_event.set()
                return
        elif d.channel == "reasoning":
            sse.send(chunk({"reasoning_content": d.text}))
        else:
            rec = _call_record(handler.op_id, state["calls"], d.call, tools)
            sse.send(chunk({"tool_calls": [{"index": state["calls"], **rec}]}))
            state["calls"] += 1


def _stream_chat(door, handler, method, model, created, reader, work, tools, include_usage,
                 stops: Optional[List[str]] = None, again=None, *, prefix_key=None, spoken=None) -> None:
    """`again`: the turn -> the reader and work of its one retry (an unparsed call block, chat_completions), or None.
    `spoken`: the reply is given aloud too, its sound whole after its text."""
    from neurobrix.serving.openai_api.stop_buffer import StopBuffer
    stopper = StopBuffer(stops or [])
    sse = handler.start_sse()
    state: Dict[str, Any] = {"id": None, "calls": 0, "op": None, "reader": reader}
    chunk = lambda delta, finish=None: {"id": state["id"], "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    def deliver(step, n, token_id, done):
        if stopper.stopped:
            return
        if state["id"] is None:
            state["id"] = f"chatcmpl-{handler.op_id}"
            sse.send(chunk({"role": "assistant", "content": ""}))
        if state["reader"] is not None:
            _emit_stream_deltas(sse, chunk, handler, state, tools, stopper, state["reader"].push(token_id))

    last = None                                 # the finished turn's last deltas, once read before the end
    try:
        op, result = _run(door, handler, method, work, deliver=lambda *a: sse.guard(deliver, *a), on_op=lambda o: state.__setitem__("op", o), prefix_key=prefix_key)
        if reader is not None and again is not None and not stopper.stopped:
            last = reader.finish()
            retried = None if _at_its_bound(result) else again(reader.turn)
            if retried is None:                 # no retry: the answer kept back goes out after the rest
                last += reader.release_held()
            else:                               # the unparsed block is not the answer: the turn, once more, forced
                _emit_stream_deltas(sse, chunk, handler, state, tools, stopper, last)
                last, (reader, work) = None, retried
                state["reader"] = reader
                op, result = _run(door, handler, method, work, deliver=lambda *a: sse.guard(deliver, *a),
                                  on_op=lambda o: state.__setitem__("op", o), prefix_key=prefix_key)
        sound = None if spoken is None else spoken.sound()
    except errors.ApiError as e:
        if not sse.started:
            raise
        sse.send(e.body())
        sse.done()
        return None
    if state["id"] is None:
        state["id"] = f"chatcmpl-{op.op_id}"
        sse.send(chunk({"role": "assistant", "content": ""}))
    ids = result.get("token_ids")
    if reader is not None:
        if not stopper.stopped:
            _emit_stream_deltas(sse, chunk, handler, state, tools, stopper, reader.finish() if last is None else last)
            tail = stopper.flush()
            if tail:
                sse.send(chunk({"content": tail}))
        calls, text = reader.turn.calls, reader.turn.content
    else:
        text = result.get("text", "")
        if stopper.active and text:
            text, _ = stopper.truncate(text)
        if text:
            sse.send(chunk({"content": text}))
        calls = []
    if sound is not None:
        sse.send(chunk({"audio": audio_part(op.op_id, created, sound, stopper.truncate(text)[0])}))
    final = chunk({}, "stop" if stopper.stopped else _finish(result, calls, reader.turn.malformed if reader else ()))
    if result.get("compaction"):            # the history was compacted before the ceiling: announced on the last chunk
        final["compaction"] = result["compaction"]
    sse.send(final)
    if include_usage:
        sse.send({"id": state["id"], "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": _usage(result, ids)})
    sse.done()
    return None

def completions(door, handler, body) -> Optional[Dict[str, Any]]:
    _check_keys(body, _COMPLETION_KEYS, "/v1/completions")
    model = _model(door, body)
    engine = door.daemon._engine
    served = Served(engine)
    if "agent" not in served.supported:
        raise errors.not_served("/v1/completions", model, served.family,
                                "a raw-prompt completion is a language model's (a family declaring `agent`)")
    prompt = body.get("prompt")
    if not isinstance(prompt, str):
        raise errors.unsupported("prompt", "one prompt string per request")
    decode = _sampling(body)
    mt = _number(body, "max_tokens", int, 1)
    if mt is not None:
        decode["max_tokens"] = mt
    stop_seqs = _parse_stop(body)
    params = {"prompt": prompt, "chat_mode": False, **decode}
    work = lambda: door.daemon._call_engine("generate", dict(params))   # noqa: E731
    created = int(time.time())
    if body.get("stream"):
        return _stream_completion(door, handler, engine, model, created, work, stop_seqs)
    op, result = _run(door, handler, "generate", work)
    from neurobrix.serving.openai_api.stop_buffer import StopBuffer, apply_stop_to_content
    text, hit = apply_stop_to_content(StopBuffer(stop_seqs), result.get("text", ""))
    finish = "stop" if hit else _finish(result, [])
    return {"id": f"cmpl-{op.op_id}", "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}]}


def _stream_completion(door, handler, engine, model: str, created: int, work, stop_seqs: List[str]) -> Optional[Dict[str, Any]]:
    from neurobrix.serving.openai_api.stop_buffer import StopBuffer
    sse = handler.start_sse()
    reader = TurnReader(engine.tokenizer)
    stopper = StopBuffer(stop_seqs)
    active_op: List[Any] = [None]

    def deliver(step, n, token_id, done):
        if stopper.stopped:
            return
        for d in reader.push(token_id):
            emit, hit = stopper.push(d.text)
            if emit:
                sse.send({"id": f"cmpl-{handler.op_id}", "object": "text_completion", "created": created,
                          "model": model, "choices": [{"index": 0, "text": emit, "finish_reason": None}]})
            if hit:
                if active_op[0] is not None:
                    active_op[0].stop_event.set()
                return

    try:
        op, result = _run(door, handler, "generate", work, deliver=lambda *a: sse.guard(deliver, *a), on_op=lambda o: active_op.__setitem__(0, o))
    except errors.ApiError as e:
        if not sse.started:
            raise
        sse.send(e.body())
        sse.done()
        return None
    tail = ""
    if not stopper.stopped:
        for d in reader.finish():
            emit, hit = stopper.push(d.text)
            tail += emit
            if hit:
                break
        if not stopper.stopped:
            tail += stopper.flush()
    finish = "stop" if stopper.stopped else _finish(result, [])
    sse.send({"id": f"cmpl-{op.op_id}", "object": "text_completion", "created": created, "model": model,
              "choices": [{"index": 0, "text": tail, "finish_reason": finish}]})
    sse.done()
    return None


def _binary(door, handler, endpoint, mode, params, ext) -> bytes:
    """Run a generate whose output is a file of the family's own format; return its bytes."""
    return _binary_and_told(door, handler, endpoint, params, ext)[0]


def _binary_and_told(door, handler, endpoint, params, ext, hear=None) -> Tuple[bytes, Dict[str, Any]]:
    """(the bytes of the file of the family's own format, the engine's answer beside it); no byte for a request of the
    phonemes alone, which makes no file. `hear` is given each piece of its sound as it is made."""
    spool = _spool(door, f"{int(time.time() * 1e6)}")
    try:
        params = dict(params, output_path=str(spool / f"out{ext}"))
        op, result = _run(door, handler, "generate", lambda: door.daemon._call_engine("generate", params), hear=hear)
        if params.get("phonemes_only"):
            return b"", result
        saved = result.get("output_path")
        if not saved or not Path(saved).is_file():
            raise errors.ApiError(500, f"{endpoint}: the flow wrote no {ext} file", "server_error", code="engine_error")
        return Path(saved).read_bytes(), result
    finally:
        shutil.rmtree(spool, ignore_errors=True)


def _parse_size(body: Dict[str, Any], params: Dict[str, Any]) -> None:
    size = body.get("size")
    if size not in (None, "auto"):
        try:
            w, h = (int(x) for x in str(size).lower().split("x"))
        except ValueError:
            raise errors.ApiError(400, f"`size` is WIDTHxHEIGHT, got {size!r}", param="size")
        params["width"], params["height"] = w, h


def _negative_prompt(body: Dict[str, Any], params: Dict[str, Any]) -> None:
    neg = body.get("negative_prompt")
    if neg is None:
        return
    if not isinstance(neg, str):
        raise errors.ApiError(400, "`negative_prompt` must be a string", param="negative_prompt")
    params["negative_prompt"] = neg


#: the key of a served body for an option the command line names otherwise
_BODY_KEYS = {"--speaker": "voice", "--phonemes": "input", "--audio": "input_audio"}


def _what_the_model_reads(door, params: Dict[str, Any]) -> Optional[str]:
    """The mode the request runs as on the served model, `params` left with what that model reads
    (`core/runtime/request_options`, the command line's own reader: the rest is ignored, said in one line of the
    daemon's log). An input the model cannot do without, when absent, is the client's error."""
    from neurobrix.core.flow.conversation import ConversationRefused
    from neurobrix.core.runtime.request_options import MissingInput, model_of, refuse_a_missing_input, settle
    from neurobrix.serving.openai_api.media_params import served_package
    pkg = served_package(door)
    model = model_of(pkg.cache_path, pkg.manifest, pkg.topology, pkg.defaults)
    try:
        settled = settle(model, params, mode_required=False)
    except ConversationRefused as exc:
        raise errors.ApiError(400, str(exc), param="messages", code=exc.api_code) from exc
    for name in settled.unread:
        del params[name]
    params.update(settled.runs_as)
    if settled.said:
        _log.info(settled.said)
    try:
        refuse_a_missing_input(model, params, settled.mode)
    except MissingInput as exc:
        key = exc.flag.lstrip("-").replace("-", "_")
        raise errors.ApiError(400, f"`{key}` is required: {exc}", param=key) from exc
    except RefusedInput as exc:
        raise errors.ApiError(400, str(exc), param=_BODY_KEYS.get(exc.flag, exc.flag.lstrip("-").replace("-", "_"))) from exc
    return settled.mode


def _image_mode(served: Served, model: str, params: Dict[str, Any], settled: Optional[str]) -> str:
    """The mode an image request runs as, once what the model does not read is off it."""
    if served.family == "upscaler" and "image_path" not in params and "input_video" not in params:
        raise errors.ApiError(400, "`input_image` or `input_video` is required for an upscaler model", param="input_image")
    mode = settled if ("image_path" in params or "input_video" in params) else served.mode_with(".png", prompt_only=True)
    if mode is None or served.refusal(mode):
        raise errors.not_served("/v1/images/generations", model, served.family,
                                served.refusal(mode) or "its family has no prompt-only mode that writes an image")
    return mode


def _spool_image_media(door, body: Dict[str, Any], params: Dict[str, Any], spool_data_url):
    if not any(k in params for k in ("image_path", "mask_path", "reference_image", "input_video")):
        return None
    spool = _spool(door, f"{int(time.time() * 1e6)}")
    for b_key, p_key, kind, ext in (
        ("input_image", "image_path", "image", ".png"),
        ("mask_image", "mask_path", "image", ".png"),
        ("reference_image", "reference_image", "image", ".png"),
        ("input_video", "input_video", "video", ".mp4"),
    ):
        if p_key in params and b_key in body:
            params[p_key] = str(spool_data_url(body[b_key], spool, kind=kind, param=b_key, default_ext=ext))
    return spool


def _parse_upscale_numbers(body: Dict[str, Any], params: Dict[str, Any]) -> None:
    for k, kind, lo in (
        ("outscale", float, 1e-9), ("fps", float, 1e-9),
        ("tile", int, 1), ("tile_pad", int, 0), ("tile_overlap", int, 0),
        ("pre_pad", int, 0), ("patches_size", int, 1), ("padding", int, 0), ("pad_size", int, 0),
    ):
        v = _number(body, k, kind, lo)
        if v is not None:
            params[k] = v


def images_generations(door, handler, body) -> Dict[str, Any]:
    from neurobrix.serving.openai_api.media_params import check_strength, spool_data_url
    _check_keys({k: v for k, v in body.items() if k != "n"}, _IMAGE_KEYS, "/v1/images/generations")
    model = _model(door, body)
    served = Served(door.daemon._engine)
    if served.family != "upscaler" and (not isinstance(body.get("prompt"), str) or not body["prompt"]):
        raise errors.ApiError(400, "`prompt` is required", param="prompt")
    if body.get("response_format") not in (None, "b64_json"):
        raise errors.unsupported("response_format", "only b64_json: the server hosts no files to link to")
    if body.get("output_format") not in (None, "png"):
        raise errors.unsupported("output_format", "only png: the engine writes PNG images")
    if body.get("quality") not in (None, "auto", "standard"):
        raise errors.unsupported("quality", "only auto or standard: the engine has no quality tiers; "
                                            "`steps` and `guidance_scale` set the render")
    n = _number(body, "n", int, 1) or 1
    params: Dict[str, Any] = {**served.mode_arg(served.mode_with(".png", prompt_only=False))}
    for key, name in (
        ("prompt", "prompt"), ("strength", "strength"), ("input_image", "image_path"),
        ("mask_image", "mask_path"), ("reference_image", "reference_image"), ("input_video", "input_video"), ("pag_scale", "pag_scale"),
        ("guidance_mode", "guidance_mode"), ("decoder", "decoder"), ("scheduler", "scheduler"),
        ("flow_shift", "flow_shift"), ("style", "style"), ("cfg_normalization", "cfg_normalization"),
        ("cfg_truncation", "cfg_truncation"), ("interval_guidance", "interval_guidance"),
        ("outscale", "outscale"), ("alpha_upsampler", "alpha_upsampler"), ("ext", "ext"),
        ("tile", "tile"), ("tile_pad", "tile_pad"), ("tile_overlap", "tile_overlap"),
        ("pre_pad", "pre_pad"), ("patches_size", "patches_size"), ("padding", "padding"),
        ("pad_size", "pad_size"), ("fps", "fps"),
    ):
        if body.get(key) not in (None, ""):
            params[name] = body[key]
    _parse_size(body, params)
    _parse_upscale_numbers(body, params)
    steps = _number(body, "steps", int, 1)
    if steps is not None:
        params["steps"] = steps
    cfg = _number(body, "guidance_scale", float, 0)
    if cfg is not None:
        params["cfg"] = cfg
    _negative_prompt(body, params)
    mode = _image_mode(served, model, params, _what_the_model_reads(door, params))
    check_strength(door, params)
    seed = _number(body, "seed", int)
    spool = _spool_image_media(door, body, params, spool_data_url)
    try:
        data = []
        if n > 1:
            params["num_images"] = n
            if seed is None:
                seed = int(time.time() * 1e6) & 0x7FFFFFFF
        if seed is not None:
            params["seed"] = seed
        for i in range(n):
            one = dict(params)
            if n > 1:
                one["batch_image_index"] = i
            png = _binary(door, handler, "/v1/images/generations", mode, one, ".png")
            data.append({"b64_json": base64.b64encode(png).decode("ascii")})
    finally:
        if spool is not None:
            shutil.rmtree(spool, ignore_errors=True)
    return {"created": int(time.time()), "data": data}


def _check_the_part_of_the_video(door, params: Dict[str, Any]) -> None:
    """A part of the video its model is not told is the client's error, before anything runs."""
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.runtime.resolution.i2v_spec import VIDEO_PLACES, told_clip
    from neurobrix.serving.openai_api.media_params import served_package
    if "video_path" not in params:
        return
    at, frames = params.get("video_at"), params.get("video_frames")
    if at is not None and at not in tuple(VIDEO_PLACES):
        raise errors.ApiError(400, f"`input_video_at` is {' or '.join(VIDEO_PLACES)}", param="input_video_at")
    package = served_package(door)
    try:
        told_clip(package.cache_path, package.topology, door.daemon.served_name(), at, frames, params.get("num_frames"))
    except ContractRefusal:
        raise
    except RuntimeError as refused:
        raise errors.ApiError(400, str(refused), param="input_video_frames" if frames is not None else "input_video_at" if at else "num_frames") from refused


#: the images and the video a video request gives (`video` is `input_video`, by its other name): the key of its body, the
#: engine's name for it, its kind and the extension of a file that states none
_VIDEO_FILES = (("input_image", "image_path", "image", ".png"), ("last_image", "last_image_path", "image", ".png"),
                ("input_video", "video_path", "video", ".mp4"), ("video", "video_path", "video", ".mp4"),
                ("mask_image", "mask_path", "image", ".png"))


def _parse_video_lot2a_opts(body: Dict[str, Any], params: Dict[str, Any]) -> Optional[List[Any]]:
    for key in ("scheduler", "guidance_type", "apg_mode", "step_spacing"):
        if body.get(key) is not None:
            params[key] = str(body[key])
    if body.get("stg_layers") is not None:
        params["stg_layers"] = body["stg_layers"]
    raw_refs = body.get("reference_images")
    if raw_refs is None and body.get("reference_image") is not None:
        raw_refs = [body["reference_image"]]
    if raw_refs is not None and not isinstance(raw_refs, list):
        raise errors.ApiError(400, "`reference_images` must be a list of image data URLs (data:image/...;base64,...)", param="reference_images")
    return raw_refs


def videos_generations(door, handler, body) -> Any:
    """`POST /v1/videos/generations`: t2v, i2v (`input_image`, `last_image`), and v2v (`input_video` or `video`,
    with `input_video_at` and `input_video_frames` for a model told a part of it, and `mask_image` for one that edits
    what a mask shows)."""
    from neurobrix.serving.openai_api.media_params import check_strength, served_capabilities, spool_data_url
    _check_keys(body, _VIDEO_KEYS, "/v1/videos/generations")
    model = _model(door, body)
    served = Served(getattr(door.daemon, "_engine", None))
    if served.family != "video":
        raise errors.not_served("/v1/videos/generations", model, served.family, "its family does not generate video")
    if body.get("input_video") is not None and body.get("video") is not None:
        raise errors.ApiError(400, "pass either `input_video` or `video`, not both", param="video")
    given_video = any(body.get(key) is not None for key in ("input_video", "video"))
    if given_video and "v2v" not in (served_capabilities(door).get("modes", {}).get("supported") or []):
        _log.info(f"the video given is not read by {model}: ignored")
        body = {key: given for key, given in body.items() if key not in ("input_video", "video")}
    if not isinstance(body.get("prompt"), str) or not body["prompt"]:
        raise errors.ApiError(400, "`prompt` is required", param="prompt")
    fmt = body.get("response_format")
    if fmt not in (None, "b64_json", "mp4"):
        raise errors.unsupported("response_format", "only b64_json or mp4")
    if body.get("output_format") not in (None, "mp4"):
        raise errors.unsupported("output_format", "only mp4: the engine writes MP4 videos")
    params: Dict[str, Any] = {"prompt": body["prompt"]}
    files = [file for file in _VIDEO_FILES if body.get(file[0]) is not None]
    for key, name in (("strength", "strength"), ("input_video_at", "video_at"), *(file[:2] for file in files)):
        if body.get(key) is not None:
            params[name] = body[key]
    _parse_size(body, params)
    for k, dst, typ, lo in (
        ("num_frames", "num_frames", int, 1), ("fps", "fps", int, 1), ("input_video_frames", "video_frames", int, 1),
        ("steps", "steps", int, 1), ("guidance_scale", "cfg", float, 0),
        ("guidance_scale_2", "cfg_2", float, 0), ("image_guidance_scale", "image_cfg", float, 0),
        ("control_scale", "control_scale", float, None), ("flow_shift", "flow_shift", float, 0), ("stg_scale", "stg_scale", float, 0), ("seed", "seed", int, None),
    ):
        v = _number(body, k, typ, lo)
        if v is not None:
            params[dst] = v
    raw_refs = _parse_video_lot2a_opts(body, params)
    if raw_refs:
        params["reference_image"] = "given"
    _negative_prompt(body, params)
    mode = params["mode"] = _what_the_model_reads(door, params)
    _check_the_part_of_the_video(door, params)
    check_strength(door, params)
    files = [file for file in files if file[1] in params]
    keep_refs = bool(raw_refs and "reference_image" in params)
    spool = _spool(door, f"{int(time.time() * 1e6)}") if (files or keep_refs) else None
    try:
        for key, name, kind, extension in files:
            params[name] = str(spool_data_url(body[key], spool, kind=kind, param=key, default_ext=extension))
        if keep_refs:
            params["reference_image"] = [
                str(spool_data_url(item, spool, kind="image", param=f"reference_images_{idx}", default_ext=".png"))
                for idx, item in enumerate(raw_refs)
            ]
        mp4 = _binary(door, handler, "/v1/videos/generations", mode, params, ".mp4")
    finally:
        if spool is not None:
            shutil.rmtree(spool, ignore_errors=True)
    if fmt == "mp4":
        return mp4
    return {"created": int(time.time()), "data": [{"b64_json": base64.b64encode(mp4).decode("ascii"), "mime_type": "video/mp4"}]}


def audio_voices(door) -> Dict[str, Any]:
    """`GET /v1/audio/voices`: the voices the served model speaks in and its default (`audio_utils.voice_listing`);
    a model that ships no voices is refused by name."""
    from neurobrix.core.flow.audio_utils import voice_listing
    package = door.daemon.served_package()
    listing = voice_listing(package.cache_path, package.defaults)
    if listing is None:
        raise errors.ApiError(404, f"{door.daemon.served_name()} ships no voices", "invalid_request_error", None,
                              "no_voices")
    return {"object": "list", "default": listing["default"],
            "data": [{"object": "voice", **v} for v in listing["voices"]]}


def _each(value: Any) -> List[Any]:
    return value if isinstance(value, list) else [value]


def _voice_file(url: str, folder: Path) -> str:
    """The path of a voice given as a data URL, written under the name its own first bytes say it is read by."""
    from neurobrix.serving.openai_api.media_params import spool_data_url
    folder.mkdir()
    path = spool_data_url(url, folder, kind="application", param="voice", default_ext=".bin")
    pickled = path.read_bytes()[:2] == b"PK"                  # what PyTorch saves is a zip archive
    return str(path.rename(folder / ("voice.pt" if pickled else "voice.safetensors")))


def _voice_asked(voice: Any, spool: Path) -> str:
    """One voice of a request: a name, several between commas, a file as a data URL, or `{"mix": [names and files]}`. A
    path is never read for a client: it would be one of the server's files."""
    from neurobrix.core.module.audio.spoken_voice import is_a_file
    parts = voice.get("mix") if isinstance(voice, dict) and set(voice) == {"mix"} else [voice]
    if not isinstance(parts, list) or not parts or not all(isinstance(part, str) and part for part in parts):
        raise errors.ApiError(400, "`voice` must be a voice's name, a data URL of its file, {\"mix\": [several of them]}, or "
                                   "a list of voices, one a speaker", param="voice")
    given = []
    for part in parts:
        if part.startswith("data:"):
            given.append(_voice_file(part, spool / f"voice{len(list(spool.iterdir()))}"))
        elif any(is_a_file(name.strip()) for name in part.split(",")):
            raise errors.ApiError(400, "`voice`: the file of a voice is given as a data URL (data:...;base64,...): a path of "
                                       "the server is not read", param="voice")
        else:
            given.append(part)
    return ",".join(given)


def _spoken_params(body: Dict[str, Any], params: Dict[str, Any], spool: Path) -> None:
    """What the request says of the speech itself, beside its text and what every generation reads."""
    for key in ("reference_text", "reference_audio"):
        if body.get(key) == []:
            raise errors.ApiError(400, f"`{key}` is an empty list: give one or several, or leave the key out", param=key)
    if body.get("voice") is not None:
        voices = [_voice_asked(voice, spool) for voice in _each(body["voice"])]
        params["speaker"] = voices if isinstance(body["voice"], list) else voices[0]
    for key, dst in (("no_voice",) * 2, ("phonemes_only",) * 2, ("word_timestamps",) * 2, ("stream", "as_made")):
        if body.get(key) is not None and not isinstance(body[key], bool):
            raise errors.ApiError(400, f"`{key}` must be true or false", param=key)
        if body.get(key):
            params[dst] = True
    if body.get("stream") and (body.get("phonemes_only") or body.get("word_timestamps")):
        raise errors.ApiError(400, "`stream` gives the sound alone, as it is made; `word_timestamps` and `phonemes_only` answer "
                                   "in JSON: ask for one or the other", param="stream")
    if body.get("input_type") not in (None, "text", "phonemes"):
        raise errors.ApiError(400, "`input_type` is text or phonemes", param="input_type")
    if body.get("input_type") == "phonemes":
        params["phonemes"] = True
    if body.get("speed") is not None:
        params["speed"] = body["speed"]
    for key in ("language", "tts_model", "text_reading", "split_pattern", "tagger"):
        if body.get(key) is not None:
            params[key] = str(body[key])
    if body.get("reference_text") is not None:
        words = [str(one) for one in _each(body["reference_text"])]
        params["reference_text"] = words if len(words) > 1 else words[0]


def _sound_as_it_is_made(door, handler, defaults, params) -> None:
    """The WAV sent piece by piece, as the voice makes them; a request that fails before the first is answered by its error."""
    from neurobrix.core.config.container_contract import read_count
    from neurobrix.core.module.audio.sound_as_made import SoundAsMade
    answer = handler.start_sound()
    sound = SoundAsMade(answer.send, read_count(defaults, "sample_rate", "runtime/defaults.json"))
    _binary_and_told(door, handler, "/v1/audio/speech", params, ".wav", hear=sound.hear)
    sound.tell()
    answer.done()


def audio_speech(door, handler, body) -> Any:
    """`POST /v1/audio/speech`: the sound, as a WAV file, sent as it is made for `stream`; a JSON object that holds it (`audio`, in base64) with the text,
    the phonemes and the times of what is said for `word_timestamps`; the phonemes alone for `phonemes_only`."""
    _check_keys(body, _SPEECH_KEYS, "/v1/audio/speech")
    model = _model(door, body)
    served = Served(door.daemon._engine)
    mode = served.mode_with(".wav", prompt_only=True)
    if mode is None:
        raise errors.not_served("/v1/audio/speech", model, served.family,
                                "its family has no prompt-only mode that writes audio")
    from neurobrix.core.runtime.speech_model import says_a_sound_again
    said_again = body.get("input_audio") is not None and says_a_sound_again(served.package.topology)
    if not said_again and (not isinstance(body.get("input"), str) or not body["input"]):
        raise errors.ApiError(400, "`input` is required", param="input")
    if body.get("response_format") not in (None, "wav"):
        raise errors.unsupported("response_format", "only wav: the engine ships no audio encoder")
    from neurobrix.core.flow.audio_utils import voices_to_choose
    if body.get("voice") is None and (voices := voices_to_choose(served.package.cache_path, served.package.defaults)):
        raise errors.ApiError(400, f"`voice` is required: this model ships {len(voices)} voices and declares none as "
                                   f"its default: {', '.join(voices)}", param="voice")
    params: Dict[str, Any] = {**served.mode_arg(mode), **({"prompt": body["input"]} if body.get("input") else {})}
    for key, dst, kind, lo in (
        ("seed", "seed", int, None), ("temperature", "temperature", float, None), ("top_p", "top_p", float, 0),
        ("top_k", "top_k", int, 0), ("min_p", "min_p", float, None), ("repetition_penalty", "repetition_penalty", float, 0),
        ("max_tokens", "max_tokens", int, 1), ("exaggeration", "exaggeration", float, None),
        ("steps", "steps", int, 1), ("guidance_scale", "cfg", float, 0),
    ):
        v = _number(body, key, kind, lo)
        if v is not None:
            params[dst] = v
    if body.get("reference_audio") is not None:
        params["reference_audio"] = body["reference_audio"]
    if body.get("input_audio") is not None:
        params["audio_path"] = body["input_audio"]
    spool = _spool(door, f"{int(time.time() * 1e6)}")
    try:
        _spoken_params(body, params, spool)
        _what_the_model_reads(door, params)
        if "reference_audio" in params:
            from neurobrix.serving.openai_api.media_params import spool_data_url
            sounds = []
            for n, sound in enumerate(_each(params["reference_audio"])):
                (folder := spool / str(n)).mkdir()
                sounds.append(str(spool_data_url(sound, folder, kind="audio", param="reference_audio", default_ext=".wav")))
            params["reference_audio"] = sounds if len(sounds) > 1 else sounds[0]
        if "audio_path" in params:
            from neurobrix.serving.openai_api.media_params import spool_data_url
            (folder := spool / "again").mkdir()
            params["audio_path"] = str(spool_data_url(params["audio_path"], folder, kind="audio", param="input_audio", default_ext=".wav"))
        if params.pop("as_made", None):
            return _sound_as_it_is_made(door, handler, served.package.defaults, params)
        if not (params.get("phonemes_only") or params.get("word_timestamps")):
            return _binary(door, handler, "/v1/audio/speech", mode, params, ".wav")
        sound, answer = _binary_and_told(door, handler, "/v1/audio/speech", params, ".wav")
        return answer["spoken"] if params.get("phonemes_only") else {"audio": base64.b64encode(sound).decode("ascii"), "format": "wav", **answer["spoken"]}
    finally:
        shutil.rmtree(spool, ignore_errors=True)


def _parse_stt_granularities(form: Dict[str, Any]) -> List[str]:
    raw_gran = form.get("timestamp_granularities[]")
    if raw_gran is None:
        raw_gran = form.get("timestamp_granularities")
    if isinstance(raw_gran, str):
        granularities = [g.strip() for g in raw_gran.split(",") if g.strip()]
    elif isinstance(raw_gran, list):
        granularities = [str(g).strip() for g in raw_gran if str(g).strip()]
    else:
        granularities = []
    for g in granularities:
        if g not in ("segment", "word"):
            raise errors.ApiError(400, f"unsupported timestamp_granularity {g!r} (expected 'segment' or 'word')", param="timestamp_granularities")
    return granularities


def _parse_strict_bool(val: Any, key: str) -> bool:
    if isinstance(val, bool):
        return val
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise errors.ApiError(400, f"`{key}` must be a boolean (true/false/1/0), got {val!r}", param=key)


def _parse_stt_form_params(form: Dict[str, Any], granularities: List[str], params: Dict[str, Any]) -> Dict[str, Any]:
    if "word" in granularities:
        params["word_timestamps"] = True
    for bkey in ("word_timestamps", "condition_on_previous_text", "carry_initial_prompt", "score_norm"):
        if form.get(bkey) not in (None, ""):
            params[bkey] = _parse_strict_bool(form[bkey], bkey)
    for ikey in ("beam_size", "best_of", "max_tokens", "maes_num_steps", "maes_prefix_alpha", "maes_expansion_beta", "segment_gap_threshold"):
        if form.get(ikey) not in (None, ""):
            try:
                params[ikey] = int(form[ikey])
            except ValueError:
                raise errors.ApiError(400, f"`{ikey}` must be an integer", param=ikey)
    for fkey in ("patience", "length_penalty", "hallucination_silence_threshold", "softmax_temperature", "maes_expansion_gamma", "ngram_lm_alpha"):
        if form.get(fkey) not in (None, ""):
            try:
                params[fkey] = float(form[fkey])
            except ValueError:
                raise errors.ApiError(400, f"`{fkey}` must be a number", param=fkey)
    for skey in ("compression_ratio_threshold", "logprob_threshold", "no_speech_threshold",
                 "temperature_increment_on_fallback", "clip_timestamps", "prepend_punctuations",
                 "append_punctuations", "decoding_strategy", "ngram_lm_model"):
        if form.get(skey) not in (None, ""):
            params[skey] = form[skey]
    if form.get("suppress_tokens") is not None:
        params["suppress_tokens"] = form["suppress_tokens"]
    fmt_opts: Dict[str, Any] = {}
    if form.get("highlight_words") not in (None, ""):
        fmt_opts["highlight_words"] = _parse_strict_bool(form["highlight_words"], "highlight_words")
    for skey in ("max_line_width", "max_line_count", "max_words_per_line"):
        if form.get(skey) not in (None, ""):
            try:
                fmt_opts[skey] = int(form[skey])
            except ValueError:
                raise errors.ApiError(400, f"`{skey}` must be an integer", param=skey)
    return fmt_opts


def _format_stt_response(result: Dict[str, Any], fmt: Optional[str], task: Optional[str],
                         language: Optional[str], granularities: List[str], fmt_opts: Optional[Dict[str, Any]] = None) -> Any:
    from neurobrix.core.module.audio.stt_formats import format_srt, format_tsv, format_verbose_json, format_vtt
    text = result.get("transcription") if result.get("transcription") is not None else result.get("text", "")
    structured = {
        "text": str(text),
        "segments": result.get("segments") or [],
        "words": result.get("words") or [],
        "language": result.get("language") or language or "",
        "duration": result.get("duration") or 0.0,
    }
    if fmt == "text":
        return str(text)
    if fmt in ("srt", "vtt", "tsv"):
        if not structured["segments"]:
            raise errors.ApiError(400, f"response_format={fmt!r} requires segment timestamps, which this model did not produce", param="response_format")
        opts = fmt_opts or {}
        if fmt == "srt":
            return format_srt(structured, **opts)
        if fmt == "vtt":
            return format_vtt(structured, **opts)
        return format_tsv(structured)
    if fmt == "verbose_json":
        return format_verbose_json(structured, task=task or "transcribe", timestamp_granularities=granularities or ("segment",))
    return {"text": str(text)}


def audio_transcriptions(door, handler, form: Dict[str, Any], *,
                         default_task: Optional[str] = None,
                         endpoint: str = "/v1/audio/transcriptions") -> Any:
    from neurobrix.serving.openai_api.media_params import served_capabilities, validate_stt_params
    allowed = _TRANSLATION_KEYS if endpoint == "/v1/audio/translations" else _TRANSCRIPTION_KEYS
    _check_keys(form, allowed, endpoint)
    model = _model(door, form)
    served = Served(door.daemon._engine)
    if "--audio" not in declared_flags(served.required) or not any(served.ext.get(m) == ".txt" for m in served.supported):
        raise errors.not_served(endpoint, model, served.family,
                                "its family does not answer an audio input with text")
    language = str(form["language"]) if form.get("language") else None
    task = default_task or (str(form["task"]) if form.get("task") else None)
    upload, prompt = form.get("file"), form.get("prompt")
    if not isinstance(upload, tuple):
        raise errors.ApiError(400, "`file` (multipart/form-data) is required", param="file")
    filename, raw = upload
    read = {"audio_path": "file", **{name: value for name, value in (("prompt", prompt), ("language", language), ("task", task))
                                     if value}}
    _what_the_model_reads(door, read)
    spoken = {name: read[name] for name in ("language", "task") if name in read}
    if default_task and "task" not in spoken:
        raise errors.unsupported("task", f"{model} has no {default_task} task, which {endpoint} asks for")
    language, task = spoken.get("language"), spoken.get("task")
    if spoken and served.family == "stt":
        validate_stt_params(language, task, served_capabilities(door))
    from neurobrix.core.module.audio.stt_formats import SUPPORTED_HTTP_FORMATS
    fmt = form.get("response_format")
    if fmt is not None and fmt not in SUPPORTED_HTTP_FORMATS:
        raise errors.unsupported("response_format", f"expected one of {SUPPORTED_HTTP_FORMATS}")
    granularities = _parse_stt_granularities(form)
    params: Dict[str, Any] = {}
    if prompt:
        params["prompt"] = prompt
    if language:
        params["language"] = language
    if task:
        params["task"] = task
    if form.get("temperature") not in (None, ""):
        try:
            params["temperature"] = float(form["temperature"])
        except ValueError:
            raise errors.ApiError(400, "`temperature` is a number", param="temperature")

    fmt_opts = _parse_stt_form_params(form, granularities, params)

    suffix = Path(filename or "").suffix
    if not suffix[1:].isalnum():
        suffix = ""
    spool = _spool(door, f"{int(time.time() * 1e6)}")
    try:
        path = spool / f"audio{suffix}"
        path.write_bytes(raw)
        params["audio_path"] = str(path)
        if served.strict:
            params["mode"] = "text"
        op, result = _run(door, handler, "generate", lambda: door.daemon._call_engine("generate", params))
    finally:
        shutil.rmtree(spool, ignore_errors=True)
    return _format_stt_response(result, fmt, task, language, granularities, fmt_opts)


def embeddings(door, handler, body) -> Dict[str, Any]:
    """One vector per input, pooled as the loaded embedding model's container declares (output_dispatch.extract_
    embeddings); a family that declares no embedding mode is refused by name (none in the catalogue today)."""
    _check_keys(body, _EMBEDDING_KEYS, "/v1/embeddings")
    model = _model(door, body)
    served = Served(door.daemon._engine)
    if "embedding" not in served.supported:
        raise errors.not_served("/v1/embeddings", model, served.family, "its family declares no embedding output")
    inputs = [body["input"]] if isinstance(body.get("input"), str) else body.get("input")
    if not isinstance(inputs, list) or not inputs or not all(isinstance(x, str) and x for x in inputs):
        raise errors.ApiError(400, "`input` is a non-empty string or a list of non-empty strings (token-id arrays are "
                                   "not accepted: the model's own tokenizer reads the text)", param="input")
    fmt = body.get("encoding_format") or "float"
    if fmt not in ("float", "base64"):
        raise errors.ApiError(400, f"`encoding_format` is float or base64, got {fmt!r}", param="encoding_format")
    data, tokens = [], 0
    for i, text in enumerate(inputs):
        params = {"prompt": text, **served.mode_arg("embedding")}
        _op, result = _run(door, handler, "generate", lambda p=params: door.daemon._call_engine("generate", p))
        if "dimensions" in body and body["dimensions"] != result["dimension"]:
            raise errors.ApiError(400, f"`dimensions` must be this model's {result['dimension']}: its vectors are not "
                                       f"truncated", param="dimensions")
        vec = result["embeddings"][0]
        tokens += int(result["tokens"])
        data.append({"object": "embedding", "index": i, "embedding": vec if fmt == "float" else
                     base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")})
    return {"object": "list", "data": data, "model": model, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


_PLAN_INT_KEYS = ("height", "width", "steps", "num_frames", "fps", "max_tokens", "max_context", "batch_size")
_PLAN_BOOL_KEYS = ("no_resolution_binning",)
_PLAN_STR_KEYS = ("mode", "prompt")
_PLAN_ALLOWED_KEYS = frozenset({
    "target", "model", "hub", "mode_engine", "engine_mode",
    *_PLAN_INT_KEYS, *_PLAN_BOOL_KEYS, *_PLAN_STR_KEYS,
})


def _parse_plan_bool(raw: Any, key: str, *, from_query: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if from_query and isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise errors.ApiError(400, f"`{key}` must be a boolean.", param=key)


def _parse_plan_int(raw: Any, key: str, *, from_query: bool) -> int:
    if isinstance(raw, bool):
        raise errors.ApiError(400, f"`{key}` must be an integer.", param=key)
    if isinstance(raw, int):
        val = raw
    elif from_query and isinstance(raw, str) and raw.strip() != "":
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise errors.ApiError(400, f"`{key}` must be an integer.", param=key) from exc
    else:
        raise errors.ApiError(400, f"`{key}` must be an integer.", param=key)
    if val <= 0:
        raise errors.ApiError(400, f"`{key}` must be positive.", param=key)
    return val


def _parse_plan_request(params: Dict[str, Any], *, from_query: bool) -> Tuple[str, Dict[str, Any], Optional[str]]:
    if not isinstance(params, dict):
        raise errors.ApiError(400, "Plan request parameters must be a JSON object.")
    for key in params:
        if key not in _PLAN_ALLOWED_KEYS:
            raise errors.ApiError(400, f"Parameter `{key}` is not supported on HTTP /v1/plan.", param=key)
    if "hub" in params and params["hub"] is not None:
        if not _parse_plan_bool(params["hub"], "hub", from_query=from_query):
            raise errors.ApiError(400, "HTTP /v1/plan only plans Hub models; local planning is CLI-only.", param="hub")
    target = params.get("target")
    model = params.get("model")
    if target is not None and model is not None and target != model:
        raise errors.ApiError(400, "`target` and `model` must match when both are provided.", param="target")
    slug = target if target is not None else model
    from neurobrix.nbx.plan_inputs import validate_hub_slug
    try:
        validate_hub_slug(slug)
    except ValueError as exc:
        raise errors.ApiError(400, "Invalid Hub model slug; expected <org>/<name>.", param="target") from exc

    overrides: Dict[str, Any] = {}
    for k in _PLAN_INT_KEYS:
        if params.get(k) is not None:
            overrides[k] = _parse_plan_int(params[k], k, from_query=from_query)
    for k in _PLAN_BOOL_KEYS:
        if params.get(k) is not None:
            overrides[k] = _parse_plan_bool(params[k], k, from_query=from_query)
    for k in _PLAN_STR_KEYS:
        if params.get(k) is not None:
            if not isinstance(params[k], str):
                raise errors.ApiError(400, f"`{k}` must be a string.", param=k)
            overrides[k] = params[k]
    asked_mode = params.get("mode_engine") or params.get("engine_mode")
    if asked_mode is not None and not isinstance(asked_mode, str):
        raise errors.ApiError(400, "`mode_engine` must be a string.", param="mode_engine")
    return str(slug), overrides, asked_mode


def _daemon_plan_context(door, asked_mode: Optional[str]) -> Tuple[Any, str]:
    from neurobrix import branch_door as _branch_door

    daemon = door.daemon
    engine = getattr(daemon, "_engine", None)
    daemon_mode = getattr(engine, "mode", None) or getattr(daemon, "_mode", None)
    if daemon_mode is None:
        daemon_mode = "triton" if _branch_door.side() == "triton" else "compiled"
    if asked_mode is not None:
        try:
            asked_side = _branch_door.side_of(asked_mode)
            daemon_side = _branch_door.side_of(daemon_mode)
        except ValueError as exc:
            raise errors.ApiError(400, str(exc), param="mode_engine") from exc
        if asked_side != daemon_side:
            raise errors.ApiError(
                400, f"Serving daemon runs the {daemon_side} branch; cannot plan {asked_mode!r}.", param="mode_engine"
            )
        execution_mode = asked_mode
    else:
        execution_mode = str(daemon_mode)

    hw_profile = getattr(engine, "_hw_profile", None) or getattr(daemon, "_hw_profile", None)
    if hw_profile is None:
        hw_id = getattr(engine, "hardware_id", None)
        if hw_id:
            load_profile = _branch_door.names("prism", "loader", "load_profile")[0]
            hw_profile = load_profile(hw_id)
        else:
            raise errors.ApiError(503, "Serving daemon hardware profile is not loaded.")
    return hw_profile, execution_mode


def plan(door, handler, params: Dict[str, Any], *, from_query: bool = False) -> Dict[str, Any]:
    """Compute a Hub `neurobrix.plan/1` record using the daemon's read-only profile and active mode."""
    import zipfile
    import requests
    from neurobrix import __version__
    from neurobrix.cli.commands.plan import engine_switch_offer, plan_hub_slug
    from neurobrix.cli.commands.registry import HubUnanswered
    from neurobrix.cli.json_out import SCHEMAS

    slug, overrides, asked_mode = _parse_plan_request(params, from_query=from_query)
    hw_profile, execution_mode = _daemon_plan_context(door, asked_mode)
    try:
        rec = plan_hub_slug(slug, execution_mode=execution_mode, hw_profile=hw_profile, overrides=overrides)
    except HubUnanswered as exc:
        raise errors.ApiError(502, "Hub service unavailable.", type_="server_error", code="hub_unavailable") from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 0
        if status == 404:
            raise errors.ApiError(404, "Model plan-inputs not found on Hub.", param="target") from exc
        raise errors.ApiError(400, "Hub rejected plan-inputs lookup.", param="target") from exc
    except (OSError, zipfile.BadZipFile) as exc:
        raise errors.ApiError(400, "Invalid Hub plan-inputs payload.", param="target") from exc
    except (ValueError, RuntimeError) as exc:
        # the engine switch `neurobrix plan` offers, as data: a daemon runs one branch and asks nothing
        offer = engine_switch_offer(exc, slug, execution_mode, forced=False, accept_slow=False, as_data=True)
        if offer is not None:
            return {"schema": f"neurobrix.plan/{SCHEMAS['plan']}", "engine": __version__, **offer}
        _log.warning("HTTP /v1/plan failed for %s: %s", slug, exc)
        raise errors.ApiError(400, "Cannot compute placement plan for the requested model.", param="target") from exc
    return {"schema": f"neurobrix.plan/{SCHEMAS['plan']}", "engine": __version__, **rec}

