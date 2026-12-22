"""The prompt's length as the autoregressive flow will prefill it - one rule for the plan and the derived census.

A language model's prefill runs at the token count of the prompt as the flow renders it (`prompt_token_ids` below: the SFT
format of an image-AR model, the chat template when the container sets `chat_mode`, else a basic encode with the
tokenizer's specials, unpadded), through the container's own tokenizer module. Prism prices the decoder's sequence
symbol at that count (`cli/commands/run.request_input_config`); without it the symbol bound to the build's extent and
TinyLlama's prefill was priced at ~0.01 GiB for a 20-, 200- or 400-token prompt alike while the Triton arena held 102,
314 and 652 MB (2026-11-08). The derived census reads the same function, so the plan and the census agree."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class ContextLengthExceeded(ValueError):
    """A prompt and its decode bound past what the model or a served session holds (OpenAI: context_length_exceeded)."""
    api_code = "context_length_exceeded"


def refuse_past_reach(what: str, rendered: int, max_tokens: int, holder: str, reach: int, source: str) -> int:
    """The positions `rendered` prompt tokens and `max_tokens` to generate need, refused by name BEFORE anything runs
    when past `reach` - the ONE check of `neurobrix run`, a chat turn (served, or `run --turns`) and both serving doors
    (a run's prompt past TinyLlama's 2048 reached the GPU while the served one was refused: Apple silicon, 2026-11-12)."""
    if (need := rendered + max_tokens) > reach:
        raise ContextLengthExceeded(f"{what} {need} positions ({rendered} rendered + {max_tokens} to generate) and "
                                    f"{holder} holds at most {reach} - {source}.")
    return need


# The remedy of a refusal for a value a container predating it lacks, in the engine's own wording for incomplete model
# data (core/module/cache/factory.py): the value is the container's, so the fix is the corrected container.
REMEDY = ("; this container predates the key: install the corrected container "
          "(neurobrix remove <model> && neurobrix import <org>/<model>)")


def declared_chat_mode(defaults: Optional[Dict[str, Any]], asked: Any = None) -> bool:
    """Whether a request is rendered by the chat template: the request's own flag when it gives one, else the
    container's `chat_mode` (runtime/defaults.json) - the ONE reader of the key for the processor, the flow, the
    prefill length, the reply's gap and the served door. Absent from the container and not asked, refused by name:
    the engine supplies no value of its own (owner reset 22/11: a missing value is added at its source)."""
    if asked is not None:
        return bool(asked)
    if not defaults or "chat_mode" not in defaults:
        raise RuntimeError("ZERO FALLBACK: the container declares no chat_mode (runtime/defaults.json) and the "
                           "request gives none: whether its prompt is rendered by the chat template is the "
                           "container's to say, not the engine's" + REMEDY)
    return bool(defaults["chat_mode"])


def decode_bound(rendered: int, reach: int, source: str, asked: Optional[int] = None) -> int:
    """The tokens a served generation may decode: the bound the request or the container declares (`asked`), up to
    the positions the session still holds after the `rendered` prompt - the user's value wins up to the context end
    and is never refused for being larger (red line 9; `bound_note` says what was trimmed). A container that declares
    no max_tokens (Devstral, Qwen3.8) is bounded by its own window, neither refused nor given an engine number
    (coordinator 23/11 09:19). Only a prompt that leaves no position is refused by name."""
    if (left := reach - rendered) < 1:
        raise ContextLengthExceeded(f"the prompt fills {rendered} of the {reach} positions a session holds "
                                    f"({source}) and leaves none to generate")
    return left if asked is None else min(int(asked), left)


def bound_note(rendered: int, reach: int, source: str, asked: Optional[int], bound: int) -> Optional[str]:
    """The informational note of a decode bound trimmed to the context end (the OpenAI door's X-NeuroBrix-Note), None
    when the asked bound fits."""
    if asked is None or int(asked) <= bound:
        return None
    return (f"max_tokens {int(asked)} is past the context: the prompt holds {rendered} of the {reach} positions "
            f"({source}); generating up to the context end ({bound} tokens, finish_reason length when reached)")


class ConversationNotKept(RuntimeError):
    """A kept conversation asked of a container that does not declare it keeps one (the OpenAI door: a 400 naming
    it, never a 500)."""
    api_code = "conversation_not_kept"


def declared_context_keeps(defaults: Optional[Dict[str, Any]], what: str) -> None:
    """A conversation kept across turns (`neurobrix run --turns`, a served chat session, a request that carries its
    history) runs only for a container that declares it keeps one - runtime/defaults.json `context: {"keeps": true}`;
    the container decides, not its family (maintainer 23/11, order B). Declared false, or not declared, refused by
    name: the engine supplies no answer of its own."""
    ctx = (defaults or {}).get("context")
    if not isinstance(ctx, dict) or "keeps" not in ctx:
        raise ConversationNotKept(f"ZERO FALLBACK: {what} keeps a conversation, and the container does not declare whether "
                           'it keeps one (runtime/defaults.json: context {"keeps": ...}): it is the container\'s '
                           "to say, not the engine's" + REMEDY)
    if not ctx["keeps"]:
        raise ConversationNotKept(f"ZERO FALLBACK: {what} keeps a conversation, and this container declares it keeps none "
                           '(runtime/defaults.json: context {"keeps": false})')


def _flatten_tokenizer_output(token_ids: Any) -> List[int]:
    """Normalize tokenizer return into a flat List[int]."""
    if hasattr(token_ids, 'input_ids'):
        token_ids = token_ids['input_ids']
    elif (isinstance(token_ids, dict) or
          (hasattr(token_ids, '__getitem__') and not isinstance(token_ids, list)
           and 'input_ids' in token_ids)):
        token_ids = token_ids['input_ids']
    if not isinstance(token_ids, list):
        token_ids = list(token_ids)
    return token_ids


def sft_generation_ids(tokenizer, prompt: str, defaults: dict, is_unconditional: bool):
    """The prompt ids of an image-generation request in the SFT format the container declares (`runtime/defaults.json
    :: sft_format`, contract 2.7.5), its image-start id read from `lm_config.image_start_token_id` (2.7.2) and its
    BOS and pad from the tokenizer's own facts (2.3). Asked only where the container declares `sft_format`: the format
    present without its ids is a named refusal, never a plain encoding."""
    from neurobrix.core.config.container_contract import read_fact
    where = "runtime/defaults.json"
    fmt = read_fact(defaults, "sft_format", where=where, kind=str, allowed=("deepseek",))
    lm = read_fact(defaults, "lm_config", where=where, kind=dict)
    start = read_fact(lm, "image_start_token_id", where=f"{where} lm_config", kind=int)
    return tokenizer.format_generation_prompt(prompt, fmt, start, is_unconditional=is_unconditional)


def prompt_token_ids(tokenizer, prompt: str, defaults: dict, is_image_ar: bool, chat_mode: bool, enable_thinking: bool | None = None):
    """The prompt's token ids by the autoregressive flow's rule (`_tokenize` priorities 1-3): the
    SFT format for an image-AR model, the HF chat template when chat_mode is on, else a basic encode
    WITH the tokenizer's specials and no padding (orpheus, openaudio). `_tokenize` calls it; so does
    the derived census, whose prefill length is its length."""
    _use_chat_template = (
        chat_mode and not is_image_ar
        and hasattr(tokenizer, "apply_chat_template")
        and (not hasattr(tokenizer, "has_chat_template")
             or tokenizer.has_chat_template())
    )
    thinking_kwargs = {}
    if enable_thinking is not None:
        if not _use_chat_template:
            raise RuntimeError(
                "ZERO FALLBACK: --thinking / --no-thinking requires an active chat_template "
                "(not supported on raw/SFT or chat_mode=False tokenization)."
            )
        from neurobrix.core.module.tokenizer.chat_template import (
            tokenizer_chat_template_text,
            validate_thinking_toggle,
        )
        thinking_kwargs = validate_thinking_toggle(
            enable_thinking, tokenizer_chat_template_text(tokenizer), defaults=defaults
        )
    if is_image_ar and "sft_format" in defaults:
        # Priority 1: the SFT format an image-AR container declares (Janus). Only taken for image-AR models to
        # avoid disturbing the LLM path.
        token_ids = sft_generation_ids(tokenizer, prompt, defaults, is_unconditional=False)
    elif _use_chat_template:
        # Priority 2: HF chat_template - ONLY when chat_mode is enabled
        # (TextProcessor parity). Preserves the Triton chat-LLM path
        # (TinyLlama, Qwen3, DeepSeek-MoE all set chat_mode=True).
        messages = [{"role": "user", "content": prompt}]
        token_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, **thinking_kwargs)
    elif hasattr(tokenizer, "encode_with_mask"):
        # Priority 3a: basic tokenization WITH special tokens (TextProcessor
        # parity for chat_mode=False models - orpheus, openaudio).
        _r = tokenizer.encode_with_mask(
            prompt, padding=False, add_special_tokens=True)
        token_ids = _r["input_ids"] if isinstance(_r, dict) else _r
    elif hasattr(tokenizer, "encode"):
        # Priority 3b: basic encode (with special tokens when supported).
        try:
            token_ids = tokenizer.encode(prompt, add_special_tokens=True)
        except TypeError:
            token_ids = tokenizer.encode(prompt)
    else:
        raise RuntimeError("Tokenizer has no encode method.")

    return _flatten_tokenizer_output(token_ids)


def is_longest_edge_vlm(vlm: Dict[str, Any]) -> bool:
    """Whether the container feeds its vision tower whole images on a patch grid (`longest_edge_patch_grid`): the flow
    that writes a token after each row of an image's vectors (`image_row_tokens`)."""
    prep = vlm.get("preprocessing") or {}
    ptype = prep.get("type") if isinstance(prep, dict) and prep.get("type") else (vlm.get("input") or {}).get("preprocessing")
    return ptype == "longest_edge_patch_grid"


def image_row_tokens(lm_config, rows: int, where: str) -> list:
    """The token its creator writes after each of the `rows` rows of an image's vectors: `image_break_token_id` after
    every row but the last, `image_end_token_id` after that one (contract 2.7.2). Each refused by name when absent."""
    from neurobrix.core.config.container_contract import read_fact
    broken, ended = (read_fact(lm_config or {}, k, kind=int, where=where)
                     for k in ("image_break_token_id", "image_end_token_id"))
    return [broken] * (rows - 1) + [ended]


def image_positions(grid_rows, merge: int, row_tokens: bool = False) -> int:
    """The language model positions a vision-language request's images take: each grid row (t, h, w) the vision tower
    is fed hands the language model t x (h // merge) x (w // merge) merged patches, one placeholder position each - the
    VLM flows' own count (their merged-token check) and the one Prism prices a run's cache with
    (`cli/commands/run.request_decode_bound`). `row_tokens`: plus the token that closes each row (`image_row_tokens`)."""
    m = int(merge)
    if m < 1:
        raise ValueError(f"ZERO FALLBACK: spatial_merge_size {merge!r} - the merged patch count is undefined")
    return sum(int(t) * (int(h) // m) * (int(w) // m + bool(row_tokens)) for t, h, w in grid_rows)


def generation_type(root: Path) -> Optional[str]:
    """The flow's generation type the container declares (`topology.json` flow.generation.type), or None."""
    topo = json.loads((Path(root) / "topology.json").read_text(encoding="utf-8"))
    return ((topo.get("flow") or {}).get("generation") or {}).get("type")


def container_tokenizer(root: Path):
    """The container's tokenizer module, where the executor loads it from; a named refusal when it has none."""
    from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path
    root = Path(root)
    topo = json.loads((root / "topology.json").read_text(encoding="utf-8"))
    tok = (topo.get("modules") or {}).get("tokenizer")
    path = ((tok.get("path") if isinstance(tok, dict) else tok) or "modules/tokenizer")   # the executor's default
    if not (root / str(path).rstrip("/")).exists():
        raise FileNotFoundError(f"ZERO FALLBACK: {root.name}: no tokenizer module at {path} - the prompt's length "
                                f"cannot be counted the way the flow will count it")
    return load_tokenizer_from_path(root / str(path).rstrip("/"), f"{root.name} {path}")


def prompt_tokens(root: Path, prompt: str, defaults: Optional[Dict[str, Any]] = None, enable_thinking: Optional[bool] = None) -> int:
    """The prefill length of `prompt` for the container at `root`, by the autoregressive flow's own rule."""
    root = Path(root)
    if defaults is None:
        p = root / "runtime" / "defaults.json"
        defaults = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return len(prompt_token_ids(container_tokenizer(root), prompt, defaults,
                                generation_type(root) == "autoregressive_image",
                                declared_chat_mode(defaults), enable_thinking=enable_thinking))


def run_prompt_tokens(root: Path, prompt: str, defaults: Dict[str, Any], asked: Optional[int], enable_thinking: Optional[bool] = None) -> Optional[int]:
    """A run's prefill length for an autoregressive container (None for another flow), Prism's `seq_len`; a text prompt
    and its decode bound (the request's, else the container's: the flow's rule) past the model's window are refused by
    name here, before anything is planned or loaded - by the check the serving doors answer 400 with."""
    gen = str(generation_type(root) or "")
    seq_len = prompt_tokens(root, prompt, defaults, enable_thinking=enable_thinking) if gen.startswith("autoregressive") else None
    if gen == "autoregressive_text" and (window := (defaults.get("lm_config") or {}).get("max_position_embeddings")):
        from neurobrix.core.runtime_values import max_tokens_of
        refuse_past_reach("this prompt needs", seq_len, int(max_tokens_of({"global.max_tokens": asked}, defaults)),
                          "the model", int(window), "its context window; shorten the prompt or lower --max-tokens")
    return seq_len
