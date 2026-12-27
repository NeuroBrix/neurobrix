"""The prompt's length as the autoregressive flow will prefill it - one rule for the plan and the derived census.

A language model's prefill runs at the token count of the prompt as the flow renders it (`prompt_token_ids` below: the creation
turn of an image-AR model, the chat template when the container sets `chat_mode`, else a basic encode with the
tokenizer's specials, unpadded), through the container's own tokenizer module. Prism prices the decoder's sequence
symbol at that count (`cli/commands/run.request_input_config`); without it the symbol bound to the build's extent and
TinyLlama's prefill was priced at ~0.01 GiB for a 20-, 200- or 400-token prompt alike while the Triton arena held 102,
314 and 652 MB (2026-11-08). The derived census reads the same function, so the plan and the census agree."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


class ContextLengthExceeded(ValueError):
    """A prompt and its decode bound past what the model or a served session holds (OpenAI: context_length_exceeded)."""
    api_code = "context_length_exceeded"


def model_context_window(defaults: Optional[Mapping[str, Any]], max_context: Optional[int] = None) -> Optional[int]:
    """The model's context window from the container contract (`lm_config.max_position_embeddings`), capped by
    `max_context` when given; None only when `lm_config` is absent (non-LM containers). When `lm_config` is present,
    missing or non-positive `max_position_embeddings` is refused by name (contract 2.6, red line 23)."""
    lm_config = (defaults or {}).get("lm_config")
    if lm_config is None:
        return None
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    raw = read_fact(lm_config, "max_position_embeddings", where="runtime/defaults.json lm_config", kind=int)
    if raw < 1:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): runtime/defaults.json lm_config 'max_position_embeddings' = {raw} "
            f"must be >= 1."
        )
    from neurobrix.core.state.price import effective_kv_window
    return effective_kv_window(raw, max_context)


def refuse_past_reach(what: str, rendered: int, max_tokens: int, holder: str, reach: int, source: str) -> int:
    """The positions `rendered` prompt tokens and `max_tokens` to generate need, refused by name BEFORE anything runs
    when past `reach` - the ONE check of `neurobrix run`, a chat turn (served, or `run --turns`) and both serving doors
    (a run's prompt past TinyLlama's 2048 reached the GPU while the served one was refused: Apple silicon, 2026-11-12)."""
    if (need := rendered + max_tokens) > reach:
        raise ContextLengthExceeded(f"{what} {need} positions ({rendered} rendered + {max_tokens} to generate) and "
                                    f"{holder} holds at most {reach} - {source}.")
    return need


def refuse_past_window(seq_len: int, defaults: Optional[Mapping[str, Any]], asked_max_tokens: Optional[int] = None, *,
                       max_context: Optional[int] = None, rope_factor: Optional[float] = None,
                       fixed_decode_tokens: Optional[int] = None) -> None:
    """Refuse by name (`ContextLengthExceeded`) when `seq_len` (plus `fixed_decode_tokens` when given, or the decode
    bound when fixed, or leaving no room when the container declares `max_tokens: null`) exceeds the model's context
    window (`model_context_window`, or its YaRN long-context window under Amendment 61)."""
    window = model_context_window(defaults, max_context=max_context)
    if window is None:
        return
    from neurobrix.core.runtime.long_context import choose_yarn, parse_long_context
    from neurobrix.core.runtime_values import max_tokens_of
    source = "its context window; shorten the prompt or lower --max-tokens"
    lc = parse_long_context(defaults)
    if fixed_decode_tokens is not None:
        bound = int(fixed_decode_tokens)
        if lc is not None and lc["method"] == "yarn":
            plan = choose_yarn(defaults, seq_len, bound, rope_factor=rope_factor, max_context=max_context)
            eff_window = plan.window if plan is not None else window
        else:
            eff_window = window
        refuse_past_reach("this prompt needs", seq_len, bound, "the model", eff_window, source)
        return
    if lc is not None and lc["method"] == "yarn":
        plan = choose_yarn(defaults, seq_len, asked_max_tokens, rope_factor=rope_factor, max_context=max_context)
        eff_window = plan.window if plan is not None else window
        if asked_max_tokens is not None:
            refuse_past_reach("this prompt needs", seq_len, int(asked_max_tokens), "the model", eff_window, source)
        else:
            decode_bound(seq_len, eff_window, source, None)
        return
    mt = max_tokens_of({"global.max_tokens": asked_max_tokens}, defaults or {}, open_bound=lambda: None)
    if mt is not None:
        refuse_past_reach("this prompt needs", seq_len, int(mt), "the model", window, source)
        return
    decode_bound(seq_len, window, source, None)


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


def image_creation_ids(tokenizer, prompt: str, defaults: dict, system: str | None = None, is_unconditional: bool = False) -> List[int]:
    """The prompt ids of a request to create an image (contract 2.7.3, 2.7.4): the turn written by the container's
    `prompt_template` behind its `system_prompt` (the request's `system` when it gives one), then
    `lm_config.image_start_token_id`. The pass without the prompt keeps the first id and the last, `pad_token_id` at
    every place between (`deepseek-ai/Janus` `generation_inference.py`, `tokens[i, 1:-1] = pad_id`)."""
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.flow.placed_prompt import behind_its_system_text, filled
    from neurobrix.core.module.tokenizer.contract import facts_of
    where, facts = "runtime/defaults.json", facts_of(tokenizer, "image creation prompt")
    text = behind_its_system_text(filled(read_fact(defaults, "prompt_template", where=where, kind=str), prompt), system, defaults)
    start = read_fact(read_fact(defaults, "lm_config", where=where, kind=dict), "image_start_token_id",
                      where=f"{where} lm_config", kind=int)
    ids = [int(i) for i in tokenizer.encode(text, padding=False, add_special_tokens=False)] + [start]
    if facts.add_bos_token:
        ids = [facts.require_one("bos_token_id"), *ids]
    return [ids[0], *[facts.require("pad_token_id")] * (len(ids) - 2), ids[-1]] if is_unconditional else ids


def _chat_template_prompt_ids(
    tokenizer, prompt: str, defaults: dict, thinking_kwargs: dict, *,
    system: str | None, documents, controls, chat_template_kwargs,
    tools, family: str | None, log_notes: bool,
):
    """Apply container defaults, request template kwargs, documents, and tools before calling `apply_chat_template`."""
    import logging
    from neurobrix.core.module.tokenizer.chat_template import (
        apply_document_kwargs,
        container_chat_template_kwargs,
        place_tools_for_template,
        request_turns,
        resolve_template_kwargs,
        tokenizer_chat_template_text,
    )
    tpl_kwargs: Dict[str, Any] = {**container_chat_template_kwargs(tokenizer), **thinking_kwargs}
    tpl_text = tokenizer_chat_template_text(tokenizer)
    notes: list[str] = []
    if chat_template_kwargs:
        resolved_ctk, ctk_notes = resolve_template_kwargs(chat_template_kwargs, tpl_text, defaults=defaults)
        tpl_kwargs.update(resolved_ctk)
        notes.extend(ctk_notes)
    if documents is not None or controls is not None:
        notes.extend(apply_document_kwargs(tpl_kwargs, documents, controls, tpl_text))
    if log_notes:
        pl_log = logging.getLogger(__name__)
        for note in notes:
            pl_log.info(note)
    turns = place_tools_for_template(
        request_turns(prompt, system), tpl_kwargs, tools, tpl_text,
        family=family or (defaults or {}).get("family"),
    )
    return tokenizer.apply_chat_template(turns, add_generation_prompt=True, **tpl_kwargs)


def prompt_token_ids(tokenizer, prompt: str, defaults: dict, is_image_ar: bool, chat_mode: bool, enable_thinking: bool | None = None,
                     system: str | None = None, documents=None, controls=None, chat_template_kwargs=None,
                     tools=None, family: str | None = None, log_notes: bool = False):
    """The prompt's token ids by the autoregressive flow's rule (`_tokenize`): the creation turn of an
    image-AR model (`image_creation_ids`), the HF chat template (the request's `system` text in a turn of its own,
    container `chat_template_kwargs` under the request's, and declared `tools`) when chat_mode is on, else a basic
    encode WITH the tokenizer's specials and no padding (orpheus, openaudio). `_tokenize` and `TextProcessor.tokenize`
    call it; so does the derived census, whose prefill length is its length."""
    from neurobrix.core.module.tokenizer.chat_template import (
        refuse_an_unplaced_system,
        refuse_unplaced_tools,
        request_turns,
    )
    if is_image_ar:
        refuse_unplaced_tools(tools, "its prompt goes through no chat template")
        return image_creation_ids(tokenizer, prompt, defaults, system)
    _use_chat_template = (
        chat_mode
        and hasattr(tokenizer, "apply_chat_template")
        and (not hasattr(tokenizer, "has_chat_template")
             or tokenizer.has_chat_template())
    )
    if not _use_chat_template:
        refuse_an_unplaced_system(system, "its prompt goes through no chat template")
        refuse_unplaced_tools(tools, "its prompt goes through no chat template")
    if enable_thinking is not None and not _use_chat_template:
        raise RuntimeError(
            "ZERO FALLBACK: --thinking / --no-thinking requires an active chat_template "
            "(not supported on raw/SFT or chat_mode=False tokenization)."
        )
    from neurobrix.core.module.tokenizer.chat_template import (
        tokenizer_chat_template_text,
        validate_thinking_toggle,
    )
    thinking_kwargs = validate_thinking_toggle(
        enable_thinking,
        tokenizer_chat_template_text(tokenizer) if _use_chat_template else None,
        defaults=defaults,
    )
    if _use_chat_template:
        token_ids = _chat_template_prompt_ids(
            tokenizer, prompt, defaults, thinking_kwargs,
            system=system, documents=documents, controls=controls,
            chat_template_kwargs=chat_template_kwargs, tools=tools,
            family=family, log_notes=log_notes,
        )
    elif hasattr(tokenizer, "encode_with_mask"):
        # Priority 3a: basic tokenization WITH special tokens (TextProcessor
        # parity for chat_mode=False models - orpheus, openaudio).
        try:
            _r = tokenizer.encode_with_mask(
                prompt, max_length=None, padding=False, add_special_tokens=True)
        except TypeError:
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

    return token_ids if (token_ids is None or isinstance(token_ids, bool)) else _flatten_tokenizer_output(token_ids)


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


def prompt_tokens(root: Path, prompt: str, defaults: Optional[Dict[str, Any]] = None, enable_thinking: Optional[bool] = None,
                  system: Optional[str] = None, chat_mode: Optional[bool] = None, tokenizer=None,
                  documents=None, controls=None, chat_template_kwargs=None,
                  tools=None) -> int:
    """The prefill length of `prompt`, and of the request's `system` text, for the container at `root`, by the autoregressive flow's own rule."""
    root = Path(root)
    if defaults is None:
        p = root / "runtime" / "defaults.json"
        defaults = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    family = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("family") if (root / "manifest.json").is_file() else None
    tok = container_tokenizer(root) if tokenizer is None else tokenizer
    return len(prompt_token_ids(tok, prompt, defaults,
                                generation_type(root) == "autoregressive_image",
                                declared_chat_mode(defaults, chat_mode), enable_thinking=enable_thinking, system=system,
                                documents=documents, controls=controls, chat_template_kwargs=chat_template_kwargs,
                                tools=tools, family=family))


def run_prompt_tokens(root: Path, prompt: str, defaults: Dict[str, Any], asked: Optional[int], enable_thinking: Optional[bool] = None,
                      system: Optional[str] = None, voice: Optional[Dict[str, Any]] = None,
                      chat_mode: Optional[bool] = None, max_context: Optional[int] = None,
                      tokenizer=None, check_window: bool = True,
                      documents=None, controls=None, rope_factor: Optional[float] = None, chat_template_kwargs=None) -> Optional[int]:
    """A run's prefill length for an autoregressive container (the text a speaking one is given for the prompt, in the
    `voice` asked), for a dual-AR one with the turn of the `voice` (its
    variables), for a speech-token voice (its rows before the first code), or for a next-token diffusion (its speakers' lines
    and voices); None for another flow. Prism's `seq_len`; any
    prompt and its decode bound past the model's context window (`lm_config.max_position_embeddings`) are refused by
    name here, before anything is planned or loaded - by the check the serving doors answer 400 with."""
    topology = json.loads((Path(root) / "topology.json").read_text(encoding="utf-8"))
    flow = topology["flow"].get("type")
    gen = str(((topology.get("flow") or {}).get("generation") or {}).get("type") or "")
    seq_len: Optional[int] = None
    if flow == "next_token_diffusion":
        from neurobrix.core.flow.speaker_voices import spoken_script
        seq_len = len(spoken_script(container_tokenizer(root) if tokenizer is None else tokenizer, topology, root, defaults,
                                    {**(voice or {}), "global.prompt": prompt}).ids)
    elif flow == "dual_ar":
        from neurobrix.core.flow.dual_ar import prompt_length
        seq_len = prompt_length(topology, defaults, container_tokenizer(root) if tokenizer is None else tokenizer,
                                {"global.prompt": prompt, **(voice or {})})
    elif flow == "tts_llm":
        from neurobrix.core.flow.tts_llm import prompt_length
        seq_len = prompt_length(topology, defaults, root, {"global.prompt": prompt, **(voice or {})})
    else:
        if not gen.startswith("autoregressive"):
            return None
        from neurobrix.core.flow.audio_utils import words_to_say
        seq_len = prompt_tokens(root, words_to_say(prompt, defaults, voice), defaults, enable_thinking, system,
                                chat_mode=chat_mode, tokenizer=tokenizer, documents=documents, controls=controls,
                                chat_template_kwargs=chat_template_kwargs,
                                tools=(voice or {}).get("global.tools"))
    if check_window:
        from neurobrix.core.runtime.lm_facts import answers_in_words, defaults_of_the_request
        if gen == "autoregressive_image" and not answers_in_words(topology, (voice or {}).get("global.mode")):
            from neurobrix.core.flow.autoregressive import image_token_count
            refuse_past_window(seq_len, defaults, asked, max_context=max_context, rope_factor=rope_factor,
                               fixed_decode_tokens=image_token_count(defaults))
        else:
            req_defaults = defaults_of_the_request(
                defaults, topology, {"global.prompt": prompt, "global.system": system, **(voice or {})}
            )
            refuse_past_window(seq_len, req_defaults, asked, max_context=max_context, rope_factor=rope_factor)
    return seq_len
