"""Pure-Python contract helpers for fixed-square (`pad_square_resize`) VLM flows.

Shared by `pytorch/core/flow/vlm_fixed_square.py` and `triton/flow/vlm_fixed_square.py`
(zero Torch, zero nbxtensor, zero vendor role literals). Matches the canonical Forge PR #55
(`#3520`) `flow.vlm` contract (`preprocessing.type == "pad_square_resize"`, `num_image_tokens`, `prompt_template`
with `{modality}` and `{text}`); the image bounds are `runtime/defaults.json` `lm_config.image_start_token_id` /
`image_end_token_id` and the BOS is the tokenizer's fact (container contract 2.7.2, 2.3)."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple

from neurobrix.core.config.container_contract import read_fact
from neurobrix.core.module.tokenizer.contract import facts_of


def is_fixed_square_vlm(vlm: Optional[Mapping[str, Any]]) -> bool:
    """Return True when `topology.flow.vlm` declares `pad_square_resize` preprocessing."""
    if not isinstance(vlm, Mapping):
        return False
    prep = vlm.get("preprocessing") or {}
    ptype = prep.get("type") if isinstance(prep, Mapping) and prep.get("type") else (vlm.get("input") or {}).get("preprocessing")
    return ptype == "pad_square_resize"


def first_graph_input_key(tensors: Optional[Mapping[str, Any]], fallback: str) -> str:
    """Return the first declared `input::<name>` key from a component graph `tensors` map."""
    if isinstance(tensors, Mapping):
        for tid in tensors:
            s = str(tid)
            if s.startswith("input::"):
                return s[len("input::"):]
    return fallback


def _encode_no_special(tokenizer: Any, text: str) -> List[int]:
    if not text:
        return []
    try:
        ids = tokenizer.encode(text, padding=False, add_special_tokens=False)
    except TypeError:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    return [int(i) for i in (ids[0] if ids and isinstance(ids[0], (list, tuple)) else ids)]


def _msg_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        return "".join(str(c.get("text", "")) for c in content if isinstance(c, Mapping) and c.get("type") == "text")
    return str(content)


def _derive_turn_framing(template: str) -> Tuple[str, str, str]:
    """Derive `(user_prefix, turn_sep, assistant_prefix)` strictly from `prompt_template`."""
    plain = template.replace("{modality}\n", "").replace("{modality}", "").replace("{image}", "")
    text_tok = "{text}" if "{text}" in plain else ("{prompt}" if "{prompt}" in plain else "")
    if not text_tok:
        return "", "\n\n", ""
    u_pre, a_tail = plain.split(text_tok, 1)
    stripped = a_tail.lstrip("\r\n")
    sep = a_tail[: len(a_tail) - len(stripped)] or "\n\n"
    return u_pre, sep, stripped


def _render_multiturn(template: str, messages: Sequence[Mapping[str, Any]], *, modality_marker: str = "") -> str:
    """Render multi-turn `messages` using only framing derived from `prompt_template` (RL7 pure)."""
    u_pre, sep, a_pre = _derive_turn_framing(template)
    last_user_idx = max((i for i, m in enumerate(messages) if str(m.get("role", "user")).lower() == "user"), default=-1)
    parts: List[str] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user")).lower()
        txt = _msg_text(msg)
        if role == "assistant":
            parts.append(f"{a_pre} {txt}" if a_pre and not a_pre.endswith(" ") else f"{a_pre}{txt}")
        elif role == "system":
            if txt:
                parts.append(txt)
        elif idx == last_user_idx and modality_marker:
            turn = template.replace("{modality}", modality_marker).replace("{image}", modality_marker)
            turn = turn.replace("{text}", txt).replace("{prompt}", txt)
            if a_pre and turn.endswith(a_pre):
                turn = turn[: -len(a_pre)].rstrip("\r\n")
            parts.append(turn)
        else:
            parts.append(f"{u_pre}{txt}")
    body = sep.join(p for p in parts if p)
    return f"{body}{sep}{a_pre}" if a_pre else body


def tokenize_fixed_square(
    tokenizer: Any,
    prompt: str,
    vlm: Mapping[str, Any],
    defaults: Mapping[str, Any],
    *,
    has_visual: bool,
    messages: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[List[int], List[int]]:
    """Tokenize prompt using `vlm.prompt_template` (canonical `{modality}` / `{text}` markers)."""
    template = vlm.get("prompt_template")
    if not isinstance(template, str) or not template:
        raise RuntimeError("ZERO FALLBACK: tokenize_fixed_square requires topology.flow.vlm.prompt_template.")
    # the BOS the fixed-square prompt opens with: the tokenizer's contract fact (2.3), refused by name when null
    bos_prefix = [facts_of(tokenizer, "fixed-square vlm prompt").require("bos_token_id")]

    if not has_visual:
        if messages and len(messages) > 1:
            rendered = _render_multiturn(template, messages)
        else:
            rendered = template.replace("{modality}\n", "").replace("{modality}", "").replace("{image}", "")
            rendered = rendered.replace("{text}", prompt).replace("{prompt}", prompt)
        return bos_prefix + _encode_no_special(tokenizer, rendered), []

    marker = "<|nbx_modality_span|>"
    if messages and len(messages) > 1:
        rendered = _render_multiturn(template, messages, modality_marker=marker)
    else:
        rendered = template.replace("{modality}", marker).replace("{image}", marker)
        rendered = rendered.replace("{text}", prompt).replace("{prompt}", prompt)
    if marker not in rendered:
        rendered = marker + rendered
    before, after = rendered.split(marker, 1)
    prefix_ids = bos_prefix + _encode_no_special(tokenizer, before)
    suffix_ids = _encode_no_special(tokenizer, after)

    # the image bounds: runtime/defaults.json lm_config, their one place (contract 2.7.2), or a refusal naming them
    lm_config = defaults.get("lm_config")
    where = "runtime/defaults.json lm_config"
    img_start = read_fact(lm_config, "image_start_token_id", where=where, kind=int)
    img_end = read_fact(lm_config, "image_end_token_id", where=where, kind=int)
    return prefix_ids + [img_start], [img_end] + suffix_ids
