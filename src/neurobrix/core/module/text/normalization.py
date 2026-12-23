"""The prompt text a diffusion model's creator cleans before tokenizing it (container contract 2.3 `text_normalization`).

One common brick for both engines (pure Python, no tensor). The policy is a fact of the model, written by the model
registry in `modules/<tok>/tokenizer_config.json` from the creator's code; the engine applies it and never chooses
one. The closed set, each value a copy of the creator function it names, line for line:

- ``none``: the prompt as given.
- ``strip_lower``: ``text.lower().strip()``, the creator pipelines' ``_text_preprocessing`` with ``clean_caption``
  false (rhymes-ai/Allegro f395a54b ``allegro/pipelines/pipeline_allegro_ti2v.py:409-428``, the same in diffusers).
- ``deepfloyd_clean_caption``: ``_clean_caption`` applied twice, the same ``_text_preprocessing`` with
  ``clean_caption`` true (``pipeline_allegro_ti2v.py:422-424`` and ``430-552``, ``bad_punct_regex`` ``:138-140``;
  copied there from diffusers ``IFPipeline``).
- ``wan_whitespace_clean``: ``whitespace_clean(basic_clean(text))`` (Wan-Video/Wan2.1 9737cba9
  ``wan/modules/tokenizers.py:12-21`` and ``:75-77``, chosen by ``wan/modules/t5.py:503`` ``clean='whitespace'``).
- ``empty_masked``: the prompt as given; an empty one has every token id 0 and no token its mask keeps, the end mark
  included (xdit-project/mochi-xdit 81f28ba9 ``src/genmo/mochi_preview/pipelines.py:237-240``, `masked_tokens`).
- ``empty_masked``: the prompt as given; an empty one has every token id 0 and no token its mask keeps, the end mark
  included (xdit-project/mochi-xdit 81f28ba9 ``src/genmo/mochi_preview/pipelines.py:237-240``, `masked_tokens`).

The creators compute with ``ftfy.fix_text`` and BeautifulSoup; the engine declares both (``pyproject.toml``) and
imports them here only, so the text is the creator's to the byte. A missing library is a refusal, never a pass
without cleaning.
"""
from __future__ import annotations

import html
import re
import urllib.parse as ul
from typing import Any, Mapping

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

TEXT_NORMALIZATIONS = ("none", "strip_lower", "deepfloyd_clean_caption", "wan_whitespace_clean", "empty_masked")


def _refusal(name: str, policy: str, exc: ImportError) -> ContractRefusal:
    return ContractRefusal(
        f"ZERO FALLBACK (red line 23): text_normalization {policy!r} computes with the creator's {name}, which is a "
        f"declared engine dependency and is not installed ({exc}); reinstall neurobrix.")


def _fix_text(policy: str):
    """The creator's `ftfy.fix_text`, or a refusal naming ftfy: no prompt passes uncleaned."""
    try:
        from ftfy import fix_text
    except ImportError as exc:
        raise _refusal("ftfy", policy, exc) from exc
    return fix_text


def _beautiful_soup(policy: str):
    """The creator's `bs4.BeautifulSoup`, or a refusal naming beautifulsoup4."""
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise _refusal("beautifulsoup4", policy, exc) from exc
    return BeautifulSoup


# -- deepfloyd_clean_caption: pipeline_allegro_ti2v.py:138-140 and 430-552 ------------------------------------------

# `bad_punct_regex` (:138-140): the creator concatenates these characters into one class.
_BAD_PUNCT = re.compile(r"[" + "#®•©™&@·º½¾¿¡§~" + r"\)" + r"\(" + r"\]" + r"\[" + r"\}" + r"\{" + r"\|" + "\\"
                        + r"\/" + r"\*" + r"]{1,}")
_DASH_OR_UNDERSCORE = re.compile(r"(?:\-|\_)")


def _clean_caption(caption: Any) -> str:
    """The creator's `_clean_caption` (:430-552), in its order; the CJK and dash ranges are written as escapes."""
    fix_text = _fix_text("deepfloyd_clean_caption")
    beautiful_soup = _beautiful_soup("deepfloyd_clean_caption")
    caption = str(caption)
    caption = ul.unquote_plus(caption)
    caption = caption.strip().lower()
    caption = re.sub("<person>", "person", caption)
    # urls
    caption = re.sub(
        r"\b((?:https?:(?:\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\-]+[.](?:com|co|ru|net|org|edu|gov|it)[\w/-]*\b\/?(?!@)))",
        "", caption)
    caption = re.sub(
        r"\b((?:www:(?:\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\-]+[.](?:com|co|ru|net|org|edu|gov|it)[\w/-]*\b\/?(?!@)))",
        "", caption)
    # html
    caption = beautiful_soup(caption, features="html.parser").text
    # @<nickname>
    caption = re.sub(r"@[\w\d]+\b", "", caption)
    # CJK strokes, katakana extensions, enclosed CJK, CJK compatibility, CJK extension A, Yijing hexagrams
    caption = re.sub(r"[\u31c0-\u31ef]+", "", caption)
    caption = re.sub(r"[\u31f0-\u31ff]+", "", caption)
    caption = re.sub(r"[\u3200-\u32ff]+", "", caption)
    caption = re.sub(r"[\u3300-\u33ff]+", "", caption)
    caption = re.sub(r"[\u3400-\u4dbf]+", "", caption)
    caption = re.sub(r"[\u4dc0-\u4dff]+", "", caption)
    # every kind of dash to "-"
    caption = re.sub(
        r"[\u002D\u058A\u05BE\u1400\u1806\u2010-\u2015\u2E17\u2E1A\u2E3A\u2E3B\u2E40\u301C\u3030\u30A0\uFE31\uFE32"
        r"\uFE58\uFE63\uFF0D]+",
        "-", caption)
    # quotes to one standard
    caption = re.sub(r"[`\u00b4\u00ab\u00bb\u201c\u201d\u00a8]", '"', caption)
    caption = re.sub(r"[\u2018\u2019]", "'", caption)
    # &quot; and &amp
    caption = re.sub(r"&quot;?", "", caption)
    caption = re.sub(r"&amp", "", caption)
    # ip addresses
    caption = re.sub(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", " ", caption)
    # article ids
    caption = re.sub(r"\d:\d\d\s+$", "", caption)
    # a literal backslash-n
    caption = re.sub(r"\\n", " ", caption)
    # "#123", "#12345..", "123456.."
    caption = re.sub(r"#\d{1,3}\b", "", caption)
    caption = re.sub(r"#\d{5,}\b", "", caption)
    caption = re.sub(r"\b\d{6,}\b", "", caption)
    # filenames
    caption = re.sub(r"[\S]+\.(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)", "", caption)

    caption = re.sub(r"[\"\']{2,}", r'"', caption)
    caption = re.sub(r"[\.]{2,}", r" ", caption)

    caption = re.sub(_BAD_PUNCT, r" ", caption)
    caption = re.sub(r"\s+\.\s+", r" ", caption)

    # this-is-my-cute-cat / this_is_my_cute_cat
    if len(re.findall(_DASH_OR_UNDERSCORE, caption)) > 3:
        caption = re.sub(_DASH_OR_UNDERSCORE, " ", caption)

    caption = fix_text(caption)
    caption = html.unescape(html.unescape(caption))

    caption = re.sub(r"\b[a-zA-Z]{1,3}\d{3,15}\b", "", caption)
    caption = re.sub(r"\b[a-zA-Z]+\d+[a-zA-Z]+\b", "", caption)
    caption = re.sub(r"\b\d+[a-zA-Z]+\d+\b", "", caption)

    caption = re.sub(r"(worldwide\s+)?(free\s+)?shipping", "", caption)
    caption = re.sub(r"(free\s)?download(\sfree)?", "", caption)
    caption = re.sub(r"\bclick\b\s(?:for|on)\s\w+", "", caption)
    caption = re.sub(r"\b(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)(\simage[s]?)?", "", caption)
    caption = re.sub(r"\bpage\s+\d+\b", "", caption)

    caption = re.sub(r"\b\d*[a-zA-Z]+\d+[a-zA-Z]+\d+[a-zA-Z\d]*\b", r" ", caption)

    caption = re.sub(r"\b\d+\.?\d*[x\u0445\u00d7]\d+\.?\d*\b", "", caption)

    caption = re.sub(r"\b\s+\:\s+", r": ", caption)
    caption = re.sub(r"(\D[,\./])\b", r"\1 ", caption)
    caption = re.sub(r"\s+", " ", caption)

    # (the creator's `caption.strip()` here discards its result: nothing to copy)

    caption = re.sub(r"^[\"\']([\w\W]+)[\"\']$", r"\1", caption)
    caption = re.sub(r"^[\'\_,\-\:;]", r"", caption)
    caption = re.sub(r"[\'\_,\-\:\-\+]$", r"", caption)
    caption = re.sub(r"^\.\S+$", "", caption)
    return caption.strip()


# -- wan_whitespace_clean: wan/modules/tokenizers.py:12-21 ------------------------------------------------------------

# Wan splits on `regex`'s `\s`, which (unlike `re`'s) does not match U+001C..U+001F: the same set, written for `re`.
_WAN_WHITESPACE = re.compile(r"[^\S\x1c-\x1f]+")


def _wan_whitespace_clean(text: str) -> str:
    """`whitespace_clean(basic_clean(text))`: ftfy, HTML unescaped twice, stripped; whitespace runs to one space."""
    fix_text = _fix_text("wan_whitespace_clean")
    text = fix_text(text)
    text = html.unescape(html.unescape(text))
    text = text.strip()
    text = _WAN_WHITESPACE.sub(" ", text)
    return text.strip()


def normalize_prompt(text: str, policy: str) -> str:
    """The prompt as the creator hands it to its tokenizer, under the model's declared `text_normalization`."""
    if policy in ("none", "empty_masked"):
        return text
    if policy == "strip_lower":
        return text.lower().strip()
    if policy == "deepfloyd_clean_caption":
        return _clean_caption(_clean_caption(text))
    if policy == "wan_whitespace_clean":
        return _wan_whitespace_clean(text)
    raise ContractRefusal(f"ZERO FALLBACK (red line 23): text_normalization {policy!r} is not one of "
                          f"{TEXT_NORMALIZATIONS}.")


def masked_tokens(tokens: Mapping[str, Any], text: str, policy: str) -> Mapping[str, Any]:
    """The `input_ids` and `attention_mask` the creator's encoder reads for `text`: under ``empty_masked`` an empty
    text is zeros in both, whatever marks its tokenizer framed it with."""
    if policy != "empty_masked" or text != "":
        return tokens
    return {name: [0] * len(tokens[name]) for name in ("input_ids", "attention_mask")}


def text_normalization(tokenizer_config: Mapping[str, Any], where: str) -> str:
    """The model's `text_normalization` (contract 2.3, closed set), or a refusal naming the file and the key."""
    return read_fact(tokenizer_config, "text_normalization", where=where, kind=str, allowed=TEXT_NORMALIZATIONS)
