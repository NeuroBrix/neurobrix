"""#3928 proofs: BPETokenizer matches OpenAI CLIP pre-tokenization, UTF-8 byte encoding, </w> BPE merges, and decode."""
from __future__ import annotations

import unicodedata
from types import SimpleNamespace
from typing import Dict, List

import pytest

from neurobrix.core.module.tokenizer.sp_tokenizer import BPETokenizer

try:
    import regex as _regex
except ImportError:
    _regex = None

_CLIP_PAT_STR = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"

# Exact 20 sentences from QA repro (staging/qa_3924/clip_contre_brique.py)
_QA_20 = [
    "a photo of a cat",
    "a red fox sitting in the snow",
    "An astronaut riding a horse on Mars, cinematic lighting, highly detailed",
    "a sign that says hello world",
    "1024x1024 poster, 35mm f/1.8",
    "in the year 2026",
    "un café près de la forêt",
    "a cyberpunk megacity with bioluminescent jellyfish",
    "it's a dog's life",
    "rock & roll #1 @ 50%",
    "photorealistic portrait, volumetric fog",
    "wow!!! really...",
    "steampunk zeppelin",
    "猫の写真",
    "a 🦊 fox",
    "Neuschwanstein castle at dusk",
    "hyper-realistic",
    'the word "Flex"',
    "unbelievably fluffernutter sandwichy",
    "black/white",
]


class _Facts(SimpleNamespace):
    def require(self, k: str):
        return getattr(self, k)

    require_one = require


def _build_mini_clip_tokenizer(do_lower_case: bool = True):
    """Build a self-contained CLIP-style byte-level BPE vocab + merges covering all 256 bytes and multi-step merges."""
    tmp = BPETokenizer.__new__(BPETokenizer)
    byte_enc = tmp._bytes_to_unicode()

    vocab: Dict[str, int] = {}
    idx = 0
    # All 256 byte symbols (both non-terminal and </w> terminal) so no UTF-8 byte ever falls back to unk
    for ch in byte_enc.values():
        vocab[ch] = idx
        idx += 1
        vocab[ch + "</w>"] = idx
        idx += 1

    # Realistic CLIP merges (ASCII words, contractions, accents, CJK, emoji, punctuation)
    def enc(s: str) -> List[str]:
        return [byte_enc[b] for b in s.encode("utf-8")]

    cafe = enc("café")
    cat_cjk = enc("猫")
    fox_emoji = enc("🦊")
    merges = [
        # ASCII + contractions + punctuation
        "p h", "ph o", "pho t", "phot o</w>",
        "c a", "ca t</w>",
        "f o", "fo x</w>",
        "h y", "hy p", "hyp e", "hype r</w>",
        "i t</w>",
        "' s</w>",
        "! !", "!! !</w>",
        ". .", ".. .</w>",
        # Accented UTF-8 ("café")
        f"{cafe[0]} {cafe[1]}",
        f"{cafe[0]}{cafe[1]} {cafe[2]}",
        f"{cafe[0]}{cafe[1]}{cafe[2]} {cafe[3]}",
        f"{cafe[0]}{cafe[1]}{cafe[2]}{cafe[3]} {cafe[4]}</w>",
        # CJK UTF-8 ("猫", 3 bytes)
        f"{cat_cjk[0]} {cat_cjk[1]}",
        f"{cat_cjk[0]}{cat_cjk[1]} {cat_cjk[2]}</w>",
        # Emoji UTF-8 ("🦊", 4 bytes)
        f"{fox_emoji[0]} {fox_emoji[1]}",
        f"{fox_emoji[0]}{fox_emoji[1]} {fox_emoji[2]}",
        f"{fox_emoji[0]}{fox_emoji[1]}{fox_emoji[2]} {fox_emoji[3]}</w>",
    ]
    for m in merges:
        a, b = m.split()
        merged = a + b
        if merged not in vocab:
            vocab[merged] = idx
            idx += 1

    bos_id = idx
    vocab["<|startoftext|>"] = bos_id
    eos_id = idx + 1
    vocab["<|endoftext|>"] = eos_id

    facts = _Facts(
        where="mini_clip",
        bos_token="<|startoftext|>",
        bos_token_id=bos_id,
        eos_token="<|endoftext|>",
        eos_token_id=eos_id,
        pad_token="<|endoftext|>",
        pad_token_id=eos_id,
        unk_token="<|endoftext|>",
        unk_token_id=eos_id,
        model_max_length=77,
        do_lower_case=do_lower_case,
        add_bos_token=True,
        add_eos_token=True,
        padding_side="right",
        truncation_side="right",
    )
    tok = BPETokenizer(vocab, merges, facts)
    return tok, vocab, merges, byte_enc


def _openai_clip_reference(text: str, vocab: Dict[str, int], merges: List[str], byte_enc: Dict[int, str],
                           do_lower_case: bool = True) -> List[int]:
    """Direct OpenAI CLIP SimpleTokenizer algorithm (reference oracle)."""
    ranks = {tuple(m.split()): i for i, m in enumerate(merges)}
    cleaned = " ".join(unicodedata.normalize("NFC", text).split())
    if do_lower_case:
        cleaned = cleaned.lower()
    if _regex is not None:
        pieces = _regex.compile(_CLIP_PAT_STR, _regex.I).findall(cleaned)
    else:
        pieces = BPETokenizer._clip_split(cleaned)
    out: List[int] = []
    for piece in pieces:
        if piece in ("<|startoftext|>", "<|endoftext|>"):
            out.append(vocab[piece])
            continue
        syms = [byte_enc[b] for b in piece.encode("utf-8")]
        syms[-1] += "</w>"
        while len(syms) > 1:
            best_r, best_i = min((ranks.get((syms[i], syms[i + 1]), 1 << 60), i) for i in range(len(syms) - 1))
            if best_r == 1 << 60:
                break
            a, b = syms[best_i], syms[best_i + 1]
            nxt: List[str] = []
            k = 0
            while k < len(syms):
                if k < len(syms) - 1 and syms[k] == a and syms[k + 1] == b:
                    nxt.append(a + b)
                    k += 2
                else:
                    nxt.append(syms[k])
                    k += 1
            syms = nxt
        out.extend(vocab[s] for s in syms)
    return out


def test_clip_split_exact_edge_cases():
    """Pre-tokenization scanner reproduces OpenAI CLIP's greedy left-to-right regex on every edge case."""
    assert BPETokenizer._clip_split("in the year 2026") == ["in", "the", "year", "2", "0", "2", "6"]
    assert BPETokenizer._clip_split("1024x1024 poster, 35mm f/1.8") == [
        "1", "0", "2", "4", "x", "1", "0", "2", "4", "poster", ",", "3", "5", "mm", "f", "/", "1", ".", "8"
    ]
    assert BPETokenizer._clip_split("wow!!! really...") == ["wow", "!!!", "really", "..."]
    assert BPETokenizer._clip_split("it's a dog's life") == ["it", "'s", "a", "dog", "'s", "life"]
    assert BPETokenizer._clip_split("hyper-realistic black/white") == ["hyper", "-", "realistic", "black", "/", "white"]
    assert BPETokenizer._clip_split('the word "flex"') == ["the", "word", '"', "flex", '"']
    # Greedy punctuation consumes quote+apostrophe before 's', and dots+<| before endoftext
    assert BPETokenizer._clip_split("\"'s") == ["\"'", "s"]
    assert BPETokenizer._clip_split("...<|endoftext|>") == ["...<|", "endoftext", "|>"]
    assert BPETokenizer._clip_split("<|startoftext|> hi <|endoftext|>") == ["<|startoftext|>", "hi", "<|endoftext|>"]
    assert BPETokenizer._clip_split("un café près de la forêt") == ["un", "café", "près", "de", "la", "forêt"]
    assert BPETokenizer._clip_split("猫の写真") == ["猫の写真"]
    assert BPETokenizer._clip_split("a 🦊 fox") == ["a", "🦊", "fox"]

    if _regex is not None:
        pat = _regex.compile(_CLIP_PAT_STR, _regex.I)
        extra = _QA_20 + [
            "", "   \t\n ", "\"'s", "'S 'RE 'LL 'VE 'M 'D 'T",
            "<|startoftext|>", "<|endoftext|>", "...<|endoftext|>", "<|endoftext|>...",
            "cafe\u0301", "🦊🔥✨", "½ ¾ ² ³", "١٢٣", "日本語123テスト!",
        ]
        for raw in extra:
            clean = " ".join(unicodedata.normalize("NFC", raw).split())
            for txt in (clean, clean.lower()):
                assert BPETokenizer._clip_split(txt) == pat.findall(txt), f"mismatch on {txt!r}"


def test_bpe_tokenizer_matches_openai_clip_on_qa20_and_unicode():
    """Zero divergence against OpenAI CLIP reference across all 20 QA prompts + NFC/NFD, CJK, emoji, contractions."""
    tok, vocab, merges, byte_enc = _build_mini_clip_tokenizer(do_lower_case=True)
    corpus = _QA_20 + [
        "cafe\u0301",  # NFD decomposed accent must normalize NFC and match "café"
        "  a\t\nphoto   of  a cat  ",
        "<|startoftext|> a cat <|endoftext|>",
        "\"'s ...<|endoftext|>",
        "don't they're I've I'm we'll he'd",
    ]
    for text in corpus:
        got = tok._content_ids(text)
        exp = _openai_clip_reference(text, vocab, merges, byte_enc, do_lower_case=True)
        assert got == exp, f"mismatch on {text!r}: got={got} exp={exp}"
        assert tok._unk_id not in got or "<|endoftext|>" in text.lower()

    # NFD and NFC produce identical IDs
    assert tok._content_ids("cafe\u0301") == tok._content_ids("café")
    # </w> is attached to the last encoded symbol and merged as a single whole token, never split into '<', '/', 'w', '>'
    assert tok._bpe("photo") == "photo</w>"
    assert tok._content_ids("photo") == [vocab["photo</w>"]]


def test_bpe_tokenizer_decode_roundtrip_utf8_and_special_tokens():
    """Decode reconstructs UTF-8 (accents, CJK, emoji) and respects skip_special_tokens."""
    tok, _, _, _ = _build_mini_clip_tokenizer(do_lower_case=True)
    for text, expected in [
        ("a photo of a cat", "a photo of a cat"),
        ("un café", "un café"),
        ("猫", "猫"),
        ("a 🦊 fox", "a 🦊 fox"),
        ("in the year 2026", "in the year 2 0 2 6"),
    ]:
        ids = tok.encode(text, add_special_tokens=True)
        assert ids[0] == tok.bos_token_id and ids[-1] == tok.eos_token_id
        assert tok.decode(ids, skip_special_tokens=True) == expected
        with_special = tok.decode(ids, skip_special_tokens=False)
        assert with_special.startswith("<|startoftext|>") and with_special.endswith("<|endoftext|>")
