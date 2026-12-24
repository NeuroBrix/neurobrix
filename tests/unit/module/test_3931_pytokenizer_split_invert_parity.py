"""#3931 proofs: PyTokenizer Split pre-tokenizer matches Hugging Face tokenizers 0.22.2 across all behaviors and invert."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurobrix.core.module.tokenizer.json_bpe import PyTokenizer, _PreTokenizer

try:
    import tokenizers as _hf_tokenizers
except ImportError:
    _hf_tokenizers = None


def test_split_invert_does_not_merge_adjacent_matches():
    """Removed + invert=True emits each adjacent regex match as its own piece (CLIP [\\p{N}] and Phi-4 \\p{N}{1,3})."""
    clip_pt = _PreTokenizer({
        "type": "Split",
        "pattern": {"Regex": r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"},
        "behavior": "Removed",
        "invert": True,
    })
    assert clip_pt("1024x1024 poster, 35mm f/1.8") == [
        "1", "0", "2", "4", "x", "1", "0", "2", "4", "poster", ",", "3", "5", "mm", "f", "/", "1", ".", "8"
    ]
    assert clip_pt("in the year 2026") == ["in", "the", "year", "2", "0", "2", "6"]
    assert clip_pt("it's 1920x1080") == ["it", "'s", "1", "9", "2", "0", "x", "1", "0", "8", "0"]

    phi4_pt = _PreTokenizer({
        "type": "Split",
        "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"},
        "behavior": "Removed",
        "invert": True,
    })
    assert phi4_pt("1024x1024") == ["102", "4", "x", "102", "4"]
    assert phi4_pt("1234567") == ["123", "456", "7"]


def test_split_all_five_behaviors_and_invert_match_hf_tokenizers():
    """All 5 SplitDelimiterBehavior values x invert=(False, True) match tokenizers 0.22.2 bit-for-bit."""
    if _hf_tokenizers is None:
        pytest.skip("tokenizers not installed")
    from tokenizers import Regex
    from tokenizers.pre_tokenizers import Split as HFSplit

    beh_map = {
        "Removed": "removed",
        "Isolated": "isolated",
        "MergedWithPrevious": "merged_with_previous",
        "MergedWithNext": "merged_with_next",
        "Contiguous": "contiguous",
    }
    patterns = [r"[\p{N}]", r"\p{N}{1,3}", r"-", r"\s+", r"'s|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"]
    texts = ["1024x1024", "1024  2026", "a--b-c", "-a-", "hello", "   ", "it's 35mm f/1.8!", ""]
    for pat in patterns:
        for beh, hf_beh in beh_map.items():
            for inv in (False, True):
                hf = HFSplit(Regex(pat), behavior=hf_beh, invert=inv)
                ours = _PreTokenizer({"type": "Split", "pattern": {"Regex": pat}, "behavior": beh, "invert": inv})
                for t in texts:
                    exp = [s for s, _ in hf.pre_tokenize_str(t)]
                    got = ours(t)
                    assert got == exp, f"pat={pat!r} beh={beh} inv={inv} t={t!r}: got={got!r} exp={exp!r}"


def test_pytokenizer_clip_and_phi4_digits_end_to_end(tmp_path: Path):
    """End-to-end PyTokenizer JSON with Removed+invert=True splits digits identically to tokenizers 0.22.2."""
    tj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"},
                    "behavior": "Removed",
                    "invert": True,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": False},
        "model": {
            "type": "BPE",
            "end_of_word_suffix": "</w>",
            "vocab": {
                "1": 0, "0": 1, "2": 2, "4": 3, "x": 4,
                "1</w>": 5, "0</w>": 6, "2</w>": 7, "4</w>": 8, "x</w>": 9,
            },
            "merges": [],
        },
    }
    p = tmp_path / "mini_clip_tokenizer.json"
    p.write_text(json.dumps(tj), encoding="utf-8")
    ours = PyTokenizer.from_file(str(p))
    # Each digit must be its own word (receiving </w>!), NOT coalesced into "1024" -> [0, 1, 2, 8]
    assert ours.encode("1024x1024", add_special_tokens=False).ids == [5, 6, 7, 8, 9, 5, 6, 7, 8]
    if _hf_tokenizers is not None:
        ref = _hf_tokenizers.Tokenizer.from_file(str(p))
        assert ours.encode("1024x1024", add_special_tokens=False).ids == ref.encode("1024x1024", add_special_tokens=False).ids
