"""A tokenizer.json step (ByteLevel, Metaspace) is read in the creator's schema with only the deserializer defaults of
the pinned HF `tokenizers` release (tokenizers 0.22.2, container contract 2.3, Amendment 2): the engine's encode and
decode of a short text equal what that release produces from the same file, and a field that release requires is
refused by name when absent.

What this would catch: a default of our own again (ByteLevel `add_prefix_space` read as false when absent, Metaspace
`replacement` read as U+2581 when absent, Metaspace `add_prefix_space` defaulting true and prefixing a `never`
scheme), the legacy Metaspace `add_prefix_space: false` read differently from the release, the Metaspace prefix put
on the first split only where the release prefixes every split, the Metaspace decoder keeping an inner replacement
of the first token as a space, the ByteLevel decoder mapping a token with a char outside the byte map char by char.

The reference library is imported by this test only, never by the engine (R34)."""
from __future__ import annotations

import json

import pytest

from neurobrix.core.module.tokenizer.json_bpe import _BYTE_ENCODER, PyTokenizer

tokenizers = pytest.importorskip("tokenizers")

PINNED = "0.22.2"
TEXT = "Hello world-again  ok\nno"


def test_the_installed_reference_is_the_pinned_release():
    assert tokenizers.__version__ == PINNED


def _tokenizer_json(vocab, merges, pre_tokenizer, decoder):
    return {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": pre_tokenizer, "post_processor": None, "decoder": decoder,
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    }


def _byte_level_json(pre_tokenizer, decoder):
    vocab = {"<unk>": 0}
    for ch in _BYTE_ENCODER.values():
        vocab[ch] = len(vocab)
    merges = [["Ġ", "w"], ["Ġw", "o"], ["H", "e"], ["l", "l"], ["He", "ll"]]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    vocab["Ġ€"] = len(vocab)          # a char outside the byte map: the decoder takes the whole token as UTF-8
    return _tokenizer_json(vocab, merges, pre_tokenizer, decoder)


def _metaspace_json(pre_tokenizer, decoder):
    vocab = {"<unk>": 0}
    for ch in "▁" + "".join(sorted(set(TEXT))):
        vocab.setdefault(ch, len(vocab))
    merges = [["▁", "w"], ["▁w", "o"], ["H", "e"]]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    vocab["a▁b"] = len(vocab)          # an inner replacement in a token (the decoder's first-token rule)
    return _tokenizer_json(vocab, merges, pre_tokenizer, decoder)


def _both(data):
    return PyTokenizer(data), tokenizers.Tokenizer.from_str(json.dumps(data))


def _same_encoding(data, text=TEXT):
    ours, ref = _both(data)
    assert ours.encode(text).ids == ref.encode(text).ids


def _same_decoding(data, ids):
    ours, ref = _both(data)
    assert ours.decode(ids) == ref.decode(ids)


DASH = {"type": "Split", "pattern": {"String": "-"}, "behavior": "Isolated", "invert": False}


@pytest.mark.parametrize("step", [
    {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},                     # use_regex absent
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": True},
    {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": False},
])
@pytest.mark.parametrize("after_split", [False, True])
def test_the_byte_level_pre_tokenizer_encodes_as_the_pinned_release(step, after_split):
    pre = {"type": "Sequence", "pretokenizers": [DASH, step]} if after_split else step
    _same_encoding(_byte_level_json(pre, None))


@pytest.mark.parametrize("decoder", [
    {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False},                   # use_regex absent
])
def test_the_byte_level_decoder_decodes_as_the_pinned_release(decoder):
    data = _byte_level_json({"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True}, decoder)
    ids = PyTokenizer(data).encode("Hello wo é").ids
    _same_decoding(data, ids + [data["model"]["vocab"]["Ġ€"]] + ids)


@pytest.mark.parametrize("step", [
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True},                     # old form
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True, "split": False},
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True, "prepend_scheme": "first"},
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": False, "prepend_scheme": "never"},
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": None},                     # Option: null = absent
])
@pytest.mark.parametrize("after_split", [False, True])
def test_the_old_metaspace_form_encodes_and_decodes_as_the_pinned_release(step, after_split):
    pre = {"type": "Sequence", "pretokenizers": [DASH, step]} if after_split else step
    data = _metaspace_json(pre, step)
    _same_encoding(data)
    _same_decoding(data, [data["model"]["vocab"][t] for t in ("▁wo", "a▁b", "▁", "H")])


@pytest.mark.parametrize("step", [
    {"type": "Metaspace", "replacement": "▁"},                                                # every field defaulted
    {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
    {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": True},
    {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never", "split": True},
    {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": False},
])
@pytest.mark.parametrize("after_split", [False, True])
def test_the_new_metaspace_form_encodes_and_decodes_as_the_pinned_release(step, after_split):
    pre = {"type": "Sequence", "pretokenizers": [DASH, step]} if after_split else step
    data = _metaspace_json(pre, step)
    _same_encoding(data)
    _same_encoding(data, "▁Hello")             # a text already starting with the replacement gets no second one
    _same_decoding(data, [data["model"]["vocab"][t] for t in ("a▁b", "▁wo", "▁", "H")])


@pytest.mark.parametrize("pre,decoder,named", [
    ({"type": "ByteLevel", "trim_offsets": True}, None, "add_prefix_space"),
    ({"type": "ByteLevel", "add_prefix_space": True}, None, "trim_offsets"),
    (None, {"type": "ByteLevel", "trim_offsets": True, "use_regex": True}, "add_prefix_space"),
    (None, {"type": "ByteLevel", "add_prefix_space": True}, "trim_offsets"),
    ({"type": "Metaspace", "prepend_scheme": "always"}, None, "replacement"),
    (None, {"type": "Metaspace", "prepend_scheme": "always"}, "replacement"),
    ({"type": "Sequence", "pretokenizers": [DASH, {"type": "Metaspace"}]}, None, "replacement"),
])
def test_a_field_the_pinned_release_requires_is_refused_by_name(pre, decoder, named):
    data = _byte_level_json(pre, decoder)
    with pytest.raises(Exception, match=f"missing field `{named}`|did not match any variant"):     # the release refuses it
        tokenizers.Tokenizer.from_str(json.dumps(data))
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*has no '{named}'.*tokenizers 0.22.2"):
        PyTokenizer(data)


@pytest.mark.parametrize("step", [
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": False},                    # scheme defaults always
    {"type": "Metaspace", "replacement": "▁", "add_prefix_space": False, "prepend_scheme": "first"},
])
def test_a_legacy_add_prefix_space_false_against_its_scheme_is_refused_as_the_release_refuses_it(step):
    data = _metaspace_json(step, None)
    with pytest.raises(Exception, match="add_prefix_space does not match declared prepend_scheme"):
        tokenizers.Tokenizer.from_str(json.dumps(data))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*add_prefix_space does not match declared prepend_scheme"):
        PyTokenizer(data)
