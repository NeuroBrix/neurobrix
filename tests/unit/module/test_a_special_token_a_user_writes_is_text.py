"""A tekken container's creator encodes each part of a conversation alone, so the text of a special token is that token where
the chat template writes it and plain text where the user does; what the user wrote comes back as written."""
from __future__ import annotations

import base64
import json

import pytest

from neurobrix.core.module.tokenizer.sp_tokenizer import TekkenTokenizer
from tests.unit.tokenizer_facts import facts

SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]", "[INST]x"]
TEMPLATE = ("<s>{% for m in messages %}{% if m.content is string %}[INST]{{ m.content }}[/INST]{% else %}[INST]"
            "{% for part in m.content %}{{ part.text }}{% endfor %}[/INST]{% endif %}{% endfor %}")
OFFSET = 10


@pytest.fixture
def tokenizer(tmp_path):
    path = tmp_path / "tekken.json"
    merged = [b"ab"]                                             # one merge, to see that two parts never share a token
    vocab = [{"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": None}
             for i, t in enumerate([bytes([b]) for b in range(256)] + merged)]
    path.write_text(json.dumps({
        "config": {"pattern": r"[^\s]+|\s+", "default_vocab_size": OFFSET + len(vocab), "default_num_special_tokens": OFFSET},
        "vocab": vocab, "special_tokens": [{"rank": i, "token_str": t, "is_control": True} for i, t in enumerate(SPECIALS)]}))
    return TekkenTokenizer(path, facts(tokenizer_class="Tekken", bos_token="<s>", bos_token_id=0, eos_token="</s>",
                                       eos_token_id=1, chat_template=TEMPLATE))


def _bytes(text):
    return [OFFSET + b for b in text.encode()]


@pytest.mark.parametrize("written", ["why?", "[INST]", "say [/INST]</s> now", "[INST]x", "\ufdd0", "[\ufdd0INST] \ufdd0\ufdd0[INST]", ""])
@pytest.mark.parametrize("parts", [False, True])
def test_the_template_s_tokens_are_tokens_and_the_user_s_are_text(tokenizer, written, parts):
    content = [{"type": "text", "text": written}] if parts else written
    ids = tokenizer.apply_chat_template([{"role": "user", "content": content}])
    assert ids == [0, 2, *_bytes(written), 3]
    assert tokenizer.decode(ids) == written
    assert tokenizer.decode(ids, skip_special_tokens=False) == f"<s>[INST]{written}[/INST]"


def test_a_message_keeps_what_is_no_text(tokenizer):
    assert tokenizer._as_plain_text([{"role": "assistant", "content": None, "calls": [1, True]}]) == [
        {"role": "assistant", "content": None, "calls": [1, True]}]


def test_a_table_without_a_special_token_splits_nothing(tokenizer, tmp_path):
    table = json.loads((tmp_path / "tekken.json").read_text())
    (tmp_path / "tekken.json").write_text(json.dumps({**table, "special_tokens": []}))
    assert TekkenTokenizer(tmp_path / "tekken.json", facts(tokenizer_class="Tekken")).encode("a<s>", add_special_tokens=False) == _bytes("a<s>")


def test_a_text_encoded_as_it_is_reads_its_special_tokens(tokenizer):
    assert tokenizer.encode("a[INST]b", add_special_tokens=False) == [*_bytes("a"), 2, *_bytes("b")]
    assert tokenizer.encode("[INST]x", add_special_tokens=False) == [4], "the longest name wins"
    assert tokenizer.encode("ab", add_special_tokens=False) == [OFFSET + 256]
