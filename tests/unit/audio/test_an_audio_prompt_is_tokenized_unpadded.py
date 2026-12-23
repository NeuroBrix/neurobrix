"""The audio flow tokenizes an LLM prompt as `encode(prompt, add_special_tokens=..., padding=False)` and builds its own
tensor from the list of ids. The Tiktoken and Tekken wrappers answer that call with the same ids as a bare encode:
unpadded (padding to the model's maximum length is what inflated VibeVoice's causal mask to 16 GiB), with the BOS
id only when special tokens are asked for and the container's `add_bos_token` says so. What this test would catch: a wrapper that pads, or that stops accepting
the padding keyword."""
import re
import pytest

from neurobrix.core.module.tokenizer.sp_tokenizer import TekkenTokenizer, TiktokenTokenizer
from tests.unit.tokenizer_facts import facts


class _Enc:
    def encode(self, text, allowed_special="all"):
        return [ord(c) % 97 for c in text]


class _Tekken:
    def encode(self, text):
        return [ord(c) % 89 for c in text]


def _tiktoken():
    t = object.__new__(TiktokenTokenizer)
    t._enc, t._facts = _Enc(), facts(tokenizer_class="TiktokenTokenizer", bos_token_id=7, add_bos_token=True)
    return t


def _tekken():
    t = object.__new__(TekkenTokenizer)
    t._inner, t._facts, t._specials = _Tekken(), facts(tokenizer_class="Tekken", bos_token_id=1, add_bos_token=True), re.compile("(?!)")
    return t


@pytest.mark.parametrize("make", [_tiktoken, _tekken])
@pytest.mark.parametrize("prompt", ["", "a", "Speaker 1: hello there"])
@pytest.mark.parametrize("add_special", [True, False])
def test_the_audio_call_gives_the_bare_encode_ids_unpadded(make, prompt, add_special):
    tok = make()
    ids = tok.encode(prompt, add_special_tokens=add_special, padding=False)
    assert ids == tok.encode(prompt, add_special_tokens=add_special)
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert len(ids) == len(prompt) + (1 if add_special else 0)
