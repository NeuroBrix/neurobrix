"""The audio flow tokenizes an LLM prompt as `encode(prompt, add_special_tokens=..., padding=False)` and builds its own
tensor from the list of ids. The Tiktoken and Tekken wrappers answer that call with the same ids as a bare encode:
unpadded (padding to the model's maximum length is what inflated VibeVoice's causal mask to 16 GiB), with the BOS
id only when special tokens are asked for. What this test would catch: a wrapper that pads, or that stops accepting
the padding keyword."""
import pytest

from neurobrix.core.module.tokenizer.sp_tokenizer import TekkenTokenizer, TiktokenTokenizer


class _Enc:
    def encode(self, text, allowed_special="all"):
        return [ord(c) % 97 for c in text]


class _Tekken:
    def encode(self, text, bos, eos):
        return ([1] if bos else []) + [ord(c) % 89 for c in text]


def _tiktoken():
    t = object.__new__(TiktokenTokenizer)
    t._use_tiktoken, t._enc, t._bos_id = True, _Enc(), 7
    return t


def _tekken():
    t = object.__new__(TekkenTokenizer)
    t._inner = _Tekken()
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
