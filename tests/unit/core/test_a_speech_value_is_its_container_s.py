"""A speech decode's values are its container's (contract 2.7.3, 2.7.5; red line 23).

The T3 speech decode of both branches sampled at a temperature of 0.8, a top-p of 0.95, a min-p of 0.05 and a
penalty of 1.2 written in the flow, Kokoro spoke American English when its container named no lexicon language, an
audio-LLM prompt began with the id 1 when its container named no prefix, and VibeVoice timed its audio at 24 kHz when
its container named no rate. Each now reads the container, the request first where the contract lets the user choose,
and refuses by name. Mutations (each seen red): a literal put back in the T3 sampling, in the lexicon language, in the
audio-LLM prefix. (The mel front ends' rates are scanned with their reader, in
test_an_audio_front_end_is_its_container_s.)
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.sampling_contract import sampling_value

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def test_a_request_value_wins_over_the_container_s():
    assert sampling_value({"global.min_p": 0.1}, {"min_p": 0.05}, "min_p", "t3") == 0.1
    assert sampling_value({}, {"min_p": 0.05}, "min_p", "t3") == 0.05


@pytest.mark.parametrize("key", ["temperature", "top_p", "min_p", "repetition_penalty"])
def test_a_t3_sampling_value_absent_from_both_is_refused_by_name(key):
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        sampling_value({}, {}, key, "tts_llm")


def test_the_lexicon_language_is_the_container_s():
    from neurobrix.core.module.audio.g2p import phoneme_lang_of
    assert phoneme_lang_of({"phoneme_lang": "b"}) == "b"
    with pytest.raises(ContractRefusal, match="no 'phoneme_lang'"):
        phoneme_lang_of({})
    with pytest.raises(ContractRefusal, match="outside its closed set"):
        phoneme_lang_of({"phoneme_lang": "f"})


def test_an_audio_llm_prompt_is_framed_by_its_container_s_ids():
    from neurobrix.core.flow.audio_utils import resolve_audio_llm_prompt_ids
    with pytest.raises(ContractRefusal, match="no 'stt_prefix_ids'"):
        resolve_audio_llm_prompt_ids({}, {"stt_suffix_ids": []})
    with pytest.raises(ContractRefusal, match="no 'stt_suffix_ids'"):
        resolve_audio_llm_prompt_ids({}, {"stt_prefix_ids": [1]})


#: the literal defaults the speech flows carried, one pattern each; none may come back
_LITERALS = [r'get\("(temperature|top_p|min_p|repetition_penalty)",\s*[\d.]+\)',
             r'get\("phoneme_lang",\s*"', r'get\("stt_(prefix|suffix)_ids",\s*\[']


@pytest.mark.parametrize("pattern", _LITERALS)
def test_no_speech_flow_carries_a_literal_default(pattern):
    hits = [f"{p.relative_to(SRC)}:{i}" for p in SRC.rglob("*.py")
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if re.search(pattern, line)]
    assert not hits, hits
