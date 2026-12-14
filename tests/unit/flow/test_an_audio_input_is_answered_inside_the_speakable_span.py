"""A request carrying audio is answered inside the speech contract's speakable span, on both branches.

The vendor's chat ends the assistant prefix with the tts-bos marker whenever the input holds audio, not only when it
asks for speech, and cuts a text answer at the tts-eos marker. The engine appended the marker for speech output only:
asked to transcribe an 11 s clip, both branches answered the single word "I", the vendor's own model given the
engine's prompt answered the same, and given the marker it transcribed the clip exactly. The rule lives once
(`core.flow.base.tts_template`) and both VLM handlers read it.

What these tests do if the code is wrong: the marker gated on speech output again is red on the audio cell; the
tts-eos stop dropped is red on the stop cell; a speech request cut at tts-eos is red on the speech cell; a handler
that appends its own marker instead of reading the rule is red on the routing cell.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from neurobrix.core.flow.base import SPEECH_MODE, tts_template

BOS, EOS = 151703, 151704
SPEECH = {"condition_type": "hidden_text_merge", "tts_bos_token_id": BOS, "tts_eos_token_id": EOS}


def test_an_audio_input_gets_the_marker_and_its_text_answer_ends_at_tts_eos():
    assert tts_template(SPEECH, "text", "audio") == ([BOS], {EOS})


def test_a_request_for_speech_gets_the_marker_and_keeps_its_span_to_the_end():
    assert tts_template(SPEECH, SPEECH_MODE, None) == ([BOS], set())
    assert tts_template(SPEECH, SPEECH_MODE, "audio") == ([BOS], set())


@pytest.mark.parametrize("span_kind", [None, "image"])
def test_a_text_request_without_audio_gets_nothing(span_kind):
    assert tts_template(SPEECH, "text", span_kind) == ([], set())


@pytest.mark.parametrize("speech", [{}, {"condition_type": "codec_talker", "tts_bos_token_id": BOS}])
def test_another_speech_contract_gets_nothing(speech):
    assert tts_template(speech, "text", "audio") == ([], set())
    assert tts_template(speech, SPEECH_MODE, "audio") == ([], set())


@pytest.mark.parametrize("handler", ["pytorch/core/flow/vlm.py", "triton/flow/vlm.py"])
def test_both_vlm_handlers_read_the_one_rule(handler):
    src = (Path(__file__).resolve().parents[3] / "src" / "neurobrix" / handler).read_text()
    assert "tts_template(" in src
    assert '["tts_bos_token_id"]' not in src
