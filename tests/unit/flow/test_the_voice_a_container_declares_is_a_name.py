"""`runtime/defaults.json` `voice` is the name of a voice, or absent (contract 2.7.5, amendment 47). It could also be a
declaration that the model needs a clip, which no container writes any more: whatever is no name is refused."""
import pytest

from neurobrix.core.flow import audio_utils as AU


def test_a_declared_voice_is_read_as_its_name():
    assert AU.declared_voice({"voice": "tara"}) == "tara"
    assert AU.declared_voice({}) is None


@pytest.mark.parametrize("value", [{"reference_clip_required": True}, {"clip": "x.wav"}, 3, ["tara"]])
def test_a_voice_that_is_no_name_is_refused(value):
    with pytest.raises(RuntimeError, match="is no voice name"):
        AU.declared_voice({"voice": value})


def test_the_voice_a_request_does_not_name_is_the_container_s(tmp_path):
    assert AU.validate_declared_voice(None, {"default_speaker": " Ana ", "voices": ["Ana"]}) == "Ana"
    assert AU.voice_listing(tmp_path, {"voices": ["Ana", "Bob"]}) == {"default": None, "voices": [{"id": "Ana"}, {"id": "Bob"}]}
    assert AU.voice_listing(tmp_path, {"voices": ["Ana"], "voice": "Ana"})["default"] == "Ana"
