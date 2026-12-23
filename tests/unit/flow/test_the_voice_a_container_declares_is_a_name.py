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
