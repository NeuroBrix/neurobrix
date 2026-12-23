"""Unit tests for data-driven --input routing, --voice alias, and redundant --mode <family>."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.cli import create_parser
from neurobrix.core.runtime.output_dispatch import resolve_mode, route_generic_input


def _ns(**kw):
    base = dict(input=None, audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_cli_voice_alias_and_input_flag():
    parser = create_parser()
    ns = parser.parse_args(["run", "--model", "demo", "--prompt", "hi", "--voice", "af_bella", "--input", "a.wav"])
    assert ns.speaker == "af_bella"
    assert ns.input == "a.wav"


def test_route_generic_input_unique_family_declarations():
    ns_stt = _ns(input="clip.wav")
    assert route_generic_input("stt", ns_stt) == "audio"
    assert ns_stt.audio == "clip.wav"

    ns_up = _ns(input="low.png")
    assert route_generic_input("upscaler", ns_up) == "input_image"
    assert ns_up.input_image == "low.png"

    ns_img = _ns(input="cat.png")
    assert route_generic_input("image", ns_img) == "input_image"
    assert ns_img.input_image == "cat.png"

    ns_allm = _ns(input="speech.wav")
    assert route_generic_input("audio_llm", ns_allm) == "audio"
    assert ns_allm.audio == "speech.wav"


def test_route_generic_input_is_disambiguated_by_mode():
    # Video declares --input-image (i2v) and --video (v2v) -> mode disambiguates, bare refuses
    ns_i2v = _ns(input="frame.png", mode="i2v")
    assert route_generic_input("video", ns_i2v) == "input_image"
    ns_v2v = _ns(input="clip.mp4", mode="v2v")
    assert route_generic_input("video", ns_v2v) == "video"
    with pytest.raises(RuntimeError, match="ambiguous"):
        route_generic_input("video", _ns(input="clip.mp4"))

    # A family with no file to generate from: the file stands for no option, never bound to another in silence
    ns_none = _ns(input="ref.wav")
    assert route_generic_input("llm", ns_none) is None and ns_none == _ns()

    # A voice reads one file in place of its text: the sound it says again
    ns_said_again = _ns(input="words.wav")
    assert route_generic_input("tts", ns_said_again) == "audio" and ns_said_again == _ns(audio="words.wav")

    # Conflict with explicit flag -> refuse
    with pytest.raises(RuntimeError, match="conflicts"):
        route_generic_input("stt", _ns(input="a.wav", audio="b.wav"))


def test_a_family_that_declares_no_input_has_no_file_to_route():
    assert route_generic_input("audio", _ns(input="a.wav")) is None and route_generic_input("embedding", _ns(input="a.txt")) is None


def test_resolve_mode_accepts_redundant_family_mode():
    assert resolve_mode("image", _ns(mode="image")) == "t2i"
    assert resolve_mode("image", _ns(mode="image", input_image="cat.png")) == "img2img"
    assert resolve_mode("video", _ns(mode="video")) == "t2v"
    assert resolve_mode("video", _ns(mode="video", input_image="frame.png")) == "i2v"
    assert resolve_mode("video", _ns(mode="video", video="clip.mp4")) == "v2v"
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        resolve_mode("image", _ns(mode="bogus"))
