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


def test_route_generic_input_disambiguated_by_mode_and_refusals():
    # Video declares --input-image (i2v) and --video (v2v) -> mode disambiguates, bare refuses
    ns_i2v = _ns(input="frame.png", mode="i2v")
    assert route_generic_input("video", ns_i2v) == "input_image"
    ns_v2v = _ns(input="clip.mp4", mode="v2v")
    assert route_generic_input("video", ns_v2v) == "video"
    with pytest.raises(RuntimeError, match="ambiguous"):
        route_generic_input("video", _ns(input="clip.mp4"))

    # TTS declares only unwired --reference-audio -> must refuse loudly, never silently bind
    with pytest.raises(RuntimeError, match="reference-audio"):
        route_generic_input("tts", _ns(input="ref.wav"))

    # LLM has no file input -> refuse
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        route_generic_input("llm", _ns(input="doc.txt"))

    # Conflict with explicit flag -> refuse
    with pytest.raises(RuntimeError, match="conflicts"):
        route_generic_input("stt", _ns(input="a.wav", audio="b.wav"))


def test_resolve_mode_accepts_redundant_family_mode():
    assert resolve_mode("image", _ns(mode="image")) == "t2i"
    assert resolve_mode("image", _ns(mode="image", input_image="cat.png")) == "img2img"
    assert resolve_mode("video", _ns(mode="video")) == "t2v"
    assert resolve_mode("video", _ns(mode="video", input_image="frame.png")) == "i2v"
    assert resolve_mode("video", _ns(mode="video", video="clip.mp4")) == "v2v"
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        resolve_mode("image", _ns(mode="bogus"))
