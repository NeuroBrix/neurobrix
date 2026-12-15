"""BRI #3422: model-agnostic --input routing by container capability, --voice alias, and redundant --mode <family>."""
from types import SimpleNamespace as NS

import pytest

from neurobrix.cli import create_parser
from neurobrix.core.runtime.output_dispatch import resolve_mode, route_generic_input


def test_input_routes_strictly_by_family_and_container_capability():
    a = NS(input="clip.wav", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("stt", a) == "--audio" and a.audio == "clip.wav"

    a2 = NS(input="clip.wav", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("audio_llm", a2) == "--audio" and a2.audio == "clip.wav"

    u = NS(input="photo.png", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("upscaler", u) == "--input-image" and u.input_image == "photo.png"

    vi = NS(input="pic.png", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("vlm", vi) == "--input-image" and vi.input_image == "pic.png"
    vv = NS(input="clip.mp4", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("vlm", vv) == "--input-video" and vv.input_video == "clip.mp4"
    va = NS(input="voice.wav", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("vlm", va) == "--audio" and va.audio == "voice.wav"

    img_topo = {"components": {"vae_encoder": {}, "unet": {}}, "flow": {"img2img": True}}
    im = NS(input="in.png", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("image", im, topology=img_topo) == "--input-image" and im.input_image == "in.png"
    assert resolve_mode("image", im) == "img2img"

    t2i_only = {"components": {"text_encoder": {}, "transformer": {}, "vae_decoder": {}}, "flow": {"diffusion": {}}}
    im_bad = NS(input="in.png", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: --input"):
        route_generic_input("image", im_bad, topology=t2i_only)

    tts_clone = {"components": {"speaker_encoder": {}}, "flow": {"speech": {}}}
    tc = NS(input="ref.wav", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    assert route_generic_input("tts", tc, topology=tts_clone) == "--reference-audio" and tc.reference_audio == "ref.wav"

    tts_preset = {"components": {"tts_lm": {}, "vocoder": {}}, "flow": {"speech": {}}}
    tp = NS(input="ref.wav", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    with pytest.raises(RuntimeError, match="no runtime reference-audio encoder"):
        route_generic_input("tts", tp, topology=tts_preset)

    lm = NS(input="doc.png", audio=None, input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    with pytest.raises(RuntimeError, match="not accepted by family 'llm'"):
        route_generic_input("llm", lm)


def test_input_conflict_with_specific_flag_is_refused_by_name():
    a = NS(input="a.wav", audio="b.wav", input_image=None, input_video=None, video=None, reference_audio=None, mode=None)
    with pytest.raises(RuntimeError, match="cannot be combined with --audio"):
        route_generic_input("stt", a)


def test_voice_flag_aliases_speaker_and_input_is_parsed_on_run_and_plan():
    parser = create_parser()
    r1 = parser.parse_args(["run", "--model", "m", "--prompt", "hi", "--voice", "af_heart", "--input", "ref.wav"])
    assert r1.speaker == "af_heart" and r1.input == "ref.wav"
    r2 = parser.parse_args(["run", "--model", "m", "--prompt", "hi", "--speaker", "af_heart"])
    assert r2.speaker == "af_heart"
    p1 = parser.parse_args(["plan", "m", "--input", "pic.png"])
    assert p1.input == "pic.png"


def test_resolve_mode_accepts_redundant_matching_family_mode_and_refuses_mismatch():
    assert resolve_mode("image", NS(mode="image", input_image=None, mask_image=None)) == "t2i"
    assert resolve_mode("image", NS(mode="image", input_image="x.png", mask_image=None)) == "img2img"
    assert resolve_mode("video", NS(mode="video", input_image=None, video=None)) == "t2v"
    with pytest.raises(RuntimeError, match="not supported for family 'image'"):
        resolve_mode("image", NS(mode="audio"))
