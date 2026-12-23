"""Small readings of a request, each with a value that tells the right one from the reading beside it."""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest


def test_an_option_given_twice_keeps_each_value_whole():
    from neurobrix.cli import _OneOrSeveral
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", action=_OneOrSeveral)
    assert parser.parse_args([]).speaker is None
    assert parser.parse_args(["--speaker", "Ana"]).speaker == "Ana"
    assert parser.parse_args(["--speaker", "Ana", "--speaker", "Bob", "--speaker", "Cléo"]).speaker == ["Ana", "Bob", "Cléo"]


def test_a_plan_is_asked_with_the_last_image_of_its_video():
    from neurobrix.cli import create_parser
    assert create_parser().parse_args(["plan", "some-video", "--last-image", "b.png"]).last_image == "b.png"


def test_a_run_keeps_the_first_voice_given_to_a_model_of_one(monkeypatch):
    from neurobrix.cli.commands import run
    from neurobrix.core.runtime import request_options
    monkeypatch.setattr(request_options, "settle", lambda model, given: SimpleNamespace(
        unread=("strength",), first={"speaker": "Ana"}, said=None, mode="audio"))
    monkeypatch.setattr(request_options, "refuse_a_missing_input", lambda *a: None)
    args = SimpleNamespace(speaker=["Ana", "Bob"], strength=0.5, mode=None, input=None)
    run.settle_request(args, SimpleNamespace(family="tts", name="m"), required=False)
    assert (args.speaker, args.strength) == ("Ana", None)


@pytest.mark.parametrize("legacy, only_at_start", [(False, True), (True, False), (None, False)])
def test_a_word_start_goes_only_at_the_start_when_the_creator_says_so(monkeypatch, legacy, only_at_start):
    from neurobrix.core.module.tokenizer import json_bpe, sp_tokenizer
    held = SimpleNamespace(register_added_token=lambda entry: None)
    monkeypatch.setattr(json_bpe.PyTokenizer, "from_file", staticmethod(lambda path: held))
    facts = SimpleNamespace(legacy=legacy, added_tokens_decoder=None)
    try:
        sp_tokenizer.HFTokenizer("tokenizer.json", facts)
    except AttributeError:                  # what follows reads facts this container does not hold
        pass
    assert held.prefix_only_at_start is only_at_start


def test_a_default_speaker_answers_only_where_no_voice_is_declared_and_is_a_name():
    from neurobrix.core.flow import audio_utils
    assert audio_utils.validate_declared_voice(None, {"voice": "Bob", "default_speaker": "Ana"}) == "Bob"
    assert audio_utils.validate_declared_voice(None, {"default_speaker": "  "}) is None


def test_a_text_alone_is_refused_by_the_chat_of_a_model_that_answers_about_a_sound(monkeypatch, tmp_path):
    from neurobrix.core.runtime import request_options
    from neurobrix.serving.openai_api import errors, media_params, routes
    package = SimpleNamespace(cache_path=tmp_path, manifest={}, topology={}, defaults={})
    monkeypatch.setattr(media_params, "served_package", lambda door: package)
    monkeypatch.setattr(routes, "_spool", lambda door, name: tmp_path / "spool")
    monkeypatch.setattr(request_options, "model_of", lambda *a: SimpleNamespace(name="m"))
    monkeypatch.setattr(request_options, "settle", lambda model, params, **kw: SimpleNamespace(
        unread=(), first={}, said=None, mode="text"))

    def refuse(model, params, mode):
        raise request_options.MissingInput("--audio", "m answers about a sound only")
    monkeypatch.setattr(request_options, "refuse_a_missing_input", refuse)
    served = SimpleNamespace(supported=("chat",), strict=False, refusal=lambda mode: None, required=[], family="audio_llm",
                             mode_arg=lambda mode: {})
    with pytest.raises(errors.ApiError) as refused:
        routes._prepare_non_agent_chat(None, served, "m", {"messages": [{"role": "user", "content": "why?"}]}, {}, None, None)
    assert (refused.value.status, refused.value.param) == (400, "audio")


def test_a_model_that_hears_and_never_writes_is_no_transcriber(monkeypatch):
    from neurobrix.serving.openai_api import errors, routes
    speaks = SimpleNamespace(required=["--audio"], ext={"speech": ".wav"}, supported=("speech",), family="speech")
    monkeypatch.setattr(routes, "Served", lambda engine: speaks)
    monkeypatch.setattr(routes, "_model", lambda door, form: "m")
    door = SimpleNamespace(daemon=SimpleNamespace(_engine=None))
    with pytest.raises(errors.ApiError) as refused:
        routes.audio_transcriptions(door, None, {"model": "m", "file": ("a.wav", b"RIFF")})
    assert refused.value.status == 409


def test_a_side_of_one_pixel_is_a_size():
    from neurobrix.core.runtime import picture_first
    assert picture_first._size([1, 1], "sizes") == (1, 1)
    with pytest.raises(Exception, match="not a \\[height, width\\]"):
        picture_first._size([0, 1], "sizes")


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_render_is_named_by_the_image_it_was_given(monkeypatch, branch):
    from neurobrix.core.runtime import render_checkpoint
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as handler
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as handler
    monkeypatch.setattr(render_checkpoint.RenderCheckpoint, "from_env",
                        classmethod(lambda cls, *, model, num_steps, extra: extra))
    held = {"global.image": np.ones((1, 3, 2, 2), np.float32)}
    flow = SimpleNamespace(_progress_label=lambda: "m", ctx=SimpleNamespace(
        variable_resolver=SimpleNamespace(get=lambda name, default=None: held.get(name, default))))
    named = handler._open_checkpoint(flow, 4)
    assert named["engine"] == {"pytorch": "compiled", "triton": "triton"}[branch] and len(named["global.image"]) == 64


def test_a_plan_is_asked_with_every_word_that_changes_the_passes_or_the_size():
    from neurobrix.serving.request_plan import request_of
    said = {name: object() for name in ("num_images", "pag_scale", "guidance_mode", "negative_prompt", "tile", "tile_pad",
                                        "tile_overlap", "patches_size", "padding", "pre_pad", "mode", "input_video")}
    asked = request_of(said)
    assert {name: getattr(asked, name) for name in said} == said and request_of({}).negative_prompt is None


@pytest.mark.parametrize("mode", ["inpaint", "reference"])
@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_image_kept_in_part_starts_as_its_own_mode_says(monkeypatch, branch, mode):
    from neurobrix.core.flow import latent_conditioning
    from neurobrix.core.runtime.resolution import latent_statistics
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as handler
    else:
        pytest.importorskip("nbxtensor")
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as handler
    noise, picture = SimpleNamespace(dim=lambda: 4), SimpleNamespace(dim=lambda: 4, of="the picture")
    driver = SimpleNamespace(timesteps=[3, 2, 1])
    monkeypatch.setattr(latent_conditioning, "has_vace_control", lambda *a: False)
    monkeypatch.setattr(latent_conditioning, "latent_start", lambda *a: ("vae_encoder", picture, 1, 0.6))
    monkeypatch.setattr(latent_statistics, "latent_scale", lambda root, name: (root, name))
    flow = SimpleNamespace(_pixart_mode=mode, _condition_pixart_masked_latents=lambda *a: a, ctx=SimpleNamespace(
        pkg=SimpleNamespace(cache_path="root", topology={}, manifest={}),
        variable_resolver=SimpleNamespace(get=lambda name, default=None: default)))
    started = handler._maybe_condition_vae_latents(flow, noise, "global.latents", driver, 3)
    assert started == (picture, noise, driver, 0.6, ("root", "vae_encoder"), "global.latents")
