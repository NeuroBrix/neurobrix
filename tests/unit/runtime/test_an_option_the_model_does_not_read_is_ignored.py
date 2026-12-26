"""An option the model, or the mode it runs in, does not read is ignored with one line that names the option and the
model, at every door (the command line, the served engine, the HTTP routes); an input the model cannot run without is
an error that names the option to pass. One reader answers all of them: `core/runtime/request_options`."""
from __future__ import annotations

import base64
import json
import logging
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import capabilities
from neurobrix.core.runtime.request_options import MissingInput, RefusedInput, installed_model, refuse_a_missing_input, settle
from tests.unit.tokenizer_facts import config

THINKS = "{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}"
PLAIN = "{% for m in messages %}{{ m.content }}{% endfor %}"
WAN = {"style": "wan", "condition_component": "vae_encoder", "channel_dim": 1, "cond_frame_indices": [0],
       "mask_channels": 4}


def _container(root, family, flow, *, defaults=None, components=(), denoiser=None, template=None, processor=None):
    """An unpacked container holding the facts a request's options are read on."""
    manifest = {"model_name": f"some-{family}", "family": family}
    names = [*components, *(["denoiser"] if denoiser is not None else [])]
    topology = {"flow": {**flow, **({"loop": {"components": ["denoiser"]}} if denoiser is not None else {})},
                "components": {name: {} for name in names}}
    files = {"manifest.json": manifest, "topology.json": topology, "runtime/defaults.json": defaults or {},
             "modules/tokenizer/tokenizer_config.json": config(chat_template=template)}
    if denoiser is not None:
        files["components/denoiser/profile.json"] = {"config": denoiser}
    if processor is not None:
        files["modules/processor/preprocessor_config.json"] = processor
    for name, value in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(value), encoding="utf-8")
    return installed_model(root, manifest)


def _diffusion(root, family="image", guidance="cfg", **kw):
    denoiser = {"guidance_mode": guidance, "cfg_formula": "uncond_plus_scale_diff", **kw.pop("denoiser", {})}
    return _container(root, family, {"type": "iterative_process"}, denoiser=denoiser, **kw)


LLM = {"type": "autoregressive_generation"}


@pytest.mark.parametrize("option,value", [
    ("input_image", "a.png"), ("audio", "a.wav"), ("reference_audio", "a.wav"), ("speaker", "tara"), ("steps", 4),
    ("language", "fr"), ("task", "translate"), ("negative_prompt", "blurry"), ("strength", 0.5), ("cfg", 3.0),
    ("reference_image", "a.png"), ("height", 64)])
def test_a_language_model_ignores_what_other_families_read(tmp_path, option, value):
    from neurobrix.core.runtime.request_options import FLAGS
    settled = settle(_container(tmp_path, "llm", LLM), {"prompt": "hi", "temperature": 0.5, option: value})
    assert settled.unread == (option,)
    assert settled.said == f"{FLAGS[option]} is not read by some-llm in mode text: ignored"


def test_one_line_names_every_unread_option_in_the_order_it_was_given(tmp_path):
    settled = settle(_container(tmp_path, "llm", LLM), {"prompt": "hi", "speaker": "tara", "seed": 3, "steps": 4})
    assert settled.said == "--speaker, --steps are not read by some-llm in mode text: ignored"
    assert settle(_container(tmp_path, "llm", LLM), {"prompt": "hi", "steps": None, "speaker": ""}).said is None


@pytest.mark.parametrize("template,read", [(THINKS, True), (PLAIN, False), (None, False)])
def test_thinking_is_read_where_the_chat_template_declares_it(tmp_path, template, read):
    model = _container(tmp_path, "llm", LLM, template=template)
    for value in (True, False):
        assert (settle(model, {"prompt": "hi", "thinking": value}).unread == ()) is read
        assert (settle(model, {"prompt": "hi", "enable_thinking": value}).unread == ()) is read
    assert settle(model, {"prompt": "hi", "thinking": True, "chat_mode": False}).unread == ("thinking",)


def test_a_negative_prompt_is_read_by_two_guided_passes_alone(tmp_path):
    asked = {"prompt": "a cat", "negative_prompt": "blurry"}
    model = _diffusion(tmp_path / "cfg", defaults={"guidance_scale": 5.0})
    assert settle(model, asked).unread == ()
    assert settle(model, {**asked, "cfg": 1.0}).unread == ("negative_prompt",)
    assert settle(model, {**asked, "set": ["global.guidance_scale=1.0"]}).unread == ("negative_prompt",)
    assert settle(model, {**asked, "set": ["global.guidance_scale=1.0", "global.guidance_scale=4"]}).unread == ()
    assert settle(_diffusion(tmp_path / "one", defaults={"guidance_scale": 1.0}), asked).unread == ("negative_prompt",)
    assert settle(model, {**asked, "cfg": 0.5}).unread == ()
    assert settle(model, {**asked, "cfg": 1.0, "set": ["global.guidance_scale=4"]}).unread == ()
    assert settle(_diffusion(tmp_path / "in", guidance="embedded", defaults={"guidance_scale": 5.0}),
                  asked).unread == ("negative_prompt",)


def test_an_image_and_its_strength_are_read_where_an_encoder_takes_them(tmp_path):
    asked = {"prompt": "a cat", "input_image": "a.png", "strength": 0.5}
    with_encoder = _diffusion(tmp_path / "a", components=("vae_encoder",))
    assert settle(with_encoder, asked)[:2] == ("img2img", ())
    assert settle(with_encoder, {"prompt": "a cat", "strength": 0.5})[:2] == ("t2i", ("strength",))
    assert settle(_diffusion(tmp_path / "b"), asked)[:2] == ("t2i", ("input_image", "strength"))


def _video(root, required=True, **block):
    spec = {**WAN, **({} if required is None else {"image_required": required}), **block}
    return _diffusion(root, "video", components=("vae_encoder",), denoiser={"i2v_latent_conditioning": spec})


def test_a_model_that_needs_an_image_names_the_option_that_gives_it(tmp_path):
    model = _video(tmp_path)
    with pytest.raises(MissingInput, match="pass --input-image <file>") as missing:
        refuse_a_missing_input(model, {"prompt": "waves"}, None)
    assert missing.value.flag == "--input-image" and "some-video" in str(missing.value)
    for given in ({"input_image": "a.png"}, {"image_path": "a.png"}, {"video": "a.mp4"}, {"video_path": "a.mp4"}):
        refuse_a_missing_input(model, given, None)


def test_the_need_for_an_image_is_the_containers_word(tmp_path):
    refuse_a_missing_input(_video(tmp_path / "a", required=False), {"prompt": "waves"}, None)
    refuse_a_missing_input(_diffusion(tmp_path / "b", "video"), {"prompt": "waves"}, None)
    with pytest.raises(ContractRefusal, match="image_required"):
        refuse_a_missing_input(_video(tmp_path / "c", required=None), {"prompt": "waves"}, None)


TOLD = {"style": "opensora_mask_video", "cond_frame_indices": [0, -1], "mask_channels": 1, "restore_latents": True}


def test_a_model_told_its_last_image_reads_it_and_starts_from_no_video(tmp_path):
    asked = {"prompt": "waves", "last_image": "b.png"}
    told = _video(tmp_path / "a", required=False, **TOLD)
    assert settle(told, asked)[:2] == ("i2v", ())
    assert settle(told, {"prompt": "waves", "last_image_path": "b.png"})[:2] == ("i2v", ())
    assert settle(told, {"prompt": "waves", "video": "a.mp4"}).unread == ("video",)
    first_alone = _video(tmp_path / "b", required=False)
    assert settle(first_alone, asked).unread == ("last_image",)
    assert settle(first_alone, {"prompt": "waves", "video": "a.mp4"}).unread == ()


def test_the_pull_of_an_image_is_read_with_an_image_by_a_model_guided_by_it(tmp_path):
    guided = _diffusion(tmp_path / "a", "video", components=("vae_encoder",), denoiser={
        "i2v_latent_conditioning": {**WAN, **TOLD, "image_required": False},
        "image_guidance_schedule": "opensora_oscillation_10_ramp"})
    for given in ({"input_image": "a.png"}, {"last_image": "a.png"}):
        assert settle(guided, {"prompt": "waves", "image_cfg": 2.0, **given}).unread == ()
    assert settle(guided, {"prompt": "waves", "image_cfg": 2.0}).unread == ("image_cfg",)
    plain = _video(tmp_path / "b", required=False, **TOLD)
    assert settle(plain, {"prompt": "waves", "image_cfg": 2.0, "input_image": "a.png"}).unread == ("image_cfg",)


def test_a_control_model_takes_an_image_and_does_without(tmp_path):
    vace = {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1}
    model = _diffusion(tmp_path, "video", components=("vae_encoder",),
                       denoiser={"vace_control_conditioning": vace, "vace_layers": [0, 2]})
    refuse_a_missing_input(model, {"prompt": "waves"}, None)
    assert settle(model, {"prompt": "waves", "input_image": "a.png"})[:2] == ("i2v", ())
    assert settle(model, {"prompt": "waves", "video": "a.mp4", "strength": 0.6})[:2] == ("v2v", ("strength",))


@pytest.mark.parametrize("family,mode", [("image", "img2img"), ("video", "v2v")])
def test_a_strength_no_one_states_is_asked_for(tmp_path, family, mode):
    stated = _diffusion(tmp_path / "a", family, components=("vae_encoder",), defaults={"strength": 0.6})
    silent = _diffusion(tmp_path / "b", family, components=("vae_encoder",), defaults={"strength": None})
    refuse_a_missing_input(stated, {}, mode)
    refuse_a_missing_input(silent, {"strength": 0.5}, mode)
    refuse_a_missing_input(silent, {}, "t2v")
    with pytest.raises(MissingInput, match="pass --strength") as missing:
        refuse_a_missing_input(silent, {}, mode)
    assert missing.value.flag == "--strength"
    with pytest.raises(ContractRefusal, match="strength"):
        refuse_a_missing_input(_diffusion(tmp_path / "c", family, components=("vae_encoder",)), {}, mode)


def test_a_text_to_video_model_ignores_an_image(tmp_path):
    assert settle(_diffusion(tmp_path, "video"), {"prompt": "waves", "input_image": "a.png"})[:2] == \
        ("t2v", ("input_image",))


@pytest.mark.parametrize("required,modes", [(True, ["i2v"]), (False, ["t2v", "i2v"])])
def test_the_capabilities_announce_the_modes_the_image_allows(tmp_path, required, modes):
    model = _video(tmp_path, required=required)
    said = capabilities.describe_container_capabilities(tmp_path)
    assert said["modes"]["supported"] == modes
    assert said["modes"]["default"] == modes[0]
    assert ("image" in said["inputs"]["required"]) is required
    assert model.name == "some-video"


def test_the_capabilities_of_a_text_to_video_model_announce_no_image(tmp_path):
    _diffusion(tmp_path, "video", components=("vae_encoder",))
    assert "i2v" not in capabilities.describe_container_capabilities(tmp_path)["modes"]["supported"]


def test_a_voice_is_read_by_a_model_that_has_some(tmp_path):
    asked = {"prompt": "hi", "speaker": "tara", "reference_audio": "a.wav"}
    named = _container(tmp_path / "a", "tts", {"type": "tts_llm"}, defaults={"voices": ["tara"]})
    assert settle(named, asked).unread == ("reference_audio",)
    cloned = _container(tmp_path / "b", "tts", {"type": "dual_ar", "dual_ar": {"reference": {"component": "codec.encoder"}}}, components=("codec.encoder",))
    assert settle(cloned, asked).unread == ("speaker",)


def test_a_transcriber_reads_the_languages_and_tasks_it_declares(tmp_path):
    asked = {"audio": "a.wav", "language": "fr", "task": "translate"}
    told = {"language_tokens": {"fr": 5}, "task_tokens": {"translate": 6, "transcribe": 7}}
    assert settle(_container(tmp_path / "a", "stt", {"type": "encoder_decoder"}, defaults=told), asked).unread == ()
    assert settle(_container(tmp_path / "b", "stt", {"type": "rnnt"}, defaults=told), asked).unread == ("language", "task")
    said = {**asked, "prompt": "names it will hear"}
    assert settle(_container(tmp_path / "d", "stt", {"type": "encoder_decoder"}, defaults=told), said).unread == ()
    assert settle(_container(tmp_path / "e", "stt", {"type": "rnnt"}, defaults=told), said).unread == \
        ("language", "task", "prompt")
    only_english = _container(tmp_path / "c", "stt", {"type": "encoder_decoder"})
    assert settle(only_english, asked).unread == ("language", "task")


def test_the_draws_an_option_sets_are_the_flows(tmp_path):
    asked = {"prompt": "hi", "temperature": 0.5, "top_k": 4, "top_p": 0.9, "repetition_penalty": 1.1}
    assert settle(_container(tmp_path / "a", "tts", {"type": "tts_llm"}), asked).unread == ("top_k",)
    assert settle(_container(tmp_path / "b", "tts", {"type": "audio"}), asked).unread == \
        ("temperature", "top_k", "top_p", "repetition_penalty")


def test_a_model_of_several_media_reads_an_option_in_its_own_mode(tmp_path):
    flow = {"type": "vlm", "vlm": {"vision_component": "vision", "audio_component": None}, "image_gen": {"steps": 1}}
    model = _container(tmp_path, "multimodal", flow, defaults={"voices": ["tara"]}, processor={"video": None})
    assert settle(model, {"prompt": "a cat", "mode": "image", "height": 64, "steps": 4}).unread == ()
    assert settle(model, {"prompt": "a cat", "mode": "text", "height": 64, "steps": 4}).unread == ("height", "steps")
    assert settle(model, {"prompt": "a cat", "mode": "image", "input_image": "a.png"}).unread == ("input_image",)
    assert settle(model, {"prompt": "a cat", "mode": "text", "input_image": "a.png"}).unread == ()
    assert settle(model, {"prompt": "a", "mode": "text", "audio": "a.wav", "input_video": "a.mp4"}).unread == \
        ("audio", "input_video")
    assert settle(model, {"prompt": "hi", "mode": "audio", "speaker": "tara"}).unread == ()
    assert settle(model, {"prompt": "hi", "mode": "text", "speaker": "tara"}).unread == ("speaker",)
    with pytest.raises(RuntimeError, match="--mode is required"):
        settle(model, {"prompt": "a cat"})
    assert settle(model, {"prompt": "a cat"}, mode_required=False).mode is None
    assert settle(model, {"prompt": "hi", "mode": "text", "steps": 4, "strength": 0.5}).unread == ("steps", "strength")


def test_what_goes_with_another_input_is_read_with_it_alone(tmp_path):
    sees = _container(tmp_path / "b", "vlm", {"type": "vlm", "vlm": {"vision_component": "vision"}}, processor={"video": {"frame_sampling": "fps_linspace"}})
    assert settle(sees, {"prompt": "hi", "fps": 2.0}).unread == ("fps",)
    assert settle(sees, {"prompt": "hi", "input_video": "a.mp4", "fps": 2.0}).unread == ()
    counts = _container(tmp_path / "d", "vlm", {"type": "vlm", "vlm": {"vision_component": "vision"}}, processor={"video": {"frame_sampling": "uniform_count"}})
    assert settle(counts, {"prompt": "hi", "input_video": "a.mp4", "fps": 2.0}).unread == ("fps",)
    grows = _container(tmp_path / "c", "upscaler", {"type": "forward_pass"})
    assert settle(grows, {"input_image": "a.png"}).unread == ()


# -- the doors -------------------------------------------------------------------------------------------------------

def _args(**given):
    return SimpleNamespace(**{"model": "m", "prompt": None, "input": None, "input_image": None, "video": None,
                              "audio": None, "turns": None, "mode": None, **given})


def test_the_command_line_drops_the_option_and_says_it_once(tmp_path, caplog):
    from neurobrix.cli.commands.run import settle_request
    args = _args(prompt="hi", steps=4)
    model = _container(tmp_path, "llm", LLM)
    with caplog.at_level(logging.INFO):
        assert settle_request(args, model) == "text"
        assert settle_request(args, model) == "text"
    assert args.steps is None
    assert [r.getMessage() for r in caplog.records].count("--steps is not read by some-llm in mode text: ignored") == 1


def test_the_command_line_settles_before_any_work(tmp_path, monkeypatch):
    from neurobrix.cli.commands import run
    from neurobrix.nbx import cache
    _video(tmp_path)
    monkeypatch.setattr(run, "find_model", lambda name: tmp_path)
    monkeypatch.setattr(cache, "ensure_extracted", lambda path: path)
    with pytest.raises(MissingInput, match="--input-image"):
        run._settle_before_any_work(_args(prompt="waves"))
    run._settle_before_any_work(_args(prompt="waves", explain_plan=True))
    run._settle_before_any_work(_args(prompt="waves", input_image="a.png"))


def _engine(root, model):
    from neurobrix.serving.engine import InferenceEngine
    engine = object.__new__(InferenceEngine)
    engine._family, engine._device = model.family, "cpu"
    engine._pkg = SimpleNamespace(cache_path=root, manifest={"model_name": model.name, "family": model.family},
                                  topology=model.topology, defaults=model.defaults)
    engine._container = SimpleNamespace(_cache_path=root, cache_path=root)
    return engine


def test_the_served_engine_drops_the_option_and_says_it(tmp_path, caplog):
    from neurobrix.serving.engine import _ReadKeys
    engine = _engine(tmp_path, _container(tmp_path, "llm", LLM, template=PLAIN))
    with caplog.at_level(logging.INFO):
        inputs, _ = engine._request_inputs("hi", _ReadKeys({"steps": 4, "enable_thinking": True, "temperature": 0.5}))
    assert inputs == {"global.mode": "text", "global.prompt": "hi", "global.temperature": 0.5}
    assert "--steps, --thinking/--no-thinking are not read by some-llm in mode text: ignored" in caplog.text


def test_the_served_engine_refuses_the_absent_image_and_an_impossible_strength(tmp_path):
    from neurobrix.serving.engine import _ReadKeys
    engine = _engine(tmp_path / "a", _video(tmp_path / "a"))
    with pytest.raises(MissingInput, match="--input-image"):
        engine._request_inputs("waves", _ReadKeys({}))
    engine = _engine(tmp_path / "b", _diffusion(tmp_path / "b", components=("vae_encoder",)))
    assert "global.strength" not in engine._request_inputs("a cat", _ReadKeys({"strength": 0.5}))[0]


def _http(monkeypatch, root, model):
    """The routes over a loaded model whose run is replaced by a note of what it was asked."""
    from neurobrix.serving.openai_api import routes
    package = _engine(root, model)._pkg
    engine = SimpleNamespace(family=model.family, package=package)
    seen = []

    def _binary(door, handler, endpoint, mode, params, ext):
        seen.append((mode, params))
        return b"bytes"
    monkeypatch.setattr(routes, "_binary", _binary)
    monkeypatch.setattr(routes, "_spool", lambda door, name: root)
    monkeypatch.setattr(routes.shutil, "rmtree", lambda *a, **k: None)
    return SimpleNamespace(daemon=SimpleNamespace(served_name=lambda: "m", _engine=engine)), seen


PNG = "data:image/png;base64," + base64.b64encode(b"png").decode()


def test_the_image_route_ignores_what_the_model_does_not_read(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    door, seen = _http(monkeypatch, tmp_path, _diffusion(tmp_path, guidance="embedded"))
    routes.images_generations(door, None, {"model": "m", "prompt": "a cat", "negative_prompt": "blurry", "strength": 9,
                                           "input_image": PNG, "guidance_scale": 3.0})
    assert seen == [("t2i", {"prompt": "a cat", "cfg": 3.0})]
    with pytest.raises(errors.ApiError, match="must be a string"):
        routes.images_generations(door, None, {"model": "m", "prompt": "a cat", "negative_prompt": 3})


def test_the_image_route_edits_and_bounds_its_strength(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    door, seen = _http(monkeypatch, tmp_path, _diffusion(tmp_path, components=("vae_encoder",)))
    body = {"model": "m", "prompt": "a cat", "input_image": PNG, "strength": 0.5}
    routes.images_generations(door, None, body)
    assert seen == [("img2img", {"prompt": "a cat", "strength": 0.5, "image_path": str(tmp_path / "input_image.png")})]
    for bad in (0, 1.5, "much", True):
        with pytest.raises(errors.ApiError) as refused:
            routes.images_generations(door, None, {**body, "strength": bad})
        assert (refused.value.status, refused.value.param) == (400, "strength")


def test_the_video_route_asks_for_the_image_the_model_needs(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    door, seen = _http(monkeypatch, tmp_path, _video(tmp_path))
    with pytest.raises(errors.ApiError, match="--input-image") as refused:
        routes.videos_generations(door, None, {"model": "m", "prompt": "waves"})
    assert (refused.value.status, refused.value.param) == (400, "input_image")
    routes.videos_generations(door, None, {"model": "m", "prompt": "waves", "input_image": PNG})
    assert seen[0][0] == "i2v" and seen[0][1]["image_path"].endswith("input_image.png")


def test_the_video_route_takes_the_last_image_and_the_pull_of_the_images(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import routes
    model = _diffusion(tmp_path, "video", components=("vae_encoder",), denoiser={
        "i2v_latent_conditioning": {**WAN, **TOLD, "image_required": False},
        "image_guidance_schedule": "opensora_oscillation_10_ramp"})
    door, seen = _http(monkeypatch, tmp_path, model)
    body = {"model": "m", "prompt": "waves", "last_image": PNG, "image_guidance_scale": 2}
    last = {"prompt": "waves", "mode": "i2v", "image_cfg": 2.0, "last_image_path": str(tmp_path / "last_image.png")}
    routes.videos_generations(door, None, body)
    routes.videos_generations(door, None, {**body, "input_image": PNG})
    routes.videos_generations(door, None, {"model": "m", "prompt": "waves", "image_guidance_scale": 2})
    assert seen == [("i2v", last), ("i2v", {**last, "image_path": str(tmp_path / "input_image.png")}),
                    ("t2v", {"prompt": "waves", "mode": "t2v"})]


def test_two_videos_asked_in_one_second_keep_their_own_images(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import routes
    door, _ = _http(monkeypatch, tmp_path, _video(tmp_path))
    now, folders = iter((100.25, 101.0, 100.5, 101.0)), []          # the folder, then the answer
    monkeypatch.setattr(routes, "time", SimpleNamespace(time=lambda: next(now)))
    monkeypatch.setattr(routes, "_spool", lambda door, name: folders.append(name) or tmp_path)
    for _ in range(2):
        routes.videos_generations(door, None, {"model": "m", "prompt": "waves", "input_image": PNG})
    assert folders == ["100250000", "100500000"]


def test_the_served_engine_prepares_the_last_image_alone(monkeypatch, tmp_path):
    from neurobrix.core.module.vision import input_processor
    from neurobrix.serving.engine import _ReadKeys
    model = _diffusion(tmp_path, "video", components=("vae_encoder",), denoiser={
        "i2v_latent_conditioning": {**WAN, **TOLD, "image_required": False},
        "image_guidance_schedule": "opensora_oscillation_10_ramp"})
    asked = []
    monkeypatch.setattr(input_processor, "prepare_image_inputs",
                        lambda topology, name, image, cache, **kw: asked.append((image, kw["last_image_path"])) or {})
    engine = _engine(tmp_path, model)
    inputs, _ = engine._request_inputs("waves", _ReadKeys({"last_image_path": "b.png", "image_cfg": 2.0}))
    engine._request_inputs("waves", _ReadKeys({"image_path": "a.png", "last_image_path": "b.png"}))
    engine._request_inputs("waves", _ReadKeys({"image_path": "a.png"}))
    engine._request_inputs("waves", _ReadKeys({}))
    assert asked == [(None, "b.png"), ("a.png", "b.png"), ("a.png", None)]
    assert inputs["global.image_guidance_scale"] == 2.0


def test_the_video_route_ignores_media_a_text_model_does_not_read(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import routes
    door, seen = _http(monkeypatch, tmp_path, _diffusion(tmp_path, "video"))
    routes.videos_generations(door, None, {"model": "m", "prompt": "waves", "input_image": PNG, "input_video": PNG})
    assert seen == [("t2v", {"prompt": "waves", "mode": "t2v"})]


def test_the_video_route_reads_a_video_where_the_model_makes_one_from_it(monkeypatch, tmp_path):
    """An encoder that serves its images is no way in for a video (`capabilities`): the video is left, never tried."""
    from neurobrix.serving.openai_api import errors, media_params, routes
    door, seen = _http(monkeypatch, tmp_path, _diffusion(tmp_path, "video", components=("vae_encoder",)))
    body = {"model": "m", "prompt": "waves", "input_video": PNG.replace("image/png", "video/mp4")}
    monkeypatch.setattr(media_params, "served_capabilities", lambda door: {"modes": {"supported": ["t2v", "i2v"]}})
    routes.videos_generations(door, None, body)
    assert seen == [("t2v", {"prompt": "waves", "mode": "t2v"})]
    monkeypatch.setattr(media_params, "served_capabilities", lambda door: {"modes": {"supported": ["t2v", "v2v"]}})
    routes.videos_generations(door, None, {**body, "strength": 0.5})
    assert seen[1][0] == "v2v" and seen[1][1]["video_path"].endswith(".mp4") and seen[1][1]["strength"] == 0.5
    with pytest.raises(errors.ApiError, match="`strength`") as refused:
        routes.videos_generations(door, None, {**body, "strength": 9})
    assert refused.value.status == 400 and len(seen) == 2


def test_the_video_route_reads_a_video_under_either_name_and_one_of_them(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, media_params, routes
    door, seen = _http(monkeypatch, tmp_path, _diffusion(tmp_path, "video", components=("vae_encoder",)))
    clip = PNG.replace("image/png", "video/mp4")
    body = {"model": "m", "prompt": "waves", "video": clip, "strength": 0.5}
    monkeypatch.setattr(media_params, "served_capabilities", lambda door: {"modes": {"supported": ["t2v", "i2v"]}})
    routes.videos_generations(door, None, body)
    assert seen == [("t2v", {"prompt": "waves", "mode": "t2v"})]
    monkeypatch.setattr(media_params, "served_capabilities", lambda door: {"modes": {"supported": ["t2v", "v2v"]}})
    routes.videos_generations(door, None, body)
    assert seen[1][0] == "v2v" and seen[1][1]["video_path"].endswith(".mp4")
    with pytest.raises(errors.ApiError, match="not both") as refused:
        routes.videos_generations(door, None, {**body, "input_video": clip})
    assert (refused.value.status, refused.value.param) == (400, "video") and len(seen) == 2


def test_the_served_engine_prepares_a_video_alone_and_hands_its_mask_on(monkeypatch, tmp_path):
    from neurobrix.core.module.vision import input_processor, vace_inputs
    from neurobrix.core.runtime import request_options
    from neurobrix.serving.engine import _ReadKeys
    engine, asked = _engine(tmp_path, _video(tmp_path)), []
    monkeypatch.setitem(request_options.CONTAINER, "mask_image", lambda model, given: True)
    monkeypatch.setattr(input_processor, "prepare_image_inputs",
                        lambda topology, name, image, cache, **kw: asked.append((image, kw["video_path"])) or {})
    monkeypatch.setattr(vace_inputs, "prepare_vace_inputs", lambda *a, video_path, mask_path, **kw: asked.append((video_path, mask_path)))
    request = {"video_path": "a.mp4", "mask_path": "m.png", "strength": 0.5}
    inputs, _ = engine._request_inputs("waves", _ReadKeys(request))
    assert asked == [(None, "a.mp4"), ("a.mp4", "m.png")]
    assert inputs["global.mask_path"] == "m.png"            # nothing edited under it: the denoiser's own mask
    monkeypatch.setattr(vace_inputs, "prepare_vace_inputs", lambda *a, **kw: "video+mask")
    inputs, _ = engine._request_inputs("waves", _ReadKeys(request))
    assert "global.mask_path" not in inputs                 # the edited clip has read it


def test_a_family_s_required_inputs_decide_what_a_prompt_alone_reaches():
    from neurobrix.serving.openai_api.routes import Served
    assert Served(SimpleNamespace(family="audio")).required == []
    listens = Served(SimpleNamespace(family="stt"))
    assert listens.mode_with(".txt", prompt_only=True) is None and listens.mode_with(".txt", prompt_only=False) == listens.default_mode


def test_a_value_given_several_times_to_a_model_of_one_voice_is_its_first(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import routes
    speech = {"components": {"speaker_encoder": "ve", "speech_tokenizer": "tok"}, "speakers": ["Ana"]}
    model = _container(tmp_path, "tts", {"type": "tts_llm", "speech": speech}, components=("ve", "tok"))
    door, _ = _http(monkeypatch, tmp_path, model)
    params = {"prompt": "a", "speaker": ["Ana", "Bob"], "language": "fr"}
    routes._what_the_model_reads(door, params)
    assert params == {"prompt": "a", "speaker": "Ana"}


def test_a_transcription_is_refused_by_a_model_that_hears_nothing_and_takes_a_file_without_a_name(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    form = {"model": "m", "file": ("", b"RIFF")}
    for family in ("tts", "llm"):
        door, _ = _http(monkeypatch, tmp_path / family, _container(tmp_path / family, family, LLM))
        with pytest.raises(errors.ApiError) as refused:
            routes.audio_transcriptions(door, None, form)
        assert refused.value.status == 409
    door, _ = _http(monkeypatch, tmp_path / "hears", _hearing(tmp_path / "hears"))
    monkeypatch.setattr(routes, "_run", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):                                       # read, and handed to the engine
        routes.audio_transcriptions(door, None, form)
    with pytest.raises(errors.ApiError) as refused:
        routes.audio_transcriptions(door, None, {"model": "m"})
    assert refused.value.status == 400


def test_the_speech_route_ignores_a_sound_to_imitate_no_component_reads(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    body = {"model": "m", "input": "hi", "reference_audio": "data:audio/wav;base64,AAAA"}
    door, seen = _http(monkeypatch, tmp_path / "a", _container(tmp_path / "a", "tts", {"type": "tts_llm"}))
    routes.audio_speech(door, None, body)
    assert seen == [("audio", {"prompt": "hi"})]
    held = _container(tmp_path / "b", "tts", {"type": "tts_llm"}, components=("voice_encoder",))
    door, seen = _http(monkeypatch, tmp_path / "b", held)              # a component no flow names as its encoder of voices
    routes.audio_speech(door, None, body)
    assert seen == [("audio", {"prompt": "hi"})]


def test_the_speech_route_takes_a_voice_with_its_words(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    flow = {"type": "dual_ar", "dual_ar": {"reference": {"component": "codec.encoder"}}}
    door, seen = _http(monkeypatch, tmp_path, _container(tmp_path, "tts", flow, components=("codec.encoder",)))
    body = {"model": "m", "input": "hi", "reference_audio": "data:audio/wav;base64,AAAA"}
    with pytest.raises(errors.ApiError, match="`reference_text` is required") as missing:
        routes.audio_speech(door, None, body)
    assert missing.value.param == "reference_text" and not seen
    with pytest.raises(errors.ApiError, match="`reference_audio` is required"):
        routes.audio_speech(door, None, {"model": "m", "input": "hi", "reference_text": "my words"})
    routes.audio_speech(door, None, {**body, "reference_text": "my words"})
    ((mode, params),) = seen
    assert mode == "audio" and params["reference_text"] == "my words" and params["reference_audio"].endswith(".wav")


#: a model that answers aloud in its own voices, and says a given text in the voice of a recording
ANSWERS_ALOUD = {"type": "vlm", "vlm": {"vision_component": "vision", "audio_component": "audio"}, "speech": {
    "condition_type": "prompt_embeds_plus_hidden", "speaker_constants": "voices", "vocoder": {"n_timesteps": 10},
    "components": {"speaker_encoder": "spk", "speech_tokenizer": "tok"}}}
GIVEN = {"prompt": "hi", "mode": "audio", "reference_audio": "a.wav", "reference_text": "my words"}
SAYS = "the voice of a recording says the prompt as it is written: some-multimodal does not answer it"


def _aloud(root):
    return _container(root, "multimodal", ANSWERS_ALOUD, components=("vision", "audio", "spk", "tok"), template=PLAIN,
                      defaults={"prompt_template": None}, processor={"video": {}})


def test_the_voice_of_a_recording_reads_a_text_and_nothing_of_an_answer(tmp_path):
    model = _aloud(tmp_path)
    settled = settle(model, {**GIVEN, "steps": 4})
    assert settled.mode == "audio" and settled.unread == () and settled.said == SAYS
    media = {"system": "be brief", "audio": "b.wav", "input_image": "a.png", "input_video": "a.mp4", "temperature": 0.5}
    settled = settle(model, {**GIVEN, **media, "speaker": "ami"})
    assert settled.unread == (*media, "speaker")
    assert settled.said == (f"{SAYS}; --system, --audio, --input-image, --input-video, --temperature, --speaker are not read by "
                            f"some-multimodal in mode audio: ignored")


def test_an_option_two_rules_leave_unread_is_named_once(tmp_path):
    settled = settle(_aloud(tmp_path), {**GIVEN, "height": 512})
    assert settled.unread == ("height",) and settled.said.count("--height") == 1


def test_an_answer_in_a_voice_of_the_container_reads_what_a_question_holds(tmp_path):
    model = _aloud(tmp_path)
    asked = {"prompt": "hi", "mode": "audio", "system": "be brief", "audio": "b.wav", "speaker": "ami", "temperature": 0.5}
    assert settle(model, asked)[1:] == ((), None, {})
    assert settle(model, {**asked, "reference_text": "my words"}).unread == ("reference_text",)
    refuse_a_missing_input(model, asked, "audio")
    text = settle(model, {**GIVEN, "mode": "text"})
    assert text.unread == ("reference_audio", "reference_text") and SAYS not in text.said


def test_a_recording_without_its_words_is_refused_at_every_door(tmp_path, monkeypatch):
    from neurobrix.serving.engine import _ReadKeys
    model = _aloud(tmp_path)
    alone = {name: value for name, value in GIVEN.items() if name != "reference_text"}
    with pytest.raises(MissingInput, match="pass --reference-text") as missing:
        refuse_a_missing_input(model, alone, "audio")
    assert "some-multimodal copies a voice" in str(missing.value)
    with pytest.raises(MissingInput, match="pass --reference-text"):
        _engine(tmp_path, model)._request_inputs("hi", _ReadKeys({k: v for k, v in alone.items() if k != "prompt"}))
    refuse_a_missing_input(model, GIVEN, "audio")
    refuse_a_missing_input(model, alone, "text")


def test_the_served_engine_hands_the_voice_the_text_alone_and_says_it(tmp_path, caplog):
    from neurobrix.serving.engine import _ReadKeys
    engine = _engine(tmp_path, _aloud(tmp_path))
    with caplog.at_level(logging.INFO):
        inputs, _ = engine._request_inputs("hi", _ReadKeys({**{k: v for k, v in GIVEN.items() if k != "prompt"}, "system": "be brief"}))
    assert inputs == {"global.mode": "audio", "global.prompt": "hi", "global.reference_audio": "a.wav", "global.reference_text": "my words"}
    assert f"{SAYS}; --system is not read" in caplog.text


FRONT_END = {"brick": "misaki", "versions": {"misaki": "0.9.4", "espeak_ng": "1.52.0"}, "languages": ["a", "f"],
             "split_pattern": "\\n+", "max_phonemes": 510, "cut_marks": ["."], "cut_closers": [")"], "chunk_chars": 400,
             "tagger": "text_tagger"}


def test_the_speech_route_reads_a_language_the_model_speaks(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    body = {"model": "m", "input": "salut", "language": "fr-fr"}
    speaks = _container(tmp_path / "a", "tts", {"type": "audio", "text_front_end": FRONT_END}, defaults={"phoneme_lang": "a"})
    door, seen = _http(monkeypatch, tmp_path / "a", speaks)
    routes.audio_speech(door, None, body)
    assert seen == [("audio", {"prompt": "salut", "language": "fr-fr"})]
    with pytest.raises(errors.ApiError, match=r"fr-fr \(f\)") as refused:
        routes.audio_speech(door, None, {**body, "language": "it"})
    assert (refused.value.status, refused.value.param, len(seen)) == (400, "language", 1)
    door, seen = _http(monkeypatch, tmp_path / "b", _container(tmp_path / "b", "tts", {"type": "tts_llm"}))
    routes.audio_speech(door, None, body)                            # a model of one language: ignored
    assert seen == [("audio", {"prompt": "salut"})]


def test_a_translation_is_refused_by_a_model_that_only_transcribes(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    door, _ = _http(monkeypatch, tmp_path, _container(tmp_path, "stt", {"type": "rnnt"}))
    with pytest.raises(errors.ApiError, match="translate"):
        routes.audio_transcriptions(door, None, {"model": "m", "file": ("a.wav", b"")}, default_task="translate", endpoint="/v1/audio/translations")
    with pytest.raises(errors.ApiError, match="`file`"):            # the language and the task are ignored
        routes.audio_transcriptions(door, None, {"model": "m", "language": "fr", "task": "translate"})


def test_a_task_a_transcriber_does_not_do_is_refused_by_name(tmp_path):
    whisper = _container(tmp_path / "a", "stt", {"type": "encoder_decoder"}, defaults={"task_tokens": {"translate": 5}})
    for task in ("translate", "transcribe", None):
        refuse_a_missing_input(whisper, {"audio": "a.wav", "task": task}, None)
    with pytest.raises(RefusedInput, match="no task 'summarize': it does transcribe, translate") as refused:
        refuse_a_missing_input(whisper, {"audio": "a.wav", "task": "summarize"}, None)
    assert refused.value.flag == "--task"


def test_the_language_a_transcriber_does_not_declare_is_refused(monkeypatch, tmp_path):
    from neurobrix.serving.openai_api import errors, routes
    model = _container(tmp_path, "stt", {"type": "encoder_decoder"}, defaults={"language_tokens": {"fr": 5}})
    door, _ = _http(monkeypatch, tmp_path, model)
    with pytest.raises(errors.ApiError) as refused:
        routes.audio_transcriptions(door, None, {"model": "m", "language": "xx", "file": ("a.wav", b"")})
    assert (refused.value.status, refused.value.param) == (400, "language")


HEARS = {"type": "audio_llm"}
WRITES_A_SYSTEM = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"


def _hearing(root, language="<{language}>", template=WRITES_A_SYSTEM):
    return _container(root, "audio_llm", HEARS, defaults={"stt_language_text": language}, template=template)


def test_a_language_is_told_to_a_transcription_alone(tmp_path):
    model = _hearing(tmp_path / "a")
    sound = {"audio": "a.wav", "language": "fr"}
    assert settle(model, sound).unread == settle(model, {"audio_path": "a.wav", "language": "fr"}).unread == ()
    for said in ({"prompt": "why?"}, {"system": "so"}):
        assert settle(model, {**sound, **said}).unread == ("language",)
    assert settle(model, {"prompt": "why?", "language": "fr"}).unread == ("language",)
    assert settle(_hearing(tmp_path / "b", language=None), sound).unread == ("language",)


def test_a_model_that_hears_reads_a_system_text_its_template_writes(tmp_path):
    asked = {"prompt": "why?", "system": "so"}
    assert settle(_hearing(tmp_path / "a"), asked).unread == ()
    users_alone = "{% for m in messages if m.role == 'user' %}{{ m.content }}{% endfor %}"
    assert settle(_hearing(tmp_path / "b", template=users_alone), asked).unread == ("system",)


def test_a_model_that_hears_is_given_a_sound_or_a_text(tmp_path):
    model = _hearing(tmp_path / "a")
    for given in ({"audio": "a.wav"}, {"audio_path": "a.wav"}, {"prompt": "why?"}, {"audio": "a.wav", "prompt": "why?"}):
        refuse_a_missing_input(model, given, None)
    with pytest.raises(MissingInput, match="was given no sound and no text: pass --audio, a sound, or --prompt, a text") as missing:
        refuse_a_missing_input(model, {"language": "fr"}, None)
    assert missing.value.flag == "--audio"
    without_a_template = _hearing(tmp_path / "b", template=None)
    refuse_a_missing_input(without_a_template, {"audio": "a.wav"}, None)
    with pytest.raises(MissingInput, match="has no chat template"):
        refuse_a_missing_input(without_a_template, {"prompt": "why?"}, None)


def test_the_speech_route_takes_a_voice_for_each_speaker(monkeypatch, tmp_path):
    from pathlib import Path
    from neurobrix.core.runtime.request_options import Model
    from neurobrix.serving.openai_api import errors, routes
    from tests.unit.decoder_facts import decoding
    from tests.unit.voice_facts import DEFAULTS
    held = Model("speaker", "tts", tmp_path, decoding("next_token_diffusion", "lm"), DEFAULTS)
    door, seen = _http(monkeypatch, tmp_path, held)
    sounds = [f"data:audio/wav;base64,{data}" for data in ("AAAA", "BBBB")]
    body = {"model": "m", "input": "hi", "voice": ["Ana", "Bob"], "reference_audio": sounds}
    routes.audio_speech(door, None, body)
    (_, got), = seen
    assert got["speaker"] == ["Ana", "Bob"] and len({Path(p) for p in got["reference_audio"]}) == 2
    routes.audio_speech(door, None, {"model": "m", "input": "hi", "voice": "Ana", "no_voice": True})
    assert seen[1] == ("audio", {"prompt": "hi", "no_voice": True})
    routes.audio_speech(door, None, {"model": "m", "input": "hi", "no_voice": False})
    assert seen[2] == ("audio", {"prompt": "hi"})
    for wrong in ({"voice": ["Ana", 3]}, {"no_voice": "yes"}):
        with pytest.raises(errors.ApiError, match=next(iter(wrong))) as refused:
            routes.audio_speech(door, None, {"model": "m", "input": "hi", **wrong})
        assert refused.value.status == 400


@pytest.mark.parametrize("family,flow", [("llm", LLM), ("vlm", {"type": "vlm", "vlm": {"vision_component": "vision"}}),
                                         ("audio_llm", {"type": "audio_llm"}), ("multimodal", {"type": "multimodal", "vlm": {"vision_component": "vision"}})])
def test_a_level_of_reasoning_is_read_by_a_template_that_names_it(tmp_path, family, flow):
    asked = {"prompt": "hi", "reasoning_effort": "low", **({"mode": "text"} if family == "multimodal" else {})}
    for name, template in (("reads", "{{ reasoning_effort|default('xhigh') }}"), ("silent", "{{ messages }}")):
        assert settle(_container(tmp_path / name, family, flow, template=template), dict(asked)).unread == (
            () if name == "reads" else ("reasoning_effort",))
