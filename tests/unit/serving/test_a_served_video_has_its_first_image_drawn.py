"""A served video request that asks for its first image to be drawn (`picture_first`), or for an aspect ratio.

The daemon's own path (`InferenceEngine.generate`) with its load, its unload and its executor replaced by writers of a log.
What would turn a cell red: the picture drawn while the video's model holds the card, the video's model not loaded again
(after a drawing, or after one that fails or is stopped), a consent lost or carried to a plan nobody was asked about, the
video made without the picture or at another size, the picture's file left behind, a bad request answered as a fault."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.serving import first_picture
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.openai_api import errors, routes
from tests.unit.runtime.test_a_video_has_its_first_image_drawn_by_another_model import DEFAULTS, _topology


@pytest.fixture
def daemon(monkeypatch, tmp_path):
    engine = InferenceEngine.__new__(InferenceEngine)
    log, topology = [], _topology()
    engine.hardware_id, engine.mode, engine._accept_slow, engine._slow_consent_granted = "v100-16g", "triton", False, True
    engine._is_loaded, engine._device, engine._family, engine._executor = True, "cuda:0", "video", None
    engine.max_context = None
    engine._pkg = SimpleNamespace(topology=topology, defaults=DEFAULTS, manifest={"family": "video", "model_name": "V"})

    def unload():
        engine._is_loaded, engine._slow_consent_granted = False, False
        log.append("video unloaded")

    def load():
        engine._is_loaded = True
        log.append("video loaded")
    engine.unload, engine.load = unload, load
    engine._settle = lambda prompt, kwargs: "i2v"
    engine._plan_for = lambda asked: log.append(("planned", {k: v for k, v in asked.items() if k != "image_path"}))

    def read(prompt, kwargs):
        log.append(("read", Path(kwargs["image_path"]).read_text() if kwargs.get("image_path") else None))
        engine.given = dict(kwargs)
        return {}, None
    engine._request_inputs = read

    def execute(inputs):
        yield
        return {}
    engine._execute_steps, engine._release_cold_request = execute, lambda: None

    def draw(facts, told, path, **options):
        log.append(("drawn", told, options))
        yield
        if engine.fails:
            raise RuntimeError("no room to draw")
        Path(path).write_text("drawn")
    engine.fails, engine.log, engine.work = False, log, tmp_path / "work" / "first_pictures"
    monkeypatch.setattr(first_picture, "draw_steps", draw)
    monkeypatch.setattr(first_picture, "find_the_model", lambda facts: None)
    monkeypatch.setattr("neurobrix.core.paths.branch_cache", lambda *a, **k: tmp_path / "work")
    monkeypatch.setattr("neurobrix.serving.engine.device_sync", lambda device: None)
    monkeypatch.setattr("neurobrix.serving.engine._branch_door", SimpleNamespace(
        module=lambda *a, **k: SimpleNamespace(extract_result=lambda *a, **k: {})))
    return engine


def test_the_picture_is_drawn_between_two_loads_and_given_to_the_video(daemon):
    daemon.generate("a wave", picture_first=True, aspect_ratio="1:1", steps=8, mode="i2v")
    told = {"prompt": "a wave", "steps": 8, "seed": 42, "cfg": 4.0, "height": 768, "width": 768}
    assert daemon.log == [
        "video unloaded", ("drawn", told, {"hardware_id": "v100-16g", "mode": "triton", "accept_slow": False}), "video loaded",
        ("read", "drawn"), ("planned", {"steps": 8, "mode": "i2v", "height": 256, "width": 256, "seed": 42, "prompt": "a wave"})]
    assert daemon._slow_consent_granted and list(daemon.work.iterdir()) == []


def test_a_consent_not_given_is_not_invented(daemon):
    daemon._slow_consent_granted = False
    daemon.generate("a wave", picture_first=True)
    assert daemon._slow_consent_granted is False


def test_a_ratio_alone_only_sizes_the_video(daemon):
    daemon.generate("a wave", aspect_ratio="9:16")
    assert daemon.log == [("read", None), ("planned", {"height": 336, "width": 192, "prompt": "a wave"})]


def test_a_request_that_asks_for_neither_is_untouched(daemon):
    daemon.generate("a wave", height=192, width=336)
    assert daemon.log == [("read", None), ("planned", {"height": 192, "width": 336, "prompt": "a wave"})]


def test_a_model_that_reads_neither_makes_its_video(daemon):
    daemon._settle = lambda prompt, kwargs: [kwargs.pop(name, None) for name in ("picture_first", "aspect_ratio")]
    daemon.generate("a wave", picture_first=True)
    assert daemon.log == [("read", None), ("planned", {"prompt": "a wave"})]


def test_a_drawing_that_fails_or_is_stopped_loads_the_video_s_model_again(daemon):
    daemon.fails = True
    with pytest.raises(RuntimeError, match="no room to draw"):
        daemon.generate("a wave", picture_first=True)
    assert daemon.log[-1] == "video loaded" and daemon._is_loaded and daemon._slow_consent_granted
    stopped = daemon.generate_steps("a wave", picture_first=True)
    next(stopped)
    stopped.close()
    assert daemon.log[-1] == "video loaded" and list(daemon.work.iterdir()) == []


def test_a_painter_not_installed_is_refused_with_the_video_s_model_still_loaded(daemon, monkeypatch):
    def absent(facts):
        raise FileNotFoundError("neurobrix import <org>/some-painter")
    monkeypatch.setattr(first_picture, "find_the_model", absent)
    with pytest.raises(FileNotFoundError):
        daemon.generate("a wave", picture_first=True)
    assert daemon.log == []


@pytest.fixture
def door(monkeypatch):
    """The HTTP route over a package that has the block; `sent` holds what reaches the engine."""
    package = SimpleNamespace(topology=_topology(), defaults=DEFAULTS)
    sent = {}
    monkeypatch.setattr(routes, "_model", lambda door, body: "V")
    monkeypatch.setattr(routes, "Served", lambda engine: SimpleNamespace(family="video"))
    monkeypatch.setattr(routes, "_what_the_model_reads", lambda door, params: "i2v")
    monkeypatch.setattr("neurobrix.serving.openai_api.media_params.served_package", lambda door: package)
    monkeypatch.setattr(first_picture, "find_the_model", lambda facts: None)

    def binary(door, handler, route, mode, params, extension):
        sent.update(params)
        return b"mp4"
    monkeypatch.setattr(routes, "_binary", binary)

    def post(**body):
        return routes.videos_generations(SimpleNamespace(daemon=SimpleNamespace()), None, {"prompt": "a wave", "response_format": "mp4", **body})
    post.sent = sent
    return post


def test_the_two_keys_reach_the_engine(door):
    assert door(picture_first=True, aspect_ratio="1:1") == b"mp4"
    assert door.sent == {"prompt": "a wave", "picture_first": True, "aspect_ratio": "1:1", "mode": "i2v"}


def test_a_picture_not_asked_for_is_not_sent(door):
    door(picture_first=False, aspect_ratio="")
    assert door.sent == {"prompt": "a wave", "mode": "i2v"}


@pytest.mark.parametrize("body, param", [
    ({"picture_first": "yes"}, "picture_first"), ({"picture_first": 1}, "picture_first"), ({"aspect_ratio": 1.5}, "aspect_ratio"),
    ({"aspect_ratio": "21:9"}, "aspect_ratio"), ({"picture_first": True, "size": "832x480"}, "picture_first")])
def test_a_bad_request_is_the_client_s_error(door, body, param):
    with pytest.raises(errors.ApiError) as refused:
        door(**body)
    assert refused.value.status == 400 and refused.value.param == param and door.sent == {}


def test_a_painter_not_installed_is_the_client_s_error(door, monkeypatch):
    def absent(facts):
        raise FileNotFoundError("neurobrix import <org>/some-painter")
    monkeypatch.setattr(first_picture, "find_the_model", absent)
    with pytest.raises(errors.ApiError, match="neurobrix import"):
        door(picture_first=True)
    assert door(aspect_ratio="1:1") == b"mp4"


@pytest.mark.parametrize("key", ["num_frames", "fps", "input_video_frames"])
def test_a_count_starts_at_one(door, key):
    door(**{key: 1})
    assert 1 in door.sent.values()
    with pytest.raises(errors.ApiError):
        door(**{key: 0})


def test_a_part_of_a_video_that_cannot_be_told_is_refused_before_the_engine(door, monkeypatch):
    seen = []

    def refuse(door, params):
        seen.append(dict(params))
        raise errors.ApiError(400, "no such part", param="input_video_at")
    monkeypatch.setattr(routes, "_check_the_part_of_the_video", refuse)
    monkeypatch.setattr("neurobrix.serving.openai_api.media_params.served_capabilities", lambda door: {"modes": {"supported": ["v2v"]}})
    with pytest.raises(errors.ApiError, match="no such part"):
        door(input_video="data:video/mp4;base64,AAAA", input_video_at="end", input_video_frames=9, num_frames=5)
    assert door.sent == {} and "video_path" in seen[0]
    assert (seen[0]["video_at"], seen[0]["video_frames"], seen[0]["num_frames"]) == ("end", 9, 5)


@pytest.mark.parametrize("at_the_request", [True, False])
def test_an_engine_told_to_wait_plans_at_its_request_with_the_package_retold(monkeypatch, tmp_path, caplog, at_the_request):
    import neurobrix.cli.utils as utils
    import neurobrix.core.runtime.loader as loader
    import neurobrix.core.workspace as workspace
    import neurobrix.nbx as nbx
    import neurobrix.serving.engine as serving
    import neurobrix.serving.request_plan as request_plan
    container = SimpleNamespace(_cache_path=tmp_path, cache_path=tmp_path, get_manifest=lambda: {"family": "image", "model_name": "P"},
                                has_preloaded_plan_metadata=False, get_neural_components=lambda: [])
    monkeypatch.setattr(utils, "find_model", lambda name: tmp_path)
    monkeypatch.setattr(nbx.NBXContainer, "load", staticmethod(lambda path: container))
    monkeypatch.setattr(loader.NBXRuntimeLoader, "load", lambda self, path: "its own package")
    monkeypatch.setattr(workspace, "weight_reader_said", lambda: None)
    monkeypatch.setattr(request_plan, "waits_for_a_request", lambda config, cache: not at_the_request)
    monkeypatch.setattr(serving, "_branch_door", SimpleNamespace(
        choose=lambda mode: None, names=lambda *a, **k: (lambda *a, **k: None,), module=lambda *a, **k: None))
    engine = InferenceEngine("P", "card", mode="triton", plan_at_the_request=at_the_request,
                             **({"retold": lambda package: f"{package}, retold"} if at_the_request else {}))
    engine._served_input_config = lambda *a: None
    engine._name_on_disk = lambda: "P"
    engine._stand_up = lambda *a: pytest.fail("planned before its request")
    with caplog.at_level("INFO"):
        engine.load()
    assert engine._pkg == ("its own package, retold" if at_the_request else "its own package")
    assert f"the size of the first {'request' if at_the_request else 'image'}" in caplog.text
