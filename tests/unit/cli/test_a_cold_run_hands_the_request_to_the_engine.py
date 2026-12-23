"""A cold `neurobrix run` hands the engine what the command line says: each draw under the engine's name, and the images
of a video prepared whichever of the two is given.

What each test would do if the code were wrong: a draw left out of the inputs or an unset one written as None, a last
image alone never prepared, an image prepared for a request that gives none, all fail here."""
from __future__ import annotations

import types

import pytest

import neurobrix.cli.commands.run as R
import neurobrix.cli.engine_choice as engine_choice
import neurobrix.cli.utils as cli_utils
import neurobrix.core.module.vision.input_processor as input_processor
import neurobrix.core.runtime.loader as loader
from neurobrix.cli import create_parser, slow_consent

DRAWS = {"guidance_scale": 4.5, "image_guidance_scale": 2.0, "temperature": 0.5, "repetition_penalty": 1.1, "top_k": 7,
         "top_p": 0.8, "max_tokens": 9}


class _Handed(Exception):
    """The inputs the engine is handed."""


@pytest.fixture
def handed(monkeypatch, tmp_path):
    """run(*options) -> the inputs the engine is handed, and what the images were prepared from."""
    size = types.SimpleNamespace(height=192, width=336, num_frames=51)
    plan = types.SimpleNamespace(strategy="single_gpu", components={}, total_memory_mb=0.0, host_footprint=None)
    package = types.SimpleNamespace(topology={}, manifest={"model_name": "M", "family": "video"}, cache_path=tmp_path)
    prepared = []
    monkeypatch.setattr(cli_utils, "resolve_model_arg", lambda model: model)
    monkeypatch.setattr(R, "_settle_before_any_work", lambda args: None)
    monkeypatch.setattr(R, "_dispatch_served_or_guard_ephemeral", lambda args, turns: None)
    monkeypatch.setattr(R, "find_model", lambda model: tmp_path)
    monkeypatch.setattr(engine_choice, "choose_engine", lambda args, log: "compiled")
    monkeypatch.setattr(engine_choice, "declare_for", lambda *a, **k: None)
    monkeypatch.setattr(R._branch_door, "module", lambda *a, **k: types.SimpleNamespace(RuntimeExecutor=None))
    monkeypatch.setattr(R, "plan_container", lambda *a, **k: {
        "container": None, "manifest": {}, "family": "video", "mode": "i2v", "cache_path": tmp_path,
        "hw_profile": types.SimpleNamespace(cpu=None), "cached_defaults": {}, "input_config": size, "execution_plan": plan})
    monkeypatch.setattr(R, "plan_why_unsaid", lambda plan: None)
    monkeypatch.setattr(slow_consent, "gate_run_plan", lambda *a, **k: None)
    monkeypatch.setattr(loader, "NBXRuntimeLoader", lambda: types.SimpleNamespace(load=lambda path: package))
    for name in ("_attach_input_video", "_attach_run_conditioning_inputs", "arm_replan"):
        monkeypatch.setattr(R, name, lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.core.runtime.resolution.vace_spec.declaration", lambda *a: None)
    monkeypatch.setattr("neurobrix.core.device_utils.sync_plan", lambda plan: None)
    for name in ("growth_baseline", "_create_executor", "compiled_sampler"):
        monkeypatch.setattr(R, name, lambda *a: None)
    monkeypatch.setattr(R, "_record_compiled_growth", lambda *a: None)

    def prepare(topology, model, image, cache_path, *, height, width, size_asked, num_frames, last_image_path, video_path, video_at, video_frames, detail):
        assert detail == {}
        prepared.append((image, last_image_path, video_path, video_at, video_frames, height, width, num_frames))
        return {"global.image": "prepared"}

    def execute(executor, inputs, args):
        raise _Handed(inputs)

    def failed(error, args, drain):
        raise error
    monkeypatch.setattr(input_processor, "prepare_image_inputs", prepare)
    monkeypatch.setattr(R, "_execute", execute)
    monkeypatch.setattr(R, "_pipeline_failed", failed)

    def run(*options):
        with pytest.raises(_Handed) as raised:
            R.cmd_run(create_parser().parse_args(["run", "--model", "M", "--prompt", "waves", *options]))
        return raised.value.args[0], prepared
    return run


def test_each_draw_goes_under_the_engine_s_name(handed):
    inputs, _ = handed("--cfg", "4.5", "--image-cfg", "2", "--temperature", "0.5", "--repetition-penalty", "1.1",
                       "--top-k", "7", "--top-p", "0.8", "--max-tokens", "9")
    assert {name: inputs[f"global.{name}"] for name in DRAWS} == DRAWS


def test_a_draw_the_request_does_not_give_is_not_said(handed):
    inputs, _ = handed("--top-k", "0")
    assert inputs["global.top_k"] == 0
    assert not {f"global.{name}" for name in DRAWS if name != "top_k"} & set(inputs)


@pytest.mark.parametrize("options,images", [((), []), (("--input-image", "a.png"), [("a.png", None, None, None, None)]),
                                            (("--last-image", "b.png"), [(None, "b.png", None, None, None)]),
                                            (("--input-image", "a.png", "--last-image", "b.png"), [("a.png", "b.png", None, None, None)]),
                                            (("--video", "c.mp4", "--video-at", "end", "--video-frames", "65"),
                                             [(None, None, "c.mp4", "end", 65)])])
def test_the_images_or_the_video_are_prepared_whichever_is_given(handed, options, images):
    inputs, prepared = handed(*options)
    assert prepared == [(*given, 192, 336, 51) for given in images]
    assert inputs.get("global.image") == ("prepared" if images else None)
