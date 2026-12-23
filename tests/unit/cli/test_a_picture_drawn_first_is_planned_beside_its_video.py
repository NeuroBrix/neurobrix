"""`--picture-first` at the command line: the video and the model that draws its first image are planned together, before
anything loads, and the picture is drawn before the video's package is.

What would turn a cell red: a plan that names one model alone, or the sum of two that are never on the card together, a
blank image left behind by a plan that was refused or only said, a picture drawn after the video's weights or for a plan
that was only asked to be explained, a consent asked for one model only, an ephemeral option handed to a daemon."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

import neurobrix.cli.commands.plan as plan_command
import neurobrix.cli.commands.run as R
from neurobrix.cli import create_parser
from neurobrix.core.runtime.request_options import Model
from tests.unit.runtime.test_a_video_has_its_first_image_drawn_by_another_model import DEFAULTS, _topology, painter  # noqa: F401


def _args(*options):
    return create_parser().parse_args(["run", "--model", "V", "--prompt", "a wave", *options])


@pytest.fixture
def planner(monkeypatch, tmp_path, painter):  # noqa: F811
    """`plan_container` over two containers, `V` and the painter, its planning replaced by a writer of what it is given."""
    seen = []

    class Container(types.SimpleNamespace):
        def get_neural_components(self):
            return []

    def load(path):
        name = Path(path).name
        return Container(cache_path=tmp_path, _cache_path=tmp_path / name, manifest={"family": "video" if name == "V" else "image", "model_name": name})
    monkeypatch.setattr("neurobrix.nbx.NBXContainer", type("N", (), {"load": staticmethod(load)}))
    monkeypatch.setattr(R, "whole_manifest", lambda container: container.manifest)
    monkeypatch.setattr("neurobrix.core.runtime.request_options.installed_model", lambda cache, manifest: Model(
        manifest["model_name"], manifest["family"], cache, _topology() if manifest["family"] == "video" else {}, DEFAULTS))
    monkeypatch.setattr(R, "settle_request", lambda args, model, **k: None)
    monkeypatch.setattr("neurobrix.core.flow.latent_conditioning.refuse_an_unserved_mode", lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.core.flow.picture_start.zero_is_a_strength", lambda *a: False)
    monkeypatch.setattr(R, "_check_build_mode_gates", lambda *a: None)

    def settled(container, manifest, family, mode, args, execution_mode, components, context, hw_profile, replan, door):
        seen.append((manifest["model_name"], args, execution_mode, hw_profile, replan, door))
        if manifest["model_name"] in settled.refused:
            raise RuntimeError("no plan holds it")
        return {"execution_plan": types.SimpleNamespace(total_memory_mb=1.0), "hw_profile": hw_profile}
    settled.refused = ()
    monkeypatch.setattr(R, "_plan_settled", settled)
    return types.SimpleNamespace(seen=seen, settled=settled, work=painter.work, path=tmp_path / "V", log=painter.log)


def test_both_models_are_planned_the_video_as_one_given_an_image(planner):
    args = _args("--picture-first", "--aspect-ratio", "1:2", "--steps", "8", "--accept-slow")
    planned = R.plan_container(planner.path, args, "triton", hw_profile="card", replan=True, check_execution_door=True)
    (video, given, *video_run), (drawing, asked, *painter_run) = planner.seen
    assert (video, drawing) == ("V", "some-painter") and video_run == painter_run == ["triton", "card", True, True]
    assert (given.height, given.width, given.seed) == (352, 176, 42) and given.input_image == planned["first_picture"].path
    assert (asked.height, asked.width, asked.steps, asked.cfg, asked.seed, asked.prompt) == (1088, 544, 8, 4.0, 42, "a wave")
    assert planned["first_picture"].planned["execution_plan"].total_memory_mb == 1.0
    assert Path(given.input_image).is_file() and planner.log == []


@pytest.mark.parametrize("refused", ["V", "some-painter"])
def test_a_plan_refused_leaves_no_blank_image(planner, refused):
    planner.settled.refused = (refused,)
    with pytest.raises(RuntimeError, match="no plan holds it"):
        R.plan_container(planner.path, _args("--picture-first"), "triton")
    assert list(planner.work.iterdir()) == []


def test_a_ratio_alone_plans_the_video_at_its_size(planner):
    planned = R.plan_container(planner.path, _args("--aspect-ratio", "9:16"), "triton")
    [(_, given, *_)] = planner.seen
    assert (given.height, given.width, given.input_image) == (336, 192, None) and planned["first_picture"] is None


@pytest.mark.parametrize("options, said", [(("--picture-first", "--input-image", "a.png"), "--input-image"),
                                           (("--aspect-ratio", "21:9"), "21:9")])
def test_what_cannot_be_made_is_refused_before_any_plan(planner, options, said):
    with pytest.raises(R._PlanGateRefusal, match=said):
        R.plan_container(planner.path, _args(*options), "triton")
    assert planner.seen == []


def test_a_painter_not_installed_is_refused_before_any_plan(planner, monkeypatch):
    def absent(name):
        raise FileNotFoundError(name)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", absent)
    with pytest.raises(R._PlanGateRefusal, match="neurobrix import <org>/some-painter"):
        R.plan_container(planner.path, _args("--picture-first"), "triton")


@pytest.mark.parametrize("options", [("--picture-first",), ("--aspect-ratio", "1:1")])
def test_a_daemon_is_not_handed_what_only_this_process_does(options):
    assert R._should_use_ephemeral(_args(*options, "--max-context", "64"))
    assert not R._should_use_ephemeral(_args("--max-context", "64"))


@pytest.mark.parametrize("explain", [False, True])
def test_the_picture_is_drawn_after_both_consents_and_before_the_video_loads(monkeypatch, tmp_path, explain):
    log = []
    plan = types.SimpleNamespace(strategy="single_gpu", components={}, total_memory_mb=5.0, host_footprint=None)
    card = types.SimpleNamespace(cpu=None, id="v100-16g")
    drawing = types.SimpleNamespace(
        facts=types.SimpleNamespace(container="P"), request=types.SimpleNamespace(model="P", steps=8),
        planned={"execution_plan": "painter's plan", "hw_profile": card}, said=lambda plan: "both",
        draw=lambda hardware_id, mode: log.append(("drawn", hardware_id, mode)))
    size = types.SimpleNamespace(height=256, width=256, num_frames=51)
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda model: model)
    monkeypatch.setattr(R, "_settle_before_any_work", lambda args: None)
    monkeypatch.setattr(R, "_dispatch_served_or_guard_ephemeral", lambda args, turns: None)
    monkeypatch.setattr(R, "find_model", lambda model: tmp_path)
    monkeypatch.setattr("neurobrix.cli.engine_choice.choose_engine", lambda args, log: "compiled")
    monkeypatch.setattr(R._branch_door, "module", lambda *a, **k: types.SimpleNamespace(RuntimeExecutor=None))
    monkeypatch.setattr(R, "plan_container", lambda *a, **k: {
        "container": None, "manifest": {}, "family": "video", "mode": "i2v", "cache_path": tmp_path, "context": None,
        "hw_profile": card, "cached_defaults": {}, "input_config": size, "execution_plan": plan, "first_picture": drawing})
    monkeypatch.setattr(R, "plan_why_unsaid", lambda plan: None)
    monkeypatch.setattr("neurobrix.cli.slow_consent.gate_run_plan", lambda args, plan, hw, **k: log.append(("consent", args.model)))
    monkeypatch.setattr(R._branch_door, "names", lambda *a, **k: (lambda plan: f"said {getattr(plan, 'strategy', plan)}", None))

    class Loaded(Exception):
        """The video's package is asked for."""

    def load(path):
        raise Loaded
    monkeypatch.setattr("neurobrix.core.runtime.loader.NBXRuntimeLoader", lambda: types.SimpleNamespace(load=load))
    if explain:
        said = []
        monkeypatch.setattr("builtins.print", lambda *a, **k: said.append(a[0]))
        assert R.cmd_run(_args("--explain-plan")) == 0
        assert said == ["both", "said painter's plan", "said single_gpu"] and log == []
        return
    with pytest.raises(Loaded):
        R.cmd_run(_args())
    assert log == [("consent", "V"), ("consent", "P"), ("drawn", "v100-16g", "compiled")]


@pytest.mark.parametrize("video, picture, need", [(400, 900, 900), (1400, 900, 1400)])
@pytest.mark.parametrize("slow", [(False, False), (True, False), (False, True)])
def test_a_plan_s_record_needs_the_larger_memory_and_either_s_consent(video, picture, need, slow):
    one = lambda name, mb, asks: {"model": name, "memory_need_mb": mb, "memory_need_bytes": mb << 20, "needs_consent": asks}   # noqa: E731
    record = plan_command._with_the_first_picture(one("V", video, slow[0]), one("P", picture, slow[1]))
    assert (record["model"], record["memory_need_mb"], record["memory_need_bytes"]) == ("V", need, need << 20)
    assert record["needs_consent"] is any(slow) and record["first_picture"]["memory_need_mb"] == picture


def test_the_plan_command_carries_both_options():
    asked = create_parser().parse_args(["plan", "V", "--picture-first", "--aspect-ratio", "1:1"])
    built = plan_command._build_plan_args(plan_command._overrides_from_args(asked))
    assert built.picture_first is True and built.aspect_ratio == "1:1" and built.seed is None
    plain = plan_command._build_plan_args(plan_command._overrides_from_args(create_parser().parse_args(["plan", "V"])))
    assert plain.picture_first is None and plain.aspect_ratio is None


def test_the_plan_s_record_holds_both_and_leaves_no_image(monkeypatch, planner):
    request = _args("--picture-first")
    planned = R.plan_container(planner.path, request, "triton")
    planned.update(manifest={"model_name": "V"}, family="video", container=types.SimpleNamespace(get_shard_sizes=dict))
    planned["first_picture"].planned.update(manifest={"model_name": "some-painter"}, family="image",
                                            container=types.SimpleNamespace(get_shard_sizes=dict))
    monkeypatch.setattr(plan_command._branch_door, "names", lambda *a: (lambda *a, **k: {},))
    monkeypatch.setattr(plan_command, "_format_plan_record", lambda **k: {
        "model": k["model_name"], "memory_need_bytes": 7, "memory_need_mb": 7, "needs_consent": False})
    monkeypatch.setattr(plan_command, "_gpu_records", lambda hw: None)
    record = plan_command._finalize_plan_record(planned, request, source="local_cache", dl_size=None, execution_mode="triton",
                                                total_weights_hint=None)
    assert record["model"] == "V" and record["first_picture"]["model"] == "some-painter"
    assert list(planner.work.iterdir()) == []
