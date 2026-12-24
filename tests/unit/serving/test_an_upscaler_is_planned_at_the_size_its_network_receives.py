"""An upscaler is planned at what its network receives: the photo with the pads its creator adds, or the creator's patch
when the network runs over patches. A daemon holds no photo at its load: it loads without a plan, and each request is
planned at its own size before its first step.

Before: `run` planned the raw photo (448 where the network received 456; 64 where it received patches of 240), and the
daemon was refused at its load, no size being known.

No card: the preparation and the plan's sizes are the real ones, on a container directory; the planner, the profile and
the executor are stand-ins that record what they are asked."""
import json
import logging
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.vision import input_processor, upscale_patches

WINDOWS = {"type": "upscaler_image", "exif_transpose": True, "do_rescale": True, "rescale_factor": 1 / 255, "do_pad": True,
           "pad_size": 8, "pad_mode": "symmetric", "pad_when_aligned": True, "border_pad": 0, "patches": None}
ALIGNED = {**WINDOWS, "pad_size": 16, "pad_mode": "reflect", "pad_when_aligned": False}
BORDER = {**WINDOWS, "border_pad": 15, "pad_when_aligned": False}
WHOLE = {**WINDOWS, "do_pad": False}
PATCHES = {**WHOLE, "patches": {"size": 192, "padding": 24, "pad_mode": "edge"}}
TOPOLOGY = {"components": {"model": {}}, "flow": {"type": "forward_pass"},
            "connections": [{"from": "global.pixel_values", "to": "model.x"}]}


def _container(root, block, family="upscaler"):
    (root / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps(block))
    (root / "manifest.json").write_text(json.dumps({"family": family}))
    (root / "topology.json").write_text(json.dumps(TOPOLOGY))
    return root


def _photo(root, h, w):
    path = root / f"{h}x{w}.png"
    Image.fromarray(np.random.default_rng(h).integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)
    return str(path)


@pytest.mark.parametrize("block, photo, received", [
    (WINDOWS, (448, 640), (456, 648)), (WINDOWS, (41, 50), (48, 56)), (ALIGNED, (448, 640), (448, 640)),
    (ALIGNED, (41, 50), (48, 64)), (BORDER, (48, 50), (80, 80)), (WHOLE, (41, 50), (41, 50)),
    (PATCHES, (64, 64), (240, 240)), (PATCHES, (400, 640), (240, 240))])
def test_the_size_is_the_one_the_network_receives(tmp_path, block, photo, received):
    root = _container(tmp_path, block)
    seen = []

    def network(x):
        seen.append(x.shape[2:])
        return x
    x, _ = input_processor.load_upscale_image(_photo(tmp_path, *photo), root)
    if block["patches"] is None:
        network(x)
    else:
        upscale_patches.run_over_patches(x, upscale_patches.patches_of(root), 1, network)
    assert set(seen) == {received} == {input_processor.upscale_input_size(root, photo)}


@pytest.mark.parametrize("asked", [{}, {"height": 99}, {"width": 99}, {"height": 99, "width": 99}])
def test_a_run_plans_the_photo_as_its_creator_prepares_it_whatever_size_is_named(tmp_path, asked):
    from neurobrix.cli.commands.run import planned_size
    root = _container(tmp_path, WINDOWS)
    assert planned_size(NS(input_image=_photo(tmp_path, 448, 640), **asked), {}, root) == (456, 648)
    assert planned_size(NS(height=99, width=99), {}, root) == (None, None), "no photo: no size to plan at"
    assert planned_size(None, {}, _container(tmp_path, PATCHES)) == (240, 240), "the patch is known without a photo"


@pytest.mark.parametrize("asked,planned", [({}, (448, 640)), ({"height": 99}, (99, None)), ({"width": 99}, (None, 99))])
def test_an_image_asked_about_is_planned_at_its_own_size_unless_the_request_names_one(tmp_path, asked, planned):
    from neurobrix.cli.commands.run import planned_size
    root = _container(tmp_path, WINDOWS, family="vlm")
    (root / "topology.json").write_text(json.dumps({"flow": {"type": "vlm", "vlm": {"image_variable": "global.image"}}}))
    assert planned_size(NS(input_image=_photo(tmp_path, 448, 640), **asked), {}, root) == planned


def test_a_photo_is_padded_on_the_side_that_needs_it_and_handed_with_the_place_it_takes(tmp_path):
    root = _container(tmp_path, ALIGNED)
    handed = input_processor.prepare_image_inputs(TOPOLOGY, "m", _photo(tmp_path, 48, 50), root)
    assert handed["global.pixel_values"].shape == (1, 3, 48, 64), "sixteens on each side, the columns alone short of one"
    assert tuple(handed["_upscale_orig_hw"]) == (48, 50, 0), "its size and its border: what the enlarged one is cut to"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_image_view_of_an_unknown_kind_is_refused_by_its_name(tmp_path, branch):
    from importlib import import_module
    held = import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(
        TOPOLOGY, _container(tmp_path, {**WINDOWS, "type": "a_new_kind"}, family="image"), "a model")
    with pytest.raises(ContractRefusal, match="a_new_kind"):
        held.pixel_view("model")


@pytest.fixture(params=["compiled", "triton"])
def daemon(request, tmp_path, monkeypatch):
    """`InferenceEngine.load` and `generate` on a container directory, the planner, the profile and the executor faked."""
    import neurobrix.serving.engine as ENGINE
    mode, root = request.param, tmp_path / "container"
    root.mkdir()
    branch_door.choose(mode)
    monkeypatch.setattr("neurobrix.cli.utils.find_model", lambda name: root)
    monkeypatch.setattr("neurobrix.nbx.NBXContainer.load", staticmethod(lambda p: NS(_cache_path=root)))
    monkeypatch.setattr(ENGINE, "whole_manifest", lambda c: {"family": "upscaler", "model_name": "m"})
    monkeypatch.setattr("neurobrix.core.runtime.loader.NBXRuntimeLoader.load", lambda self, p: NS(
        topology=TOPOLOGY, defaults={}, manifest={"family": "upscaler", "model_name": "m"}, cache_path=root))
    monkeypatch.setattr(branch_door.module("prism", "loader"), "launch_profile", lambda *a, **k: NS(cpu=None, devices=[]))
    monkeypatch.setattr(branch_door.module("prism", "slow_plan"), "stamp_plan", lambda plan, hw: NS(
        requires_slow_consent=plan.slow, strategy_label="slow", estimate_display="9 s"))
    monkeypatch.setattr("neurobrix.cli.commands.run.growth_baseline", lambda *a: None)
    monkeypatch.setattr("neurobrix.cli.commands.run.arm_replan", lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.cli.commands.run.compiled_sampler", lambda mode: None)
    monkeypatch.setattr(ENGINE, "device_sync", lambda device: None)
    monkeypatch.setattr(branch_door.module("core.runtime", "output_dispatch"), "extract_result", lambda *a, **k: {})
    if mode == "triton":
        monkeypatch.setattr(branch_door.module("dtype"), "declare_hardware_profile", lambda hw: None)
    e = ENGINE.InferenceEngine("m", "a card", mode)
    e.log, e.slow, e.cold, e.refused, e.root = [], False, False, None, root

    class Executor:
        executors, _persistent_mode, plan = {}, False, None

        def hold_components(self, held): self._persistent_mode = held       # noqa: E704
        def setup(self): e.log.append("setup")                              # noqa: E704

        def replan_between_requests(self, solve, persistent):
            self.plan = solve()
            return []

        def execute_steps(self, inputs, **_):
            e.log.append(("step", inputs["global.pixel_values"].shape[2:]))
            return {}
            yield

    def solve(hw, config, request=None):
        e.log.append(("plan", (config.height, config.width)))
        if e.refused:
            raise RuntimeError(e.refused)
        return NS(strategy="single_gpu", loading_mode="eager", primary_device="cuda:0", kv_cache_plan=None, slow=e.slow,
                  residency_plan=NS(residency_tier="disk_stream") if e.cold else None, execution_door=None, components={}, size=(config.height, config.width)), config
    e._solve_served = solve

    def built(kind):
        executor = Executor()
        executor.plan = e._plan
        return executor
    e._build_serving_executor = built
    e._build_kv_tier = lambda hw, engines: (None, "")
    e._name_on_disk = lambda: "m"
    return e


def test_a_daemon_loads_without_a_photo_and_plans_each_one_at_its_size(daemon, tmp_path):
    _container(daemon.root, WINDOWS)
    daemon.load()
    assert daemon.log == [] and daemon._is_loaded and daemon.get_status()["loaded"], "nothing to plan before a photo"
    small, large = _photo(tmp_path, 41, 50), _photo(tmp_path, 448, 640)
    daemon.generate(image_path=small)
    assert daemon.log == [("plan", (48, 56)), "setup", ("step", (48, 56))]
    assert daemon._device == "cuda:0" and daemon._warm_serving
    daemon.log.clear()
    daemon.generate(image_path=small)
    assert daemon.log == [("step", (48, 56))], "a photo of the planned size plans nothing"
    daemon.log.clear()
    daemon.generate(image_path=large)
    assert daemon.log == [("plan", (456, 648)), ("step", (456, 648))]
    assert daemon._plan.size == (456, 648)


def test_a_daemon_of_patches_is_planned_at_its_load_and_once(daemon, tmp_path):
    _container(daemon.root, PATCHES)
    daemon.load()
    assert daemon.log == [("plan", (240, 240)), "setup"]
    daemon.generate(image_path=_photo(tmp_path, 41, 50))
    daemon.generate(image_path=_photo(tmp_path, 300, 50))
    assert [entry[0] for entry in daemon.log[2:]] == ["step", "step"]


@pytest.mark.parametrize("block,cold,read", [(WINDOWS, False, None), (PATCHES, False, "2 GB read"), (PATCHES, True, None)],
                         ids=["no plan yet", "kept on the card", "read again at each request"])
def test_a_load_says_what_it_is_ready_for(daemon, block, cold, read, caplog, monkeypatch):
    said, lines = [], branch_door.names("prism", "", "launch_lines")[0]
    monkeypatch.setattr(lines, "say", lambda phase, what="": said.append((phase, what)))
    monkeypatch.setattr("neurobrix.core.workspace.weight_reader_said", lambda: read)
    daemon.cold = cold
    _container(daemon.root, block)
    with caplog.at_level(logging.DEBUG, logger="neurobrix.serving.engine"):
        daemon.load()
    assert said == ([] if read is None else [("loaded", read)])
    waits = block is WINDOWS
    assert ("the plan is made at the size of the first image" in caplog.text) is waits
    assert bool(re.search(r"single_gpu \| Ready in \d{1,2}\.\d\ds", caplog.text)) is not waits
    assert ("Cold serving" in caplog.text) is cold


def test_the_first_photo_s_plan_is_said_with_its_size(daemon, tmp_path, caplog):
    _container(daemon.root, WINDOWS)
    daemon.load()
    with caplog.at_level(logging.INFO, logger="neurobrix.serving.engine"):
        daemon.generate(image_path=_photo(tmp_path, 41, 50))
    assert "planned for this request: height 48, width 56, batch 1" in caplog.text


def test_a_request_is_planned_with_what_its_model_reads_of_it(daemon, tmp_path, monkeypatch):
    _container(daemon.root, WINDOWS)
    daemon.load()
    asked = []
    monkeypatch.setattr(daemon, "_plan_for", lambda params: asked.append(params) or type(daemon)._plan_for(daemon, params))
    photo = _photo(tmp_path, 41, 50)
    daemon.generate("sharper", image_path=photo)
    assert asked == [{"image_path": photo}], "an upscaler reads no text"


def test_a_later_photo_no_plan_holds_is_refused_beside_the_size_in_force(daemon, tmp_path):
    _container(daemon.root, WINDOWS)
    daemon.load()
    daemon.generate(image_path=_photo(tmp_path, 41, 50))
    daemon.refused = "no strategy holds it"
    with pytest.raises(RuntimeError, match=r"this request \(height 456, width 648, batch 1\) is not the size the daemon planned "
                                           r"\(height 48, width 56, batch 1\), and planned again no plan holds it"):
        daemon.generate(image_path=_photo(tmp_path, 448, 640))


def test_a_slow_plan_that_could_not_be_put_in_place_leaves_the_daemon_its_own(daemon, tmp_path):
    from neurobrix.core.slow_consent import request_consent
    _container(daemon.root, WINDOWS)
    daemon.load()
    daemon.generate(image_path=_photo(tmp_path, 41, 50))
    daemon.slow = True

    def broken(solve, persistent):
        solve()
        raise MemoryError("the host is full")
    daemon._executor.replan_between_requests = broken
    with request_consent(True), pytest.raises(MemoryError):
        daemon.generate(image_path=_photo(tmp_path, 448, 640))
    assert daemon._plan.size == (48, 56) and daemon.slow_plan_label() is None


def test_a_first_photo_no_plan_holds_is_refused_and_the_next_one_is_served(daemon, tmp_path):
    _container(daemon.root, WINDOWS)
    daemon.load()
    daemon.refused = "no strategy holds it"
    with pytest.raises(RuntimeError, match=r"this request \(height 456, width 648, batch 1\): no plan holds it; nothing "
                                           r"ran:\nno strategy holds it"):
        daemon.generate(image_path=_photo(tmp_path, 448, 640))
    assert daemon._executor is None and daemon._plan is None and "setup" not in daemon.log
    daemon.refused = None
    daemon.generate(image_path=_photo(tmp_path, 41, 50))
    assert daemon.log[-1] == ("step", (48, 56))


def test_a_first_photo_whose_plan_is_slow_asks_before_it_builds(daemon, tmp_path):
    from neurobrix.core.slow_consent import SlowPlanConsentRequired, request_consent
    _container(daemon.root, WINDOWS)
    daemon.load()
    daemon.slow, photo = True, _photo(tmp_path, 41, 50)
    with pytest.raises(SlowPlanConsentRequired):
        daemon.generate(image_path=photo)
    assert daemon.log == [("plan", (48, 56))] and daemon._executor is None
    with request_consent(True):
        daemon.generate(image_path=photo)
    assert daemon.log[-1] == ("step", (48, 56)) and daemon.slow_plan_label() == "slow"


def test_an_executor_that_failed_to_build_is_built_again_for_the_same_photo(daemon, tmp_path):
    _container(daemon.root, WINDOWS)
    daemon.load()
    build, photo = daemon._build_serving_executor, _photo(tmp_path, 41, 50)

    def broken(kind):
        raise MemoryError("the host is full")
    daemon._build_serving_executor = broken
    with pytest.raises(MemoryError):
        daemon.generate(image_path=photo)
    daemon._build_serving_executor = build
    daemon.generate(image_path=photo)
    assert daemon.log[-1] == ("step", (48, 56))
