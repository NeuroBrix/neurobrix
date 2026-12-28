"""A daemon plans once, at the size its container declares. A request of another size, frame count or batch is planned
again before its first step, by the served planner, or refused by name before that step when no plan holds it.

Before: a diffusion request of another size ran its whole denoising under the load's plan and met its refusal at the
decoder (CogVideoX, 360x240 under a 480x720 plan), every step paid.

No card: the daemon's own path (`InferenceEngine.generate`) on a container directory, over the real executor's re-plan
(`RuntimeExecutor.replan_between_requests`) with fake components, on both branches. The planner is a stand-in that
records the config it is asked with and tiles the decoder above a size, as Prism does.

What each cell does if the code is wrong: a request at the planned size that plans, or one that keeps the plan of the
request before it (red); the first step run under the old plan, or under a tiling decided at another size (red); a plan
asked while the weights still hold the card (red); a size no plan holds that reaches the first step, or that leaves the
daemon on another plan, cold, or unable to serve the next request (red)."""
import json
import types

import pytest

from neurobrix import branch_door
from neurobrix.serving.engine import InferenceEngine

DEFAULTS = {"height": 480, "width": 720, "num_frames": 49, "guidance_scale": 6.0}
TOPOLOGY = {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}


def _plan(config, strategy="single_gpu", door=None):
    tiled = config.height * config.width > 480 * 720
    return types.SimpleNamespace(
        strategy=strategy, loading_mode="eager", primary_device="cuda:0", kv_cache_plan=None, execution_door=door,
        components={c: types.SimpleNamespace(devices=["cuda:0"], strategy=strategy) for c in ("transformer", "vae")},
        component_tiling={"vae": {"tile": 256}} if tiled else {})


@pytest.fixture(params=["compiled", "triton"])
def daemon(request, tmp_path, monkeypatch):
    mode = request.param
    branch_door.choose(mode)
    for component, config in (("transformer", {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}),
                              ("vae", {"vae_scale_factor": 8, "temporal_compression_ratio": 4})):
        (tmp_path / "components" / component).mkdir(parents=True)
        (tmp_path / "components" / component / "profile.json").write_text(json.dumps({"config": config}))
    (tmp_path / "topology.json").write_text(json.dumps(TOPOLOGY))
    module = branch_door.module("core.runtime", "executor")
    monkeypatch.setattr(module, "_release_device_memory", lambda *a, **k: None)
    InputConfig = branch_door.names("prism", "", "InputConfig")[0]
    log = []

    ex = module.RuntimeExecutor.__new__(module.RuntimeExecutor)
    ex.mode, ex._flow_ctx, ex._persistent_mode, ex.kv_tier = mode, None, True, None
    ex.executors = {c: types.SimpleNamespace(built=0, loaded=True, _persistent=True) for c in ("transformer", "vae")}
    ex._input_synthesizer, ex.strategy = types.SimpleNamespace(plan=None), None
    ex._get_primary_device = lambda: "cuda:0"

    def unload(name):
        if not ex.executors[name]._persistent:
            ex.executors[name].loaded = False

    ex._unload_component_weights = unload
    ex._build_executor = lambda c: types.SimpleNamespace(built=ex.executors[c].built + 1, loaded=False,
                                                         _persistent=ex._persistent_mode, take_the_request_of=lambda _old: None)
    ex._init_strategy = lambda: setattr(ex, "strategy", ex._strategy_name)
    ex.tiled_again = []
    ex._apply_plan_tiling = lambda components=None: ex.tiled_again.append(components)

    def steps(inputs, **_):
        log.append(("step", ex.plan, dict(ex.plan.component_tiling)))
        return {"out": 1}
        yield
    ex.execute_steps = steps

    e = InferenceEngine.__new__(InferenceEngine)
    e.mode, e.model_name, e._hw_profile, e._growth, e._family, e.max_context = mode, "org/m", None, None, "video", None
    e._is_loaded, e._warm_serving, e._device, e._executor, e._topo_path = True, True, "cuda:0", ex, None
    e._accept_slow, e._slow_consent_granted, e._slow_plan_assessment = False, False, None
    e._session, e._agent_kv, e._agent_folds, e.asked, e.log = None, None, [], [], log
    e._container = types.SimpleNamespace(_cache_path=tmp_path)
    e._pkg = types.SimpleNamespace(topology=TOPOLOGY, defaults=DEFAULTS, manifest={"family": "video"})
    e._input_config = InputConfig(height=480, width=720, num_frames=49, batch_size=2, guidance_passes=2, vae_scale=8,
                                  temporal_compression=4)
    e._plan = ex.plan = _plan(e._input_config)
    e.answer = lambda config: _plan(config)

    def solve(hw_profile, config, request=None):
        e.asked.append(config)
        log.append(("solve", [c for c, x in ex.executors.items() if x.loaded]))
        answer = e.answer(config)
        if isinstance(answer, Exception):
            raise answer
        return answer, config
    e._solve_served = solve
    e._gate_slow = lambda plan, hw: None
    monkeypatch.setattr("neurobrix.cli.commands.run.arm_replan", lambda *a, **k: None)
    monkeypatch.setattr("neurobrix.cli.commands.run.compiled_sampler", lambda mode: None)
    monkeypatch.setattr("neurobrix.serving.engine.device_sync", lambda device: None)
    monkeypatch.setattr(branch_door.module("core.runtime", "output_dispatch"), "extract_result", lambda *a, **k: {})
    monkeypatch.setattr(branch_door.module("prism", "slow_plan"), "stamp_plan", lambda plan, hw: types.SimpleNamespace(
        requires_slow_consent=False, strategy_label="fast"))
    return e


@pytest.mark.parametrize("request_", [{}, {"height": 480, "width": 720}, {"num_frames": 49, "cfg": 3.0}])
def test_a_request_at_the_planned_size_plans_nothing(daemon, request_):
    plan = daemon._plan
    daemon.generate(prompt="a wave", **request_)
    assert daemon.asked == [] and daemon._plan is plan
    assert daemon.log == [("step", plan, {})]
    assert all(x.built == 0 and x.loaded for x in daemon._executor.executors.values())


@pytest.mark.parametrize("request_, axes", [
    ({"height": 240, "width": 360}, (240, 360, 49)), ({"num_frames": 81}, (480, 720, 81)),
    ({"height": 960}, (960, 720, 49))])
def test_a_request_of_another_size_is_planned_once_before_its_first_step(daemon, request_, axes):
    daemon.generate(prompt="a wave", **request_)
    (config,) = daemon.asked
    assert (config.height, config.width, config.num_frames) == axes
    assert (config.batch_size, config.vae_scale, config.temporal_compression) == (2, 8, 4), "the other fields are kept"
    (first, held), (second, plan, tiling) = daemon.log
    assert (first, second) == ("solve", "step")
    assert held == [], "the plan was asked while the components still held the card"
    assert plan is daemon._plan is daemon._executor.plan is daemon._executor._input_synthesizer.plan
    assert tiling == ({"vae": {"tile": 256}} if axes[0] > 480 else {}), "the tiling is not the one of this size"


def test_only_what_the_plan_moves_is_rebuilt_and_the_daemon_stays_warm(daemon):
    daemon.generate(prompt="a wave", height=960)
    built = {c: x.built for c, x in daemon._executor.executors.items()}
    assert built == {"transformer": 0, "vae": 1}
    assert daemon._warm_serving and all(x._persistent for x in daemon._executor.executors.values())


def test_each_request_is_sized_from_its_own_words_never_from_the_one_before(daemon):
    daemon.generate(prompt="a wave", height=240, width=360, num_frames=81)
    daemon.generate(prompt="a wave", height=240, width=360, num_frames=81)
    assert len(daemon.asked) == 1, "the size now planned plans nothing"
    daemon.generate(prompt="a wave", height=240, width=360)
    daemon.generate(prompt="a wave")
    assert [(c.height, c.width, c.num_frames) for c in daemon.asked[1:]] == [(240, 360, 49), (480, 720, 49)]


@pytest.mark.parametrize("answer", ["refused", "door"])
def test_a_size_no_plan_holds_is_refused_before_the_first_step(daemon, answer):
    before = daemon._plan, daemon._input_config
    daemon.answer = lambda config: (RuntimeError("the decoder needs 90 GB") if answer == "refused"
                                    else _plan(config, door="the decoder needs 90 GB"))
    with pytest.raises(RuntimeError, match=r"height 2160, width 3840.*nothing ran") as said:
        daemon.generate(prompt="a wave", height=2160, width=3840)
    assert "90 GB" in str(said.value)
    assert [kind for kind, *_ in daemon.log] == ["solve"], "a step ran"
    assert (daemon._plan, daemon._input_config) == before and daemon._executor.plan is before[0]
    assert daemon._executor._persistent_mode and all(x._persistent for x in daemon._executor.executors.values())
    daemon.generate(prompt="a wave")
    assert daemon.log[-1] == ("step", before[0], {}), "the daemon no longer serves its own size"


def test_a_slower_plan_asks_its_consent_before_the_first_step(daemon):
    from neurobrix.core.slow_consent import SlowPlanConsentRequired
    before = daemon._plan

    def gate(plan, hw):
        raise SlowPlanConsentRequired("org/m", types.SimpleNamespace(
            requires_slow_consent=True, strategy_label="layer streaming", estimate_display="no estimate", reason=""))
    daemon._gate_slow = gate
    with pytest.raises(SlowPlanConsentRequired):
        daemon.generate(prompt="a wave", height=960)
    assert [kind for kind, *_ in daemon.log] == ["solve"] and daemon._plan is before


def test_a_decode_session_is_planned_again_only_for_a_larger_batch(daemon):
    """Its plan prices its reach: the size of an image it is shown moves nothing, a batch it was not priced for does."""
    from neurobrix.serving import request_plan
    ask = lambda planned, **params: request_plan.input_config_of(
        params, planned, DEFAULTS, TOPOLOGY, daemon._container._cache_path, True)
    import dataclasses
    assert ask(daemon._input_config, height=64, width=64) is None
    assert ask(dataclasses.replace(daemon._input_config, batch_size=4)) is None
    assert ask(dataclasses.replace(daemon._input_config, batch_size=1)).batch_size == 2


@pytest.mark.parametrize("asked, batch", [({}, None), ({"cfg": 1.0}, None), ({"cfg": 5.0}, 2)])
def test_a_request_that_guides_its_image_tokens_is_planned_at_two_passes(daemon, tmp_path, asked, batch):
    """An image head whose container states the neutral scale is planned at one pass: the request's own scale makes two."""
    import dataclasses
    from neurobrix.serving import request_plan
    (tmp_path / "components" / "gen_head").mkdir()
    (tmp_path / "components" / "gen_head" / "profile.json").write_text(json.dumps(
        {"config": {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"}}))
    topology = {"flow": {"type": "autoregressive_generation",
                         "generation": {"type": "autoregressive_image", "head_component": "gen_head"}}}
    planned = dataclasses.replace(daemon._input_config, batch_size=1, guidance_passes=None)
    config = request_plan.input_config_of(asked, planned, {"guidance_scale": 1.0}, topology, tmp_path, True)
    assert (config and (config.batch_size, config.guidance_passes)) == (batch and (batch, 2))


def test_an_enlarged_picture_is_planned_at_its_own_size(daemon, tmp_path):
    """An upscaler's request names no size: it is its picture's, as its creator hands it to the network."""
    import dataclasses
    from PIL import Image
    from neurobrix.serving import request_plan
    (tmp_path / "manifest.json").write_text(json.dumps({"family": "upscaler"}))
    (tmp_path / "modules" / "processor").mkdir(parents=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({
        "type": "upscaler_image", "exif_transpose": False, "do_rescale": False, "do_pad": True, "pad_size": 16,
        "pad_mode": "reflect", "pad_when_aligned": True, "border_pad": 0, "patches": None}))
    topology = {"flow": {"type": "forward_pass"}}
    (tmp_path / "topology.json").write_text(json.dumps(topology))
    Image.new("RGB", (160, 112)).save(tmp_path / "photo.png")
    planned = dataclasses.replace(daemon._input_config, height=64, width=64, num_frames=None, batch_size=1,
                                  guidance_passes=None)
    ask = lambda config: request_plan.input_config_of(
        {"image_path": str(tmp_path / "photo.png")}, config, {"height": 64, "width": 64}, topology, tmp_path, False)
    config = ask(planned)
    assert (config.height, config.width) == (128, 176)
    assert ask(config) is None, "the size now planned plans nothing"


def test_the_new_plan_is_the_daemon_s_before_the_request_draws(daemon, monkeypatch):
    """The seed goes to the device of the plan the request runs under, and that plan is the daemon's by its first step."""
    seeded, seen = [], []
    monkeypatch.setattr("neurobrix.serving.engine.device_seed", lambda device, seed: seeded.append((device, seed)))
    steps = daemon._executor.execute_steps

    def watched(inputs, **kwargs):
        seen.append(daemon._plan is daemon._executor.plan)
        return (yield from steps(inputs, **kwargs))
    daemon._executor.execute_steps = watched

    def moved(config):
        plan = _plan(config)
        plan.primary_device = "cuda:1"
        return plan
    daemon.answer = moved
    daemon.generate(prompt="a wave", height=960, seed=7)
    assert seeded == [("cuda:1", 7)] and seen == [True]


def test_a_decode_session_gives_its_histories_back_before_it_is_planned_again(daemon):
    """The caches kept between requests hold the card and the executors the new plan rebuilds."""
    daemon._plan.kv_cache_plan = types.SimpleNamespace()
    daemon._session = types.SimpleNamespace(clear=lambda: daemon.log.append("history"))
    daemon._agent_kv, daemon._agent_folds = object(), [1]
    daemon._executor.release_kept_kv_caches = lambda: daemon.log.append("kept caches")
    daemon._input_config.batch_size = 1
    daemon._plan_for({})
    assert daemon.log[:2] == ["history", "kept caches"] and daemon.log[2][0] == "solve"
    assert daemon._agent_kv is None and daemon._agent_folds == []


def test_what_the_plan_moves_is_tiled_again_and_its_kept_size_forgotten(daemon, monkeypatch):
    """The op tiling of the new plan, and on the Triton branch the slab size kept on disk for the former one."""
    forgotten = []
    monkeypatch.setattr("neurobrix.triton.replay.retire_component_size_cache", forgotten.append)
    daemon.generate(prompt="a wave", height=960)
    assert daemon._executor.tiled_again == [{"vae"}]
    assert forgotten == (["vae"] if daemon.mode == "triton" else [])
