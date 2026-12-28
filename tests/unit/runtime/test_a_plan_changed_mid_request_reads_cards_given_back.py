"""A diffusion run measures its denoiser's precision on its first steps, then has Prism plan again. The first plan's pieces
and the allocator's pool were still on the card: Prism read 16 GB of this process as somebody else's, moved the model to the
other card, and only the measured component was rebuilt there (Wan2.2-I2V, two 16 GB cards). The plan is asked on cards
given back, beside what stays live, and every component it executes otherwise is rebuilt."""
import types

import pytest

from neurobrix import branch_door
from neurobrix.core.runtime import replan as rp
from neurobrix.core.runtime.replan import GraphReloadMixin, Replan, reload_component_contract

COMPONENTS = ("text_encoder", "transformer", "transformer_2", "vae")


def _plan(strategy="layer_streaming", cards=None, **own):
    cards = {**{c: "cuda:0" for c in COMPONENTS}, **(cards or {})}
    return types.SimpleNamespace(
        strategy=strategy, loading_mode="lazy", kv_cache_plan=None, layer_stream_graph={"transformer": "measured"},
        operation_split={}, components={c: types.SimpleNamespace(device=d, strategy=own.get(c)) for c, d in cards.items()})


class Executor:
    family, _persistent = "diffusion", False

    def __init__(self, name, device, log):
        self.name, self.device, self.log = name, device, log
        self._runtime_height = self._runtime_width = None

    def source_graph(self):
        return {}

    def compute_dtype_name(self):
        return "float16"

    def set_runtime_resolution(self, height, width):
        self._runtime_height, self._runtime_width = height, width

    take_the_request_of = GraphReloadMixin.take_the_request_of

    def unload_for_replan(self):
        self.log.append(("pieces", self.name))

    def reload_from_source_graph(self):
        self.log.append(("in place", self.name))


@pytest.fixture(params=["compiled", "triton"])
def run(request, monkeypatch):
    branch_door.choose(request.param)
    module = branch_door.module("core.runtime", "executor")
    log = []
    ex = module.RuntimeExecutor.__new__(module.RuntimeExecutor)
    ex.mode, ex.pkg, ex._persistent_mode, ex._flow_ctx, ex._stream_runtime = request.param, None, False, None, {}
    ex.log, ex.plan = log, _plan()
    ex.executors = {c: Executor(c, "cuda:0", log) for c in COMPONENTS}
    ex._input_synthesizer = types.SimpleNamespace(plan=ex.plan)
    ex.strategy = types.SimpleNamespace(release_host_tier=lambda c: log.append(("host", c)))
    ex._unload_component_weights = lambda c: log.append(("weights", c))
    ex._init_strategy = lambda: None
    ex._apply_plan_tiling = lambda components: log.append(("tiling", sorted(components)))
    ex._build_executor = lambda c: log.append(("built", c)) or Executor(c, ex.plan.components[c].device, log)
    monkeypatch.setattr(module, "_release_kept_kv_caches_of", lambda _rt: 0)
    monkeypatch.setattr(module, "_release_device_memory",
                        lambda *a, **_k: log.append(("card", a[1] if request.param == "triton" else a[0])))
    live = {"cuda:0": 174.0}
    if request.param == "triton":
        monkeypatch.setattr(module, "live_on_cards", lambda _devices: log.append("live") or dict(live))
        from neurobrix.triton import replay
        monkeypatch.setattr(replay, "retire_component_size_cache", lambda c: log.append(("retired", c)))
    else:
        ex._live_on_the_cards = lambda: log.append("live") or dict(live)
    monkeypatch.setattr(rp, "_cut_on_another_graph", lambda *_a: True)

    def calibrated(new, component="transformer", refused=None):
        """The end of `component`'s precision measurement, Prism answering `new`."""
        def solve(**facts):
            log.append(("solve", facts))
            if refused is not None:
                raise refused
            return new
        ex.replan = Replan(is_device_oom=None, record_growth=None, solve=solve)
        reload_component_contract(ex, component, None, warm=ex._persistent_mode)
    ex.calibrated = calibrated
    return ex


def _said(log, what):
    return [e[1] for e in log if isinstance(e, tuple) and e[0] == what]


def test_the_same_plan_rebuilds_nothing_and_reloads_in_place(run):
    before = dict(run.executors)
    run.calibrated(_plan())
    assert run.executors == before and not _said(run.log, "built")
    assert _said(run.log, "in place") == ["transformer"]
    assert run.log[-1] == ("tiling", ["transformer"])


def test_prism_is_asked_once_the_cards_are_given_back_and_told_what_stays_live(run):
    run.executors["vae"].device = "cuda:1"
    run.calibrated(_plan())
    asked = next(i for i, e in enumerate(run.log) if e[0] == "solve")
    given = run.log[:asked]
    assert _said(run.log, "solve") == [{"live_before": {"cuda:0": 174.0}}]
    for what in ("weights", "pieces", "host"):
        assert _said(given, what) == list(COMPONENTS)
    assert _said(given, "card") == ["cuda:0", "cuda:1"]
    assert given[-1] == "live"
    assert max(i for i, e in enumerate(given) if e[0] in ("weights", "pieces", "host")) < given.index(("card", "cuda:0"))


def test_every_component_the_new_plan_moves_is_rebuilt_at_the_request_s_size(run):
    for c in COMPONENTS:
        run.executors[c].set_runtime_resolution(480, 832)
    run.executors["vae"]._runtime_width = None
    new = _plan("lazy_sequential", {c: "cuda:1" for c in COMPONENTS})
    run.calibrated(new)
    assert run.plan is new and run._input_synthesizer.plan is new
    assert _said(run.log, "built") == list(COMPONENTS) and not _said(run.log, "in place")
    assert {e.device for e in run.executors.values()} == {"cuda:1"}
    assert [(e._runtime_height, e._runtime_width) for e in run.executors.values()] == [(480, 832)] * 3 + [(None, None)]


@pytest.mark.parametrize("changed", ["transformer", "vae"])
def test_one_component_executed_otherwise_is_the_only_one_rebuilt(run, changed):
    before = dict(run.executors)
    run.calibrated(_plan(**{changed: "zero3"}))          # the transformer is the one measured, whichever changes
    assert _said(run.log, "built") == [changed]
    assert [c for c in COMPONENTS if run.executors[c] is not before[c]] == [changed]
    assert _said(run.log, "in place") == ([] if changed == "transformer" else ["transformer"])


@pytest.mark.parametrize("warm", [False, True])
def test_a_refusal_or_the_same_plan_gives_the_persistence_back(run, warm):
    run._persistent_mode = warm
    run.calibrated(_plan())
    assert run._persistent_mode is warm
    with pytest.raises(RuntimeError, match="refused"):
        run.calibrated(None, refused=RuntimeError("refused"))
    assert run._persistent_mode is warm and all(e._persistent is warm for e in run.executors.values())


def test_a_component_that_loads_as_planned_asks_prism_nothing(run, monkeypatch):
    monkeypatch.setattr(rp, "_cut_on_another_graph", lambda *_a: False)
    run.calibrated(_plan("lazy_sequential"))
    assert run.log == [("in place", "transformer"), ("tiling", ["transformer"])]


@pytest.mark.parametrize("warm", [False, True])
def test_a_served_model_says_so_to_the_plan_asked_again(run, monkeypatch, warm):
    run._persistent_mode, asked = warm, []
    monkeypatch.setattr(rp, "reload_component_contract", lambda _rt, c, *_a, **facts: asked.append((c, facts)))
    run.reload_component_contract("transformer")
    assert asked == [("transformer", {"warm": warm})]
