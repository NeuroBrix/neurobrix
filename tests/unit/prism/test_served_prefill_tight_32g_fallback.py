"""A served omni model whose plan fits an idle 32 GB card is served there, on both engines.

`serve --triton` of MiniCPM-o-4_5 on an empty V100-32GB was refused (2026-12-30): its `single_gpu` plan holds 30 903 MB
(20 325 of weights, 6 331 for the dearest activation, 4 248 of cache) and the execution door read 33 924, the
activations of components that run one after another added up. The plan made again on what was free was the same plan,
read the same way, and the refusal named "0 MB taken by other applications" as what filled the card.

What this test does if the code is wrong: the price cells fail when an eager plan is read at the sum of its phase's
activations, when its cache is left out or counted twice, when a component the request never loads is counted, or when a
tiled or streamed component is read whole (CogVideoX, Allegro: a decoder cut into tiles inside a `single_gpu` plan); the
growth cell when the shortfall leaves out what the door refused on; the wording cells when an application is blamed for
0 MB; the served cells when the door refuses the plan of the real container, or lets through one that does not fit.
"""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from neurobrix.core.slow_consent import busy_words
from tests.unit.prism._pinned_machine import (V100_32GB, container_root, no_door, pin_dedicated_card, pin_host,
                                              pin_no_calibration, profile)

MIB = 1024 * 1024
BRANCHES = ("pytorch", "triton")
MODEL = "MiniCPM-o-4_5"
CARD = NS(device_string="cuda:0", spec=NS())
FREE_MB = 32192.0


def _module(branch, name):
    return importlib.import_module(f"neurobrix.{branch}.prism.{name}")


def _solver(branch):
    """A solver whose card facts are the cells' own: the figures are the components', as written."""
    s = _module(branch, "solver").PrismSolver()
    s._lm_component_name = "decoder"
    s._live_activation_mb = lambda m, *dev: m.activation_bytes / MIB
    s._classify_lifecycle = lambda c: (["decoder"], ["vision", "voice"])
    s._unloaded_by_request = lambda c: {"unused"}
    s._estimate_kv_cache_bytes = lambda c: 100 * MIB
    s._phase_peak = lambda c, held, carry=False: sum(held.values())
    s._held_as_planned_mb = lambda c, n, m, dev, a, tiling=None, stream=None, **k: (
        m.weight_bytes / MIB + ((tiling or stream)["mb"] if (tiling or stream) else m.activation_bytes / MIB))
    return s


def _plan(branch, strategy="single_gpu", **cut):
    mem = _module(branch, "solver").ComponentMemory
    parts = {"decoder": mem("decoder", 16000 * MIB, 6431 * MIB, 0),      # the cache's estimate, 100, sits inside
             "vision": mem("vision", 2325 * MIB, 3021 * MIB, 0), "voice": mem("voice", 2000 * MIB, 900 * MIB, 0),
             "unused": mem("unused", 5000 * MIB, 9000 * MIB, 0)}
    return NS(strategy=strategy, component_memory=parts, kv_cache_plan=NS(memory_bytes=4248 * MIB),
              components={n: NS(strategy="single_gpu", devices=["cuda:0"]) for n in parts},
              component_tiling=cut.get("tiling"), component_stream=cut.get("stream"))


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_eager_plan_is_read_at_its_weights_its_dearest_activation_and_its_cache(branch):
    s, plan = _solver(branch), _plan(branch)
    assert s._on_demand_peak_mb(plan, None, CARD) == 20325 + 6331 + 4248 < FREE_MB


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_eager_plan_under_the_lifecycle_holds_one_pass_at_a_time(branch):
    s, plan = _solver(branch), _plan(branch, "single_gpu_lifecycle")
    assert s._on_demand_peak_mb(plan, None, CARD) == 16000 + max(6331, 2325 + 3021) + 4248
    plan.component_memory["vision"].weight_bytes = 9000 * MIB             # a released encoder dearer than the loop
    assert s._on_demand_peak_mb(plan, None, CARD) == 16000 + (9000 + 3021) + 4248


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("kind", ["tiling", "stream"])
def test_a_component_cut_into_tiles_or_chunks_is_read_at_one_of_them(branch, kind):
    s, plan = _solver(branch), _plan(branch, **{kind: {"vision": {"mb": 700}}})
    plan.component_memory["vision"].activation_bytes = 21214 * MIB
    assert s._on_demand_peak_mb(plan, None, CARD) == 20325 + 6331 + 4248
    getattr(plan, f"component_{kind}")["vision"]["mb"] = 7000             # one tile dearer than the decoder's own
    assert s._on_demand_peak_mb(plan, None, CARD) == 20325 + 7000 + 4248


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_plan_that_loads_on_demand_keeps_its_phase_s_figure(branch):
    s, plan = _solver(branch), _plan(branch, "lazy_sequential")
    want = sum((m.weight_bytes + m.activation_bytes) / MIB for m in plan.component_memory.values())
    assert s._on_demand_peak_mb(plan, None, CARD) == want


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_shortfall_counts_the_growth_the_door_refused_on(branch, monkeypatch):
    s, plan, module = _solver(branch), _plan(branch), _module(branch, "solver")
    no_door(monkeypatch)
    monkeypatch.setattr(module, "growth_held_back_mb", lambda *a: 242.0)
    s._effective_capacity_mb, s._runtime_growth_fact = (lambda d: FREE_MB), (lambda spec: (242.0, "measured"))
    dev = NS(device_string="cuda:0", spec=NS(has_unified_memory=False), capacity_mb=32501.0, live_free_mb=FREE_MB,
             live_held_mb=0.0, budget_note="")
    assert not s._shut_door(plan, dev, FREE_MB - 242, "cuda:0")
    assert s._shut_door(plan, dev, FREE_MB - 100, "cuda:0")
    assert plan.execution_door_mb["planned_mb"] - plan.execution_door_mb["free_mb"] == 142


@pytest.mark.parametrize("held", [0.0, 0.4])
def test_no_application_is_blamed_for_nothing(held):
    who, close = busy_words(held)
    assert "0 MB" not in who and "taken" not in who and close == ""


def test_an_application_that_holds_memory_is_named_with_the_way_out():
    who, close = busy_words(1500.0)
    assert "1500 MB taken by other applications" in who and "close an application" in close


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_refused_re_plan_blames_no_application_for_nothing(branch):
    refusal = RuntimeError("no plan")
    need = ("single_gpu", (33924.0, FREE_MB, "on cuda:0"), refusal, False) if branch == "triton" else (refusal,)
    refused = lambda held: str(_module(branch, "slow_plan").busy_refusal("the door", held, *need))
    assert "taken by other applications" not in refused(0.0) and "1500 MB taken by other applications" in refused(1500.0)


# --- the real container, through the whole solve ---------------------------------------------------------------------

def _served(monkeypatch, branch, driver_total_mb=32501):
    root = container_root(MODEL)
    from neurobrix.nbx import NBXContainer
    from neurobrix.serving.engine import InferenceEngine
    mode = "triton" if branch == "triton" else "compiled"
    no_door(monkeypatch)
    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "the rack's host")
    pin_dedicated_card(monkeypatch, driver_total_mb, 309, "an empty V100-32GB")
    container = NBXContainer.load(str(root))
    cache = Path(container.cache_path)
    engine = InferenceEngine(str(root), MODEL, mode=mode)
    engine._topo_path = cache / "topology.json"
    defaults = cache / "runtime" / "defaults.json"
    request = engine._served_input_config(container.get_manifest() or {},
                                          json.loads(defaults.read_text()) if defaults.exists() else {}, cache)
    return _module(branch, "served_prefill").solve_served(
        container, profile(V100_32GB, _module(branch, "loader")), request, mode=mode)[0]


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_omni_model_is_served_whole_on_an_empty_32g_card(branch, monkeypatch):
    plan = _served(monkeypatch, branch)
    assert plan.strategy == "single_gpu" and not getattr(plan, "execution_door", None)
    assert getattr(plan, "busy_replan", None) is None, "nothing else is on the card: the first plan stands"
    held = sum(m.weight_bytes for n, m in plan.component_memory.items()) / MIB + plan.kv_cache_plan.memory_bytes / MIB
    assert held < FREE_MB
