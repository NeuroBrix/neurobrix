"""A serving daemon keeps the streamed pieces its plan holds in host RAM (`layer_stream_host_held`) between requests,
whether or not the card part is kept warm; it gives them back only at the model's unload, the daemon's stop (which
unloads) or a re-plan. A one-shot run still gives them back with their component.

The card part follows the daemon's warm rule unchanged: `host_partial` (a streamed plan holding some pieces in host
RAM) is outside `WARM_RESIDENCY_TIERS` and served cold, as `disk_stream` was for the same plan before it held any -
its card-held pieces leave at the end of each request; the host tier stays by its own rule
(`StrategyContext.keep_host_tier`, set from `RuntimeExecutor.keep_host_tier` by the daemon).

Before: a cold request's release (`_release_cold_request`, the base's `cleanup`) uninstalled the component and freed
its host tier, so every request read the held pieces from the container again; a re-plan dropped the old strategy with
its host tier still held (the RAM waited for a collection, and Prism re-planned on the RAM free without it); and
`host_partial` was a warm tier. Both twins, no card."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from neurobrix.core.state.residency_tier import WARM_RESIDENCY_TIERS, ResidencyPlan


@pytest.fixture(params=["pytorch", "triton"])
def side(request):
    return request.param


class Piece:
    """A segment executor that counts its container reads (the `GraphExecutor.load_weights(host_held=)` contract)."""

    def __init__(self, i, reads):
        self._dag = {"ops": {f"op{i}": {"output_tensor_ids": [f"t{i}"]}}, "segment_input_names": [f"t{i - 1}"],
                     "segment_index": i, "tensors": {}}
        self.i, self.reads, self._weights_loaded = i, reads, False

    def load_weights(self, nbx_path, component, host_held=None):
        if host_held is None or host_held.host is None:
            self.reads[self.i] = self.reads.get(self.i, 0) + 1
        if host_held is not None and host_held.host is None:
            host_held.keep({"w": bytes(16)}, 16, None)
        self._weights_loaded = True

    def unload_weights(self):
        self._weights_loaded = False

    def release_run_tensors(self):
        pass

    def protect_tensor_id(self, tid):
        pass

    def run(self, feed, *a, **k):
        return {f"t{self.i}": feed[f"t{self.i - 1}"] + 1}

    def tensors_of_last_run(self, tids):
        return {}


def _held(tier):
    return sum(p.nbytes for p in tier.pieces.values())


def _strategy(side, keep):
    LS = importlib.import_module(f"neurobrix.{side}.strategies.layer_streaming").LayerStreamingStrategy
    s = LS.__new__(LS)
    s.context = SimpleNamespace(layer_resident={"lm": frozenset()}, layer_swapped=frozenset(), layer_segments={},
                                layer_host_held={"lm": {"pieces": [0, 1], "bytes": 32, "pinned": [], "pinned_bytes": 0}},
                                cpu_ram_mb=64 * 1024, component_executors={}, topology={}, keep_host_tier=keep)
    s._produced, s._last_read, s._host_tiers, s.failed_pieces = {}, {}, {}, {}
    s._nbx_path = lambda name: "/nowhere"
    reads = {}
    pieces = [Piece(i + 1, reads) for i in range(3)]          # 0 and 1 held in host RAM, 2 from the container
    s._segment_executors, s._installed_pieces = {"lm": pieces}, {}
    return s, pieces, reads


def _request(s, pieces):
    base = SimpleNamespace(_dag={"output_tensor_ids": [f"t{len(pieces)}"], "tensors": {}}, _persistent_tensor_ids=())
    s._run_pieces("lm", base, pieces, {"t0": 0})
    s.uninstall_for_executor("lm", None)         # the end of a cold request (`_release_cold_request`, `cleanup`)


def test_the_strategy_context_says_whether_the_host_tier_is_kept(side):
    ctx = importlib.import_module(f"neurobrix.{side}.strategies.base").StrategyContext
    assert ctx.__dataclass_fields__["keep_host_tier"].default is False          # a one-shot run gives them back


def test_a_daemon_reads_its_host_held_pieces_once_over_three_cold_requests(side):
    if side == "pytorch":
        pytest.importorskip("torch")
    s, pieces, reads = _strategy(side, keep=True)
    for _ in range(3):
        _request(s, pieces)
    assert reads == {1: 1, 2: 1, 3: 3}, reads                # held: once; streamed from the container: every request
    assert _held(s._host_tier("lm")) == 32
    s.release_host_tier("lm")                                # the model's unload, the daemon's stop, a re-plan
    assert _held(s._host_tier("lm")) == 0


def test_a_one_shot_run_still_gives_them_back_with_the_component(side):
    if side == "pytorch":
        pytest.importorskip("torch")
    s, pieces, reads = _strategy(side, keep=False)
    _request(s, pieces)
    assert _held(s._host_tier("lm")) == 0
    _request(s, pieces)
    assert reads == {1: 2, 2: 2, 3: 2}, reads


def test_release_host_tiers_gives_back_every_component_s(side):
    if side == "pytorch":
        pytest.importorskip("torch")
    from neurobrix import branch_door as _branch_door
    RuntimeExecutor = _branch_door.module("core.runtime", "executor",
                                          mode="compiled" if side == "pytorch" else "triton").RuntimeExecutor
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    released = []
    ex.strategy = SimpleNamespace(release_host_tier=released.append)
    ex.executors = {"text_encoder": object(), "lm": object()}
    ex.release_host_tiers()
    assert sorted(released) == ["lm", "text_encoder"]
    ex.strategy = SimpleNamespace()                         # a strategy that holds none: nothing to give back
    ex.release_host_tiers()


def test_a_re_plan_gives_the_host_tier_back_before_prism_reads_the_free_ram(side):
    """A device out-of-memory at a component re-plans (`_replan_after_oom`: every component unloaded, Prism asked
    again, the strategy replaced): the old plan's host-held pieces are given back first."""
    if side == "pytorch":
        pytest.importorskip("torch")
    from neurobrix import branch_door as _branch_door
    RuntimeExecutor = _branch_door.module("core.runtime", "executor",
                                          mode="compiled" if side == "pytorch" else "triton").RuntimeExecutor
    from neurobrix.core.runtime.replan import Replan
    log, calls = [], []
    ex = RuntimeExecutor.__new__(RuntimeExecutor)
    ex.strategy = SimpleNamespace(release_host_tier=lambda c: log.append(("release_host_tier", c)))
    ex.executors = {"lm": object()}
    ex._completed, ex._replanned = set(), set()
    ex.replan = Replan(is_device_oom=lambda e: True, record_growth=lambda: None, solve=lambda: None)

    def call(comp, phase, ts):
        calls.append(comp)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return "out"
    ex._execute_component_call = call
    ex._replan_after_oom = lambda comp, failure, *_demand: log.append(("re-plan", comp))
    assert ex._execute_component("lm", "forward", None) == "out"
    assert log == [("release_host_tier", "lm"), ("re-plan", "lm")], log


def _engine(tier):
    from neurobrix.serving.engine import InferenceEngine
    eng = object.__new__(InferenceEngine)
    rp = ResidencyPlan(residency_tier=tier, vram_budget_mb=12288.0, host_pinned_budget_mb=48000.0,
                       peer_spill_allowed=False, interconnect_bandwidth_gbps=0.0, prefetch_depth=1, reason="test")
    eng._plan = SimpleNamespace(strategy="layer_streaming", loading_mode="lazy", residency_plan=rp, components={})
    return eng


def test_host_partial_is_served_cold_for_its_card_part():
    assert "host_partial" not in WARM_RESIDENCY_TIERS and "disk_stream" not in WARM_RESIDENCY_TIERS
    eng = _engine("host_partial")
    assert eng._resolve_warm_serving(eng._plan) is False
    assert _engine("host_pinned")._resolve_warm_serving(_engine("host_pinned")._plan) is True


def test_a_cold_request_drops_the_card_part_and_keeps_the_host_tier(side):
    if side == "pytorch":
        pytest.importorskip("torch")
    s, pieces, reads = _strategy(side, keep=True)
    base = SimpleNamespace(_dag={"output_tensor_ids": [f"t{len(pieces)}"], "tensors": {}}, _persistent_tensor_ids=())
    s._run_pieces("lm", base, pieces, {"t0": 0})
    eng = _engine("host_partial")
    eng._warm_serving = eng._resolve_warm_serving(eng._plan)
    lm = SimpleNamespace(unload_weights=lambda: None, _weights_loaded=True, _devices_computed=True)
    eng._executor = SimpleNamespace(strategy=s, executors={"lm": lm})
    eng._release_cold_request()
    assert lm._weights_loaded is False                       # the card part: released, as a cold plan's is
    assert _held(s._host_tier("lm")) == 32             # the host tier: kept for the next request


def test_unload_gives_the_host_tier_back_after_the_components():
    from neurobrix.serving.engine import InferenceEngine
    import neurobrix.serving.engine as S
    log = []
    eng = object.__new__(InferenceEngine)
    eng._device = "cpu"
    eng._executor = SimpleNamespace(executors={"lm": SimpleNamespace(_persistent=True)},
                                    _unload_component_weights=lambda c: log.append(("unload", c)),
                                    release_host_tiers=lambda: log.append("release_host_tiers"),
                                    release_kept_kv_caches=lambda: log.append("release_kept_kv_caches"),
                                    hold_components=lambda persistent: None)
    kept, S.device_empty_cache = S.device_empty_cache, lambda device: None
    try:
        eng.unload()
    finally:
        S.device_empty_cache = kept
    assert log == [("unload", "lm"), "release_host_tiers", "release_kept_kv_caches"], log
