"""Card-less unit tests for TritonAudioEngine residency and warm-cache Replay fast-start."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.triton import replay
from neurobrix.triton.flow.audio import TritonAudioEngine


def _make_audio_flow(loading_mode: str, persistent_mode: bool = False):
    unloads = []
    ctx = SimpleNamespace(
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
        plan=SimpleNamespace(loading_mode=loading_mode),
        connections_index={"decoder": {"x": ["x"]}},
        variable_resolver=SimpleNamespace(resolved={"x": object()}),
        pkg=SimpleNamespace(topology={"components": {"decoder": {"inputs": [{"name": "x"}]}}}),
        executors={"decoder": SimpleNamespace()},
    )
    flow = TritonAudioEngine.__new__(TritonAudioEngine)
    flow.ctx = ctx
    flow._ensure_weights_loaded = lambda c: None
    flow._execute_component = lambda c, m, s: None
    flow._unload_component_weights = lambda c: unloads.append(c)
    return flow, unloads


def test_audio_flow_skips_unload_when_eager_and_deduplicates_release(monkeypatch):
    import neurobrix.triton.flow.audio as audio_mod
    monkeypatch.setattr(audio_mod, "_is_tensor", lambda v: True)

    flow_eager, unloads_eager = _make_audio_flow("eager")
    flow_eager._try_chunked_forward = lambda c: False
    flow_eager._execute_forward_stage({"component": "decoder"})
    assert unloads_eager == []

    flow_lazy, unloads_lazy = _make_audio_flow("lazy")
    flow_lazy._try_chunked_forward = lambda c: False
    flow_lazy._execute_forward_stage({"component": "decoder"})
    assert unloads_lazy == ["decoder"]


class _FakeSeq:
    dag = {"component_name": "decoder"}
    device_idx = 0
    _is_multi_device = False
    _replay_ineligible = False
    _op_uid_interceptors = {}
    _op_interceptors = {}
    _num_weights = 0
    _num_inputs = 0
    _arena = []
    _symbol_resolver = None
    _invariant = None
    _ops = []

    def _run_single_device(self, skip_kills, cb):
        return None


def test_replay_warmstart_records_on_pass1_when_autotune_seeded(monkeypatch):
    seq = _FakeSeq()
    monkeypatch.setattr(replay, "ENABLED", True)
    monkeypatch.setattr(replay, "_install_seams", lambda: None)
    monkeypatch.setattr(replay, "_load_slab_size", lambda s, sig: 4096)
    monkeypatch.setattr(replay, "_seed_autotune_once", lambda: None)
    monkeypatch.setattr(replay.FP, "room_for", lambda dev, sb, vb: (True, 1 << 30))

    class _FakeSlab:
        shortfall = 0
        size = 4096
        def retire(self): pass

    monkeypatch.setattr(replay.FP, "slabs", lambda sb, dev, hw: (_FakeSlab(), {}))
    recorded = []
    monkeypatch.setattr(replay.FP, "record", lambda fn, slab, others: (recorded.append(1) or [], None, None))
    class _FakeFrozenPlan:
        def __init__(self, *a, **k):
            self.launches = 0
            self.actions = 0
            self.frozen_inputs = ()
            self.extra_scan = ()
        def replay(self, arena):
            return None
        def hand_out_outputs(self, arena):
            return None
    monkeypatch.setattr(replay, "FrozenPlan", _FakeFrozenPlan)

    # With _AT_SEEDED_COUNT == 0: pass 1 runs eager warmup (no FP.record).
    seq.__dict__.pop("_replay_plans", None)
    monkeypatch.setattr(replay, "_AT_SEEDED_COUNT", 0)
    assert replay.maybe_run(seq, False, None) is True
    assert len(recorded) == 0

    # With _AT_SEEDED_COUNT > 0: pass 1 enters FP.record directly.
    seq.__dict__.pop("_replay_plans", None)
    monkeypatch.setattr(replay, "_AT_SEEDED_COUNT", 18)
    assert replay.maybe_run(seq, False, None) is True
    assert len(recorded) == 1
