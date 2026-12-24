"""A Triton run measures its precision record as a PyTorch run does (RED_LINES A.3: the triton/ brick mirrors its twin):
its request names the stimulus the record carries (`calibration.measure_request`), each decode step of its flow is
counted as one (`TritonLMSession` sets the executor's `decode_step`, the sequence counts the pass with it), and every
compiled run ends through the shared `calibration.end_of_run`, so the census settles at the first decode step that adds
no op and its record is written there, in the Triton branch's part of the store.

The Dell's finding (2026-12-21): a Triton record carried `stimulus: {}` and 0 decode steps, and was written only at the
end of the request, where the PyTorch twin's (tests/unit/dtype/test_the_first_conservative_run_measures_its_precision_record.py,
`test_the_census_stops_at_the_first_decode_step_that_adds_no_op_and_writes_the_record_there`) names its stimulus, counts
2 decode steps and settles.

Card-less and torch-free: the real request start, session, compiled run, sequence pass and shared calibration; only
the op loop (what a run observes, handed to the census as `triton/range_census.observe` does), the device selection and
the tensor container are stand-ins.

What this test would do if the code were wrong: a record with no stimulus, 0 decode steps, or not written at the
settling step (red); a verify step not counted as a decode step (red)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix import branch_door
from neurobrix.core.dtype import calibration as cal

MODEL, COMPONENT = "ModelM", "model"
REQUEST = {"global.prompt": "a stimulus", "global.max_tokens": 8, "global.seed": 1, "global.image": [0.0]}
PREFILL_OPS = ("op_add", "op_norm", "op_mul")
DECODE_OPS = PREFILL_OPS + ("op_sq",)          # a decode-only op: first observed on decode step 1


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    """The store under tmp, no session left behind; the process runs the Triton branch (reset by tests/conftest.py)."""
    branch_door._CHOSEN[0] = "triton"
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    monkeypatch.setattr(cal, "_ACTIVE", None)
    monkeypatch.setattr(cal, "_EVERY", False, raising=False)
    monkeypatch.setattr(cal, "_DECODING", set())
    monkeypatch.delenv("NBX_ACTIVATIONS_FP16_SAFE", raising=False)
    monkeypatch.setenv("NBX_LAZY_BIND", "0")


def _container(tmp_path) -> str:
    cache = tmp_path / "cache" / MODEL
    cache.mkdir(parents=True)
    (cache / "manifest.json").write_text(json.dumps({"model_name": MODEL, "family": "llm"}), encoding="utf-8")
    return str(cache)


def _dag():
    ops = {uid: {"op_type": "aten::mul", "input_tensor_ids": [], "output_tensor_ids": []} for uid in DECODE_OPS}
    return {"component_name": COMPONENT, "ops": ops, "execution_order": list(ops), "tensors": {}}


def _sequence(monkeypatch, observes):
    """The Triton branch's compiled sequence of the component, its op loop a stand-in that hands the census what the
    run observes (`observes()`: the op uids of this run)."""
    import neurobrix.triton.sequence as S
    from nbxtensor import DType
    monkeypatch.setattr(S, "invalidate_device_cache", lambda: None)
    monkeypatch.setattr(S, "_nbx_device", SimpleNamespace(select_for_launch=lambda idx: None))
    monkeypatch.setattr(S._replay, "ENABLED", False)
    seq = object.__new__(S.TritonSequence)
    seq.dag, seq.device_idx, seq._is_multi_device, seq._invariant = {"component_name": COMPONENT}, 0, False, None
    seq._compute_dtype, seq._activations_fp16_safe, seq._dtype_engine = DType.float16, False, None

    def op_loop(skip_kills, pre_op_callback):
        census = cal.active_census(COMPONENT)
        for uid in observes() if census is not None else ():
            census.observe_host(uid, 30.0, False)
    seq._run_single_device = op_loop
    seq.bind_weights = seq.bind_inputs = seq.bind_symbols = seq.defer_inputs = lambda *a: None
    seq.gather_outputs = lambda: {}
    return seq


class _Executor:
    """The component's graph executor as `_run_triton_compiled` reads it (the Triton branch's half of GraphExecutor)."""
    decode_step = False

    def __init__(self, cache, seq):
        self._cache_path, self._component_name, self.mode, self._triton_seq = cache, COMPONENT, "triton", seq
        self._fp32_constants_bound, self._pre_op_callback, self._persistent_pre_op_callback = True, None, None
        self._weights, self._parked_inputs, self.flags, self.kills = {}, {}, [], []

    def _ensure_triton_compiled(self, device_idx):
        pass

    def _drop_handed_inputs(self, input_map=None):
        pass

    def run(self, run_inputs, skip_kills=False):
        from neurobrix.triton.core.runtime.graph_executor_triton import _run_triton_compiled
        self.flags.append(self.decode_step)
        self.kills.append(skip_kills)
        return _run_triton_compiled(self, {}, 0, skip_kills)

    def get_hidden_states(self, expected_hidden_dim=None, expected_batch_size=None):
        return _Host(np.zeros((1, 1, 4), dtype=np.float32))


class _Host:
    """A tensor stand-in on the host: the session only reads its shape and hands it on."""

    def __init__(self, a):
        self.a = np.asarray(a)

    @classmethod
    def from_numpy(cls, a, *args, **kwargs):
        return cls(a)

    shape = property(lambda self: self.a.shape)
    ndim = property(lambda self: self.a.ndim)


class _Cache:
    def update_position_offset(self):
        pass

    def get_cache_len(self):
        return 5


def _session(monkeypatch, executor, kv=None):
    import neurobrix.triton.session as sess
    monkeypatch.setattr(sess, "_nbx_device", SimpleNamespace(select=lambda idx: None))
    monkeypatch.setattr(sess, "Tensor", _Host)
    s = object.__new__(sess.TritonLMSession)
    s.kv_wrapper, s.recurrent_state, s.uses_absolute_position, s.device_idx = kv or _Cache(), None, False, 0
    s.uses_embeds, s.graph_inputs, s.hidden_dim = False, {"input_ids"}, 4
    s._add_visual_stubs = lambda run_inputs: None
    s._lift_positions = lambda a: a
    s.executor = executor
    return s


class _StopAfterTheStimulus(Exception):
    pass


def _start_request(cache, request=REQUEST):
    """The Triton runtime executor's start of a request on the container at `cache`, up to its defaults (where it
    stops, as a request whose setup fails there would): the request's own stimulus, as its start filled it."""
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor

    def stop(inputs):
        raise _StopAfterTheStimulus
    me = SimpleNamespace(mode="triton", _container_identity=lambda: cache, _prepare_defaults=stop, _arm_user_lora=lambda *_a: None, _disarm_user_lora=lambda: None)
    stimulus = {}
    with pytest.raises(_StopAfterTheStimulus):
        next(RuntimeExecutor._request_units(me, None, dict(request), None, None, stimulus))
    return stimulus


def test_a_triton_measuring_request_counts_its_decode_steps_names_its_stimulus_and_settles(tmp_path, monkeypatch):
    from neurobrix.core.runtime import precision_contract as pc
    cache = _container(tmp_path)
    run_ops = [PREFILL_OPS]
    ex = _Executor(cache, _sequence(monkeypatch, lambda: run_ops[0]))
    # the load: the Triton compile's resolve site (`precision_contract(measure=True)`) enrolls the component
    assert pc.resolve(cache, COMPONENT, _dag(), compute_dtype="float16", measure=True) == (False, frozenset(), frozenset())
    assert cal.measuring()
    stimulus = _start_request(cache)
    session = _session(monkeypatch, ex)
    path = cal.store_path(MODEL, COMPONENT, "triton")
    seen = []
    with cal.container_scope(cache, stimulus):
        ex.run({})                                                   # the prefill: not a decode step
        run_ops[0] = DECODE_OPS
        for _ in range(3):
            session.decode_step(_Host(np.zeros((1, 1), dtype=np.int64)))
            seen.append((path.exists(), cal.active_census(COMPONENT, cache) is not None))
    assert ex.flags == [False, True, True, True]
    # decode step 1 observes op_sq (new): still measured; decode step 2 adds nothing: written there, measured no more
    assert seen == [(False, True), (True, False), (True, False)]
    rec = cal.CalibrationRecord.load(path)
    assert set(rec.max_abs) == set(DECODE_OPS) and rec.passes == 3 and rec.decode_steps == 2
    assert rec.stimulus == {"prompt": "a stimulus", "max_tokens": 8, "seed": 1}
    assert rec.reference.endswith(":triton")
    assert not cal.store_path(MODEL, COMPONENT, "pytorch").exists()
    assert not cal.measuring()


def test_a_cold_request_that_enrolls_at_its_first_compile_names_its_stimulus(tmp_path, monkeypatch):
    """The cold first request: nothing is enrolled when it starts (`measuring()` is False then), the component's
    census is enrolled DURING it, at the Triton sequence's compile (`_ensure_triton_compiled` ->
    `precision_contract.resolve(measure=True)`); its record still names the request's stimulus. The request's end
    names it inside its own units only: a census enrolled outside them names none."""
    from neurobrix.core.runtime import precision_contract as pc
    from neurobrix.triton.core.runtime.executor import RuntimeExecutor
    cache = _container(tmp_path)
    run_ops = [PREFILL_OPS]
    ex = _Executor(cache, _sequence(monkeypatch, lambda: run_ops[0]))
    compiled = []

    def compile_once(device_idx):                                    # the sequence compiles at its first run only
        if not compiled:
            compiled.append(pc.resolve(cache, COMPONENT, _dag(), compute_dtype="float16", measure=True))
    ex._ensure_triton_compiled = compile_once
    assert not cal.measuring()
    stimulus = _start_request(cache)
    session = _session(monkeypatch, ex)
    path = cal.store_path(MODEL, COMPONENT, "triton")
    with cal.container_scope(cache, stimulus):
        ex.run({})                                                   # the prefill, its compile enrolls the census
        assert cal.measuring()
        run_ops[0] = DECODE_OPS
        for _ in range(3):
            session.decode_step(_Host(np.zeros((1, 1), dtype=np.int64)))
    rec = cal.CalibrationRecord.load(path)
    assert rec.stimulus == {"prompt": "a stimulus", "max_tokens": 8, "seed": 1} and rec.decode_steps == 2
    me = SimpleNamespace(executors={}, _container_identity=lambda: cache, _disarm_user_lora=lambda: None)
    RuntimeExecutor._end_of_request(me, SimpleNamespace(alone=lambda: True), None)
    assert cal.enroll(cache, "other", _dag()) and cal.active_census("other", cache).stimulus == {}


def test_two_requests_interleaved_on_one_container_each_name_their_own_stimulus(tmp_path):
    """A request whose unit enrolls a census after ANOTHER request on the same container has started (a greedy paged
    request shares the executor, its prefill yields) names its own stimulus, not the later request's."""
    cache = _container(tmp_path)
    mine = _start_request(cache)
    later = _start_request(cache, {**REQUEST, "global.prompt": "a later request", "global.seed": 2})
    with cal.container_scope(cache, mine):                       # a unit of the first request, after the later started
        assert cal.enroll(cache, COMPONENT, _dag())
    assert cal.active_census(COMPONENT, cache).stimulus == {"prompt": "a stimulus", "max_tokens": 8, "seed": 1}
    with cal.container_scope(cache, later):
        assert cal.enroll(cache, "other", _dag())
    assert cal.active_census("other", cache).stimulus["prompt"] == "a later request"


def test_a_request_whose_setup_fails_leaves_no_stimulus_behind(tmp_path):
    """A request that fails during its setup (before its flow handler runs, so before its end) leaves nothing: a census
    enrolled afterwards, in or out of a unit of the container, names no stimulus."""
    cache = _container(tmp_path)
    _start_request(cache)                                        # stops (fails) at its defaults, never reaches its end
    assert cal.enroll(cache, COMPONENT, _dag()) and cal.active_census(COMPONENT, cache).stimulus == {}
    with cal.container_scope(cache):
        assert cal.enroll(cache, "other", _dag())
    assert cal.active_census("other", cache).stimulus == {}


def test_an_expert_store_tail_run_under_a_census_counts_its_decode_step(monkeypatch):
    """A routed component whose expert store holds a card-held tail runs its step through `_run_expert_tail` (each
    segment direct: the replay declines under a census); that run is a pass of its census like any other, counted
    with its decode-step flag. A tail run that raises counts nothing."""
    import neurobrix.triton.sequence as S
    seq = _sequence(monkeypatch, lambda: PREFILL_OPS)
    monkeypatch.setattr(S._replay, "ENABLED", True)
    seq._is_multi_device, seq._expert_store = True, object()
    seq._expert_tail_cut = lambda: 1
    seq._expert_segments = lambda: [("direct", 0, 1, None, None)]
    ran = []
    seq._run_multi_device = lambda skip_kills, pre_op_callback: ran.append("direct")
    census = cal.RangeCensus()
    monkeypatch.setattr(cal, "_ACTIVE", {(None, COMPONENT): census})
    monkeypatch.setattr(cal, "_EVERY", True)
    seq.run(decode_step=True)
    assert ran == ["direct"] and census.passes == 1 and census.decode_steps == 1

    def fails(skip_kills, pre_op_callback):
        raise RuntimeError("the tail failed")
    seq._run_multi_device = fails
    with pytest.raises(RuntimeError, match="the tail failed"):
        seq.run(decode_step=True)
    assert census.passes == 1 and census.decode_steps == 1


def test_a_full_context_decode_step_is_counted_as_a_decode_step(tmp_path, monkeypatch):
    """A session with no KV cache nor recurrent state (the O(n) path, `NBX_KV_RECOMPUTE=1`) re-runs the whole context
    at each decode step: still a decode step for the census, its kills kept (`skip_kills=False`, the full context's
    intermediates are large)."""
    import neurobrix.triton.session as sess
    cache = _container(tmp_path)
    ex = _Executor(cache, _sequence(monkeypatch, lambda: PREFILL_OPS))
    session = _session(monkeypatch, ex)
    session.kv_wrapper = None
    session._accumulated_ids = _Host(np.zeros((1, 4), dtype=np.int64))
    session._to_session_device = lambda t: t
    monkeypatch.setattr(sess, "_nbx_device", SimpleNamespace(select_for_launch=lambda idx: None, synchronize=lambda: None))
    monkeypatch.setattr(sess, "nt", SimpleNamespace(cat=lambda ts, dim: _Host(np.concatenate([t.a for t in ts], axis=dim))))
    census = cal.RangeCensus()
    monkeypatch.setattr(cal, "_ACTIVE", {(cache, COMPONENT): census})
    monkeypatch.setattr(cal, "_EVERY", True)
    with cal.container_scope(cache):
        session.decode_step(_Host(np.zeros((1, 1), dtype=np.int64)))
    assert ex.flags == [True] and ex.kills == [False] and ex.decode_step is False
    assert census.passes == 1 and census.decode_steps == 1


def test_a_verify_step_of_several_rows_is_counted_as_a_decode_step(tmp_path, monkeypatch):
    cache = _container(tmp_path)
    ex = _Executor(cache, _sequence(monkeypatch, lambda: PREFILL_OPS))
    rows = []
    kv = SimpleNamespace(get_cache_len=lambda: 5, rows_supported=lambda n: True, begin_rows=rows.append,
                         end_rows=lambda: None, set_decode_mode=lambda: None)
    session = _session(monkeypatch, ex, kv)
    census = cal.RangeCensus()
    monkeypatch.setattr(cal, "_ACTIVE", {(cache, COMPONENT): census})
    monkeypatch.setattr(cal, "_EVERY", True)                        # a calibration: every pass counted, none settles
    with cal.container_scope(cache):
        session.decode_multi_step([5, 6, 7])
    assert rows == [3] and ex.flags == [3] and ex.decode_step is False
    assert census.passes == 1 and census.decode_steps == 1
