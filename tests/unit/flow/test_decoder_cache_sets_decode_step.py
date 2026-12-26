"""core/flow/decoder_cache.DecodeSteps arms executor.decode_step=1 on cached 1-token steps (#4001).

Pure Python (no torch), runnable in both nbx_t214 and nbx_notorch.
"""
from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
import pytest

from neurobrix.core.flow import decoder_cache as dc


class _FakeExecutor:
    def __init__(self, dag=None):
        self._dag = dag
        self.decode_step = False
        self.vendor = None
        self.arch = None
        self._op_uid_interceptors = {}
        self.seen_decode_steps = []

    def register_op_uid_interceptors(self, mapping):
        self._op_uid_interceptors.update(mapping)

    def run(self):
        self.seen_decode_steps.append(self.decode_step)


class _FakeWrapper:
    def __init__(self, executor=None):
        if executor is not None:
            self.decode_executor = executor
        self.events = []

    def reset_for_new_sequence(self):
        self.events.append("reset")

    def use_branch(self, branch):
        self.events.append(("branch", branch))

    def update_position_offset(self):
        self.events.append("offset")

    def set_decode_mode(self, actual_seq_len=1):
        self.events.append(("decode_mode", actual_seq_len))


def _minimal_dag():
    return {
        "input_tensor_ids": ["input::input_ids", "input::position_ids"],
        "execution_order": ["aten.scaled_dot_product_attention::0"],
        "tensors": {
            "input::input_ids": {"shape": [1, 4]},
            "input::position_ids": {"shape": [1, 4]},
            "q": {"shape": [1, 4, 4, 16]},
            "k": {"shape": [1, 2, 4, 16]},
            "v": {"shape": [1, 2, 4, 16]},
        },
        "ops": {
            "aten.scaled_dot_product_attention::0": {
                "op_type": "aten::scaled_dot_product_attention",
                "input_tensor_ids": ["q", "k", "v"],
                "output_tensor_ids": ["attn_out"],
                "attributes": {},
            },
        },
    }


def _patch_open_decoder_cache_deps(monkeypatch):
    monkeypatch.setattr(
        "neurobrix.core.flow.decoder_kv.decoder_self_attention_plan",
        lambda _dag: {
            "self_attn_uids": ["aten.scaled_dot_product_attention::0"],
            "cross_attn_uids": [],
            "arange_uids": [],
            "position_slice_uids": [],
            "position_cumsum_uids": [],
            "positions_input": "input::position_ids",
            "num_layers": 1,
            "num_heads": 4,
            "head_dim": 16,
        },
    )
    fake_names = lambda mod, *_args, **_kw: (
        (lambda _ex, _dag: None,) if "recurrent_state_torch" in mod else (None, None)
    )
    monkeypatch.setattr("neurobrix.branch_door.names", fake_names)


def test_step0_prefill_keeps_decode_step_false_and_steps_ge1_arm_1_then_reset():
    ex = _FakeExecutor()
    wrapper = _FakeWrapper(ex)
    steps = dc.DecodeSteps(wrapper)

    # Step 0 (prefill, one_token == False): decode_step must be False during and after run.
    assert steps.one_token is False
    ex.decode_step = 1  # stale value must be cleared by step-0 before_run
    steps.before_run()
    assert ex.decode_step is False
    ex.run()
    steps.after_run()
    assert ex.decode_step is False

    # Steps 1 and 2 (cached 1-token decode, one_token == True): armed to int 1 during run, False after.
    for _ in range(2):
        assert steps.one_token is True
        steps.before_run()
        assert ex.decode_step == 1 and type(ex.decode_step) is int
        ex.run()
        steps.after_run()
        assert ex.decode_step is False

    assert ex.seen_decode_steps == [False, 1, 1]


def test_open_decoder_cache_attaches_executor_and_resets_after_interrupted_step(monkeypatch):
    _patch_open_decoder_cache_deps(monkeypatch)
    ex = _FakeExecutor(_minimal_dag())
    fake_wrapper = _FakeWrapper()
    ex._decoder_kv_wrapper = fake_wrapper
    ctx = SimpleNamespace(
        executors={"model.decoder": ex},
        scope=None,
        plan=SimpleNamespace(kv_cache_plan=None),
    )

    wrapper = dc.open_decoder_cache(ctx, "model.decoder", max_tokens=16)
    assert wrapper is fake_wrapper
    assert wrapper.decode_executor_ref() is ex
    assert not hasattr(wrapper, "decode_executor")
    assert ex.decode_step is False

    steps = dc.DecodeSteps(wrapper)
    # Complete prefill
    steps.before_run()
    ex.run()
    steps.after_run()

    # Step 1 raises before after_run() -> decode_step is left armed at 1
    steps.before_run()
    assert ex.decode_step == 1
    with pytest.raises(RuntimeError, match="boom"):
        raise RuntimeError("boom")
    assert ex.decode_step == 1

    # A fresh open_decoder_cache must reset executor.decode_step back to False
    wrapper2 = dc.open_decoder_cache(ctx, "model.decoder", max_tokens=16)
    assert wrapper2 is fake_wrapper
    assert wrapper2.decode_executor_ref() is ex
    assert not hasattr(wrapper2, "decode_executor")
    assert ex.decode_step is False


def test_open_decoder_cache_resets_decode_step_even_on_early_none_return():
    ex = _FakeExecutor(dag=None)
    ex.decode_step = 1
    ctx = SimpleNamespace(executors={"model.decoder": ex}, scope=None)

    assert dc.open_decoder_cache(ctx, "model.decoder", max_tokens=16) is None
    assert ex.decode_step is False


def test_disarm_clears_decode_step_after_exception():
    ex = _FakeExecutor()
    wrapper = _FakeWrapper(ex)
    steps = dc.DecodeSteps(wrapper)
    steps.before_run()
    steps.after_run()

    steps.before_run()
    assert ex.decode_step == 1
    steps.disarm()
    assert ex.decode_step is False


def test_wrapper_none_recompute_oracle_leaves_decode_step_unchanged():
    ex = _FakeExecutor()
    ex.decode_step = "untouched"
    steps = dc.DecodeSteps(None)

    for _ in range(3):
        assert steps.one_token is False
        steps.before_run()
        assert ex.decode_step == "untouched"
        steps.after_run()
        assert ex.decode_step == "untouched"


def test_branched_decode_steps_arms_and_disarms_and_stub_without_executor_is_noop():
    ex = _FakeExecutor()
    wrapper = _FakeWrapper(ex)
    steps = dc.DecodeSteps(wrapper, branch="b0")

    steps.before_run()
    assert ex.decode_step is False
    steps.after_run()
    assert ex.decode_step is False

    steps.before_run()
    assert ex.decode_step == 1
    steps.after_run()
    assert ex.decode_step is False
    assert ("branch", "b0") in wrapper.events

    # Triton interceptor / stub without decode_executor attribute must work cleanly
    stub = _FakeWrapper(executor=None)
    assert not hasattr(stub, "decode_executor")
    stub_steps = dc.DecodeSteps(stub)
    stub_steps.before_run()
    stub_steps.after_run()
    stub_steps.before_run()
    stub_steps.after_run()


def test_open_decoder_cache_weakref_breaks_executor_wrapper_cycle_without_gc(monkeypatch):
    """QA #4001 (1): open_decoder_cache keeps a weakref to executor so dropping both frees executor with gc disabled."""
    _patch_open_decoder_cache_deps(monkeypatch)

    def _open_and_drop():
        ex = _FakeExecutor(_minimal_dag())
        fake_wrapper = _FakeWrapper()
        ex._decoder_kv_wrapper = fake_wrapper
        ctx = SimpleNamespace(
            executors={"model.decoder": ex},
            scope=None,
            plan=SimpleNamespace(kv_cache_plan=None),
        )
        wrapper = dc.open_decoder_cache(ctx, "model.decoder", max_tokens=16)
        assert wrapper is fake_wrapper
        assert wrapper.decode_executor_ref() is ex
        assert not hasattr(wrapper, "decode_executor")
        return weakref.ref(ex)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        ex_ref = _open_and_drop()
        assert ex_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_decode_steps_context_manager_disarms_on_exception_and_advances_on_success():
    """QA #4001 (2): `with steps:` guarantees executor.decode_step=False and does not advance runs on exception."""
    ex = _FakeExecutor()
    wrapper = _FakeWrapper(ex)
    steps = dc.DecodeSteps(wrapper)

    # Prefill step succeeds via context manager
    with steps as entered:
        assert entered is steps
        assert ex.decode_step is False
        ex.run()
    assert ex.decode_step is False
    assert steps.runs == 1

    # Cached decode step raises: decode_step must fall back to False immediately, runs must stay 1
    with pytest.raises(RuntimeError, match="boom"):
        with steps:
            assert ex.decode_step == 1
            raise RuntimeError("boom")
    assert ex.decode_step is False
    assert steps.runs == 1

    # Next cached decode step succeeds: armed to 1 during run, disarmed to False after, runs becomes 2
    with steps:
        assert ex.decode_step == 1
        ex.run()
    assert ex.decode_step is False
    assert steps.runs == 2


def test_triton_open_decoder_cache_and_decode_steps_arm_and_disarm(monkeypatch):
    """QA #4026-1: triton/flow/decoder_cache mirrors core/flow/decoder_cache:
    - open_decoder_cache resets executor.decode_step = False (including early None return)
      and binds interceptor.decode_executor_ref = weakref.ref(executor) without a strong cycle.
    - Triton DecodeSteps arms decode_step=1 on steps >= 1 and after_run() disarms before runs += 1."""
    import gc
    import weakref
    from neurobrix.triton.flow import decoder_cache as tdc

    # Early None return still clears stale decode_step
    ex_empty = _FakeExecutor(dag=None)
    ex_empty.decode_step = 1
    assert tdc.open_decoder_cache(SimpleNamespace(executors={"lm": ex_empty}, scope=None), "lm", max_tokens=8) is None
    assert ex_empty.decode_step is False

    # Patch decoder_kv + recurrent state for warm open
    monkeypatch.setattr("neurobrix.core.flow.decoder_kv.positions_are_offset_by", lambda _plan: True)
    monkeypatch.setattr(
        "neurobrix.core.flow.decoder_kv.decoder_self_attention_plan",
        lambda _dag: {
            "self_attn_uids": ["aten.scaled_dot_product_attention::0"],
            "cross_attn_uids": [],
            "arange_uids": [],
            "position_slice_uids": [],
            "position_cumsum_uids": [],
            "positions_input": "input::position_ids",
            "num_layers": 1,
            "num_heads": 4,
            "head_dim": 16,
        },
    )
    monkeypatch.setattr("neurobrix.triton.recurrent_state.attach_triton_recurrent_state", lambda _ex, _dag: None)

    class _FakeTritonItc:
        def __init__(self):
            self.reset_calls = 0
            self.decode_mode_calls = 0
            self.offset_calls = 0
        def reset(self):
            self.reset_calls += 1
        def set_decode_mode(self):
            self.decode_mode_calls += 1
        def update_position_offset(self):
            self.offset_calls += 1

    ex = _FakeExecutor(_minimal_dag())
    ex.decode_step = 1
    itc = _FakeTritonItc()
    ex._decoder_kv_interceptor = itc
    ctx = SimpleNamespace(executors={"lm": ex}, scope=None, plan=SimpleNamespace(kv_cache_plan=None))

    got = tdc.open_decoder_cache(ctx, "lm", max_tokens=16)
    assert got is itc
    assert ex.decode_step is False
    assert itc.decode_executor_ref() is ex
    assert not hasattr(itc, "decode_executor")

    steps = tdc.DecodeSteps(got)
    # Step 0 (prefill)
    with steps:
        assert ex.decode_step is False
        ex.run()
    assert ex.decode_step is False
    assert steps.runs == 1
    assert itc.decode_mode_calls == 1

    # Step 1 (decode)
    with steps:
        assert ex.decode_step == 1 and type(ex.decode_step) is int
        ex.run()
    assert ex.decode_step is False
    assert steps.runs == 2

    # Exception inside with block disarms without incrementing runs
    with pytest.raises(RuntimeError, match="boom"):
        with steps:
            assert ex.decode_step == 1
            raise RuntimeError("boom")
    assert ex.decode_step is False
    assert steps.runs == 2

    # Weakref cycle check under gc.disable()
    ex_ref = weakref.ref(ex)
    gc.disable()
    try:
        del ctx, ex, got, itc, steps
        assert ex_ref() is None
    finally:
        gc.enable()
