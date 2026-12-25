"""core/flow/decoder_cache.DecodeSteps arms executor.decode_step=1 on cached 1-token steps (#4001).

Pure Python (no torch), runnable in both nbx_t214 and nbx_notorch.
"""
from __future__ import annotations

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
    assert wrapper.decode_executor is ex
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
    assert wrapper2.decode_executor is ex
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
