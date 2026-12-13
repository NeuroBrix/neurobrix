"""The Triton first-block run, on stand-in tensors: at the first block's end it decides, on a skip it writes the stand-in
into the tail's slot, frees what the skipped ops would have released and returns the skip list the loop reads; at the
tail's end it records the residual. The host mixin refuses by name what cannot be cut."""
from types import SimpleNamespace

import pytest

import neurobrix.core.flow.first_block_run as fr
import neurobrix.triton.first_block as fb
from neurobrix.core.flow.first_block_cache import FirstBlockCache


def _run(cache, base_skip=None):
    # ops: 0 head, 1..3 tail (1 and 2 skipped, 3 produces the stream), 4 post; slots: 0 head, 1 tail, 2 held-by-tail
    fns = fr.TensorFns(lambda a, b: abs(a - b) / abs(b), lambda a, b: a + b, lambda a, b: a - b)
    return fr.FirstBlockRun(cache, fns, 0, 3, 0, 1, [False, True, True, True, False], [2])


def _step(run, cache, i, head, tail):
    """One executed-or-skipped step over a 3-slot arena; returns (skipped, arena, freed, skip list)."""
    cache.begin_step(i)
    arena, freed = [head, None, "held"], []
    skip = run.after_op(0, arena, freed.append, None)
    if skip is not None:
        return True, arena, freed, skip
    arena[1] = tail
    assert run.after_op(3, arena, freed.append, None) is None
    return False, arena, freed, None


def test_an_executed_step_records_and_a_similar_next_step_is_replaced():
    cache = FirstBlockCache(0.05, 2, 5)
    run = _run(cache)
    assert _step(run, cache, 0, 10.0, 20.0)[0] is False
    skipped, arena, freed, skip = _step(run, cache, 1, 10.1, None)
    assert skipped and skip == [False, True, True, True, False]
    assert arena[1] == pytest.approx(10.1 + 10.0)            # head + the cached residual
    assert freed == ["held"] and arena[2] is None


def test_a_step_that_moved_runs_in_full_and_never_the_last():
    cache = FirstBlockCache(0.05, 2, 3)
    run = _run(cache)
    assert _step(run, cache, 0, 10.0, 20.0)[0] is False
    assert _step(run, cache, 1, 14.0, 28.0)[0] is False      # moved: executed
    assert _step(run, cache, 2, 14.0, 28.0)[0] is False      # the last step: executed


def test_the_skip_list_joins_the_invariant_ops_already_skipped():
    cache = FirstBlockCache(0.5, 2, 5)
    run = _run(cache)
    cache.begin_step(0)
    arena = [10.0, None, "held"]
    assert run.after_op(0, arena, lambda t: None, None) is None
    arena[1] = 20.0
    run.after_op(3, arena, lambda t: None, None)
    cache.begin_step(1)
    arena = [10.1, None, "held"]
    merged = run.after_op(0, arena, lambda t: None, [True, False, False, False, False])
    assert merged == [True, True, True, True, False]


def test_the_host_refuses_a_component_over_several_devices_and_a_graph_with_no_stack():
    host = fb.FirstBlockHost.__new__(fb.FirstBlockHost)
    host._is_multi_device = True
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*one device"):
        host.arm_first_block(FirstBlockCache(0.1, 1, 4))
    host._is_multi_device, host._ops, host._tid_to_slot = False, [], {}
    host.dag = {"tensors": {}, "ops": {}, "execution_order": [], "output_tensor_ids": []}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*repeated block stack"):
        host.arm_first_block(FirstBlockCache(0.1, 1, 4))
    host.arm_first_block(None)
    assert host._first_block is None


def test_a_sequence_is_a_first_block_host_and_a_run_declines_replay():
    from neurobrix.triton.sequence import TritonSequence
    assert issubclass(TritonSequence, fb.FirstBlockHost)
    import neurobrix.triton.replay as replay
    armed = SimpleNamespace(_first_block=object(), dag={})
    assert "first-block" in replay._unobservable_reason(armed, None)


def test_the_pytorch_host_arms_the_same_run_and_refuses_the_same_things():
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.runtime.graph.first_block_torch as ft
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    assert issubclass(CompiledSequence, ft.FirstBlockHostTorch) and "_first_block" in CompiledSequence.__slots__
    a, b = torch.full((4,), 10.0), torch.full((4,), 10.5)
    assert ft._rel_l1(b, a) == pytest.approx(0.05)
    host = ft.FirstBlockHostTorch()
    host._is_multi_device = True
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*one device"):
        host.arm_first_block(FirstBlockCache(0.1, 1, 4))
    host._is_multi_device, host._ops, host._tensor_id_to_slot = False, [], {}
    host.dag = {"tensors": {}, "ops": {}, "execution_order": [], "output_tensor_ids": []}
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*repeated block stack"):
        host.arm_first_block(FirstBlockCache(0.1, 1, 4))
