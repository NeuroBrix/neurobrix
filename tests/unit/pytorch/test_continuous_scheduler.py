"""CPU unit tests for pure-Python core/state ContinuousBatchScheduler."""
from __future__ import annotations

from neurobrix.core.state.continuous_scheduler import ContinuousBatchScheduler
from neurobrix.core.state.radix_prefix_cache import RadixPrefixCache


def test_continuous_scheduler_is_pure_python_and_preempts_when_full():
    assert "torch" not in ContinuousBatchScheduler.__module__
    radix = RadixPrefixCache(max_tokens=32)
    sched = ContinuousBatchScheduler(max_num_batched_tokens=4, max_active_kv_tokens=10, radix_cache=radix)
    sched.submit("req-1", [1, 2, 3, 4, 5, 6], max_new_tokens=2, priority=0)
    sched.submit("req-2", [1, 2, 3, 4, 7, 8], max_new_tokens=2, priority=1)

    prefills, decodes = [], []
    step = sched.step(
        lambda rid, n: prefills.append((rid, n)),
        lambda rid: decodes.append(rid) or 99,
    )
    assert prefills == [("req-2", 4)]
    assert sched.running_count() == 1
    assert step.slices[0].request_id == "req-2"
