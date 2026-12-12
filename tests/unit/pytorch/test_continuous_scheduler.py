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


def test_inference_worker_orders_queued_llm_jobs_by_radix_prefix():
    import threading
    from neurobrix.serving.worker import InferenceWorker

    radix = RadixPrefixCache(max_tokens=64)
    radix.insert([1, 2, 3, 4], [0, 1, 2, 3])

    worker = InferenceWorker("test-prefix-worker")
    worker.set_prefix_score_fn(lambda toks: radix.match_prefix(toks)[1])

    gate = threading.Event()
    started = threading.Event()
    order = []

    def blocker():
        started.set()
        gate.wait(timeout=5.0)
        order.append("blocker")

    b = worker.submit(blocker, "blocker")
    assert started.wait(timeout=2.0)

    j_uncached = worker.submit(lambda: order.append("uncached"), "llm-uncached", prompt_tokens=[99, 98, 97])
    j_cached = worker.submit(lambda: order.append("cached"), "llm-cached", prompt_tokens=[1, 2, 3, 4, 5])
    j_ctrl = worker.submit(lambda: order.append("ctrl"), "ctrl")

    gate.set()
    for j in (b, j_uncached, j_cached, j_ctrl):
        j.done.wait(timeout=5.0)
        j.outcome()
    worker.stop()

    assert order == ["blocker", "cached", "uncached", "ctrl"]
