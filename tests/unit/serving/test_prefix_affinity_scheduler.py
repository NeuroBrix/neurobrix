"""Unit tests for InferenceWorker prefix-affinity scheduling, barriers, and starvation guard."""
from __future__ import annotations

import threading

from neurobrix.serving.worker import InferenceWorker, request_prefix_key


def test_request_prefix_key_extracts_messages_and_prompts():
    k1 = request_prefix_key("complete", {"messages": [{"role": "system", "content": "sysA"}, {"role": "user", "content": "u1"}]})
    k2 = request_prefix_key("complete", {"messages": [{"role": "system", "content": "sysA"}, {"role": "user", "content": "u2"}]})
    assert k1 is not None and k2 is not None
    assert k1[0] == k2[0]
    assert k1[1] != k2[1]

    kp = request_prefix_key("generate", {"prompt": "hello world"})
    assert kp == ("hello world",)
    assert request_prefix_key("unload", {"messages": [{"role": "user", "content": "x"}]}) is None


def test_worker_groups_matching_prefixes_while_head_is_running():
    worker = InferenceWorker("test-affinity", max_skips=4)
    gate = threading.Event()
    started = threading.Event()
    order = []

    def first():
        started.set()
        gate.wait(timeout=5.0)
        order.append("A1")

    j_a1 = worker.submit(first, "A1", prefix_key=("sysA", "q1"))
    assert started.wait(timeout=5.0)

    j_b1 = worker.submit(lambda: order.append("B1"), "B1", prefix_key=("sysB", "q1"))
    j_a2 = worker.submit(lambda: order.append("A2"), "A2", prefix_key=("sysA", "q2"))
    j_b2 = worker.submit(lambda: order.append("B2"), "B2", prefix_key=("sysB", "q2"))
    j_a3 = worker.submit(lambda: order.append("A3"), "A3", prefix_key=("sysA", "q3"))
    j_b3 = worker.submit(lambda: order.append("B3"), "B3", prefix_key=("sysB", "q3"))

    gate.set()
    for j in (j_a1, j_b1, j_a2, j_b2, j_a3, j_b3):
        j.done.wait(timeout=5.0)
        j.outcome()
    worker.stop()

    assert order == ["A1", "A2", "A3", "B1", "B2", "B3"]


def test_worker_starvation_guard_and_barrier_discipline():
    worker = InferenceWorker("test-guard", max_skips=2)
    gate = threading.Event()
    started = threading.Event()
    order = []

    def first():
        started.set()
        gate.wait(timeout=5.0)
        order.append("A1")

    j_a1 = worker.submit(first, "A1", prefix_key=("sysA", "q1"))
    assert started.wait(timeout=5.0)

    j_b1 = worker.submit(lambda: order.append("B1"), "B1", prefix_key=("sysB", "q1"))
    j_a2 = worker.submit(lambda: order.append("A2"), "A2", prefix_key=("sysA", "q2"))
    j_a3 = worker.submit(lambda: order.append("A3"), "A3", prefix_key=("sysA", "q3"))
    j_a4 = worker.submit(lambda: order.append("A4"), "A4", prefix_key=("sysA", "q4"))
    j_bar = worker.submit(lambda: order.append("BARRIER"), "barrier", prefix_key=None)
    j_a5 = worker.submit(lambda: order.append("A5"), "A5", prefix_key=("sysA", "q5"))

    gate.set()
    for j in (j_a1, j_b1, j_a2, j_a3, j_a4, j_bar, j_a5):
        j.done.wait(timeout=5.0)
        j.outcome()
    worker.stop()

    # After A2 and A3 skip B1 (max_skips=2), B1 must run before A4, and A5 cannot jump BARRIER.
    assert order.index("B1") < order.index("A4")
    assert order.index("BARRIER") < order.index("A5")


def test_worker_refuses_max_skips_below_one():
    import pytest

    with pytest.raises(ValueError, match="max_skips must be >= 1"):
        InferenceWorker("bad", max_skips=0)
