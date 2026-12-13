"""`InferenceEngine.batchable`: the requests that interleave (a stateless greedy text decode on a warm model) and the ones
that run alone; the refusals that mean "wait" (`MustWait`); the flag and the daemon's own refusal of a bad value.

Injections (each seen red, then restored): the temperature test dropped (a sampled request batched); `warm_serving`
dropped; `demand_alone` raising a plain RuntimeError; `private_cache.admit` raising a plain RuntimeError."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix.core.serving.request_scope import MustWait, SharedState
from neurobrix.serving.engine import InferenceEngine


def _engine(**over):
    e = object.__new__(InferenceEngine)
    e.__dict__.update(dict(_is_loaded=True, _warm_serving=True, _family="llm", _speculative="none",
                           _quantize_weights="none", _pkg=SimpleNamespace(defaults={"temperature": 0.0})))
    e.__dict__.update(over)
    return e


def test_a_greedy_stateless_text_request_on_a_warm_model_is_batchable():
    e = _engine()
    assert e.batchable("complete", {"messages": []}) and e.batchable("generate", {"prompt": "x", "temperature": 0})


@pytest.mark.parametrize("method,params,over", [
    ("chat", {}, {}),                                                      # the session's: stateful
    ("complete", {"temperature": 0.7}, {}),                                # sampled
    ("complete", {"seed": 3}, {}),                                         # seeded
    ("complete", {"grammar": object()}, {}),                               # constrained
    ("complete", {}, {"_warm_serving": False}),                            # a cold plan
    ("complete", {}, {"_family": "image"}),                                # another family
    ("complete", {}, {"_speculative": "ngram"}),                           # speculation
    ("complete", {}, {"_quantize_weights": "int8"}),
    ("complete", {}, {"_is_loaded": False}),
    ("complete", {}, {"_pkg": SimpleNamespace(defaults={})}),              # no temperature anywhere: not known greedy
])
def test_every_other_request_runs_alone(method, params, over):
    assert not _engine(**over).batchable(method, params)


def _units():
    yield 1
    yield 2


def test_a_request_that_starts_beside_one_needing_the_object_alone_must_wait():
    shared = SharedState([], name="executor")
    a, b = shared.scope("a"), shared.scope("b")
    run = a.run(_units())
    next(run)
    a.demand_alone("it samples")
    try:
        with pytest.raises(MustWait, match="needs the executor to itself"):
            b.run(_units()).send(None)
    finally:
        run.close()


def test_a_request_that_demands_the_object_alone_beside_another_must_wait():
    shared = SharedState([], name="executor")
    a, b = shared.scope("a"), shared.scope("b")
    run_a, run_b = a.run(_units()), b.run(_units())
    next(run_a)
    next(run_b)
    try:
        with pytest.raises(MustWait, match="to itself"):
            b.demand_alone("it samples")
    finally:
        run_a.close()
        run_b.close()


def test_a_card_without_room_for_a_second_cache_is_a_must_wait(monkeypatch):
    from neurobrix.triton.flow import private_cache
    import nbxtensor.memory as nm
    monkeypatch.setattr(nm, "device_free_bytes", lambda device_idx=None: 10)
    with pytest.raises(MustWait):
        private_cache.admit(SimpleNamespace(memory_bytes=100), [], 0)


def test_max_concurrent_is_an_integer_of_at_least_one():
    from neurobrix.serving.server import ServingDaemon
    for bad in (0, -1, 2.5, True, "2"):
        with pytest.raises(ValueError, match="--max-concurrent must be an integer >= 1"):
            ServingDaemon("fake", "none", engine=SimpleNamespace(), max_concurrent=bad)


def test_the_serve_command_takes_the_flag_and_defaults_to_one():
    from neurobrix.cli import create_parser
    p = create_parser()
    assert p.parse_args(["serve", "--model", "m"]).max_concurrent == 1
    assert p.parse_args(["serve", "--model", "m", "--max-concurrent", "2"]).max_concurrent == 2
