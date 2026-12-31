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
    # the adapter of a model that hears is scaled by the request (a sound, or none): two scales never share a pass
    ("generate", {"prompt": "x", "temperature": 0}, {"_family": "audio_llm"}),
    ("generate", {"audio_path": "a.wav", "temperature": 0}, {"_family": "audio_llm"}),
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


def _daemon(**kw):
    from neurobrix.serving.server import ServingDaemon
    return ServingDaemon("fake", "none", engine=SimpleNamespace(), **kw)


def test_requests_batch_only_above_one_and_never_with_keep_alive_zero():
    """Keep-alive 0 unloads the weights after each request: a second live request would lose them.
    Injection (seen red): `batches_requests` ignoring the keep-alive."""
    assert _daemon(max_concurrent=2).batches_requests() is True
    assert _daemon(max_concurrent=1).batches_requests() is False
    assert _daemon(max_concurrent=2, keep_alive=0.0).batches_requests() is False


def test_a_work_with_steps_is_submitted_stepped_only_above_one(monkeypatch):
    """At the default the request is one plain job as it always was. Injection (seen red): run_operation submitting
    stepped work at `max_concurrent` 1."""
    from neurobrix.serving.worker import Work
    for mc, stepped in ((1, False), (2, True)):
        d = _daemon(max_concurrent=mc)
        seen = []
        monkeypatch.setattr(d._worker, "submit_stepped", lambda *a, **k: seen.append("stepped") or (_ for _ in ()).throw(RuntimeError("stop")))
        monkeypatch.setattr(d._worker, "submit", lambda *a, **k: seen.append("plain") or (_ for _ in ()).throw(RuntimeError("stop")))
        op = d._ops.open("generate", None)
        with pytest.raises(RuntimeError, match="stop"):
            d.run_operation(op, Work(lambda: {}, lambda: iter(())))
        assert seen == ["stepped" if stepped else "plain"], (mc, seen)


def test_the_serve_command_hands_the_flag_to_the_daemon(monkeypatch):
    """Injection (seen red): serve.py never passing `max_concurrent` (the flag parsed and dropped)."""
    import neurobrix.cli.commands.serve as serve_cmd
    import neurobrix.serving.client as client_mod
    import neurobrix.serving.server as server_mod

    seen = {}

    class _Daemon:
        def __init__(self, **kw):
            seen.update(kw)

        def start(self, **kw):
            pass

        def end_process(self):
            pass

    monkeypatch.setattr(client_mod.DaemonClient, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(serve_cmd, "_resolve_serve_mode", lambda _a: "compiled")
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)
    monkeypatch.setattr(server_mod, "ServingDaemon", _Daemon)
    args = SimpleNamespace(model="m", hardware=None, timeout=60, foreground=True, http=False, http_host=None,
                           http_port=None, api_key_file=None, max_context=None, keep_alive=None, accept_slow=False,
                           ready_fd=None, ready_file=None, max_concurrent=3)
    serve_cmd.cmd_serve(args)
    assert seen["max_concurrent"] == 3


def test_the_background_daemon_child_keeps_the_flag():
    """Injection (seen red): `_foreground_command` dropping `--max-concurrent` for the child it starts."""
    from neurobrix.serving.server import ServingDaemon
    d = object.__new__(ServingDaemon)
    d._engine = SimpleNamespace(model_name="m", hardware_id=None, mode="compiled", max_context=None)
    d._idle_timeout, d._keep_alive, d._accept_slow, d._ssd_stream_budget_mb = 300, None, False, 0
    d._http, d._kv_runtime_kw = None, {}
    d.served_name = lambda: "m"
    d._max_concurrent = 3
    cmd = d._foreground_command()
    assert cmd[cmd.index("--max-concurrent") + 1] == "3"
    d._max_concurrent = 1
    assert "--max-concurrent" not in d._foreground_command()


def test_a_malformed_temperature_is_not_batchable_and_raises_nothing():
    """The request then runs as one call, which refuses the value by name; no operation is left open by an eligibility
    error. Injection (seen red): `float(temperature)` unguarded."""
    for bad in ("oops", [0], {}):
        assert _engine().batchable("generate", {"temperature": bad}) is False


def test_a_stepped_completion_reuses_the_folds_a_door_already_made():
    """A history the agent path folded is sent again as its head, as `check_context` and `complete_turn` do, and the
    reply carries the reused compaction. Injection (seen red): `reuse_folds` removed from `complete_turn_steps`."""
    from neurobrix.serving.session import Compaction
    old = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}, {"role": "user", "content": "three"}]
    fold = Compaction(messages=2, summary="S", replaces=3, head=({"role": "user", "content": "SUMMARY three"},),
                      originals=tuple(old))
    seen = {}
    e = _engine(_agent_folds=[fold], _executor=SimpleNamespace(modules={"tokenizer": object()}))
    e._pkg = SimpleNamespace(defaults={"temperature": 0.0, "context": {"keeps": True}})
    e._decode_inputs = lambda kw: {}
    e.session_reach = lambda: (4096, "test")
    e._max_tokens = lambda d: 16
    e._decode_bound = lambda d, n, c, s: 16

    def rendered(messages, tools, chat_template_kwargs=None):
        seen["messages"] = list(messages)
        return [0] * len(messages)
    e._rendered = rendered

    def generate(token_ids, decode, kv_session=None):
        return {"text": "ok"}
        yield                                        # a generator, as the real units
    e._generate_from_token_ids_steps = generate
    e._turn_reply = lambda result, tools, tok, ids, mt, note, n, compaction: ("reply", compaction)
    steps = e.complete_turn_steps(old)
    try:
        next(steps)
    except StopIteration as done:
        reply = done.value
    assert seen["messages"] == [{"role": "user", "content": "SUMMARY three"}]
    assert reply == ("reply", fold)
