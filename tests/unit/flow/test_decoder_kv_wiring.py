"""The encoder-decoder flow registers the KV brick on the decoder's
self-attentions and positional arange only - never on a cross-attention -
and honours the recompute oracle switch."""
import types

import pytest
pytest.importorskip("torch")

from tests.unit.flow.test_decoder_kv_plan import _dag

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)


class _Executor:
    dtype = "float16"
    # the card the decoder runs on: its vendor file gives the paged KV cache's page size and release rule
    vendor, arch = "nvidia", "volta"

    def __init__(self):
        self._dag = _dag()
        self.registered = {}

    def register_op_uid_interceptors(self, interceptors):
        self.registered.update(interceptors)


def _handler(executor, with_plan=True, max_cache_len=448):
    from neurobrix import branch_door
    ED = branch_door.module("flow.encoder_decoder" if branch_door.side() == "triton" else "core.flow.encoder_decoder")    # the copy of the side the `branch_side` fixture chose
    h = ED.EncoderDecoderHandler.__new__(ED.EncoderDecoderHandler) \
        if hasattr(ED, "EncoderDecoderHandler") else None
    if h is None:
        cls = next(c for c in vars(ED).values() if isinstance(c, type) and (hasattr(c, "_decoder_kv_wrapper") or hasattr(c, "_decoder_kv_interceptor")))
        h = cls.__new__(cls)
    # The flow takes the decoder's cache from the PLAN and checks it against the graph (lm_facts.
    # decoder_cache_from_plan, 2026-09-29: Prism prices the cache of every decoding flow): the
    # stand-in context carries the plan Prism would hand it, its geometry read by the flow's own reader.
    from neurobrix.core.runtime.lm_facts import decoder_cache_facts
    facts = decoder_cache_facts(executor._dag)
    kv_plan = None if not with_plan or facts is None else types.SimpleNamespace(
        num_layers=facts["num_layers"], num_kv_heads=facts["num_heads"], k_head_dim=facts["head_dim"],
        v_head_dim=facts["head_dim"], max_cache_len=max_cache_len, memory_bytes=1 << 30)
    from neurobrix.core.flow.base import FlowContext
    h.ctx = types.SimpleNamespace(
        executors={"dec": executor}, scope=None, mode="triton" if branch_door.side() == "triton" else "compiled",
        plan=types.SimpleNamespace(kv_cache_plan=kv_plan, components={"dec": types.SimpleNamespace(dtype="float16")}),
        pkg=types.SimpleNamespace(topology={}, defaults={}))
    h.ctx.compute_dtype = FlowContext.compute_dtype.__get__(h.ctx)
    return h


def _kv(h, *a, **kw):
    return (getattr(h, "_decoder_kv_wrapper", None) or getattr(h, "_decoder_kv_interceptor"))(*a, **kw)


def test_kv_is_registered_on_self_attentions_and_arange_only(monkeypatch):
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    ex = _Executor()
    kv = _kv(_handler(ex), "dec", max_tokens=64)
    assert kv is not None
    assert set(ex.registered) == {"aten._scaled_dot_product_efficient_attention::0",
                                  "aten._scaled_dot_product_efficient_attention::2",
                                  "aten.arange::0"}
    assert "aten._scaled_dot_product_efficient_attention::1" not in ex.registered   # cross-attention stays native
    # a second window reuses the registered wrapper and resets it
    assert _kv(_handler(ex), "dec", max_tokens=64) is kv


def test_recompute_oracle_switch_disables_the_cache(monkeypatch):
    monkeypatch.setenv("NBX_KV_RECOMPUTE", "1")
    ex = _Executor()
    assert _kv(_handler(ex), "dec", max_tokens=64) is None
    assert ex.registered == {}


def test_a_positional_table_slice_is_registered_like_the_arange(monkeypatch):
    from tests.unit.flow.test_decoder_kv_plan import _dag_with_positional_table_slice
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    ex = _Executor()
    ex._dag = _dag_with_positional_table_slice()
    kv = _kv(_handler(ex), "dec", max_tokens=64)
    assert kv is not None
    assert "aten.slice::0" in ex.registered and ex.registered["aten.slice::0"] == kv.intercept_position_slice
    assert "aten.slice::1" not in ex.registered


def test_a_decoder_with_no_positional_mechanism_refuses_the_cache(monkeypatch, engine_log):
    """Neither an arange nor a positional-table slice: one token per step
    would sit at position 0 every step (whisper-large, 2026-09-05) - the
    cache is refused loudly and the recompute path keeps the transcript right."""
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    ex = _Executor()
    del ex._dag["ops"]["aten.arange::0"]
    assert _kv(_handler(ex), "dec", max_tokens=64) is None
    assert ex.registered == {}
    assert "KV cache REFUSED" in engine_log()


def test_a_plan_without_the_decoders_cache_is_refused_by_name(monkeypatch):
    """The flow never sizes the cache itself: a plan that carries none, or one shorter than the window
    it decodes, is refused naming the decoder."""
    import pytest
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    with pytest.raises(RuntimeError, match="the plan carries no KV cache for the decoder 'dec'"):
        (getattr(_handler(_Executor(), with_plan=False), "_decoder_kv_wrapper", None) or getattr(_handler(_Executor(), with_plan=False), "_decoder_kv_interceptor"))("dec", max_tokens=64)
    with pytest.raises(RuntimeError, match="holds 8 positions"):
        (getattr(_handler(_Executor(), max_cache_len=8), "_decoder_kv_wrapper", None) or getattr(_handler(_Executor(), max_cache_len=8), "_decoder_kv_interceptor"))("dec", max_tokens=64)


def _second_open_is_refused(monkeypatch):
    """The uid hooks of the first decode stay registered on the executor: EVERY open claims it, not only the one that
    builds the cache. Injection: the claim moved back inside the build-once branch (the second open sails through)."""
    from neurobrix.core.serving.request_scope import SharedState
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)
    ex = _Executor()
    h = _handler(ex)
    assert _kv(h, "dec", max_tokens=64) is not None            # the first open builds the cache and registers the hooks

    def units():
        yield 1
        yield 2

    shared = SharedState([], name="executor")
    other = shared.scope("other")
    other_run = other.run(units())
    next(other_run)                                            # another request is alive on the executor
    mine = shared.scope("mine")
    running = mine.run(units())          # kept: a temporary generator is finalised at once and would end `mine`
    next(running)
    h.ctx.scope = mine
    try:
        with pytest.raises(RuntimeError, match="ZERO FALLBACK.*decoder cache hooks the executor's ops by uid"):
            _kv(h, "dec", max_tokens=64)                       # the second open: the cache is built, the claim still holds
    finally:
        running.close()
        other_run.close()


def test_a_second_open_is_refused_on_the_triton_branch(monkeypatch):
    _second_open_is_refused(monkeypatch)


@pytest.mark.branch_side("pytorch")
def test_a_second_open_is_refused_on_the_compiled_branch(monkeypatch):
    _second_open_is_refused(monkeypatch)
