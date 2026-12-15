"""A speculative verify pass is a decode step of n rows where the paged cache takes it (`begin_rows`): the interceptor
leaves prefill mode, the replay key carries the rows, and a cache that cannot (quantized, spilled, several sequences,
too many rows) is refused by name rather than run through a different path unannounced."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.triton.kv_cache import TritonAttentionInterceptor


class _Cache:
    num_kv_heads, batch, spilled, kv_quant, max_decode_rows, dtype = 2, 1, 0, "none", 5, "float16"
    host_spill = None
    lens = None

    def __init__(self):
        self.length = 10

    def get_cache_len(self):
        return self.length

    def replay_key(self, bucket, rows=1):
        return ("key", bucket, rows)


def _icpt(**cache):
    c = _Cache()
    for k, v in cache.items():
        setattr(c, k, v)
    return TritonAttentionInterceptor(c)


def test_a_verify_step_leaves_prefill_mode_and_keys_its_replay_by_its_rows(monkeypatch):
    monkeypatch.delenv("NBX_KV_BUCKET", raising=False)
    i = _icpt()
    i.begin_rows(3)
    assert i._is_prefill is False and i._rows == 3 and i._position_offset == 10
    assert i.replay_signature([]) == ("key", 256, 3)
    i.end_rows()
    assert i._rows == 1 and i.replay_signature([]) == ("key", 256, 1)


@pytest.mark.parametrize("cache,n", [({"kv_quant": "int8"}, 2), ({"spilled": 4}, 2), ({"batch": 2}, 2),
                                    ({}, 6), ({}, 1), ({"host_spill": object()}, 2)])
def test_a_step_the_cache_cannot_take_is_refused_by_name(cache, n):
    i = _icpt(**cache)
    assert i.rows_supported(n) is False
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: a decode step of"):
        i.begin_rows(n)
    assert i._is_prefill is True


class _Host:
    """A tensor stand-in on the host (numpy behind it): the session and the interceptor only read its shape and hand it
    on, so these tests need no GPU runtime and run card-less in CI."""

    def __init__(self, a):
        self.a = np.asarray(a)

    @classmethod
    def from_numpy(cls, a, *args, **kwargs):
        return cls(a)

    shape = property(lambda self: self.a.shape)
    ndim = property(lambda self: self.a.ndim)
    dtype = property(lambda self: self.a.dtype)

    def numpy(self):
        return self.a

    def squeeze(self, dim):
        return _Host(self.a.squeeze(dim))


class _Executor:
    """What the session's run is, for the verify pass: it records the interceptor's state AT the run."""

    def __init__(self, kv):
        self.kv, self.seen, self.boom = kv, [], False

    def run(self, run_inputs, skip_kills=False):
        self.seen.append((self.kv._is_prefill, self.kv._rows, int(run_inputs["input_ids"].shape[1])))
        if self.boom:
            raise ValueError("the run failed")
        return {}

    def get_hidden_states(self, expected_hidden_dim=None, expected_batch_size=None):
        return _Host(np.zeros((1, self.seen[-1][2], 4), dtype=np.float32))


def _session(monkeypatch, **cache):
    import neurobrix.triton.session as sess
    monkeypatch.setattr(sess, "_nbx_device", SimpleNamespace(select=lambda i: None))
    monkeypatch.setattr(sess, "Tensor", _Host)
    c = _Cache()
    c.calls = []
    c.replay_key = lambda bucket, *rows: (c.calls.append(rows), ("key", bucket) + rows)[1]
    for k, v in cache.items():
        setattr(c, k, v)
    kv = TritonAttentionInterceptor(c)
    s = object.__new__(sess.TritonLMSession)
    s.kv_wrapper, s.recurrent_state, s.uses_absolute_position, s.device_idx = kv, None, False, 0
    s.uses_embeds, s.graph_inputs, s.hidden_dim = False, {"input_ids"}, 4
    s._add_visual_stubs = lambda run_inputs: None
    s._lift_positions = lambda a: a
    s.executor = _Executor(kv)
    return s, kv, c


def test_the_verify_pass_runs_n_rows_then_the_next_step_is_one_row_again(monkeypatch):
    monkeypatch.delenv("NBX_KV_BUCKET", raising=False)
    s, kv, c = _session(monkeypatch)
    s.decode_multi_step([5, 6, 7])
    assert s.executor.seen == [(False, 3, 3)]                    # not a prefill, three rows, three ids
    assert kv._rows == 1 and kv._is_prefill is False
    assert kv.replay_signature([]) == ("key", 256) and c.calls == [()]    # a one-token step signs no rows field


def test_a_failed_verify_run_still_restores_one_row(monkeypatch):
    s, kv, _ = _session(monkeypatch)
    s.executor.boom = True
    with pytest.raises(ValueError, match="the run failed"):
        s.decode_multi_step([5, 6])
    assert kv._rows == 1


@pytest.mark.parametrize("fact,value", [("kv_quant", "int8"), ("spilled", 3), ("host_spill", object()), ("batch", 2), ("max_decode_rows", 1)])
def test_a_cache_that_cannot_take_rows_refuses_the_verify_pass_by_name_and_runs_nothing(monkeypatch, fact, value):
    s, kv, _ = _session(monkeypatch, **{fact: value})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*verify pass of 2 rows.*no host spill attached"):
        s.decode_multi_step([5, 6])
    assert s.executor.seen == [] and kv._rows == 1


@pytest.mark.parametrize("rows,want", [(3, "rows"), (1, "one")])
def test_the_decode_attention_calls_decode_rows_for_several_rows_and_decode_for_one(rows, want):
    calls = []

    class _C(_Cache):
        def decode_rows(self, *a, **k):
            calls.append("rows")
            return "out"

        def decode(self, *a, **k):
            calls.append("one")
            return "out"

    kv = TritonAttentionInterceptor(_C(), num_heads=2)
    kv._is_prefill, kv._rows = False, rows
    x = _Host(np.zeros((1, 2, rows, 4), dtype=np.float16))
    assert kv.intercept(x, x, x, layer_idx=0) == "out"
    assert calls == [want]
