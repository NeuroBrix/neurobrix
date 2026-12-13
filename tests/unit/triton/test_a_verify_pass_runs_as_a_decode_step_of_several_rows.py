"""A speculative verify pass is a decode step of n rows where the paged cache takes it (`begin_rows`): the interceptor
leaves prefill mode, the replay key carries the rows, and a cache that cannot (quantized, spilled, several sequences,
too many rows) is refused by name rather than run through a different path unannounced."""
import pytest

from neurobrix.triton.kv_cache import TritonAttentionInterceptor


class _Cache:
    num_kv_heads, batch, spilled, kv_quant, max_decode_rows = 2, 1, 0, "none", 5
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
                                    ({}, 6), ({}, 1)])
def test_a_step_the_cache_cannot_take_is_refused_by_name(cache, n):
    i = _icpt(**cache)
    assert i.rows_supported(n) is False
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: a decode step of"):
        i.begin_rows(n)
    assert i._is_prefill is True


def test_the_session_takes_the_rows_path_only_where_the_cache_does():
    import inspect
    from neurobrix.triton.session import TritonLMSession
    src = inspect.getsource(TritonLMSession.decode_multi_step)
    assert "rows_supported(n)" in src and "begin_rows(n)" in src and "_run_prefill_chunk" in src
