"""The read pattern a container declares for its decode LM reaches the KV cache through every door that opens one: the
flows' opener of both branches, the Triton autoregressive session, and the compiled session's factory.

The cache's own reading of a pattern is proven beside it (test_a_decoder_reads_the_keys_its_container_declares,
test_the_triton_kv_reads_the_declared_keys). If a door handed nothing, every layer would read every key: on a prompt
shorter than the window no refusal sounds, and a long answer reads keys the model never reads."""
import types

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.decoder_facts import decoding
from tests.unit.flow import test_every_decoding_flow_opens_the_one_cache as one_cache

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

W = 7
LM = {"layer_types": ["sliding_attention", "full_attention", "sliding_attention"], "sliding_window": W,
      "use_bidirectional_attention": "vision"}
SPAN = ((2, 5),)
DECLARED = [(W, SPAN), (None, ()), (W, SPAN)]
CAUSAL = [(None, ())] * 3
BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def _opener(branch):
    if branch == "triton":
        from neurobrix.triton.flow.decoder_cache import open_decoder_cache
    else:
        pytest.importorskip("torch")
        from neurobrix.core.flow.decoder_cache import open_decoder_cache

    def opened(ctx, *args, **kwargs):
        ctx.mode = {"pytorch": "compiled", "triton": "triton"}[branch]
        return open_decoder_cache(ctx, *args, **kwargs)
    return opened


def _ctx(decode_lm="dec", **facts):
    ctx = one_cache._ctx(one_cache._Executor(one_cache._decoder_dag("input")))
    ctx.pkg = types.SimpleNamespace(
        topology=decoding("vlm", decode_lm, components=("dec", "other"), vlm={}),
        defaults={"lm_config": {**LM, **facts}})
    return ctx


def _reads(cache):
    return [cache.mask_of(i) for i in range(3)]


@pytest.fixture(autouse=True)
def _with_a_cache(monkeypatch):
    monkeypatch.delenv("NBX_KV_RECOMPUTE", raising=False)


@BRANCHES
def test_the_decode_lm_gets_its_window_and_the_request_s_image_spans(branch):
    assert _reads(_opener(branch)(_ctx(), "dec", 64, image_spans=SPAN)) == DECLARED


@BRANCHES
def test_another_decoder_of_the_model_reads_every_key(branch):
    """`lm_config` describes the decode LM alone."""
    assert _reads(_opener(branch)(_ctx(decode_lm="other"), "dec", 64, image_spans=SPAN)) == CAUSAL


@BRANCHES
def test_the_next_request_on_the_same_cache_starts_without_image_spans(branch):
    ctx = _ctx()
    held = _opener(branch)(ctx, "dec", 64, image_spans=SPAN)
    assert _opener(branch)(ctx, "dec", 64) is held
    assert _reads(held) == [(W, ()), (None, ()), (W, ())]


@BRANCHES
def test_a_layer_count_that_is_not_the_graph_s_is_refused(branch):
    with pytest.raises(ContractRefusal, match="names 1 layers"):
        _opener(branch)(_ctx(layer_types=["full_attention"]), "dec", 64)


def test_the_triton_text_session_gets_the_declared_window(monkeypatch):
    """`_setup_kv_interceptor`, the one way every text request of the Triton branch, served or not, opens its cache."""
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler as Handler
    flow = Handler.__new__(Handler)
    flow.ctx = types.SimpleNamespace(kv_quant="none", mode="triton")
    cache = types.SimpleNamespace(num_layers=3, num_kv_heads=2, kv_quant="none")
    monkeypatch.setattr(Handler, "_get_or_create_kv_cache", lambda self, *_a, **_kw: cache)
    registered = {}
    executor = types.SimpleNamespace(register_triton_interceptors=registered.update)
    sdpa = "aten::scaled_dot_product_attention"
    kv = flow._setup_kv_interceptor(executor, dict(LM), 2, True, True, {sdpa}, None)
    assert kv.cache is cache and registered[sdpa].__self__ is kv
    assert [kv.mask_of(i)[0] for i in range(3)] == [W, None, W]


def test_the_compiled_session_s_factory_hands_the_declared_window(monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.cache.factory import StateCacheFactory
    from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig
    config = KVCacheConfig(num_layers=3, num_kv_heads=2, k_head_dim=8, v_head_dim=8, max_cache_len=64,
                           dtype="float32", page_tokens=4, async_release=False)
    monkeypatch.setattr(StateCacheFactory, "config", staticmethod(lambda *_a: config))
    kv = StateCacheFactory.create(None, dict(LM), "cpu", None)
    assert [kv.mask_of(i)[0] for i in range(3)] == [W, None, W]
