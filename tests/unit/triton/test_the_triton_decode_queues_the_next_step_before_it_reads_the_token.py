"""The Triton decode loop runs one step ahead of the host: a token is sampled and kept on the device, its readback is
queued, the next token's step is queued, and only then is the token read. The step that ran past the last token is
rewound out of the cache, so tokens and cache match the per-token loop; where the rewind is not exact the loop reads
each token first and says once why. Card-less: host stand-ins for the session, the strategy, the token and the
library's copy and event."""
import logging

import numpy as np
import pytest

from nbxtensor import DType, Tensor
from neurobrix.kernels import census as _census
from neurobrix.triton import generator as G
from neurobrix.triton.core.flow import decode_run_ahead as RA
from neurobrix.triton.flow import autoregressive as AR

_EOS = 3


class _Token:
    """A sampled id on the 'device': read only through `item` (the per-token loop) or the readback."""
    ndim = 2

    def __init__(self, i):
        self.i = i

    def item(self):
        return self.i

    def reshape(self, *shape):
        return self

    def narrow(self, dim, start, length):
        return self


class _Logits:
    """[1, vocab] logits carrying the token the strategy names next."""
    ndim, nbx_dtype, shape = 2, DType.float32, (1, 16)

    def __init__(self, nxt):
        self.nxt = nxt


class _Cache:
    def __init__(self, n):
        self.n, self.host_spill, self.truncations = n, None, []

    def get_cache_len(self):
        return self.n

    def truncate(self, length):
        assert 0 <= length <= self.n
        self.truncations.append(length)
        self.n = length


class _Wrapper:
    def __init__(self, n):
        self.cache = _Cache(n)

    def get_cache_len(self):
        return self.cache.get_cache_len()


class _Session:
    """One position per decode step; the hidden carries the fed token so the logits can name the next one."""

    def __init__(self, events, prompt_len=4):
        self.events, self.recurrent_state = events, None
        self.kv_wrapper = _Wrapper(prompt_len)

    def decode_step(self, ids, inputs_embeds=None):
        self.events.append(("step", ids.i))
        self.kv_wrapper.cache.n += 1
        return ids.i


class _Strategy:
    """The next token is a fixed function of the fed one; token 0 is the prompt's last."""
    order = {0: 7, 7: 5, 5: 9, 9: _EOS, _EOS: 11}

    def get_logits(self, hidden, step_idx):
        return _Logits(self.order[hidden])

    def embed_token(self, next_token, step_idx):
        return None

    def prepare_decode_input(self, next_token, token_embed, batch_size):
        return next_token, None


class _Readback:
    def __init__(self, events):
        self.events, self.held = events, None

    def start(self, token):
        self.events.append(("readback", token.i))
        self.held = token.i

    def token(self):
        self.events.append(("read", self.held))
        return self.held


def _generator(max_tokens, eos=_EOS):
    g = G.TritonGenerator({"max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                           "repetition_penalty": 1.0, "eos_token_id": eos})
    g._sampler = lambda logits, input_ids=None: _Token(logits.nxt)
    return g


def _decode(monkeypatch, run_ahead, max_tokens=50, eos=_EOS):
    monkeypatch.delenv("NBX_DECODE_TOPK", raising=False)
    monkeypatch.delenv("NBX_DECODE_BOUND", raising=False)
    events = []
    readback = _Readback(events) if run_ahead else None
    seen = []
    monkeypatch.setattr(RA, "readback_for", lambda *a: (seen.append(a), readback)[1])
    monkeypatch.setattr(AR, "_start_speculation", lambda *a: None)
    g = _generator(max_tokens, eos)
    session = _Session(events)
    handler = object.__new__(AR.TritonAutoregressiveHandler)
    handler.ctx = None
    list(handler._decode_steps(session, _Strategy(), g, 0, 1, [1, 2]))
    return g.get_generated_tokens(), session.kv_wrapper.cache, events, seen


def test_the_next_step_is_queued_before_the_token_is_read(monkeypatch):
    _, _, events, seen = _decode(monkeypatch, run_ahead=True)
    assert events[:6] == [("readback", 7), ("step", 7), ("read", 7), ("readback", 5), ("step", 5), ("read", 5)]
    assert len(seen) == 1                       # the readback is asked for once, at the first token


def test_running_ahead_gives_the_tokens_and_the_cache_of_the_per_token_loop(monkeypatch):
    ahead_tokens, ahead_cache, events, _ = _decode(monkeypatch, run_ahead=True)
    plain_tokens, plain_cache, _, _ = _decode(monkeypatch, run_ahead=False)
    assert ahead_tokens == plain_tokens == [7, 5, 9, _EOS]
    assert ahead_cache.n == plain_cache.n == 4 + 3


def test_eos_drops_the_step_that_ran_ahead_and_restores_the_cache_length(monkeypatch):
    _, cache, events, _ = _decode(monkeypatch, run_ahead=True)
    assert ("step", _EOS) in events             # the step past EOS was queued ...
    assert cache.truncations == [4 + 3] and cache.n == 4 + 3     # ... and rewound to its length before it
    assert events[-1] == ("read", _EOS)         # nothing is queued after the last token's read


def test_the_loop_yields_once_per_kept_step_as_the_per_token_loop_does(monkeypatch):
    def yields(run_ahead):
        monkeypatch.setattr(RA, "readback_for", lambda *a: _Readback([]) if run_ahead else None)
        monkeypatch.setattr(AR, "_start_speculation", lambda *a: None)
        handler = object.__new__(AR.TritonAutoregressiveHandler)
        handler.ctx = None
        return list(handler._decode_steps(_Session([]), _Strategy(), _generator(50), 0, 1, [1, 2]))
    assert yields(True) == yields(False) == [0, 1, 2]


def test_the_last_token_the_length_allows_is_read_before_any_step(monkeypatch):
    tokens, cache, events, _ = _decode(monkeypatch, run_ahead=True, max_tokens=2)
    assert tokens == [7, 5] and cache.n == 4 + 1 and cache.truncations == []
    assert events == [("readback", 7), ("step", 7), ("read", 7)]


def test_a_generation_ended_by_its_length_matches_the_per_token_loop(monkeypatch):
    ahead = _decode(monkeypatch, run_ahead=True, max_tokens=3, eos=None)
    plain = _decode(monkeypatch, run_ahead=False, max_tokens=3, eos=None)
    assert ahead[0] == plain[0] == [7, 5, 9] and ahead[1].n == plain[1].n == 4 + 2


def test_a_requested_stop_rewinds_the_step_that_ran_ahead(monkeypatch):
    monkeypatch.setattr(G.decode_stop, "requested", lambda n: n >= 2)
    tokens, cache, events, _ = _decode(monkeypatch, run_ahead=True)
    assert tokens == [7, 5] and ("step", 5) in events and cache.truncations == [4 + 1] and cache.n == 4 + 1


# ---- the refusals ---------------------------------------------------------------------------------------------------

def _plain_session():
    return _Session([])


@pytest.mark.parametrize("change, why", [
    (lambda s: s.__setattr__("recurrent_state", object()), "a recurrent state does not rewind a step"),
    (lambda s: s.kv_wrapper.cache.__setattr__("host_spill", object()), "a KV host tier"),
    (lambda s: s.__setattr__("kv_wrapper", None), "no paged KV cache to rewind a step"),
    (lambda s: delattr(_Cache, "truncate"), "no paged KV cache to rewind a step"),
])
def test_a_request_whose_rewind_is_not_exact_reads_each_token_first(change, why, monkeypatch):
    monkeypatch.delenv(RA.DISABLE_SWITCH, raising=False)
    monkeypatch.setattr(_Cache, "truncate", _Cache.truncate)    # restored after the cell that removes it
    session = _plain_session()
    change(session)
    assert RA.refusal(session, 1, False).startswith(why)


def test_a_plain_request_is_not_refused(monkeypatch):
    monkeypatch.delenv(RA.DISABLE_SWITCH, raising=False)
    assert RA.refusal(_plain_session(), 1, False) == ""


def test_a_batch_a_debug_read_a_census_shadow_and_the_switch_each_refuse_by_name(monkeypatch):
    monkeypatch.delenv(RA.DISABLE_SWITCH, raising=False)
    assert "batch of 2" in RA.refusal(_plain_session(), 2, False)
    assert "NBX_DEBUG_DECODE" in RA.refusal(_plain_session(), 1, True)
    monkeypatch.setitem(_census._ACTIVE, "census", True)
    assert "census shadow" in RA.refusal(_plain_session(), 1, False)
    monkeypatch.setitem(_census._ACTIVE, "census", False)
    monkeypatch.setenv(RA.DISABLE_SWITCH, "1")
    assert RA.refusal(_plain_session(), 1, False) == f"{RA.DISABLE_SWITCH}=1"
    monkeypatch.setenv(RA.DISABLE_SWITCH, "0")
    assert RA.refusal(_plain_session(), 1, False) == ""


def test_the_switch_turns_the_loop_into_the_per_token_loop(monkeypatch):
    """The real `readback_for` behind the loop: with the switch set, no readback is built and every token is read
    before its next step."""
    monkeypatch.setenv(RA.DISABLE_SWITCH, "1")
    monkeypatch.setattr(RA, "_SAID", set())
    monkeypatch.setattr(RA.TokenReadback, "on", classmethod(lambda cls, t: pytest.fail("a readback was built")))
    monkeypatch.setattr(AR, "_start_speculation", lambda *a: None)
    g = _generator(50)
    events = []
    session = _Session(events)
    handler = object.__new__(AR.TritonAutoregressiveHandler)
    handler.ctx = None
    list(handler._decode_steps(session, _Strategy(), g, 0, 1, [1, 2]))
    assert g.get_generated_tokens() == [7, 5, 9, _EOS] and session.kv_wrapper.cache.truncations == []
    assert events == [("step", 7), ("step", 5), ("step", 9)]


def test_a_host_token_reads_each_token_first_and_says_so_once(caplog, monkeypatch):
    monkeypatch.delenv(RA.DISABLE_SWITCH, raising=False)
    monkeypatch.setattr(RA, "_SAID", set())
    monkeypatch.setattr(RA.log, "propagate", True)
    _library(monkeypatch)              # a card's copy and event would be granted: the host token alone refuses
    token = Tensor.empty_host((1, 1), DType.int64)
    with caplog.at_level(logging.INFO, logger=RA.log.name):
        for _ in range(3):
            assert RA.readback_for(_plain_session(), 1, token, False) is None
    said = [r.getMessage() for r in caplog.records if "[DecodeRunAhead]" in r.getMessage()]
    assert len(said) == 1 and "sampled on the host" in said[0]


# ---- the readback itself, the library's copy and event stood in ------------------------------------------------------

class _Device:
    def __init__(self, kind, index):
        self.kind, self.index = kind, index


class _CardToken(_Token):
    nbx_dtype = DType.int64

    def __init__(self, i, index=1):
        super().__init__(i)
        self.device = _Device("cuda", index)


class _Host:
    def __init__(self):
        self.value = None

    def numpy(self):
        return np.asarray([self.value], dtype=np.int64)


class _Event:
    def __init__(self, log_):
        self.log = log_

    def record(self):
        self.log.append("record")

    def synchronize(self):
        self.log.append("sync")


def _library(monkeypatch, fail=None):
    log_, selected = [], []
    monkeypatch.setattr(RA, "_pinned_slot", lambda dtype: (log_.append(("slot", dtype)), _Host())[1])

    def event():
        if fail:
            raise fail
        return _Event(log_)
    monkeypatch.setattr(RA, "Event", event)

    def copy(src, dst, non_blocking):
        log_.append(("copy", src.i, non_blocking))
        dst.value = src.i
    monkeypatch.setattr(RA, "copy_async", copy)
    monkeypatch.setattr(RA._nbx_device, "current", lambda: 0)
    monkeypatch.setattr(RA._nbx_device, "select", lambda i: selected.append(i))
    return log_, selected


def test_the_readback_queues_the_copy_then_the_event_and_reads_after_the_wait(monkeypatch):
    log_, selected = _library(monkeypatch)
    rb, why = RA.TokenReadback.on(_CardToken(42))
    assert why == "" and rb is not None and rb.index == 1
    assert log_ == [("slot", DType.int64), "record", "sync"]      # the backend proved once at the first token
    log_.clear()
    rb.start(_CardToken(42))
    assert log_ == [("copy", 42, True), "record"]                 # queued, not waited
    assert rb.token() == 42 and log_[-1] == "sync"
    assert selected == [1, 0, 1, 0]                               # the token's card, then the caller's again


def test_a_backend_without_events_reads_each_token_first_by_name(monkeypatch):
    _library(monkeypatch, fail=RuntimeError("Event create unsupported on backend 'x'"))
    rb, why = RA.TokenReadback.on(_CardToken(1))
    assert rb is None and why.startswith("no pinned host memory or event for cuda devices (RuntimeError")


def test_a_split_step_is_the_step(monkeypatch):
    """`step` is `sample` then `commit`; a commit handed the read token does not read the device again."""
    monkeypatch.delenv("NBX_DECODE_TOPK", raising=False)
    g = _generator(50)

    class _NoRead(_Token):
        def item(self):
            raise AssertionError("the token was read again")
    g._sampler = lambda logits, input_ids=None: _NoRead(logits.nxt)
    token = g.sample(_Logits(9), 0)
    assert g.get_generated_tokens() == []                         # sampling takes nothing
    assert g.commit(token, 0, 9) is False and g.get_generated_tokens() == [9]
    assert g.commit(_NoRead(_EOS), 1, _EOS) is True
    h = _generator(50)
    assert h.step(_Logits(_EOS), 0)[1] is True and h.get_generated_tokens() == [_EOS]


def test_the_census_pace_is_asked_after_each_token_but_the_last(monkeypatch):
    calls = []
    monkeypatch.setattr(AR._triton_census, "pace", lambda length: (calls.append(length), 0)[1])
    _decode(monkeypatch, run_ahead=False)
    assert calls == [5, 6, 7]                   # after tokens 7, 5, 9; never after EOS


def test_the_census_pace_skips_a_session_without_a_kv_cache():
    from types import SimpleNamespace
    AR._census_pace(SimpleNamespace(kv_wrapper=None), _generator(5))
