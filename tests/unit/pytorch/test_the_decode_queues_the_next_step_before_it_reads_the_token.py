"""The PyTorch decode loop runs one step ahead of the host from the second token on: a token is sampled and kept on the
device, its readback is queued, the next token's step is queued, and only then is the token read. The first token is
read before any decode step, so the run-ahead adds nothing to the time to the first token. The step that ran past the
last token is rewound out of the cache, so tokens and cache match the per-token loop; where the rewind is not exact the loop reads
each token first and says once why. Sampling and the repetition penalty never read the device back."""
import logging

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from neurobrix.pytorch.core.flow import decode_run_ahead  # noqa: E402
from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler  # noqa: E402
from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator  # noqa: E402
from neurobrix.pytorch.core.module.autoregressive.samplers import _apply_repetition_penalty  # noqa: E402

_V = 16
_EOS = 3


class _HostReads(TorchDispatchMode):
    """Counts the ops that hand a device value to the host."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.is_nonzero.default):
            self.reads += 1
        return func(*args, **(kwargs or {}))


class _Cache:
    def __init__(self, n):
        self.n, self.host_spill = n, None

    def get_seq_len(self):
        return self.n

    def truncate(self, length):
        self.n = length


class _Session:
    """One position per decode step; the hidden row carries the fed token so the logits can name the next one."""

    def __init__(self, events, prompt_len=4):
        self.events, self.recurrent_state = events, None
        self.kv_wrapper = type("W", (), {})()
        self.kv_wrapper.cache = _Cache(prompt_len)

    def decode_step(self, ids, inputs_embeds=None):
        self.events.append(("step", int(ids.reshape(-1)[0])))
        self.kv_wrapper.cache.n += 1
        return ids.reshape(1, 1, 1).float()


class _Strategy:
    """The next token is a fixed function of the fed one; token 0 is the prompt's last."""
    order = {0: 7, 7: 5, 5: 9, 9: _EOS}

    def get_logits(self, last_hidden, step_idx):
        logits = torch.zeros(1, 1, _V)
        logits[0, 0, self.order[int(last_hidden.reshape(-1)[0])]] = 1.0
        return logits

    def embed_token(self, next_token, step_idx):
        return next_token

    def prepare_decode_input(self, next_token, token_embed, batch_size):
        return next_token.reshape(1, 1), None


class _Readback:
    def __init__(self, events):
        self.events, self.held = events, None

    def start(self, token):
        self.events.append(("readback", int(token.reshape(-1)[0])))
        self.held = token.clone()

    def token(self):
        self.events.append(("read", int(self.held.reshape(-1)[0])))
        return int(self.held.reshape(-1)[0])


def _decode(monkeypatch, run_ahead, max_tokens=50):
    events = []
    readback = _Readback(events) if run_ahead else None
    monkeypatch.setattr(decode_run_ahead, "readback_for", lambda *a: readback)
    g = AutoregressiveGenerator({"max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                                 "repetition_penalty": 1.0, "eos_token_id": _EOS, "vocab_size": _V})
    session = _Session(events)
    handler = object.__new__(AutoregressiveHandler)
    list(handler.decode_steps(session, _Strategy(), g, torch.zeros(1, 1, 1), 1))
    return g._state.generated_tokens, session.kv_wrapper.cache.n, events


def test_the_next_step_is_queued_before_the_token_is_read(monkeypatch):
    _, _, events = _decode(monkeypatch, run_ahead=True)
    assert events[:7] == [("step", 7), ("readback", 5), ("step", 5), ("read", 5), ("readback", 9), ("step", 9),
                          ("read", 9)]


def test_the_first_token_is_taken_before_any_decode_step_is_queued(monkeypatch):
    """The time to the first token holds no decode step: the first token is committed (where `flow.first_token` is
    stamped) and only then is the readback asked for and the first decode step queued."""
    events = []
    real_commit = AutoregressiveGenerator.commit

    def commit(self, next_token, step_idx, *a, **k):
        events.append(("commit", step_idx))
        return real_commit(self, next_token, step_idx, *a, **k)
    monkeypatch.setattr(AutoregressiveGenerator, "commit", commit)
    readback = _Readback(events)
    monkeypatch.setattr(decode_run_ahead, "readback_for", lambda *a: (events.append(("asked",)), readback)[1])
    g = AutoregressiveGenerator({"max_tokens": 50, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                                 "repetition_penalty": 1.0, "eos_token_id": _EOS, "vocab_size": _V})
    handler = object.__new__(AutoregressiveHandler)
    list(handler.decode_steps(_Session(events), _Strategy(), g, torch.zeros(1, 1, 1), 1))
    assert events[:4] == [("commit", 0), ("asked",), ("step", 7), ("readback", 5)]


def test_running_ahead_gives_the_tokens_and_the_cache_of_the_per_token_loop(monkeypatch):
    ahead_tokens, ahead_len, events = _decode(monkeypatch, run_ahead=True)
    plain_tokens, plain_len, _ = _decode(monkeypatch, run_ahead=False)
    assert ahead_tokens == plain_tokens == [7, 5, 9, _EOS]
    assert ("step", _EOS) in events and ahead_len == plain_len == 4 + 3


def test_the_last_token_the_length_allows_is_read_before_any_step(monkeypatch):
    tokens, length, events = _decode(monkeypatch, run_ahead=True, max_tokens=3)
    assert tokens == [7, 5, 9] and length == 4 + 2
    assert events == [("step", 7), ("readback", 5), ("step", 5), ("read", 5)]


@pytest.mark.parametrize("change, why", [
    (lambda s: s.__setattr__("recurrent_state", object()), "a recurrent state does not rewind a step"),
    (lambda s: s.kv_wrapper.cache.__setattr__("host_spill", object()), "a KV host tier"),
    (lambda s: s.__setattr__("kv_wrapper", None), "no paged KV cache to rewind a step"),
])
def test_a_request_whose_rewind_is_not_exact_reads_each_token_first(change, why):
    session = _Session([])
    change(session)
    assert decode_run_ahead.refusal(session, 1, False).startswith(why)


def test_a_batch_a_debug_read_and_the_switch_each_refuse_by_name(monkeypatch):
    assert "batch of 2" in decode_run_ahead.refusal(_Session([]), 2, False)
    assert "NBX_DEBUG_DECODE" in decode_run_ahead.refusal(_Session([]), 1, True)
    monkeypatch.setenv(decode_run_ahead.DISABLE_SWITCH, "1")
    assert decode_run_ahead.DISABLE_SWITCH in decode_run_ahead.refusal(_Session([]), 1, False)


def test_a_cpu_decode_reads_each_token_first_and_says_so_once(caplog, monkeypatch):
    monkeypatch.setattr(decode_run_ahead, "_SAID", set())
    logger = decode_run_ahead.log
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.INFO, logger=logger.name):
        for _ in range(3):
            assert decode_run_ahead.readback_for(_Session([]), 1, torch.zeros(1, 1, dtype=torch.long), False) is None
    said = [r.getMessage() for r in caplog.records if "[DecodeRunAhead]" in r.getMessage()]
    assert len(said) == 1 and "cpu device" in said[0]


def test_sampling_leaves_the_token_on_the_device_and_the_commit_reads_it():
    g = AutoregressiveGenerator({"max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                                 "repetition_penalty": 1.3, "eos_token_id": _EOS, "vocab_size": _V})
    g.set_prompt_ids([1, 2, 2])
    logits = torch.randn(1, _V, generator=torch.Generator().manual_seed(0))
    g.sample(logits, 0)                      # the first sample uploads the prompt's ids once
    with _HostReads() as mode:
        token = g.sample(logits, 1)
    assert mode.reads == 0
    with _HostReads() as mode:
        g.commit(token, 1)
    assert mode.reads == 1 and g._state.generated_tokens == [int(token)]


def test_the_repetition_penalty_never_reads_the_device_back():
    logits = torch.randn(1, _V, generator=torch.Generator().manual_seed(1))
    with _HostReads() as mode:
        _apply_repetition_penalty(logits, torch.tensor([[1, 4, 4, 40]]), 1.3)
    assert mode.reads == 0
