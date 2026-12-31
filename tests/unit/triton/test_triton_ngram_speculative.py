"""CPU unit tests for `--speculative ngram` on the Triton branch: the option gate, the refusals by name, and the verify
loop proven lossless against the one-token loop on a deterministic fake model (no GPU, no torch)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.state.price import validate_speculative_option
from neurobrix.triton.flow import ngram_speculative as ngram
from neurobrix.core.runtime.steps import drain


def _run(*a):
    return drain(ngram.steps(*a))


def test_validate_speculative_option_triton_gate():
    assert validate_speculative_option("none", execution_mode="triton") == "none"
    assert validate_speculative_option("ngram", execution_mode="triton") == "ngram"
    assert validate_speculative_option("ngram", execution_mode="compiled") == "ngram"
    for mode in ("triton-sequential", "triton_sequential"):
        with pytest.raises(ValueError, match="ZERO FALLBACK.*sequential"):
            validate_speculative_option("ngram", execution_mode=mode)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_speculative_option("eagle3", execution_mode="triton")


# ---- a deterministic fake model: the token after a context is ORACLE[len(context) % len(ORACLE)] -----------------
ORACLE = [5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 5, 6, 7, 3, 4]    # repeats, so the n-gram lookup drafts and sometimes misses


class _T:
    """A tensor stand-in holding rows of token ids (one id per row = the argmax of that row's logits)."""
    def __init__(self, rows):
        self.rows = list(rows)
    def numpy(self):
        return np.asarray(self.rows, dtype=np.int64)
    dense, copies = True, 0
    device = SimpleNamespace(kind="cpu")
    def host_view(self):
        return self.numpy()
    def select(self, dim, i):
        return _T([self.rows[i]])
    def is_contiguous(self):
        return self.dense
    def contiguous(self):
        type(self).copies += 1
        return self


class _Cache:
    kv_quant, max_decode_rows = "none", 8

    def __init__(self, n, held):
        self.n, self.truncations, self.held = n, [], held
    def get_cache_len(self):
        return self.n
    def truncate(self, length):
        assert 0 <= length <= self.n
        self.truncations.append(length)
        self.n = length
        del self.held[length:]                      # the rejected rows' K/V are gone


def _next_id(context):
    return ORACLE[len(context) % len(ORACLE)]


class _Session:
    def __init__(self, prompt):
        self.ctx = list(prompt)           # the tokens whose K/V the cache holds
        self.cache = _Cache(len(prompt), self.ctx)
        self.kv_wrapper = SimpleNamespace(cache=self.cache)
        self.recurrent_state = None
        self.verify_passes = 0
    def decode_step(self, ids, inputs_embeds=None):
        self.ctx.append(int(ids.numpy().reshape(-1)[0]))
        self.cache.n += 1
        return _T([_next_id(self.ctx)])
    def decode_multi_step(self, token_ids):
        self.verify_passes += 1
        rows = []
        for t in token_ids:
            self.ctx.append(int(t))
            self.cache.n += 1
            rows.append(_next_id(self.ctx))
        return _T(rows)


class _Strategy:
    def get_logits(self, hidden, step_idx):
        return _T([hidden.rows[-1]])
    def get_logits_all(self, hidden):
        return hidden
    def embed_token(self, token, step_idx):
        return None
    def prepare_decode_input(self, token, embed, batch):
        return token, None


class _Generator:
    temperature, constraint = 0.0, None
    def __init__(self, max_tokens, eos=None):
        self.max_tokens, self.eos, self.tokens = max_tokens, eos, []
    def reset(self):
        self.tokens = []
    def get_generated_tokens(self):
        return self.tokens
    def step(self, logits, step_idx):
        tid = int(logits.rows[0])
        self.tokens.append(tid)
        return _T([tid]), (tid == self.eos or len(self.tokens) >= self.max_tokens)


def _plain(prompt, max_tokens, eos=None):
    s, g = _Session(prompt), _Generator(max_tokens, eos)
    tok, done = g.step(_Strategy().get_logits(_T([_next_id(prompt)]), 0), 0)
    i = 1
    while not done:
        h = s.decode_step(tok)
        tok, done = g.step(_Strategy().get_logits(h, i), i)
        i += 1
    return g.tokens


@pytest.mark.parametrize("max_tokens", [1, 2, 7, 24])
@pytest.mark.parametrize("eos", [None, 3])
def test_verify_loop_emits_exactly_the_one_token_loop(max_tokens, eos):
    prompt = [5, 6, 7, 8, 9, 5, 6]
    want = _plain(prompt, max_tokens, eos)
    s, g = _Session(prompt), _Generator(max_tokens, eos)
    _run(s, _Strategy(), g, prompt, _T([_next_id(prompt)]))
    assert g.tokens == want
    assert len(g.tokens) <= max_tokens


def test_rejected_draft_rows_are_truncated_and_passes_are_saved():
    prompt = [5, 6, 7, 8, 9, 5, 6]
    s, g = _Session(prompt), _Generator(24)
    _run(s, _Strategy(), g, prompt, _T([_next_id(prompt)]))
    assert s.verify_passes > 0
    assert s.cache.truncations, "the oracle breaks the repetition: a draft must have been cut"
    assert s.cache.n == len(prompt) + len(g.tokens) - 1      # the one-token loop leaves the last emitted token uncached
    assert s.ctx == (prompt + g.tokens)[:len(s.ctx)]          # the cache holds exactly the real stream


def test_refusals_by_name():
    ok = SimpleNamespace(speculative="ngram")
    gen, sess, strat = _Generator(4), _Session([1, 2, 3]), _Strategy()
    assert ngram.can_speculate(SimpleNamespace(speculative="none"), sess, strat, gen, 1, _Strategy) is False
    assert ngram.can_speculate(ok, sess, strat, gen, 1, _Strategy) is True
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*batch_size == 1"):
        ngram.can_speculate(ok, sess, strat, gen, 2, _Strategy)
    hot = _Generator(4); hot.temperature = 0.7
    with pytest.raises(RuntimeError, match="temperature"):
        ngram.can_speculate(ok, sess, strat, hot, 1, _Strategy)
    con = _Generator(4); con.constraint = object()
    with pytest.raises(RuntimeError, match="grammar"):
        ngram.can_speculate(ok, sess, strat, con, 1, _Strategy)
    nokv = _Session([1]); nokv.kv_wrapper = None
    with pytest.raises(RuntimeError, match="paged KV"):
        ngram.can_speculate(ok, nokv, strat, gen, 1, _Strategy)
    rec = _Session([1]); rec.recurrent_state = object()
    with pytest.raises(RuntimeError, match="non-recurrent"):
        ngram.can_speculate(ok, rec, strat, gen, 1, _Strategy)
    with pytest.raises(RuntimeError, match="non-recurrent"):
        ngram.can_speculate(ok, sess, object(), gen, 1, _Strategy)


def test_the_brick_imports_no_torch():
    src = open(ngram.__file__, encoding="utf-8").read()
    assert "import torch" not in src and "from torch" not in src
    assert chr(0x2014) not in src


def _drive_execute(speculative, flow_type):
    """Run the executor's `execute` up to the flow handler on a stand-in, returning the FlowContext the handler got."""
    from unittest.mock import MagicMock
    import neurobrix.triton.core.runtime.executor as ex
    from neurobrix.core.runtime.loader import RuntimePackage
    seen = {}
    import types
    me = MagicMock()
    me.pkg = RuntimePackage(None, None, manifest={}, topology={}, variables={}, defaults={})
    me._request_defaults.return_value = {}
    me.mode, me.speculative, me._binned_request = "triton", speculative, None
    me._detect_flow_type.return_value = flow_type
    me._create_flow_handler.side_effect = lambda ft, ctx: (seen.update(ctx=ctx), types.SimpleNamespace(execute=lambda: {}))[1]
    for name in ("execute_steps", "_request_state", "_request_units", "_flow_context", "_end_of_request", "_process_wide_slots"):
        setattr(me, name, types.MethodType(getattr(ex.RuntimeExecutor, name), me))     # the executor's own, on the stand-in
    ex.RuntimeExecutor.execute(me, {})
    return seen["ctx"]


@pytest.mark.parametrize("mode", ["ngram", "none"])
def test_the_triton_flow_context_carries_the_speculative_mode(mode):
    """A mode the executor holds but the flow context never receives is ignored in silence."""
    assert _drive_execute(mode, "autoregressive_generation").speculative == mode


def test_a_speculative_mode_on_a_flow_that_does_not_read_it_is_refused_by_name():
    with pytest.raises(RuntimeError, match="needs an autoregressive flow.*forward_pass"):
        _drive_execute("ngram", "forward_pass")
    assert _drive_execute("none", "forward_pass").speculative == "none"


def test_the_decode_bound_harness_bounds_the_speculative_budget(monkeypatch):
    prompt = [5, 6, 7, 8, 9, 5, 6]
    monkeypatch.setenv("NBX_DECODE_BOUND", "2")
    s, g = _Session(prompt), _Generator(24)
    _run(s, _Strategy(), g, prompt, _T([_next_id(prompt)]))
    assert g.tokens == _plain(prompt, 2)
    assert len(g.tokens) == 2


def test_the_first_logits_reach_the_dump_callback_once():
    prompt = [5, 6, 7, 8, 9, 5, 6]
    got = []
    s, g = _Session(prompt), _Generator(8)
    _run(s, _Strategy(), g, prompt, _T([_next_id(prompt)]), 1, got.append)
    assert len(got) == 1 and int(got[0].rows[0]) == _next_id(prompt)


def test_the_dump_callback_exists_only_when_a_dump_is_asked(tmp_path):
    from neurobrix.triton.flow.autoregressive import _first_logits_sink
    assert _first_logits_sink(None) is None and _first_logits_sink("") is None
    assert callable(_first_logits_sink(str(tmp_path / "d.json")))


@pytest.mark.parametrize("eos", sorted(set(ORACLE)))
@pytest.mark.parametrize("prompt", [[5, 6, 7, 8, 9, 5, 6], [9, 5, 6, 7, 8, 9, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9, 5, 6]])
def test_a_stop_token_inside_a_draft_ends_the_stream_exactly_where_the_one_token_loop_ends(eos, prompt):
    """The stop id is, over the cases, a drafted and accepted row, the bonus row, or a rejected one: nothing follows it."""
    want = _plain(prompt, 40, eos)
    s, g = _Session(prompt), _Generator(40, eos)
    _run(s, _Strategy(), g, prompt, _T([_next_id(prompt)]))
    assert g.tokens == want
    assert eos not in g.tokens[:-1] and (g.tokens[-1] == eos or len(g.tokens) == 40)
    stream = prompt + g.tokens
    assert s.cache.n in (len(stream) - 1, len(stream)), "uncached last token, or the accepted stop token kept"
    assert s.ctx == stream[:s.cache.n]                    # what the cache holds is the real stream


def test_a_stop_token_that_is_an_accepted_draft_row_stays_in_the_cache():
    """The documented contract in the one case where it differs from the one-token loop."""
    kept = []
    for eos in sorted(set(ORACLE)):
        for prompt in ([5, 6, 7, 8, 9, 5, 6], [9, 5, 6, 7, 8, 9, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9, 5, 6]):
            s, g = _Session(prompt), _Generator(40, eos)
            _run(s, _Strategy(), g, prompt, _T([_next_id(prompt)]))
            if g.tokens[-1] == eos and s.cache.n == len(prompt) + len(g.tokens):
                kept.append((eos, prompt))
    assert kept, "no case puts the stop token inside an accepted draft"


def test_a_cache_bounded_to_its_card_pages_is_refused_by_name():
    sess = _Session([1, 2, 3])
    sess.cache.host_spill = object()
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*bounded to its card pages"):
        ngram.can_speculate(SimpleNamespace(speculative="ngram"), sess, _Strategy(), _Generator(4), 1, _Strategy)


@pytest.mark.parametrize("fact,value,match", [("kv_quant", "int8", "quantised KV cache.*kv_quant='int8'"),
                                              ("kv_quant", "fp8", "quantised KV cache.*kv_quant='fp8'"),
                                              ("max_decode_rows", 4, "5 rows a pass.*takes 4")])
def test_a_cache_that_cannot_take_the_verify_pass_is_refused_by_name_before_any_draft(fact, value, match):
    sess = _Session([1, 2, 3])
    setattr(sess.cache, fact, value)
    with pytest.raises(RuntimeError, match=f"ZERO FALLBACK.*{match}"):
        ngram.can_speculate(SimpleNamespace(speculative="ngram"), sess, _Strategy(), _Generator(4), 1, _Strategy)
    assert sess.verify_passes == 0


class _Row(_T):
    """First-token logits as a flat row (what the dump reads): a one-hot over 16 ids at the token the model picks."""
    _shape = (16,)
    ndim = 1
    def to(self, _dtype):
        return self
    def numpy(self):
        out = np.zeros(16, dtype=np.float32)
        out[int(self.rows[0])] = 1.0
        return out


class _RowStrategy(_Strategy):
    def get_logits(self, hidden, step_idx):
        return _Row([hidden.rows[-1]])


@pytest.mark.parametrize("asked", [True, False])
def test_the_handlers_speculative_start_writes_the_first_token_dump_when_asked(asked, tmp_path, monkeypatch):
    """The handler's call site, with NBX_DUMP_LOGITS set: a speculative run writes the file with the first token's
    argmax (before, it wrote none and a parity read met a stale one); with no dump asked it writes none."""
    import json
    from neurobrix.triton.flow import autoregressive as flow
    monkeypatch.setattr(flow, "TritonTextStrategy", _RowStrategy)
    prompt = [5, 6, 7, 8, 9, 5, 6]
    path = tmp_path / "first_logits.json"
    path.write_text("stale")
    s, g = _Session(prompt), _Generator(8)
    ctx = SimpleNamespace(speculative="ngram")
    started = flow._start_speculation(ctx, s, _RowStrategy(), g, prompt, _T([_next_id(prompt)]), 1,
                                      str(path) if asked else None)
    assert started is not None
    drain(started)
    assert g.tokens == _plain(prompt, 8)
    if asked:
        rec = json.loads(path.read_text())
        assert rec["engine"] == "triton" and rec["argmax"] == _next_id(prompt) and len(rec["logits"]) == 16
    else:
        assert path.read_text() == "stale"


def test_nbx_dump_logits_reaches_the_speculative_start_through_decode_steps(tmp_path, monkeypatch):
    """The environment variable to the callback, through the flow's own `_decode_steps`: the file holds the first
    token's argmax, written by the speculative loop (the env read, `_first_logits_sink` and the loop's call)."""
    import json
    from neurobrix.triton.flow import autoregressive as flow
    monkeypatch.setattr(flow, "TritonTextStrategy", _RowStrategy)
    path = tmp_path / "first_logits.json"
    monkeypatch.setenv("NBX_DUMP_LOGITS", str(path))
    prompt = [5, 6, 7, 8, 9, 5, 6]
    s, g = _Session(prompt), _Generator(8)
    owner = SimpleNamespace(ctx=SimpleNamespace(speculative="ngram"))
    units = list(flow.TritonAutoregressiveHandler._decode_steps(owner, s, _RowStrategy(), g, _T([_next_id(prompt)]), 1,
                                                                prompt))
    assert len(units) >= 2        # a unit per draft-and-verify iteration, so a scheduler can run something between them
    rec = json.loads(path.read_text())
    assert rec["engine"] == "triton" and rec["argmax"] == _next_id(prompt) and g.tokens == _plain(prompt, 8)
    monkeypatch.delenv("NBX_DUMP_LOGITS")
    path.unlink()
    s, g = _Session(prompt), _Generator(8)
    list(flow.TritonAutoregressiveHandler._decode_steps(owner, s, _RowStrategy(), g, _T([_next_id(prompt)]), 1, prompt))
    assert not path.exists()


@pytest.mark.parametrize("dense", [True, False])
def test_a_verify_row_is_copied_only_when_it_is_not_already_contiguous(monkeypatch, dense):
    """`logits_all.select(1, i)` of a [1, rows, vocab] tensor is already one dense row: no copy launch for it."""
    monkeypatch.setattr(_T, "dense", dense)
    monkeypatch.setattr(_T, "copies", 0)
    prompt = [5, 6, 7, 8, 9, 5, 6]
    s, g = _Session(prompt), _Generator(8)
    ngram._verify(s, _Strategy(), g, _T([_next_id(prompt)]), [_next_id(prompt + [_next_id(prompt)]), 1], 0)
    assert (_T.copies == 0) == dense
