"""CPU unit tests for Triton n-gram speculative decoding and TritonLMSession.decode_multi_step."""
from __future__ import annotations

import ast
import logging
from types import SimpleNamespace
import numpy as np
import pytest

from nbxtensor import Tensor
from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler, TritonTextStrategy
from neurobrix.triton.session import TritonLMSession


def test_triton_files_have_zero_torch_imports():
    for rel in (
        "src/neurobrix/triton/core/runtime/runtime_quant.py",
        "src/neurobrix/triton/flow/autoregressive.py",
        "src/neurobrix/triton/session.py",
    ):
        tree = ast.parse(open(rel, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), f"{rel} imports from {mod}"


def test_triton_can_speculate_ngram_zero_fallback_guards():
    h = TritonAutoregressiveHandler.__new__(TritonAutoregressiveHandler)
    h.ctx = SimpleNamespace(speculative="ngram")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        h._can_speculate_ngram(
            SimpleNamespace(kv_wrapper=SimpleNamespace(cache=object()), recurrent_state=None),
            SimpleNamespace(), SimpleNamespace(temperature=0.7, constraint=None), 1,
        )
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        h._can_speculate_ngram(
            SimpleNamespace(kv_wrapper=None, recurrent_state=None),
            SimpleNamespace(), SimpleNamespace(temperature=0.0, constraint=None), 1,
        )


def test_triton_ngram_speculative_loop_greedy_parity(caplog, monkeypatch):
    from neurobrix.triton.flow import autoregressive as ar_mod
    monkeypatch.setattr(ar_mod._nbx_device, "select", lambda _idx: None)

    oracle = [10, 20, 30, 40, 10, 20, 30, 40]

    class _FakeCache:
        def __init__(self):
            self.seq_len = 4
            self.truncated_to = []

        def get_cache_len(self):
            return self.seq_len

        def truncate(self, n):
            self.seq_len = n
            self.truncated_to.append(n)

    class _FakeSession:
        def __init__(self, cache):
            self.kv_wrapper = SimpleNamespace(cache=cache, get_cache_len=cache.get_cache_len)
            self.device_idx = 0
            self.calls = 1

        def decode_step(self, ids):
            tok = oracle[min(self.calls, len(oracle) - 1)]
            self.calls += 1
            self.kv_wrapper.cache.seq_len += 1
            return Tensor.from_numpy(np.asarray([[[float(tok)]]], dtype=np.float32))

        def decode_multi_step(self, ids):
            seq_len = int(ids.shape[1])
            out = []
            for _ in range(seq_len):
                tok = oracle[min(self.calls, len(oracle) - 1)]
                out.append([float(tok)])
                self.calls += 1
                self.kv_wrapper.cache.seq_len += 1
            return Tensor.from_numpy(np.asarray([out], dtype=np.float32))

    class _FakeStrategy(TritonTextStrategy):
        def __init__(self):
            pass

        def get_logits(self, hidden, step_idx):
            return hidden

        def get_logits_all(self, hidden):
            return hidden

    class _FakeGen:
        def __init__(self):
            self.max_tokens = 8
            self.temperature = 0.0
            self.constraint = None
            self._state = SimpleNamespace(generated_tokens=[])

        def step(self, logits, step_idx):
            tid = int(logits.numpy().reshape(-1)[0])
            self._state.generated_tokens.append(tid)
            return Tensor.from_numpy(np.asarray([[tid]], dtype=np.int64)), (len(self._state.generated_tokens) >= self.max_tokens)

        def get_generated_tokens(self):
            return list(self._state.generated_tokens)

    cache = _FakeCache()
    h = TritonAutoregressiveHandler.__new__(TritonAutoregressiveHandler)
    h.ctx = SimpleNamespace(speculative="ngram")
    gen = _FakeGen()
    with caplog.at_level(logging.INFO):
        h._run_ngram_speculative_loop(
            _FakeSession(cache), _FakeStrategy(), gen,
            Tensor.from_numpy(np.asarray([[10, 20, 30, 40]], dtype=np.int64)),
            Tensor.from_numpy(np.asarray([[[float(oracle[0])]]], dtype=np.float32)),
        )
    assert gen._state.generated_tokens == oracle


def test_triton_lmsession_decode_multi_step_uses_whole_pages(monkeypatch):
    from neurobrix.triton import session as sess_mod
    monkeypatch.setattr(sess_mod._nbx_device, "select", lambda _idx: None)

    events = []
    class _FakeKV:
        def update_position_offset(self):
            events.append("update_pos")
        def get_cache_len(self):
            return 10
        def begin_chunk(self, start, real, whole_pages=False):
            events.append(("begin_chunk", start, real, whole_pages))
        def set_decode_mode(self):
            events.append("set_decode_mode")

    class _FakeExec:
        def enable_hidden_states_capture(self):
            pass
        def run(self, run_inputs, skip_kills=False):
            events.append(("run", sorted(run_inputs.keys()), skip_kills))
            return {}
        def get_hidden_states(self, expected_hidden_dim, expected_batch_size):
            return Tensor.from_numpy(np.zeros((1, 3, expected_hidden_dim), dtype=np.float32))

    s = TritonLMSession.__new__(TritonLMSession)
    s.kv_wrapper = _FakeKV()
    s.recurrent_state = None
    s.uses_absolute_position = True
    s.uses_embeds = False
    s.device_idx = 0
    s.graph_inputs = {"input_ids", "position_ids"}
    s.executor = _FakeExec()
    s.hidden_dim = 8
    s._add_visual_stubs = lambda _ri: None
    s._lift_positions = lambda arr: arr

    out = s.decode_multi_step(Tensor.from_numpy(np.asarray([[1, 2, 3]], dtype=np.int64)))
    assert tuple(int(d) for d in out.shape) == (1, 3, 8)
    assert ("begin_chunk", 10, 3, True) in events
    assert "set_decode_mode" in events
