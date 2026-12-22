"""The speech leg receives the hidden rows of the whole tts span, on the PyTorch and the Triton branch.

A staged vlm flow decodes on the decoder cache: the first forward covers the whole context (the prefill), every
later one the single new token. The speech leg conditions on the hidden row of every position of its tts span, so
the flow keeps the rows of each forward as it happens (the prefill's, then one per cached step) and hands the leg
the concatenation `[1, S, H]` in position order. Before, it was handed the last forward's output alone, `[1, 1, H]`,
and refused: "the final decode forward covers 1 positions but the tts span ends at 34 - hidden rows unavailable".

The decode loop of the flow runs for real, with the real step protocol (`DecodeSteps`) over a fake cache; the LM
is a fake whose row for position p is the number p, so the rows the leg receives say which positions they cover.

Both decodes are run: on the cache (the prefill's rows, then one row per cached step), and without it (the recompute
oracle: every forward covers the whole context, so each one's rows REPLACE what was kept; keeping them all would
hand the leg the same positions several times).
"""
from __future__ import annotations

import json
import types

import numpy as np
import pytest

from tests.unit.decoder_facts import TABLE, decoding
from tests.unit.tokenizer_facts import runner

PROMPT_IDS = [5, 6, 7, 8]
TTS_BOS, TTS_EOS = 100, 101
GENERATED = [21, 22, 23, TTS_EOS]      # the tts-eos ends the decode: it is sampled, never fed
HIDDEN = 3


class _Cache:   # the decoder cache the step protocol drives
    def use_branch(self, _b):
        pass

    def update_position_offset(self):
        pass

    def set_decode_mode(self, actual_seq_len=None):
        pass


class _Tokenizer:
    pass


def _ctx(tmp_path, dtype):
    topology = decoding("vlm", "lm", vlm={}, speech={
        "condition_type": "hidden_text_merge", "tts_bos_token_id": TTS_BOS, "tts_eos_token_id": TTS_EOS})
    tensors = {"input::position_ids": {"shape": ["B", "S"]}}
    (tmp_path / "components" / "lm").mkdir(parents=True)
    (tmp_path / "components" / "lm" / "graph.json").write_text(json.dumps({"tensors": tensors}))
    lm = types.SimpleNamespace(_dag={"tensors": tensors}, _weights={TABLE: object()})
    return types.SimpleNamespace(
        pkg=types.SimpleNamespace(topology=topology, defaults={"max_tokens": 16},
                                  cache_path=str(tmp_path)),
        variable_resolver=types.SimpleNamespace(resolved={"global.prompt": "hi", "global.mode": _mode()}, resolve_all=lambda: {}),
        modules={"tokenizer": runner(eos_token_id=[0, TTS_EOS])}, executors={"lm": lm}, persistent_mode=True, primary_device="cpu",
        compute_dtype={"lm": dtype}.__getitem__)       # the decoder's context is made at the decoder's dtype


def _mode():
    from neurobrix.core.flow.base import SPEECH_MODE
    return SPEECH_MODE


def _lm_forward(engine, to_numpy, make):
    """The LM fake: rows of the fed positions, each row filled with its absolute position."""
    resolved = engine.ctx.variable_resolver.resolved

    def _execute_component(name, *_a, **_k):
        if name != "lm":
            return
        pos = to_numpy(resolved["position_ids"]).reshape(-1)
        rows = np.broadcast_to(pos.reshape(1, -1, 1).astype(np.float32), (1, len(pos), HIDDEN)).copy()
        resolved["lm.output_0"] = make(rows)
    engine._execute_component = _execute_component
    engine._get_component_output = lambda name: resolved.get(f"{name}.output_0")
    engine._ensure_weights_loaded = lambda name: None
    engine._tokenize_with_placeholder_run = lambda *a, **k: (list(PROMPT_IDS), 0, 0)


def _sampled(monkeypatch, module):
    ids = iter(GENERATED)
    monkeypatch.setattr(module, "sample_next_id", lambda sampler, logits, generated: next(ids))


def _check(received):
    assert len(received) == 1
    rows = received[0]["lm_hidden"]
    rows = rows.numpy() if hasattr(rows, "numpy") else rows.data
    n_ids = len(PROMPT_IDS) + 1 + len(GENERATED)           # + the tts-bos the audio-mode prompt ends with
    span_end = n_ids - 1                                   # the tts-eos position: the span stops before it
    assert rows.shape == (1, span_end, HIDDEN)             # a row for every position the LM has run
    assert rows[0, :, 0].tolist() == list(range(span_end))  # ... in position order, none twice
    assert received[0]["full_ids"] == PROMPT_IDS + [TTS_BOS] + GENERATED


CACHE_OR_NOT = pytest.mark.parametrize("cached", [True, False], ids=["on_the_cache", "recomputing_the_whole_context"])


@CACHE_OR_NOT
def test_the_pytorch_branch_hands_the_speech_leg_the_rows_of_every_position(cached, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import neurobrix.core.flow.decoder_cache as decoder_cache
    import neurobrix.pytorch.core.flow.speech_cfm as speech_cfm
    import neurobrix.pytorch.core.flow.table_gather as table_gather
    import neurobrix.pytorch.core.flow.vlm as cvlm
    import neurobrix.pytorch.core.module.autoregressive.samplers as samplers
    import neurobrix.core.module.sampling_contract as sampling_contract

    received = []
    monkeypatch.setattr(speech_cfm, "SpeechCFMLeg", lambda engine: types.SimpleNamespace(run=received.append))
    monkeypatch.setattr(sampling_contract, "sampler_config", lambda *a, **k: {})
    monkeypatch.setattr(sampling_contract, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(samplers, "CombinedSampler", lambda cfg: None)
    _sampled(monkeypatch, samplers)
    monkeypatch.setattr(cvlm, "_effective_sampling", lambda ctx, defaults: ({}, set()))
    monkeypatch.setattr(table_gather, "gather_rows", lambda w, ids, device, dtype: torch.zeros(1, len(ids[0]), HIDDEN))
    monkeypatch.setattr(decoder_cache, "open_decoder_cache", lambda *a: _Cache() if cached else None)

    engine = object.__new__(cvlm.VLMEngine)
    engine.ctx = _ctx(tmp_path, torch.float32)
    _lm_forward(engine, lambda t: t.numpy(), torch.from_numpy)
    engine._execute_staged_splice(engine.ctx.pkg.topology["flow"]["vlm"])
    _check(received)


class _T:   # the slice of Tensor the staged decode loop touches, over numpy
    def __init__(self, a):
        self.data = np.asarray(a)

    shape = property(lambda self: self.data.shape)
    dtype = property(lambda self: self.data.dtype)
    device = "cpu"

    def __getitem__(self, idx):
        return _T(self.data[idx])

    def __setitem__(self, idx, val):
        self.data[idx] = val.data if isinstance(val, _T) else val

    def to(self, *_a):
        return self

    def narrow(self, dim, start, length):
        return _T(np.take(self.data, range(start, start + length), axis=dim))

    def numpy(self):
        return self.data

    @staticmethod
    def from_numpy(a):
        return _T(a)

    @staticmethod
    def cat(tensors, dim=0):
        return _T(np.concatenate([t.data for t in tensors], axis=dim))


@CACHE_OR_NOT
def test_the_triton_branch_hands_the_speech_leg_the_rows_of_every_position(cached, tmp_path, monkeypatch):
    import neurobrix.triton.flow.decoder_cache as decoder_cache
    import neurobrix.triton.flow.speech_cfm as speech_cfm
    import neurobrix.triton.flow.table_gather as table_gather
    import neurobrix.triton.flow.vlm as tvlm

    received = []
    monkeypatch.setattr(speech_cfm, "SpeechCFMLeg", lambda engine: types.SimpleNamespace(run=received.append))
    monkeypatch.setattr(tvlm, "sampler_config", lambda *a, **k: {})
    monkeypatch.setattr(tvlm, "CombinedSampler", lambda cfg: None)
    monkeypatch.setattr(tvlm, "_effective_sampling", lambda ctx, defaults: ({}, set()))
    monkeypatch.setattr(tvlm, "enforce_sampling_support", lambda *a, **k: None)
    import nbxtensor
    monkeypatch.setattr(tvlm, "Tensor", _T)
    monkeypatch.setattr(nbxtensor, "cat", _T.cat)
    monkeypatch.setattr(table_gather, "gather_rows", lambda w, ids, dtype: _T(np.zeros((1, len(ids[0]), HIDDEN), np.float32)))
    monkeypatch.setattr(nbxtensor, "zeros", lambda shape, dtype=None, device=None: _T(np.zeros(shape, dtype=dtype or np.float32)))
    _sampled(monkeypatch, tvlm)
    monkeypatch.setattr(decoder_cache, "open_decoder_cache", lambda *a: _Cache() if cached else None)

    engine = object.__new__(tvlm.TritonVLMEngine)
    engine.ctx = _ctx(tmp_path, nbxtensor.DType.float32)
    _lm_forward(engine, lambda t: t.data, _T)
    engine._execute_staged_splice(engine.ctx.pkg.topology["flow"]["vlm"])
    _check(received)
