"""Card-less unit tests for triton/flow hot-loop optimizations and brick_ratchet gate."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from neurobrix.triton.flow import tts_llm as tts_llm_mod
from tests.unit.decoder_facts import Executor


class _MockTensor:
    """Minimal card-less Tensor stand-in supporting narrow, select, to, numpy."""

    def __init__(self, arr: np.ndarray, device: str = "cuda:0") -> None:
        self._arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def nbx_dtype(self):
        return self._arr.dtype

    def to(self, dtype=None, device=None) -> _MockTensor:
        if dtype is None:
            return self
        np_dt = np.float32 if str(dtype).endswith("float32") else self._arr.dtype
        return _MockTensor(self._arr.astype(np_dt), device or self.device)

    def narrow(self, dim: int, start: int, length: int) -> _MockTensor:
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _MockTensor(self._arr[tuple(sl)], self.device)

    def select(self, dim: int, index: int) -> _MockTensor:
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = index
        return _MockTensor(self._arr[tuple(sl)], self.device)

    @staticmethod
    def from_numpy(arr) -> _MockTensor:
        return _MockTensor(arr)

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeKV:
    def branch_state(self):
        return "cond"

    def new_branch(self):
        return "uncond"

    def use_branch(self, b):
        pass

    def update_position_offset(self):
        pass

    def set_decode_mode(self, actual_seq_len=1):
        pass


def test_tts_llm_on_device_speech_head_and_kv_no_concat(monkeypatch) -> None:
    """tts_llm narrows hidden on device before host speech_head projection and avoids O(N^2) concat when _kv is active."""
    monkeypatch.setattr(tts_llm_mod, "Tensor", _MockTensor)
    monkeypatch.setattr(tts_llm_mod._nbx_device, "select", lambda idx: None)

    rng = np.random.default_rng(11)
    hidden_np = rng.standard_normal((1, 5, 4)).astype(np.float32)
    head_np = rng.standard_normal((7, 4)).astype(np.float32)

    host_shapes = []

    def _track_float32_host(x):
        arr = x.numpy() if isinstance(x, _MockTensor) else np.asarray(x)
        host_shapes.append(arr.shape)
        return arr.astype(np.float32)

    monkeypatch.setattr(tts_llm_mod, "float32_host", _track_float32_host)

    logits = tts_llm_mod._project_speech_logits_host(_MockTensor(hidden_np), head_np)
    assert logits.dtype == np.float32 and logits.shape == (1, 1, 7)
    np.testing.assert_allclose(logits, hidden_np[:, -1:, :] @ head_np.T, rtol=1e-5, atol=1e-5)
    assert (1, 5, 4) not in host_shapes

    from neurobrix.triton.flow import decoder_cache as dc_mod

    monkeypatch.setattr(dc_mod, "open_decoder_cache", lambda ctx, name, mt: _FakeKV())
    monkeypatch.setattr(tts_llm_mod._triton_census, "pace", lambda n: 0)
    monkeypatch.setattr(tts_llm_mod.decode_stop, "requested", lambda n: False)
    monkeypatch.setattr(tts_llm_mod, "draw_from_masked_logits", lambda *a, **k: 2)
    monkeypatch.setattr(tts_llm_mod, "tts_llm_text_ids", lambda *a: [1, 2])      # the text rules: not this cell's subject
    # an unguided speech LM (its guidance decision is the cascade's, not this cell's subject)
    monkeypatch.setattr("neurobrix.core.guidance_cascade.guidance_cascade", lambda *a, **k: (None, False))

    concat_calls = []
    orig_concat = np.concatenate

    def _spy_concat(seq, axis=0):
        concat_calls.append((axis, [np.asarray(s).shape for s in seq]))
        return orig_concat(seq, axis=axis)

    monkeypatch.setattr(tts_llm_mod.np, "concatenate", _spy_concat)

    resolved = {"global.prompt": "hi", "global.seed": 0}
    eng = object.__new__(tts_llm_mod.TritonTTSLLMEngine)
    eng.ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            manifest={}, cache_path=None,
            topology={"flow": {"stages": [{"role": "speaker_embedding", "component": "ve"},
                                          {"role": "speech_lm", "component": "lm", "execution": "autoregressive", "auxiliary_weights": {"text_emb": "te", "speech_emb": "se", "speech_head": "sh"}}],
                               "speech": {"components": {}}}},
            defaults={"max_tokens": 4, "temperature": 0.0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "speech_stop_token_id": 99, "speech_start_token_id": 0, "speech_start_positions": [0]},
        ),
        variable_resolver=SimpleNamespace(resolved=resolved, get=lambda k, d=None: resolved.get(k, d), resolve_all=lambda: resolved),
        modules={"tokenizer": SimpleNamespace(encode=lambda t, **kw: [1, 2])},
        executors={"lm": Executor(_weights={"te": np.ones((8, 4), dtype=np.float32),
                                                   "se": np.ones((8, 4), dtype=np.float32), "sh": _MockTensor(head_np)})},
        persistent_mode=True,
        primary_device="cuda:0",
    )
    eng._ensure_weights_loaded = lambda name: None
    eng._build_conditioning_via_graph = lambda *a: np.zeros((1, 2, 4), dtype=np.float32)
    eng._speak = lambda *a: None   # the speech leg's token2wav: not this cell's subject

    seen_feeds = []

    def _exec_comp(name, fn, _):
        inp = resolved["inputs_embeds"]
        pos = resolved["position_ids"]
        seen_feeds.append((inp.shape, pos.numpy().tolist()))
        resolved["lm.output"] = _MockTensor(np.ones((1, inp.shape[1], 4), dtype=np.float32))

    eng._execute_component = _exec_comp
    monkeypatch.setattr(tts_llm_mod, "_get_component_output", lambda ctx, name: resolved.get("lm.output"))

    try:
        eng.execute()
    except RuntimeError as exc:
        assert "codec.quantizer" in str(exc)
    assert len([c for c in concat_calls if c[0] == 1]) == 1
    assert seen_feeds[0] == ((1, 5, 4), [[0, 1, 2, 3, 4]])
    assert seen_feeds[1:] == [((1, 1, 4), [[5]]), ((1, 1, 4), [[6]]), ((1, 1, 4), [[7]])]


def test_brick_ratchet_passes() -> None:
    """brick_ratchet.py passes with no regressed functions or modules."""
    repo_root = Path(__file__).resolve().parents[3]
    res = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "brick_ratchet.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    targets = ("tts_llm.py", "encoder_decoder.py", "audio.py", "iterative_process.py", "factory.py")
    worse = [
        ln for ln in res.stdout.splitlines()
        if ln.strip() and not ln.startswith("resolved, run --update:") and any(t in ln for t in targets)
    ]
    # The twin notices of `lesson_guards.run_pregate_guards` are advisories, written on stderr and never a refusal: a
    # branch that changes one side of a twin prints them with exit 0. Anything else on stderr is a failure.
    errors = [ln for ln in res.stderr.splitlines() if ln.strip() and not ln.startswith("AVIS jumeau: ")]
    said = f"{res.stdout}\n{res.stderr}"
    assert res.returncode == 0, f"brick_ratchet refused:\n{said}"
    assert not worse and not errors, f"brick_ratchet regressed in target files:\n{said}"
