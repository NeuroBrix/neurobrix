"""Card-less unit tests for on-device logit projection in TritonTTSLLMEngine."""
from __future__ import annotations

import numpy as np

from nbxtensor import DType
from neurobrix.triton.flow import tts_llm


class _FakeDevTensor:
    def __init__(self, arr: np.ndarray, nbx_dtype: DType = DType.float16, device: str = "cuda:0"):
        self.arr = np.asarray(arr)
        self.shape = self.arr.shape
        self.nbx_dtype = nbx_dtype
        self.device = device
        self.to_calls = []

    def reshape(self, shape):
        return _FakeDevTensor(self.arr.reshape(shape), self.nbx_dtype, self.device)

    def __getitem__(self, item):
        return _FakeDevTensor(self.arr[item], self.nbx_dtype, self.device)

    def contiguous(self):
        return _FakeDevTensor(np.ascontiguousarray(self.arr), self.nbx_dtype, self.device)

    def t(self):
        return _FakeDevTensor(self.arr.T, self.nbx_dtype, self.device)

    def to(self, device=None, dtype=None):
        self.to_calls.append((device, dtype))
        arr = self.arr.astype(np.float32) if dtype == DType.float32 else self.arr
        return _FakeDevTensor(arr, dtype or self.nbx_dtype, device or self.device)


def test_prepare_and_project_last_hidden_logits_on_device(monkeypatch):
    rng = np.random.RandomState(0)
    head_np = rng.randn(16, 8).astype(np.float16)
    head_w = _FakeDevTensor(head_np, nbx_dtype=DType.float16, device="cuda:0")

    monkeypatch.setattr(tts_llm, "_is_tensor", lambda x: isinstance(x, _FakeDevTensor))
    monkeypatch.setattr(tts_llm, "float32_host", lambda x: np.asarray(x.arr if isinstance(x, _FakeDevTensor) else x, dtype=np.float32))

    matmul_calls = []

    def _fake_matmul(a, b):
        matmul_calls.append((a.shape, b.shape, a.nbx_dtype, b.nbx_dtype))
        return _FakeDevTensor(a.arr @ b.arr, nbx_dtype=DType.float32, device=a.device)

    monkeypatch.setattr(tts_llm, "matmul", _fake_matmul)

    head_t = tts_llm._prepare_speech_head(head_w, "cuda:0")
    assert head_t.shape == (8, 16)
    assert head_t.nbx_dtype == DType.float32

    # Decode step (S == 1)
    hidden_1 = rng.randn(1, 1, 8).astype(np.float16)
    out_1 = _FakeDevTensor(hidden_1, nbx_dtype=DType.float16)
    got_1 = tts_llm._project_last_hidden_logits(out_1, head_t)
    expected_1 = hidden_1.astype(np.float32)[:, -1:, :] @ head_np.astype(np.float32).T
    np.testing.assert_allclose(got_1, expected_1, rtol=1e-5, atol=1e-5)

    # Prefill step (S > 1)
    hidden_4 = rng.randn(1, 4, 8).astype(np.float16)
    out_4 = _FakeDevTensor(hidden_4, nbx_dtype=DType.float16)
    got_4 = tts_llm._project_last_hidden_logits(out_4, head_t)
    expected_4 = hidden_4.astype(np.float32)[:, -1:, :] @ head_np.astype(np.float32).T
    np.testing.assert_allclose(got_4, expected_4, rtol=1e-5, atol=1e-5)

    assert len(matmul_calls) == 2
    assert matmul_calls[0] == ((1, 8), (8, 16), DType.float32, DType.float32)
    assert matmul_calls[1] == ((1, 8), (8, 16), DType.float32, DType.float32)
