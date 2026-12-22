"""The triton vlm flow keeps its decode context in a pre-allocated buffer: the bytes a join of the whole context would
build, with no join. The loops that use it, in both branches: tests/unit/pytorch/test_vlm_prealloc_context.py."""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.triton.flow import vlm as vlm_mod


class _StubTensor:
    """Minimal NumPy-backed tensor stub supporting narrow/slicing for _ContextEmbedsBuffer."""

    def __init__(self, arr: np.ndarray, device: str = "cuda:0") -> None:
        self._arr = arr
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    def to(self, dtype=None, device=None) -> _StubTensor:
        return self

    def narrow(self, dim: int, start: int, length: int) -> _StubTensor:
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _StubTensor(self._arr[tuple(sl)], self.device)

    def __getitem__(self, item) -> _StubTensor:
        return _StubTensor(self._arr[item], self.device)

    def __setitem__(self, item, value) -> None:
        rhs = value._arr if isinstance(value, _StubTensor) else value
        self._arr[item] = rhs

    def numpy(self) -> np.ndarray:
        return self._arr


def test_context_embeds_buffer_equivalence_and_zero_cat(monkeypatch) -> None:
    """_ContextEmbedsBuffer matches nbxtensor.cat step-by-step with 0 cat calls and raises on overflow."""
    cat_calls = []
    zeros_calls = []

    def _forbid_cat(parts, dim=0):
        cat_calls.append((parts, dim))
        raise AssertionError("nbxtensor.cat must not be called")

    def _fake_zeros(shape, dtype=None, device=None):
        zeros_calls.append(tuple(shape))
        return _StubTensor(np.zeros(list(shape), dtype=dtype), device or "cuda:0")

    monkeypatch.setattr(vlm_mod.nbxtensor, "cat", _forbid_cat)
    monkeypatch.setattr(vlm_mod.nbxtensor, "zeros", _fake_zeros)

    rng = np.random.default_rng(7)
    init_np = rng.standard_normal((1, 5, 8)).astype(np.float32)
    toks_np = [rng.standard_normal((1, 1, 8)).astype(np.float32) for _ in range(6)]

    buf = vlm_mod._ContextEmbedsBuffer(_StubTensor(init_np.copy()), max_tokens=6)
    ref = init_np.copy()

    for tok_np in toks_np:
        assert buf.seq_len == ref.shape[1]
        np.testing.assert_allclose(buf.view().numpy(), ref, rtol=0, atol=0)
        np.testing.assert_allclose(buf.last().numpy(), ref[:, -1:, :], rtol=0, atol=0)
        buf.append(_StubTensor(tok_np.copy()))
        ref = np.concatenate([ref, tok_np], axis=1)

    assert buf.seq_len == 11
    np.testing.assert_allclose(buf.view().numpy(), ref, rtol=0, atol=0)
    assert zeros_calls == [(1, 11, 8)]
    assert cat_calls == []

    with pytest.raises(ValueError, match="capacity 11 exceeded"):
        buf.append(_StubTensor(np.zeros((1, 1, 8), dtype=np.float32)))

    with pytest.raises(ValueError, match="non-negative"):
        vlm_mod._ContextEmbedsBuffer(_StubTensor(init_np.copy()), max_tokens=-1)
