"""Card-less unit tests for batched CFG gen_head and sampler context_ids upload skip/cache."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from neurobrix.triton import samplers as samplers_mod
from neurobrix.triton.cfg.engine import TritonCFGEngine
from neurobrix.triton.flow.autoregressive import TritonImageStrategy


class _MiniTensor:
    """Minimal tensor stub supporting narrow/select/unsqueeze/arithmetic for CFG head tests."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    def is_contiguous(self) -> bool:
        return bool(self._arr.flags["C_CONTIGUOUS"])

    def contiguous(self) -> "_MiniTensor":
        return _MiniTensor(np.ascontiguousarray(self._arr))

    def select(self, dim: int, idx: int) -> "_MiniTensor":
        return _MiniTensor(np.take(self._arr, idx, axis=dim))

    def unsqueeze(self, dim: int) -> "_MiniTensor":
        return _MiniTensor(np.expand_dims(self._arr, axis=dim))

    def narrow(self, dim: int, start: int, length: int) -> "_MiniTensor":
        sl = [slice(None)] * self._arr.ndim
        sl[dim] = slice(start, start + length)
        return _MiniTensor(self._arr[tuple(sl)])

    def numpy(self) -> np.ndarray:
        return self._arr.copy()


def test_cfg_get_logits_batches_head_into_single_run(monkeypatch) -> None:
    """TritonImageStrategy.get_logits runs _head.run once on [2, 1, D] when CFG is enabled."""
    strat = TritonImageStrategy.__new__(TritonImageStrategy)
    strat._use_cfg = True
    strat._cfg_weight = 3.0
    strat._head_in = "x"

    head_calls = []

    class _FakeHead:
        def run(self, inputs):
            x = inputs["x"]
            head_calls.append(x.shape)
            # Linear projection stub: scale by 2.0 + 0.5
            return {"logits": _MiniTensor(x.numpy() * 2.0 + 0.5)}

    strat._head = _FakeHead()
    monkeypatch.setattr(
        TritonCFGEngine,
        "apply_guidance",
        staticmethod(lambda cond, uncond, w: _MiniTensor(uncond.numpy() + w * (cond.numpy() - uncond.numpy()))),
    )

    hidden = _MiniTensor(np.arange(2 * 4 * 6, dtype=np.float32).reshape(2, 4, 6))
    got = strat.get_logits(hidden, step_idx=0).numpy()

    # Reference: two separate batch=1 calls
    last = hidden.select(1, 3).unsqueeze(1)
    l_c = (last.narrow(0, 0, 1).numpy() * 2.0 + 0.5)
    l_u = (last.narrow(0, 1, 1).numpy() * 2.0 + 0.5)
    ref = l_u + 3.0 * (l_c - l_u)

    assert head_calls == [(2, 1, 6)]
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_sample_next_id_skips_from_numpy_when_repetition_penalty_is_one(monkeypatch) -> None:
    """sample_next_id skips Tensor.from_numpy upload when repetition_penalty == 1.0."""
    uploads = []

    class _FakeTensorCls:
        @staticmethod
        def from_numpy(arr, device=None):
            uploads.append(arr.copy())
            return arr

    monkeypatch.setattr(samplers_mod, "Tensor", _FakeTensorCls)

    seen_input_ids = []

    class _FakeRow:
        ndim = 2
        nbx_dtype = samplers_mod.DType.float32
        device = "cuda:0"

        def clone(self):
            return self

    def _sampler(row, input_ids=None):
        seen_input_ids.append(input_ids)
        return SimpleNamespace(item=lambda: 7)

    _sampler.repetition_penalty = 1.0

    tok = samplers_mod.sample_next_id(_sampler, _FakeRow(), [1, 2, 3, 4])
    assert tok == 7
    assert uploads == []
    assert seen_input_ids == [None]


def test_sample_next_id_reuses_host_buffer_when_repetition_penalty_active(monkeypatch) -> None:
    """sample_next_id reuses host int64 buffer across growing and reset context_ids when penalty != 1.0."""
    uploads = []

    class _FakeTensorCls:
        @staticmethod
        def from_numpy(arr, device=None):
            uploads.append(arr.copy())
            return arr

    monkeypatch.setattr(samplers_mod, "Tensor", _FakeTensorCls)

    class _FakeRow:
        ndim = 2
        nbx_dtype = samplers_mod.DType.float32
        device = "cuda:0"

        def clone(self):
            return self

    def _sampler(row, input_ids=None):
        return SimpleNamespace(item=lambda: int(input_ids[0, -1]))

    _sampler.repetition_penalty = 1.2

    assert samplers_mod.sample_next_id(_sampler, _FakeRow(), [10, 20]) == 20
    assert samplers_mod.sample_next_id(_sampler, _FakeRow(), [10, 20, 30]) == 30
    assert samplers_mod.sample_next_id(_sampler, _FakeRow(), [99, 88, 77]) == 77
    assert [u.tolist() for u in uploads] == [[[10, 20]], [[10, 20, 30]], [[99, 88, 77]]]
