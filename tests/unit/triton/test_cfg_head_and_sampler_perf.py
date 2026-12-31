"""Card-less unit tests for batched CFG gen_head and direct host context_ids forwarding."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from nbxtensor import Tensor

from neurobrix.triton import samplers as samplers_mod
from neurobrix.triton.cfg.engine import TritonCFGEngine
from neurobrix.triton.flow.autoregressive import TritonImageStrategy
from neurobrix.core.cfg_steps import CFGSteps   # the one combination both engines inherit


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
    strat._cfg_formula = "uncond_plus_scale_diff"   # Janus: logit_uncond + cfg_weight * (logit_cond - logit_uncond)
    strat._head_in = "x"

    head_calls = []

    class _FakeHead:
        def run(self, inputs):
            x = inputs["x"]
            head_calls.append(x.shape)
            return {"logits": _MiniTensor(x.numpy() * 2.0 + 0.5)}

    strat._head = _FakeHead()
    monkeypatch.setattr(
        TritonCFGEngine,
        "apply_guidance",
        staticmethod(lambda cond, uncond, w, formula: _MiniTensor(
            CFGSteps.apply_guidance(cond.numpy(), uncond.numpy(), w, formula))),
    )

    hidden = _MiniTensor(np.arange(2 * 4 * 6, dtype=np.float32).reshape(2, 4, 6))
    got = strat.get_logits(hidden, step_idx=0).numpy()

    last = hidden.select(1, 3).unsqueeze(1)
    l_c = (last.narrow(0, 0, 1).numpy() * 2.0 + 0.5)
    l_u = (last.narrow(0, 1, 1).numpy() * 2.0 + 0.5)
    ref = l_u + 3.0 * (l_c - l_u)

    assert head_calls == [(2, 1, 6)]
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_sample_next_id_passes_context_ids_directly_without_from_numpy(monkeypatch) -> None:
    """sample_next_id forwards context_ids or None directly without Tensor.from_numpy."""
    uploads = []

    class _FakeTensorCls:
        @staticmethod
        def from_numpy(arr, device=None):
            uploads.append(arr)
            return arr

    monkeypatch.setattr(samplers_mod, "Tensor", _FakeTensorCls)

    seen_input_ids = []

    class _FakeRow:
        ndim = 2
        nbx_dtype = samplers_mod.DType.float32
        device = "cuda:0"

        def clone(self):
            return self

    def _sampler(row, input_ids=None, generated_ids=None):
        seen_input_ids.append(input_ids)
        return Tensor.from_numpy(np.array([7], dtype=np.int64), device="cpu")   # the drawn id, a real host tensor
    _sampler.suppress_tokens = ()

    assert samplers_mod.sample_next_id(_sampler, _FakeRow(), [1, 9, 3, 4]) == 7
    assert samplers_mod.sample_next_id(_sampler, _FakeRow(), []) == 7
    assert uploads == []
    assert seen_input_ids == [[1, 9, 3, 4], None]
