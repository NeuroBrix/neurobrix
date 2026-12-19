"""Unit test verifying triton execute_gated_delta_rule promotes narrowed g/state to float32."""

from types import SimpleNamespace
from nbxtensor import DType
from neurobrix.triton import gated_delta_rule as gdr_mod


class _FakeGPUTensor:
    is_cpu = False
    device = SimpleNamespace(kind="cuda")

    def __init__(self, shape, nbx_dtype):
        self.shape = shape
        self.nbx_dtype = nbx_dtype
        self.dtype = nbx_dtype

    def to(self, dt):
        return _FakeGPUTensor(self.shape, dt)


def test_execute_gated_delta_rule_promotes_g_and_state_to_fp32(monkeypatch):
    seen = {}

    def _fake_gdr(q, k, v, g, beta, state, **kwargs):
        seen["g_dtype"] = g.nbx_dtype
        seen["state_dtype"] = state.nbx_dtype if state is not None else None
        return v, state

    monkeypatch.setattr(gdr_mod._F, "gated_delta_rule", _fake_gdr)
    q = _FakeGPUTensor((1, 4, 2, 16), DType.float16)
    k = _FakeGPUTensor((1, 4, 2, 16), DType.float16)
    v = _FakeGPUTensor((1, 4, 2, 16), DType.float16)
    g = _FakeGPUTensor((1, 4, 2), DType.float16)
    beta = _FakeGPUTensor((1, 4, 2), DType.float16)
    state = _FakeGPUTensor((1, 2, 16, 16), DType.float16)

    gdr_mod.execute_gated_delta_rule(q, k, v, g, beta, state, return_state=True)
    assert seen["g_dtype"] == DType.float32
    assert seen["state_dtype"] == DType.float32
