"""PyTorch (--compiled / --sequential) first-launch matmul_tflops must use torch.mm, never Triton autotune.buckets."""
from __future__ import annotations

import types
import sys
import pytest


def test_pytorch_matmul_tflops_never_calls_triton_autotune_buckets(monkeypatch):
    from neurobrix.pytorch.prism import facts_probe as P

    def boom(*a, **kw):
        raise RuntimeError(
            "ZERO FALLBACK: the bound hardware profile 'ada' declares no autotune.buckets ladder, "
            "so dimension 'M' has no bucket"
        )

    monkeypatch.setattr(P, "matmul_tflops", boom)

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape
        def to(self, *a, **kw):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)
    fake_torch.mps = types.SimpleNamespace(synchronize=lambda: None)
    fake_torch.ones = lambda shape, device=None, dtype=None: _FakeTensor(shape)
    fake_torch.mm = lambda a, b: _FakeTensor((a.shape[0], b.shape[1]))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    res = P.matmul_tflops_for_engine("float16", [64], 1, 2, engine="pytorch")
    assert res["best"] > 0
