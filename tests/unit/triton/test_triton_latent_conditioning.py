"""Zero-Torch unit test for Triton vae_encoder latent conditioning brick (#3424, RL1/RL2)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from neurobrix.triton.flow.latent_conditioning import condition_latents_from_vae_encoder


class _CpuArrayTensor:
    """Minimal Tensor-API stub backed by numpy so Triton flow math runs card-free on CPU under nbx_notorch."""

    def __init__(self, arr: np.ndarray, device: str = "cpu"):
        self._arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    def dim(self):
        return self._arr.ndim

    def to(self, target):
        if isinstance(target, str):
            return _CpuArrayTensor(self._arr.copy(), device=target)
        return _CpuArrayTensor(self._arr.astype(target), device=self.device)

    def permute(self, *axes):
        return _CpuArrayTensor(np.transpose(self._arr, axes), device=self.device)

    def contiguous(self):
        return _CpuArrayTensor(np.ascontiguousarray(self._arr), device=self.device)

    def numpy(self):
        return self._arr

    def __getitem__(self, item):
        return _CpuArrayTensor(self._arr[item], device=self.device)

    def __sub__(self, other):
        val = other._arr if isinstance(other, _CpuArrayTensor) else other
        return _CpuArrayTensor(self._arr - val, device=self.device)

    def __mul__(self, other):
        val = other._arr if isinstance(other, _CpuArrayTensor) else other
        return _CpuArrayTensor(self._arr * val, device=self.device)

    def __add__(self, other):
        val = other._arr if isinstance(other, _CpuArrayTensor) else other
        return _CpuArrayTensor(self._arr + val, device=self.device)


def test_triton_latent_conditioning_zero_torch_and_math():
    class _FlowDriver:
        is_flow_matching = True

        def __init__(self):
            self.timesteps = [1000.0, 750.0, 500.0, 250.0]
            self.sigmas = [1.0, 0.75, 0.5, 0.25, 0.0]

    drv = _FlowDriver()
    clean = _CpuArrayTensor(np.full((1, 4, 2, 2), 2.0, dtype=np.float32))
    noise = _CpuArrayTensor(np.full((1, 4, 2, 2), -1.0, dtype=np.float32))
    out, start_idx = condition_latents_from_vae_encoder(
        clean, noise, drv, 0.5, scaling_factor=0.5, shift_factor=1.0
    )
    assert start_idx == 2
    assert drv.timesteps == [500.0, 250.0]
    assert drv.sigmas == [0.5, 0.25, 0.0]
    np.testing.assert_allclose(out.numpy(), np.full((1, 4, 2, 2), -0.25, dtype=np.float32), atol=1e-6)

    # 2*C posterior slicing
    drv2 = _FlowDriver()
    posterior = _CpuArrayTensor(np.concatenate([clean.numpy(), np.full((1, 4, 2, 2), 77.0, dtype=np.float32)], axis=1))
    out2, _ = condition_latents_from_vae_encoder(
        posterior, noise, drv2, 0.5, scaling_factor=0.5, shift_factor=1.0
    )
    np.testing.assert_allclose(out2.numpy(), out.numpy(), atol=1e-6)

    # Diffusion alphas_cumprod
    class _DiffDriver:
        is_flow_matching = False

        def __init__(self):
            self.timesteps = [9, 6, 3, 0]
            self.alphas_cumprod = np.linspace(0.9, 0.1, 10).tolist()

    ddrv = _DiffDriver()
    out_d, start_d = condition_latents_from_vae_encoder(clean, noise, ddrv, 0.5)
    assert start_d == 2
    assert ddrv.timesteps == [3, 0]
    alpha_bar = ddrv.alphas_cumprod[3]
    expected = math.sqrt(alpha_bar) * 2.0 + math.sqrt(1.0 - alpha_bar) * (-1.0)
    np.testing.assert_allclose(out_d.numpy(), np.full((1, 4, 2, 2), expected, dtype=np.float32), atol=1e-5)

    # Missing timesteps refuses cleanly
    class _EmptyDriver:
        timesteps = []
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        condition_latents_from_vae_encoder(clean, noise, _EmptyDriver(), 0.5)


def test_triton_latent_conditioning_5d_axis_swap_and_batch_slice():
    class _FlowDriver:
        is_flow_matching = True

        def __init__(self):
            self.timesteps = [1000.0, 500.0]
            self.sigmas = [1.0, 0.5, 0.0]

    # VACE-style [2, T=5, C=16, H=4, W=4] vs denoiser [1, C=16, T=5, H=4, W=4] with distinct (b, t, c) values
    arr = np.zeros((2, 5, 16, 4, 4), dtype=np.float32)
    for b in range(2):
        for t in range(5):
            for c in range(16):
                arr[b, t, c] = float(b * 1000 + t * 100 + c)
    clean = _CpuArrayTensor(arr)
    noise = _CpuArrayTensor(np.zeros((1, 16, 5, 4, 4), dtype=np.float32))
    drv = _FlowDriver()
    out, start_idx = condition_latents_from_vae_encoder(clean, noise, drv, 0.5)
    assert start_idx == 1
    assert out.shape == (1, 16, 5, 4, 4)
    expected = np.transpose(arr[:1], (0, 2, 1, 3, 4)) * 0.5
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-6)


def test_triton_latent_conditioning_unipc_flow_sigmas_and_ts_np_slice():
    class _UniPCFlowDriver:
        use_flow_sigmas = True

        def __init__(self):
            self._ts_np = np.array([1000, 800, 600, 400, 200], dtype=np.int64)
            self.timesteps = [1000, 800, 600, 400, 200]
            self.sigmas = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0], dtype=np.float64)
            self._step_index = 0

    clean = _CpuArrayTensor(np.full((1, 4, 2, 2), 2.0, dtype=np.float32))
    noise = _CpuArrayTensor(np.full((1, 4, 2, 2), -1.0, dtype=np.float32))
    drv = _UniPCFlowDriver()
    out, start_idx = condition_latents_from_vae_encoder(clean, noise, drv, 0.6)
    assert start_idx == 2
    assert drv.timesteps == [600, 400, 200]
    assert list(drv._ts_np) == [600, 400, 200]
    assert len(drv.sigmas) == 4
    assert drv._step_index is None
    # sigma=0.6 => (1 - 0.6) * 2.0 + 0.6 * (-1.0) = 0.8 - 0.6 = 0.2
    np.testing.assert_allclose(out.numpy(), np.full((1, 4, 2, 2), 0.2, dtype=np.float32), atol=1e-6)
