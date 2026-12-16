"""Zero-Torch tests for Triton latent conditioning, all 6 Triton schedulers, and TritonAutoregressiveHandler._tokenize."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from nbxtensor import Tensor

from neurobrix.triton.flow.latent_conditioning import condition_latents_from_vae_encoder
from neurobrix.triton.scheduler.ddim import TritonDDIMScheduler
from neurobrix.triton.scheduler.dpm_solver_pp import TritonDPMSolverPPScheduler
from neurobrix.triton.scheduler.euler import (
    TritonEulerAncestralDiscreteScheduler,
    TritonEulerDiscreteScheduler,
)
from neurobrix.triton.scheduler.flow_euler import TritonFlowEulerScheduler
from neurobrix.triton.scheduler.unipc_multistep import TritonUniPCMultistepScheduler



class _CpuArrayTensor:
    """Card-less numpy stand-in matching nbxtensor.Tensor surface for CPU unit tests."""
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)
        self.device = None
    @property
    def shape(self):
        return self._arr.shape
    @property
    def dtype(self):
        return self._arr.dtype
    @property
    def nbx_dtype(self):
        return self._arr.dtype
    @property
    def ndim(self):
        return self._arr.ndim
    def dim(self):
        return self._arr.ndim
    def clone(self):
        return _CpuArrayTensor(self._arr.copy())
    def clamp(self, min=None, max=None):
        return _CpuArrayTensor(np.clip(self._arr, min, max))
    def float(self):
        return _CpuArrayTensor(self._arr.astype(np.float32))
    def to(self, target=None, *, dtype=None):
        dt = dtype if dtype is not None else target
        return _CpuArrayTensor(self._arr.astype(dt) if isinstance(dt, (type, np.dtype)) else self._arr)
    def permute(self, *dims):
        return _CpuArrayTensor(np.transpose(self._arr, dims))
    def contiguous(self):
        return _CpuArrayTensor(np.ascontiguousarray(self._arr))
    def item(self):
        return self._arr.reshape(-1)[0].item()
    def numpy(self):
        return self._arr.copy()
    def __getitem__(self, key):
        return _CpuArrayTensor(self._arr[key])
    def _v(self, o):
        return o._arr if isinstance(o, _CpuArrayTensor) else o
    def __add__(self, o): return _CpuArrayTensor(self._arr + self._v(o))
    def __radd__(self, o): return _CpuArrayTensor(self._v(o) + self._arr)
    def __sub__(self, o): return _CpuArrayTensor(self._arr - self._v(o))
    def __rsub__(self, o): return _CpuArrayTensor(self._v(o) - self._arr)
    def __mul__(self, o): return _CpuArrayTensor(self._arr * self._v(o))
    def __rmul__(self, o): return _CpuArrayTensor(self._v(o) * self._arr)
    def __truediv__(self, o): return _CpuArrayTensor(self._arr / self._v(o))
    def __neg__(self): return _CpuArrayTensor(-self._arr)


@pytest.fixture(autouse=True)
def _cpu_nbxtensor_from_numpy(monkeypatch):
    import neurobrix.triton.flow.latent_conditioning as lc_mod
    import neurobrix.triton.scheduler.ddim as s_ddim
    import neurobrix.triton.scheduler.dpm_solver_pp as s_dpm
    import neurobrix.triton.scheduler.euler as s_euler
    import neurobrix.triton.scheduler.flow_euler as s_flow
    import nbxtensor
    import neurobrix.triton.scheduler.unipc_multistep as s_unipc
    monkeypatch.setattr(nbxtensor, "randn_like", lambda x: _CpuArrayTensor(np.zeros_like(x._arr)))
    fake = SimpleNamespace(from_numpy=staticmethod(lambda arr, *a, **kw: _CpuArrayTensor(arr)))
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda arr, *a, **kw: _CpuArrayTensor(arr)))
    for mod in (lc_mod, s_ddim, s_dpm, s_euler, s_flow, s_unipc):
        if hasattr(mod, "Tensor"):
            monkeypatch.setattr(mod, "Tensor", _CpuArrayTensor)
    monkeypatch.setattr(_CpuArrayTensor, "from_numpy", staticmethod(lambda arr, *a, **kw: _CpuArrayTensor(arr)), raising=False)
    if hasattr(s_euler, "nt"):
        monkeypatch.setattr(s_euler.nt, "randn_like", lambda x: _CpuArrayTensor(np.zeros_like(x._arr)), raising=False)
    if hasattr(s_euler, "randn"):
        monkeypatch.setattr(s_euler, "randn", lambda shape, *a, **kw: _CpuArrayTensor(np.zeros(shape, dtype=np.float32)), raising=False)

def _scale_spec(scale=0.5, shift=0.0, ch=4, layout=None):
    return {"mode": "scale_shift", "scaling_factor": scale, "shift_factor": shift, "latent_channels": ch, "output_layout": layout}


def test_triton_flow_euler_set_begin_index_add_noise_and_step():
    for inv in (False, True):
        sched = TritonFlowEulerScheduler({"invert_sigmas": inv})
        sched.set_timesteps(10)
        x = Tensor.from_numpy(np.full((1, 4, 4, 4), 2.0, dtype=np.float32))
        n = Tensor.from_numpy(np.full((1, 4, 4, 4), -1.0, dtype=np.float32))
        out = condition_latents_from_vae_encoder(x, n, sched, 0.6, vae_spec=_scale_spec(1.0, 0.0))
        assert len(sched.timesteps) == 6
        sigma = float(sched.sigmas[0])
        expected = (2.0 * sigma + (-1.0) * (1.0 - sigma)) if inv else (2.0 * (1.0 - sigma) + (-1.0) * sigma)
        np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)
        # Must step cleanly without TypeError (3424-1)
        step_out = sched.step(n, sched.timesteps[0], out)
        assert step_out["prev_sample"].shape == out.shape


def test_triton_euler_and_ancestral_use_edm_add_noise():
    for cls in (TritonEulerDiscreteScheduler, TritonEulerAncestralDiscreteScheduler):
        sched = cls({})
        sched.set_timesteps(10)
        x = Tensor.from_numpy(np.full((1, 4, 4, 4), 1.5, dtype=np.float32))
        n = Tensor.from_numpy(np.full((1, 4, 4, 4), 0.5, dtype=np.float32))
        out = condition_latents_from_vae_encoder(x, n, sched, 0.5, vae_spec=_scale_spec(1.0, 0.0))
        assert len(sched.timesteps) == 5
        sigma = float(sched.sigmas[0])
        np.testing.assert_allclose(out.numpy(), 1.5 + 0.5 * sigma, atol=1e-4)
        res = sched.step(n, sched.timesteps[0], out)
        assert res["prev_sample"].shape == out.shape


def test_triton_ddim_dpm_and_unipc_vp_and_flow_sigmas():
    for cls, cfg in (
        (TritonDDIMScheduler, {"clip_sample": False}),
        (TritonDPMSolverPPScheduler, {"use_flow_sigmas": False}),
        (TritonDPMSolverPPScheduler, {"use_flow_sigmas": True, "flow_shift": 3.0}),
        (TritonUniPCMultistepScheduler, {"use_flow_sigmas": False}),
        (TritonUniPCMultistepScheduler, {"use_flow_sigmas": True, "flow_shift": 3.0, "_diffusers_version": "0.37.0"}),
    ):
        sched = cls(cfg)
        sched.set_timesteps(10)
        x = Tensor.from_numpy(np.full((1, 4, 4, 4), 2.0, dtype=np.float32))
        n = Tensor.from_numpy(np.full((1, 4, 4, 4), -1.0, dtype=np.float32))
        out = condition_latents_from_vae_encoder(x, n, sched, 0.6, vae_spec=_scale_spec(1.0, 0.0))
        assert len(sched.timesteps) == 6
        if cfg.get("use_flow_sigmas"):
            sigma = float(sched.sigmas[0])
            expected = 2.0 * (1.0 - sigma) + (-1.0) * sigma
        else:
            t_idx = int(round(float(sched.timesteps[0].item())))
            ab = float(sched.alphas_cumprod[t_idx])
            expected = 2.0 * math.sqrt(ab) + (-1.0) * math.sqrt(1.0 - ab)
        np.testing.assert_allclose(out.numpy(), expected, atol=1e-4)
        res = sched.step(n, sched.timesteps[0], out)
        assert res["prev_sample"].shape == out.shape


def test_triton_layout_ambiguity_and_shape_and_scheduler_guards():
    sched = TritonFlowEulerScheduler({})
    sched.set_timesteps(4)
    # T == C == 4 without output_layout must refuse by name (3424-3)
    x5 = Tensor.from_numpy(np.zeros((1, 4, 4, 2, 2), dtype=np.float32))
    n5 = Tensor.from_numpy(np.ones((1, 4, 4, 2, 2), dtype=np.float32))
    with pytest.raises(RuntimeError, match="ambiguous 5D"):
        condition_latents_from_vae_encoder(x5, n5, sched, 0.5, vae_spec=_scale_spec(1.0, 0.0, ch=4))
    # Explicit channels_first resolves ambiguity
    out = condition_latents_from_vae_encoder(x5, n5, sched, 0.5, vae_spec=_scale_spec(1.0, 0.0, ch=4, layout="channels_first"))
    assert out.shape == n5.shape
    # Shape mismatch must refuse (M12)
    sched2 = TritonFlowEulerScheduler({})
    sched2.set_timesteps(4)
    bad = Tensor.from_numpy(np.zeros((1, 4, 8, 8), dtype=np.float32))
    n4 = Tensor.from_numpy(np.ones((1, 4, 4, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="does not match"):
        condition_latents_from_vae_encoder(bad, n4, sched2, 0.5, vae_spec=_scale_spec(1.0, 0.0, ch=4))
    # Scheduler without set_begin_index/add_noise must refuse (3424-1)
    with pytest.raises(RuntimeError, match="set_begin_index"):
        condition_latents_from_vae_encoder(n4, n4, SimpleNamespace(timesteps=[1, 2]), 0.5, vae_spec=_scale_spec(1.0, 0.0, ch=4))


def test_triton_channel_stats_norm_and_missing_latent_refusal():
    sched = TritonFlowEulerScheduler({})
    sched.set_timesteps(4)
    x = Tensor.from_numpy(np.full((1, 2, 2, 2), 3.0, dtype=np.float32))
    n = Tensor.from_numpy(np.zeros((1, 2, 2, 2), dtype=np.float32))
    spec = {"mode": "channel_stats", "latents_mean": [1.0, 1.0], "latents_std": [2.0, 2.0], "latent_channels": 2}
    out = condition_latents_from_vae_encoder(x, n, sched, 0.5, vae_spec=spec)
    sigma = float(sched.sigmas[0])
    np.testing.assert_allclose(out.numpy(), 1.0 * (1.0 - sigma), atol=1e-5)

    # M18: TritonIterativeProcessHandler._maybe_condition_vae_latents refuses missing vae_encoder latent
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler
    h = object.__new__(TritonIterativeProcessHandler)
    vr = SimpleNamespace(resolved={}, get=lambda k, default=None: "img2img" if k == "global.mode" else default)
    h.ctx = SimpleNamespace(
        variable_resolver=vr,
        pkg=SimpleNamespace(topology={"components": {"vae_encoder": {}}}, manifest={}, defaults={}),
    )
    with pytest.raises(RuntimeError, match="requires a resolved vae_encoder latent"):
        h._maybe_condition_vae_latents(n, "global.latents", sched, 4)


def test_triton_autoregressive_tokenize_wires_enable_thinking(monkeypatch):
    # M9: drives REAL TritonAutoregressiveHandler._tokenize
    import neurobrix.triton.flow.autoregressive as ar_mod
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    monkeypatch.setattr(ar_mod._nbx_device, "select", lambda idx: None)
    monkeypatch.setattr(ar_mod.Tensor, "from_numpy", staticmethod(lambda arr: SimpleNamespace(numpy=lambda: arr)))

    seen = {}

    class _FakeTok:
        def __init__(self, tpl):
            self._tpl = tpl
        def chat_template_text(self):
            return self._tpl
        def apply_chat_template(self, msgs, **kw):
            seen.update(kw)
            return [1, 2, 3]

    def _make_handler(tpl):
        h = object.__new__(TritonAutoregressiveHandler)
        vals = {"global.prompt": "hi", "global.chat_mode": True, "global.enable_thinking": True}
        h.ctx = SimpleNamespace(
            variable_resolver=SimpleNamespace(resolved=vals, get=lambda k, default=None: vals.get(k, default)),
            pkg=SimpleNamespace(defaults={}),
            modules={"tokenizer": _FakeTok(tpl)},
        )
        return h

    # Non-thinking template -> refused
    with pytest.raises(RuntimeError, match="enable_thinking"):
        _make_handler("{{ messages[0].content }}")._tokenize({"type": "autoregressive_text"}, None)
    # Thinking template -> passes enable_thinking=True
    toks = _make_handler("{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}")._tokenize({"type": "autoregressive_text"}, None)
    assert list(toks.numpy().reshape(-1)) == [1, 2, 3]
    assert seen.get("enable_thinking") is True
