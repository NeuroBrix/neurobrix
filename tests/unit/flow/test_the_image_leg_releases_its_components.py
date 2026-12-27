"""Unit tests for #4089: ImageGenLeg releases its owned components at the end of a non-persistent request
(including on error via finally), keeps them in persistent mode, matches the exact phase Prism prices
(_vlm_phases / unloaded_by_request), and preserves global.output_image pixels after unload + release_flow_memory."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.base import (
    _vlm_phases,
    image_gen_owned_components,
    unloaded_by_request,
)


class _CpuTensor:
    """Pure-numpy Tensor double for cardless CPU unit tests of Triton ImageGenLeg."""

    def __init__(self, arr):
        self._a = np.asarray(arr)
        self.shape = self._a.shape
        self.dtype = self._a.dtype
        self.device = SimpleNamespace(index=0)

    def to(self, dtype=None):
        return _CpuTensor(self._a.astype(np.float32) if self._a.dtype != bool else self._a)

    def reshape(self, *shape):
        return _CpuTensor(self._a.reshape(*shape))

    def contiguous(self):
        return _CpuTensor(np.ascontiguousarray(self._a))

    def narrow(self, dim, start, length):
        sl = [slice(None)] * self._a.ndim
        sl[dim] = slice(start, start + length)
        return _CpuTensor(self._a[tuple(sl)])

    def float(self):
        return _CpuTensor(self._a.astype(np.float32))

    def numpy(self):
        return self._a

    def __add__(self, other):
        return _CpuTensor(self._a + (other._a if isinstance(other, _CpuTensor) else other))

    def __radd__(self, other):
        return _CpuTensor((other._a if isinstance(other, _CpuTensor) else other) + self._a)

    def __sub__(self, other):
        return _CpuTensor(self._a - (other._a if isinstance(other, _CpuTensor) else other))

    def __mul__(self, other):
        return _CpuTensor(self._a * (other._a if isinstance(other, _CpuTensor) else other))

    def __rmul__(self, other):
        return _CpuTensor((other._a if isinstance(other, _CpuTensor) else other) * self._a)

    def __truediv__(self, other):
        return _CpuTensor(self._a / (other._a if isinstance(other, _CpuTensor) else other))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_container(tmp_path: Path) -> tuple[dict, dict]:
    _write_json(tmp_path / "modules" / "scheduler" / "scheduler_config.json", {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "prediction_type": "flow_prediction",
        "scheduler_state_dtype": "float32",
        "latents_dtype": "float32",
        "noise_dtype": "float32",
        "shift": 3.0,
        "use_dynamic_shifting": False,
        "invert_sigmas": False,
        "sigma_schedule": {"family": "linspace_to_sigma_min"},
        "custom_sigmas": None,
    })
    for comp in ("img_denoiser", "img_denoiser_ref"):
        cfg = {
            "timestep_scale": 1.0,
            "timestep_convention": "identity",
            "output_sign": 1,
            "cfg_formula": "uncond_plus_scale_diff",
            "guidance_schedule": "constant",
            "timestep_dtype": "float32",
            "guidance_mode": "cfg",
        }
        if comp == "img_denoiser_ref":
            cfg["reference_guidance"] = {
                "active_above": 1.0,
                "passes": ["none", "image", "text", "both"],
                "formulas": {"image_then_text": "u + gi (i - u) + gt (f - i)"},
                "default": "image_then_text",
            }
        _write_json(tmp_path / "components" / comp / "profile.json", {"config": cfg})
    for comp in ("img_vae", "img_vae_enc"):
        _write_json(tmp_path / "components" / comp / "profile.json", {"config": {
            "scaling_factor": 1.5305,
            "scaling_applied_by": "engine",
            "shift_factor": 0.0609,
            "vae_scale_factor": 8,
            "latent_channels": 4,
            "latents_mean": None,
            "latents_std": None,
        }})
    flow = {
        "type": "vlm",
        "vlm": {
            "vision_component": "vision_tower",
            "vision_projection_component": "vision_proj",
            "lm_component": "cond_lm",
        },
        "generation": {
            "type": "autoregressive_text",
            "lm_component": "cond_lm",
            "head_component": "cond_head",
        },
        "speech": {
            "components": {
                "talker": "speech_talker",
            }
        },
        "image_gen": {
            "components": {
                "condition_lm": "cond_lm",
                "connector": "img_connector",
                "denoiser": "img_denoiser",
                "denoiser_with_reference": "img_denoiser_ref",
                "vae": "img_vae",
                "vae_encoder": "img_vae_enc",
            }
        },
    }
    defaults = {
        "num_inference_steps": 1,
        "guidance_scale": 2.0,
        "image_guidance_scale": 1.5,
        "reference_guidance": "image_then_text",
        "height": 16,
        "width": 16,
        "seed": 7,
    }
    return {"flow": flow}, defaults


def _prism_image_gen_phase(flow: dict) -> set[str]:
    """The exact image_gen component set Prism prices in _vlm_phases (excluding served `left`)."""
    phases = _vlm_phases(flow, served=True)
    decode = {"cond_lm", "cond_head", "speech_talker"}
    left = decode - {"cond_lm"}
    return phases[-1] - left


def test_image_gen_owned_components_matches_prism_phase_and_unloaded():
    flow = {
        "type": "vlm",
        "vlm": {"vision_component": "vision_tower", "lm_component": "cond_lm"},
        "generation": {"type": "autoregressive_text", "lm_component": "cond_lm", "head_component": "cond_head"},
        "speech": {"components": {"talker": "speech_talker"}},
        "image_gen": {
            "components": {
                "condition_lm": "cond_lm",
                "shared_vision": "vision_tower",
                "connector": "img_connector",
                "denoiser": "img_denoiser",
                "denoiser_dup": "img_denoiser",
                "denoiser_with_reference": "img_denoiser_ref",
                "vae": "img_vae",
                "vae_encoder": "img_vae_enc",
            }
        },
    }
    owned = image_gen_owned_components(flow)
    assert owned == ("img_connector", "img_denoiser", "img_denoiser_ref", "img_vae", "img_vae_enc")
    assert set(owned) == _prism_image_gen_phase(flow)
    assert set(owned) == unloaded_by_request({"flow": flow}, "text") - {"speech_talker"}


def _setup_leg(branch: str, tmp_path: Path, monkeypatch, *, persistent_mode: bool,
               has_reference: bool, fail_on: str | None = None):
    topology, defaults = _make_container(tmp_path)
    resolved: dict = {"global.seed": 7}
    if has_reference:
        resolved["global.image_gen_reference"] = np.ones((1, 3, 16, 16), dtype=np.float32) * 0.25

    expected_pixels = np.linspace(0.1, 0.9, 1 * 3 * 16 * 16, dtype=np.float32).reshape(1, 3, 16, 16)
    events: list[tuple[str, object]] = []
    executor_outputs: dict[str, object] = {}

    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import image_gen as ig_mod
        from neurobrix.pytorch import run_stream
        run_stream.set_run_seed(7)

        def fake_release_mem(dev):
            events.append(("release_flow_memory", dev))

        monkeypatch.setattr(ig_mod, "release_flow_memory", fake_release_mem)
        gen_hidden = torch.ones((1, 4, 8), dtype=torch.float32)
        state = {"gen_hidden": gen_hidden, "device": torch.device("cpu")}

        def fake_run(self, comp, **kwargs):
            events.append(("run", comp))
            if comp == fail_on:
                raise RuntimeError(f"boom in {comp}")
            if comp == "img_connector":
                out = torch.ones((1, 4, 8), dtype=torch.float32)
            elif comp == "img_vae_enc":
                out = torch.ones((1, 4, 2, 2), dtype=torch.float32) * 0.5
            elif comp in ("img_denoiser", "img_denoiser_ref"):
                out = torch.zeros_like(kwargs["hidden_states"])
            elif comp == "img_vae":
                out = torch.from_numpy(expected_pixels.copy())
            else:
                raise AssertionError(f"unexpected component {comp}")
            executor_outputs[comp] = out
            return out

        compute_dtype = lambda name: torch.float32
    else:
        nbxtensor = pytest.importorskip("nbxtensor")
        from nbxtensor import DType
        from neurobrix.triton.flow import image_gen as ig_mod
        from neurobrix.triton.scheduler import factory as tr_sf

        monkeypatch.setattr(ig_mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _CpuTensor(arr)))
        monkeypatch.setattr(ig_mod.nbxtensor, "cat", lambda xs, dim=0: _CpuTensor(np.concatenate([x._a for x in xs], axis=dim)))
        monkeypatch.setattr(ig_mod.run_stream, "normal", lambda shape, dtype, dev: _CpuTensor(np.ones(shape, dtype=np.float32) * 0.1))

        class _FakeSched:
            latents_dtype = "float32"
            noise_dtype = "float32"
            timesteps = [500.0]

            def set_timesteps(self, steps):
                self.timesteps = [500.0] * steps

            def step(self, guided, latents):
                return latents

        monkeypatch.setattr(tr_sf.TritonSchedulerFactory, "create", staticmethod(lambda *a, **kw: _FakeSched()))

        def fake_release_mem(dev):
            events.append(("release_flow_memory", dev))

        monkeypatch.setattr(ig_mod, "release_flow_memory", fake_release_mem)
        gen_hidden = _CpuTensor(np.ones((1, 4, 8), dtype=np.float32))
        state = {"gen_hidden": gen_hidden}

        def fake_run(self, comp, **kwargs):
            events.append(("run", comp))
            if comp == fail_on:
                raise RuntimeError(f"boom in {comp}")
            if comp == "img_connector":
                out = _CpuTensor(np.ones((1, 4, 8), dtype=np.float32))
            elif comp == "img_vae_enc":
                out = _CpuTensor(np.ones((1, 4, 2, 2), dtype=np.float32) * 0.5)
            elif comp in ("img_denoiser", "img_denoiser_ref"):
                hs = kwargs["hidden_states"]
                out = _CpuTensor(np.zeros(hs.shape, dtype=np.float32))
            elif comp == "img_vae":
                out = _CpuTensor(expected_pixels.copy())
            else:
                raise AssertionError(f"unexpected component {comp}")
            executor_outputs[comp] = out
            return out

        compute_dtype = lambda name: DType.float32

    monkeypatch.setattr(ig_mod.ImageGenLeg, "_run", fake_run)

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "test"}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        compute_dtype=compute_dtype,
        persistent_mode=persistent_mode,
        primary_device="cuda:0",
    )

    def unload_component_weights(comp: str) -> None:
        events.append(("unload", comp))
        executor_outputs.pop(comp, None)

    engine = SimpleNamespace(ctx=ctx, unload_component_weights=unload_component_weights)
    leg = ig_mod.ImageGenLeg(engine)
    return leg, state, resolved, topology["flow"], events, expected_pixels, executor_outputs


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("has_reference", [False, True])
def test_image_leg_releases_owned_components_matching_prism_phase(branch, has_reference, tmp_path, monkeypatch):
    leg, state, resolved, flow, events, expected_pixels, executor_outputs = _setup_leg(
        branch, tmp_path, monkeypatch, persistent_mode=False, has_reference=has_reference,
    )
    leg.run(state)

    unloaded = [arg for kind, arg in events if kind == "unload"]
    released_mem = [arg for kind, arg in events if kind == "release_flow_memory"]

    assert set(unloaded) == _prism_image_gen_phase(flow)
    assert "cond_lm" not in unloaded
    assert "vision_tower" not in unloaded
    assert "cond_head" not in unloaded
    assert "speech_talker" not in unloaded
    assert released_mem == ["cuda:0"]
    last_unload_idx = max(i for i, (k, _) in enumerate(events) if k == "unload")
    rel_idx = next(i for i, (k, _) in enumerate(events) if k == "release_flow_memory")
    assert rel_idx > last_unload_idx
    assert executor_outputs == {}
    img = resolved["global.output_image"]
    arr = img.detach().cpu().numpy() if hasattr(img, "detach") else img.numpy()
    np.testing.assert_allclose(arr, expected_pixels, rtol=0, atol=0)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("fail_on", ["img_connector", "img_denoiser", "img_vae"])
def test_image_leg_releases_components_on_error(branch, fail_on, tmp_path, monkeypatch):
    leg, state, _resolved, flow, events, _expected, _exec_out = _setup_leg(
        branch, tmp_path, monkeypatch, persistent_mode=False, has_reference=False, fail_on=fail_on,
    )
    with pytest.raises(RuntimeError, match=f"boom in {fail_on}"):
        leg.run(state)

    unloaded = [arg for kind, arg in events if kind == "unload"]
    released_mem = [arg for kind, arg in events if kind == "release_flow_memory"]
    assert set(unloaded) == _prism_image_gen_phase(flow)
    assert released_mem == ["cuda:0"]


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("fail_on", [None, "img_denoiser"])
def test_image_leg_keeps_components_in_persistent_mode(branch, fail_on, tmp_path, monkeypatch):
    leg, state, resolved, _flow, events, expected_pixels, _exec_out = _setup_leg(
        branch, tmp_path, monkeypatch, persistent_mode=True, has_reference=False, fail_on=fail_on,
    )
    if fail_on is None:
        leg.run(state)
        img = resolved["global.output_image"]
        arr = img.detach().cpu().numpy() if hasattr(img, "detach") else img.numpy()
        np.testing.assert_allclose(arr, expected_pixels, rtol=0, atol=0)
    else:
        with pytest.raises(RuntimeError, match=f"boom in {fail_on}"):
            leg.run(state)

    assert [arg for kind, arg in events if kind == "unload"] == []
    assert [arg for kind, arg in events if kind == "release_flow_memory"] == []


def test_triton_output_image_pixels_survive_real_nbxtensor_slot_store_and_release_flow_memory(tmp_path, monkeypatch):
    """Point 3 Triton: a real NBXTensor stored in global.output_image stays valid and pixel-exact after
    SlotStore.release() (simulating unload_weights) and nbxtensor.memory.release_flow_memory(None)."""
    nbxtensor = pytest.importorskip("nbxtensor")
    from nbxtensor import Tensor
    from nbxtensor.memory import release_store
    from neurobrix.triton.flow import image_gen as ig_mod
    from neurobrix.triton.scheduler import factory as tr_sf

    topology, defaults = _make_container(tmp_path)
    resolved: dict = {"global.seed": 7}
    expected = np.linspace(-1.0, 1.0, 1 * 3 * 16 * 16, dtype=np.float32).reshape(1, 3, 16, 16)

    class _FakeSlotStore:
        def __init__(self):
            self.slots: list = []

        def release(self):
            self.slots.clear()

    store = _FakeSlotStore()
    captured: dict = {}

    real_vae_tensor = nbxtensor.Tensor.from_numpy(expected.copy(), device="cpu")

    monkeypatch.setattr(ig_mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _CpuTensor(arr)))
    monkeypatch.setattr(ig_mod.nbxtensor, "cat", lambda xs, dim=0: _CpuTensor(np.concatenate([x._a for x in xs], axis=dim)))
    monkeypatch.setattr(ig_mod.run_stream, "normal", lambda shape, dtype, dev: _CpuTensor(np.ones(shape, dtype=np.float32) * 0.1))

    class _FakeSched:
        latents_dtype = "float32"
        noise_dtype = "float32"
        timesteps = [500.0]

        def set_timesteps(self, steps):
            self.timesteps = [500.0] * steps

        def step(self, guided, latents):
            return latents

    monkeypatch.setattr(tr_sf.TritonSchedulerFactory, "create", staticmethod(lambda *a, **kw: _FakeSched()))

    def fake_run(self, comp, **kwargs):
        if comp == "img_connector":
            return _CpuTensor(np.ones((1, 4, 8), dtype=np.float32))
        if comp == "img_denoiser":
            return _CpuTensor(np.zeros(kwargs["hidden_states"].shape, dtype=np.float32))
        if comp == "img_vae":
            store.slots.append(real_vae_tensor)
            captured["vae"] = real_vae_tensor
            return real_vae_tensor
        raise AssertionError(f"unexpected {comp}")

    monkeypatch.setattr(ig_mod.ImageGenLeg, "_run", fake_run)

    unloaded: list[str] = []

    def unload_component_weights(comp: str) -> None:
        unloaded.append(comp)
        if comp == "img_vae":
            release_store(store)
            captured.clear()

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "test"}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        compute_dtype=lambda name: nbxtensor.DType.float32,
        persistent_mode=False,
        primary_device=None,
    )
    leg = ig_mod.ImageGenLeg(SimpleNamespace(ctx=ctx, unload_component_weights=unload_component_weights))
    leg.run({"gen_hidden": _CpuTensor(np.ones((1, 4, 8), dtype=np.float32))})

    assert "img_vae" in unloaded
    assert store.slots == []
    assert captured == {}
    out = resolved["global.output_image"]
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=0)
