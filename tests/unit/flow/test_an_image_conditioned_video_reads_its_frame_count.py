"""#4064 Part A: an image-conditioned video served without `num_frames` reads the container's
`runtime/defaults.json` `num_frames` via `read_fact` (and refuses by name when absent from both).

Both branches (PyTorch and Triton) inherit `IterativeSteps._join_image_condition`.
Pure CPU, zero-Torch compatible for Triton.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.flow.denoising_loop import BRANCHES, numbers, put_under_the_triton_flows, tensor


class _StrictResolver:
    """Matches real VariableResolver.get(name, default=_UNSET): raises KeyError when default is omitted."""
    _UNSET = object()

    def __init__(self, initial=None):
        self.resolved = dict(initial or {})

    def get(self, name, default=_UNSET):
        if name in self.resolved:
            return self.resolved[name]
        if default is not self._UNSET:
            return default
        raise KeyError(f"Variable '{name}' not found")

    def set(self, name, value):
        self.resolved[name] = value


def _make_handler(branch, tmp_path, *, defaults, resolved, style="cogvideox"):
    cdir = tmp_path / f"i2v_{branch}_{style}"
    (cdir / "components" / "transformer").mkdir(parents=True, exist_ok=True)
    (cdir / "components" / "vae_encoder").mkdir(parents=True, exist_ok=True)
    (cdir / "components" / "transformer" / "profile.json").write_text(json.dumps({
        "config": {
            "i2v_latent_conditioning": {
                "style": style,
                "condition_component": "vae_encoder",
                "channel_dim": 2 if style == "cogvideox" else 1,
                "mask_channels": 4,
                "cond_frame_indices": [0],
                "image_required": True,
                "restore_latents": False,
            },
        },
    }), encoding="utf-8")
    (cdir / "components" / "vae_encoder" / "profile.json").write_text(json.dumps({
        "config": {
            "latent_channels": 4,
            "vae_temporal_compression_ratio": 4,
            "latents_mean": None,
            "latents_std": None,
            "scaling_factor": 1.0,
            "shift_factor": None,
            "scaling_applied_by": "graph",
        },
    }), encoding="utf-8")
    topo = {
        "flow": {"type": "iterative_process", "loop": {"components": ["transformer"], "state_variable": "global.latents"}},
        "components": {"transformer": {}, "vae_encoder": {}},
    }
    if branch == "triton":
        from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler
        from neurobrix.triton import i2v_conditioning as mod
    else:
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
        from neurobrix.pytorch.core.runtime.resolution import i2v_conditioning as mod

    h = Handler.__new__(Handler)
    h.ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=cdir, topology=topo, manifest={"model_name": "i2v-test"}, defaults=defaults),
        variable_resolver=_StrictResolver(resolved),
        modules={},
    )
    return h, mod


@pytest.fixture(params=BRANCHES)
def branch(request, monkeypatch):
    if request.param == "triton":
        put_under_the_triton_flows(monkeypatch)
        import neurobrix.triton.i2v_conditioning as tr_i2v
        from tests.unit.host_tensor import HostTensor
        monkeypatch.setattr(tr_i2v, "Tensor", HostTensor)
        monkeypatch.setattr(tr_i2v, "nt", SimpleNamespace(
            cat=lambda ts, dim=0: HostTensor(np.concatenate([t.numpy() for t in ts], axis=dim), device=ts[0].device),
        ))
    return request.param


def test_join_image_condition_reads_container_default_when_request_omits_num_frames(branch, tmp_path):
    """Served request omits `global.num_frames`: reads `runtime/defaults.json` (49) and matches noise latent_frames (13).
    Kills any mutant that restores direct `variable_resolver.get("global.num_frames")` (raises KeyError)."""
    # 49 pixel frames with temporal ratio 4 -> (49 - 1)//4 + 1 = 13 latent frames (CogVideoX-5b-I2V).
    noise = tensor(branch, np.zeros((1, 13, 4, 2, 2), dtype=np.float32))
    enc = tensor(branch, np.ones((1, 1, 4, 2, 2), dtype=np.float32) * 3.0)
    h, mod = _make_handler(
        branch, tmp_path,
        defaults={"num_frames": 49},
        resolved={"global.latents": noise, "vae_encoder.output_0": enc},
        style="cogvideox",
    )
    seen = []

    def _spy(ctx, spec, nf):
        seen.append(nf)
        return mod.build_condition(ctx, spec, nf)

    h._join_image_condition(["transformer"], _spy)
    assert seen == [49]
    cond = h.ctx.variable_resolver.get("global.i2v_condition")
    assert tuple(int(d) for d in cond.shape) == (1, 13, 4, 2, 2)
    arr = numbers(cond)
    np.testing.assert_allclose(arr[:, 0:1], 3.0)
    np.testing.assert_allclose(arr[:, 1:], 0.0)


def test_join_image_condition_prefers_request_num_frames_over_container_default(branch, tmp_path):
    """Request passes `global.num_frames` (including a grid-rounded count like 8 -> 2 latent frames): request wins."""
    # 8 pixel frames with stride 4 -> (8 - 1)//4 + 1 = 2 latent frames.
    noise = tensor(branch, np.zeros((1, 2, 4, 2, 2), dtype=np.float32))
    enc = tensor(branch, np.ones((1, 1, 4, 2, 2), dtype=np.float32) * 2.0)
    h, mod = _make_handler(
        branch, tmp_path,
        defaults={"num_frames": 49},
        resolved={"global.num_frames": 8, "global.latents": noise, "vae_encoder.output_0": enc},
        style="cogvideox",
    )
    seen = []

    def _spy(ctx, spec, nf):
        seen.append(nf)
        return mod.build_condition(ctx, spec, nf)

    h._join_image_condition(["transformer"], _spy)
    assert seen == [8]
    cond = h.ctx.variable_resolver.get("global.i2v_condition")
    assert tuple(int(d) for d in cond.shape) == (1, 2, 4, 2, 2)


def test_join_image_condition_refuses_when_num_frames_absent_from_request_and_defaults(branch, tmp_path):
    """Absent from both request and `runtime/defaults.json` (or None): ContractRefusal naming both."""
    for defaults in ({}, {"num_frames": None}):
        h, mod = _make_handler(
            branch, tmp_path,
            defaults=defaults,
            resolved={},
            style="cogvideox",
        )
        with pytest.raises(ContractRefusal) as exc_info:
            h._join_image_condition(["transformer"], mod.build_condition)
        msg = str(exc_info.value)
        assert "num_frames" in msg and "runtime/defaults.json" in msg
