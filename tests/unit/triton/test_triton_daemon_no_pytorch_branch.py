"""Red Line 2: Triton component lookup resolves Triton handlers (including VAE scaling) without pytorch/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from nbxtensor import Tensor

from neurobrix import branch_door
from neurobrix.core.components.handlers.transformer_handler import TransformerComponentHandler
from neurobrix.core.components.registry import HANDLER_REGISTRY, _DoorHandler, get_component_handler


class _HostLatent(Tensor):
    """Host-only Tensor subclass for card-less arithmetic without a GPU runtime."""

    def __new__(cls, arr: np.ndarray):
        return Tensor.__new__(cls)

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def dim(self) -> int:
        return self._arr.ndim

    def __truediv__(self, other):
        return _HostLatent(self._arr / other)

    def __add__(self, other):
        return _HostLatent(self._arr + other)

    def numpy(self) -> np.ndarray:
        return self._arr


class _MissingPyTorchFinder:
    """Meta-path finder simulating a deleted neurobrix.pytorch package."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "neurobrix.pytorch" or fullname.startswith("neurobrix.pytorch."):
            raise ModuleNotFoundError("No module named 'neurobrix.pytorch'", name="neurobrix.pytorch")
        return None


def _block_pytorch_branch(monkeypatch):
    for mod in list(sys.modules):
        if mod == "neurobrix.pytorch" or mod.startswith("neurobrix.pytorch."):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_MissingPyTorchFinder(), *sys.meta_path])
    monkeypatch.setitem(HANDLER_REGISTRY, "vae", _DoorHandler("handlers.vae_handler", "VAEComponentHandler"))


def _make_component_cache(tmp_path: Path, name: str, class_name: str, component_type: str, **extra) -> str:
    comp_dir = tmp_path / "components" / name
    comp_dir.mkdir(parents=True)
    (comp_dir / "profile.json").write_text(json.dumps({"class_name": class_name, "component_type": component_type, **extra}))
    (comp_dir / "runtime.json").write_text(json.dumps({}))
    return str(tmp_path)


def test_get_component_handler_in_triton_mode_does_not_require_pytorch(monkeypatch, tmp_path):
    cache = _make_component_cache(tmp_path, "model", "LlamaForCausalLM", "transformer")
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    _block_pytorch_branch(monkeypatch)

    handler = get_component_handler("model", "transformer", cache)
    assert isinstance(handler, TransformerComponentHandler)

    vae_cache = _make_component_cache(tmp_path / "vae_case", "vae", "AutoencoderKL", "vae", config={"scaling_factor": 0.5})
    vae_handler = get_component_handler("vae", "vae", vae_cache)
    assert vae_handler.__class__.__module__.startswith("neurobrix.triton.")
    latent = _HostLatent(np.ones((1, 4, 2, 2), dtype=np.float32))
    scaled = vae_handler.transform_inputs({"latents": latent}, "post_loop")["latents"].numpy()
    np.testing.assert_allclose(scaled, np.full((1, 4, 2, 2), 2.0, dtype=np.float32))


def test_get_component_handler_in_pytorch_mode_still_refuses_missing_pytorch(monkeypatch, tmp_path):
    vae_cache = _make_component_cache(tmp_path, "vae", "AutoencoderKL", "vae")
    monkeypatch.setattr(branch_door, "_CHOSEN", ["pytorch"])
    _block_pytorch_branch(monkeypatch)

    with pytest.raises(branch_door.BranchNotInstalled, match="no neurobrix/pytorch/core.components"):
        get_component_handler("vae", "vae", vae_cache)
