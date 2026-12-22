"""Tests for the branch-dispatched tensor concatenation text_encoder_handler finalizes embeddings with."""
from __future__ import annotations

import importlib.abc
import sys
import types

from neurobrix import branch_door


class _BlockTorchAndPytorchFinder(importlib.abc.MetaPathFinder):
    """Refuse any import of `torch` or `neurobrix.pytorch` while active."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch.") or fullname == "neurobrix.pytorch" or fullname.startswith("neurobrix.pytorch."):
            raise ImportError(f"blocked import in Triton test: {fullname}")
        return None


def test_cat_on_triton_dispatches_to_nbxtensor_cat_without_torch(monkeypatch) -> None:
    """The handler's concatenation door on Triton routes to triton.core.components.handlers.text_encoder_handler.cat
    (nt.cat) without torch."""
    calls = []

    class _FakeTensor:
        """Minimal tensor stub without a class-level .cat() method (matches nbxtensor 0.2.0)."""

    fake_nt = types.ModuleType("nbxtensor")

    def _fake_cat(tensors, dim=0):
        calls.append((list(tensors), dim))
        return ("catted", len(tensors), dim)

    fake_nt.cat = _fake_cat

    for mod_name in list(sys.modules):
        if mod_name == "torch" or mod_name.startswith("torch.") or mod_name == "neurobrix.pytorch" or mod_name.startswith("neurobrix.pytorch."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    # the branch's handler took its `cat` at import: read again under the stand-in, whichever test imported it first
    monkeypatch.delitem(sys.modules, "neurobrix.triton.core.components.handlers.text_encoder_handler", raising=False)

    monkeypatch.setitem(sys.modules, "nbxtensor", fake_nt)
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    monkeypatch.setattr(sys, "meta_path", [_BlockTorchAndPytorchFinder(), *sys.meta_path])

    t0, t1 = _FakeTensor(), _FakeTensor()
    out = branch_door.module("core", "components.handlers.text_encoder_handler").cat([t0, t1], dim=1)

    assert out == ("catted", 2, 1)
    assert calls == [([t0, t1], 1)]
