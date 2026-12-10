"""Contract test: --profile-kernels is refused by name on PyTorch modes."""
from __future__ import annotations

import argparse
from types import SimpleNamespace
import pytest

from neurobrix.cli.commands.run import _execute, refuse_profile_kernels_for_pytorch


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_profile_kernels_refuses_pytorch_mode_before_execution(mode):
    called = []
    executor = SimpleNamespace(mode=mode, execute=lambda inputs: called.append(inputs))
    args = argparse.Namespace(profile_kernels="")
    with pytest.raises(RuntimeError, match="--profile-kernels"):
        _execute(executor, {"x": 1}, args)
    assert called == []


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_profile_kernels_refuses_pytorch_mode_before_turns(mode):
    args = argparse.Namespace(profile_kernels="", turns="turns.json")
    with pytest.raises(RuntimeError, match="--profile-kernels"):
        refuse_profile_kernels_for_pytorch(mode, args)
