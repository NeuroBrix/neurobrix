"""A plan whose request names no height, width or frame count, for a container that states no default, is refused
naming the flag that gives it (--height, --width, --num-frames), never a graph symbol or a build-time extent. Both
twins of the planner say the same."""
from __future__ import annotations

import importlib

import pytest

from neurobrix.core.runtime_values import MissingRuntimeValue

TWINS = ("neurobrix.pytorch.prism.profiler", "neurobrix.triton.prism.profiler")


@pytest.mark.parametrize("twin", TWINS)
@pytest.mark.parametrize("axis, flag", [("height", "--height"), ("width", "--width"), ("time", "--num-frames")])
def test_the_refusal_names_the_flag(twin, axis, flag):
    profiler = importlib.import_module(twin).ActivationProfiler
    with pytest.raises(MissingRuntimeValue) as e:
        profiler._raise_missing_axis(axis)
    text = str(e.value)
    assert flag in text
    assert "build-time" not in text and "symbol" not in text and "stimulus" not in text
