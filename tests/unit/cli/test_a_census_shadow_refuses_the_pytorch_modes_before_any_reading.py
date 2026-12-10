"""A census shadow (NBX_CENSUS=1) covers the Triton modes only: a PyTorch mode is refused when the command chooses its
engine, before any hardware profile is read or measured and before Prism plans on live memory.

The door stood in `run` alone, after `launch_profile` and `solve_smart`: `run --compiled` measured the device into the
generated profile before it was refused, and `upscale --compiled` / `serve --compiled` were never refused at all. It
now stands in `core/runtime/engines.require_engine`, which every command that runs a model asks.

What it would do if the claim were wrong: a PyTorch mode chosen under a shadow (red, both modes, through the shared
door and through `upscale`'s engine choice); a Triton mode refused under a shadow, or a PyTorch mode refused without
one (red)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime import engines


@pytest.mark.parametrize("mode", engines.PYTORCH_MODES)
def test_a_pytorch_mode_is_refused_under_a_census_shadow(monkeypatch, mode):
    monkeypatch.setenv("NBX_CENSUS", "1")
    with pytest.raises(engines.CensusShadowNotCoveredError, match=f"census shadow does not cover --{mode}"):
        engines.require_engine(mode)


@pytest.mark.parametrize("mode", engines.PYTORCH_MODES)
def test_a_pytorch_mode_runs_without_a_shadow(monkeypatch, mode):
    monkeypatch.delenv("NBX_CENSUS", raising=False)
    import importlib.util as _iu
    monkeypatch.setattr(_iu, "find_spec", lambda name: object())     # torch present
    engines.require_engine(mode)


@pytest.mark.parametrize("mode", engines.TRITON_MODES)
def test_a_triton_mode_is_the_shadow_s_own(monkeypatch, mode):
    monkeypatch.setenv("NBX_CENSUS", "1")
    import importlib.util as _iu
    monkeypatch.setattr(_iu, "find_spec", lambda name: object())     # triton present
    engines.require_engine(mode)


@pytest.mark.parametrize("flag", ["compiled", "sequential"])
def test_upscale_s_engine_choice_refuses_a_pytorch_mode_under_a_shadow(monkeypatch, caplog, flag):
    # `upscale` (and `run`, `calibrate`) choose their engine through `choose_engine`: refused there, logged, exit 1
    from neurobrix.cli.engine_choice import choose_engine
    monkeypatch.setenv("NBX_CENSUS", "1")
    args = SimpleNamespace(compiled=False, sequential=False, triton=False, triton_sequential=False)
    setattr(args, flag, True)
    log = logging.getLogger("test.census_door")
    with caplog.at_level(logging.ERROR, logger="test.census_door"):
        assert choose_engine(args, log) is None
    assert f"census shadow does not cover --{flag}" in caplog.text
