"""A sampling value equal to the container's default is inherited, never "explicit": the configuration pipeline fills
`global.*` from the container's defaults too. A value that differs from the container's is the request's. No family
file takes part (red line 23)."""
import importlib.util
import types

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch branch test requires torch")


class _Resolver:
    def __init__(self, values):
        self._v = values

    def get(self, name, default=None):
        return self._v.get(name, default)


def _ctx(family, values):
    return types.SimpleNamespace(pkg=types.SimpleNamespace(manifest={"family": family}),
                                 variable_resolver=_Resolver(values))


def test_the_container_default_is_inherited_not_explicit():
    pytest.importorskip("torch")
    defaults = {"temperature": 0.0, "top_k": 50}
    from neurobrix.pytorch.core.flow import audio_llm as AL
    cfg, explicit = AL._effective_sampling(_ctx("audio_llm", {"global.top_k": 50, "global.temperature": 0.0}), defaults)
    assert cfg["top_k"] == 50 and explicit == set()


def test_a_value_the_container_does_not_hold_is_explicit():
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow import audio_llm as AL
    cfg, explicit = AL._effective_sampling(_ctx("audio_llm", {"global.top_k": 20}), {"top_k": None})
    assert explicit == {"top_k"}


def test_without_a_resolver_nothing_is_explicit():
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow import audio_llm as AL
    cfg, explicit = AL._effective_sampling(types.SimpleNamespace(), {"top_k": 7})
    assert cfg["top_k"] == 7 and explicit == set()
