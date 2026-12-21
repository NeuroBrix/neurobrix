"""Contract 2.8 (amendment 6): the batch a request is planned with is an engine setting, not a model fact. The
request's explicit batch, else its single input item, else `ENGINE_BATCH_SIZE` (one item); a container's or a
family file's `batch_size` is never read. Guidance doubles it where it is in force. Both branches' twins. No card."""
from types import SimpleNamespace

import pytest

TWINS = ["neurobrix.pytorch.prism.request_config", "neurobrix.triton.prism.request_config"]


def _plan(mod, request=None, container=None, family=None, single=None):
    import importlib
    m = importlib.import_module(mod)
    return m.request_batch_and_dtype(request, {"dtype": "float16", **(container or {})}, family or {}, {}, single)


@pytest.mark.parametrize("mod", TWINS)
def test_a_request_s_explicit_batch_comes_first(mod):
    assert _plan(mod, SimpleNamespace(batch_size=3, guidance_scale=None, dtype=None), single=1)[0] == 3


@pytest.mark.parametrize("mod", TWINS)
def test_a_single_item_is_a_batch_of_one(mod):
    assert _plan(mod, single=1)[0] == 1


@pytest.mark.parametrize("mod", TWINS)
def test_a_container_or_family_batch_is_never_read(mod):
    assert _plan(mod, container={"batch_size": 4}, family={"batch_size": 8})[0] == 1


@pytest.mark.parametrize("mod", TWINS)
def test_guidance_in_force_doubles_the_engine_s_batch(mod):
    assert _plan(mod, container={"guidance_scale": 4.5})[:2] == (2, 2)
