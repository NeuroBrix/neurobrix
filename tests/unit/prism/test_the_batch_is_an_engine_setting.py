"""Contract 2.8 (amendment 6): the batch a request is planned with is an engine setting, not a model fact. The
request's explicit batch, else its single input item, else `ENGINE_BATCH_SIZE` (one item); a container's
`batch_size` is never read. Guidance doubles it where it is in force. Both branches' twins. No card."""
from types import SimpleNamespace

import pytest

TWINS = ["neurobrix.pytorch.prism.request_config", "neurobrix.triton.prism.request_config"]


def _plan(mod, request=None, container=None, single=None):
    import importlib
    m = importlib.import_module(mod)
    return m.request_batch_and_dtype(request, {"dtype": "float16", **(container or {})}, {}, single, {}, None)


@pytest.mark.parametrize("mod", TWINS)
def test_a_request_s_explicit_batch_comes_first(mod):
    assert _plan(mod, SimpleNamespace(batch_size=3, guidance_scale=None, dtype=None), single=1)[0] == 3


@pytest.mark.parametrize("mod", TWINS)
def test_a_single_item_is_a_batch_of_one(mod):
    assert _plan(mod, single=1)[0] == 1


@pytest.mark.parametrize("mod", TWINS)
def test_a_container_batch_is_never_read(mod):
    assert _plan(mod, container={"batch_size": 4})[0] == 1


#: an image-AR generation whose head guides by contract 2.2 (amendment 14)
IMAGE_AR = {"flow": {"type": "autoregressive_generation",
                     "generation": {"type": "autoregressive_image", "head_component": "gen_head"}}}


def _guided_head(root, mode, formula="uncond_plus_scale_diff"):
    import json
    (root / "components" / "gen_head").mkdir(parents=True, exist_ok=True)
    (root / "components" / "gen_head" / "profile.json").write_text(
        json.dumps({"config": {"guidance_mode": mode, "cfg_formula": formula}}), encoding="utf-8")
    return root


@pytest.mark.parametrize("mod", TWINS)
def test_guidance_in_force_doubles_the_engine_s_batch(mod, tmp_path):
    import importlib
    m = importlib.import_module(mod)
    plan = lambda scale, root: m.request_batch_and_dtype(None, {"dtype": "float16", "guidance_scale": scale}, {},
                                                          None, IMAGE_AR, root)[:2]
    assert plan(4.5, _guided_head(tmp_path, "cfg")) == (2, 2)
    assert plan(1.0, tmp_path) == (1, None)                                   # the formula's neutral scale
    assert plan(0.5, _guided_head(tmp_path, "cfg", "pos_plus_scale_diff")) == (2, 2)   # above its neutral 0.0
    assert plan(4.5, _guided_head(tmp_path, "none")) == (1, None)
    # a flow that guides no decode, whatever scale its container states (a speech LM guides by sequential passes)
    assert _plan(mod, container={"guidance_scale": 4.5})[:2] == (1, None)
