"""The memory and the time a plan announces are those of the passes the engine really makes: both read one count
(`cfg_steps.guidance_passes_of`), at the same scale and with the same images, on each branch."""
import importlib
import json
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal

BRANCHES = {"pytorch": ("neurobrix.pytorch.core.cfg.engine", "CFGEngine"),
            "triton": ("neurobrix.triton.cfg.engine", "TritonCFGEngine")}
TOPOLOGY = {"flow": {"type": "iterative_process", "loop": {"components": ["high", "low"]}}}
AR = {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_image", "head_component": "high"}}}
SUM, ABOVE = "uncond_plus_scale_diff", "pos_plus_scale_diff"
RAMP = "opensora_oscillation_10_ramp"


def _container(root, **config):
    for name in ("high", "low"):
        (root / "components" / name).mkdir(parents=True)
        (root / "components" / name / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "cfg", **config}}))
    return root


class _Resolver(SimpleNamespace):
    def get(self, name, default=None):
        return self.resolved.get(name, default)


def _engine_guides(branch, root, scale, **resolved):
    module, name = BRANCHES[branch]
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=TOPOLOGY, defaults={"guidance_scale": scale}, cache_path=root, manifest={}),
        variable_resolver=_Resolver(resolved={f"global.{k}": v for k, v in resolved.items()}))
    return getattr(importlib.import_module(module), name).from_topology(ctx, None, None).is_enabled


def _plan(branch, root, scale, topology=TOPOLOGY, **asked):
    config = importlib.import_module(f"neurobrix.{branch}.prism.request_config")
    return config.request_batch(SimpleNamespace(**asked), {"guidance_scale": scale}, 1, topology, root)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("config, scale, passes", [
    ({"cfg_formula": SUM}, 5.0, 2), ({"cfg_formula": SUM}, 1.0, 1), ({"cfg_formula": SUM}, 0.0, 2),
    ({"cfg_formula": ABOVE}, 0.0, 1), ({"cfg_formula": ABOVE}, 1.0, 2),
    ({"cfg_formula": ABOVE, "cfg_active_above": 1.0}, 0.0, 1), ({"cfg_formula": ABOVE, "cfg_active_above": 1.0}, 1.0, 1),
    ({"cfg_formula": ABOVE, "cfg_active_above": 1.0}, 1.5, 2), ({"guidance_mode": "embedded"}, 5.0, 1)])
def test_the_plan_and_the_engine_make_the_same_passes(branch, config, scale, passes, tmp_path):
    root = _container(tmp_path, **config)
    assert _plan(branch, root, scale) == (passes, passes if passes > 1 else None)
    assert _engine_guides(branch, root, scale) is (passes > 1)


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_image_that_pulls_keeps_its_passes_where_the_prompt_guides_nothing(branch, tmp_path):
    root = _container(tmp_path, cfg_formula=SUM, image_guidance_schedule=RAMP)
    for option, variable in (("input_image", "image"), ("last_image", "last_image")):
        assert _plan(branch, root, 1.0, **{option: "a.png"}) == (3, 3)
        assert _engine_guides(branch, root, 1.0, **{variable: object()})
    assert _plan(branch, root, 1.0) == (1, None) and not _engine_guides(branch, root, 1.0)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_plan_reads_the_scale_under_the_names_the_request_gives_it(branch, tmp_path):
    root = _container(tmp_path, cfg_formula=SUM)
    for topology in (TOPOLOGY, AR):
        assert _plan(branch, root, 5.0, topology) == (2, 2)
        for asked in ({"cfg": 1.0}, {"guidance_scale": 1.0}, {"set": ["global.seed=3", "global.guidance_scale=1.0"], "cfg": 4.0}):
            assert _plan(branch, root, 5.0, topology, **asked) == (1, None), asked


def test_one_denoiser_that_guides_is_enough_and_a_bound_is_a_number(tmp_path):
    from neurobrix.core.cfg_steps import guidance_passes_of
    root = _container(tmp_path, cfg_formula=ABOVE, cfg_active_above=1.0)
    low = {"guidance_mode": "cfg", "cfg_formula": ABOVE}
    (root / "components" / "low" / "profile.json").write_text(json.dumps({"config": low}))
    assert guidance_passes_of(root, TOPOLOGY, 0.5, False) == 2
    (root / "components" / "low" / "profile.json").write_text(json.dumps({"config": {**low, "cfg_active_above": "one"}}))
    with pytest.raises(ContractRefusal, match="cfg_active_above"):
        guidance_passes_of(root, TOPOLOGY, 0.5, False)
