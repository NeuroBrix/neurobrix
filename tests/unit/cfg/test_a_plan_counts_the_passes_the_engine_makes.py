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
EXPERTS = {**TOPOLOGY, "components": {"high": {"role": "denoiser"}, "low": {"role": "denoiser_low_noise"}}}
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


def _defaults(scale, low):
    """A model of one denoiser, or of two experts, the second guided at `low` unless the request says otherwise."""
    return {"guidance_scale": scale, **({"boundary_ratio": None} if low is None else {"boundary_ratio": 0.9, "guidance_scale_2": low})}


def _engine_guides(branch, root, scale, low=None, topology=TOPOLOGY, **resolved):
    if branch == "pytorch":
        pytest.importorskip("torch")
    module, name = BRANCHES[branch]
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=_defaults(scale, low), cache_path=root, manifest={}),
        variable_resolver=_Resolver(resolved={f"global.{k}": v for k, v in resolved.items()}))
    return getattr(importlib.import_module(module), name).from_topology(ctx, None, None).is_enabled


def _plan(branch, root, scale, topology=TOPOLOGY, low=None, **asked):
    config = importlib.import_module(f"neurobrix.{branch}.prism.request_config")
    return config.request_batch(SimpleNamespace(**asked), _defaults(scale, low), 1, topology, root)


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
    from neurobrix.core.runtime import request_options
    model = SimpleNamespace(flow=TOPOLOGY["flow"], cache_path=root, topology=TOPOLOGY, defaults=_defaults(1.0, None))
    for given in ({"input_image": "a.png"}, {"last_image": "a.png"}, {"video": "a.mp4"}, {}):
        assert request_options._guides_away(model, given) is bool(given), given


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_pass_whose_attention_is_skipped_guides_at_the_neutral_scale_too(branch, tmp_path, monkeypatch):
    """Sana's creator guides by it when the text guides nothing (NVlabs/Sana, dpm_solver.py, `classifier-free_PAG`)."""
    from neurobrix.core.runtime import request_options
    root = _container(tmp_path, cfg_formula=SUM)
    skips = {"guidances": {"default": "classifier_free", "skipped_attention": {"scale": 1.0, "off_at_most": 0.0, "layers": [0]}}}
    plain = _defaults
    monkeypatch.setitem(globals(), "_defaults", lambda scale, low: {**plain(scale, low), **skips})
    model = SimpleNamespace(flow=TOPOLOGY["flow"], cache_path=root, topology=TOPOLOGY, defaults=_defaults(5.0, None))
    for scale, pag, passes in ((1.0, 2.0, 3), (5.0, 2.0, 3), (1.0, 0.0, 1), (5.0, 0.0, 2), (1.0, None, 1)):
        assert _plan(branch, root, 5.0, cfg=scale, pag_scale=pag) == (passes, passes if passes > 1 else None), (scale, pag)
        assert _engine_guides(branch, root, 5.0, guidance_scale=scale, pag_scale=pag) is (passes > 1), (scale, pag)
        # the text to keep away from is read by the text's guidance alone
        assert request_options._guides_away(model, {"cfg": scale, "pag_scale": pag}) is (scale > 1), (scale, pag)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_plan_reads_the_scale_under_the_names_the_request_gives_it(branch, tmp_path):
    root = _container(tmp_path, cfg_formula=SUM)
    for topology in (TOPOLOGY, AR):
        assert _plan(branch, root, 5.0, topology) == (2, 2)
        for asked in ({"cfg": 1.0}, {"guidance_scale": 1.0}, {"set": ["global.seed=3", "global.guidance_scale=1.0"], "cfg": 4.0}):
            assert _plan(branch, root, 5.0, topology, **asked) == (1, None), asked


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("scale, low, asked, passes", [
    (5.0, 5.0, {}, 2), (1.0, 1.0, {}, 1), (1.0, 3.0, {}, 2), (3.0, 1.0, {}, 2), (5.0, 5.0, {"cfg": 1.0}, 1),
    (5.0, 5.0, {"cfg": 1.0, "cfg_2": 2.0}, 2), (1.0, 5.0, {"cfg_2": 1.0}, 1),
    (1.0, 5.0, {"set": ["global.guidance_scale_2=1.0"]}, 1)])
def test_each_expert_of_a_model_of_two_is_counted_at_its_own_scale(branch, scale, low, asked, passes, tmp_path):
    root = _container(tmp_path, cfg_formula=SUM)
    # the order of the loop decides nothing: an expert is known by its role
    topology = {"flow": {"type": "iterative_process", "loop": {"components": ["low", "high"]}},
                "components": {"high": {"role": "denoiser"}, "low": {"role": "denoiser_low_noise"}}}
    assert _plan(branch, root, scale, topology, low, **asked) == (passes, passes if passes > 1 else None)
    said = {"guidance_scale": asked.get("cfg"), "guidance_scale_2": asked.get("cfg_2", 1.0 if "set" in asked else None)}
    assert _engine_guides(branch, root, scale, low, topology, **said) is (passes > 1)


def test_one_denoiser_that_guides_is_enough_and_a_bound_is_a_number(tmp_path):
    from neurobrix.core.cfg_steps import guidance_passes_of
    root = _container(tmp_path, cfg_formula=ABOVE, cfg_active_above=1.0)
    low = {"guidance_mode": "cfg", "cfg_formula": ABOVE}
    (root / "components" / "low" / "profile.json").write_text(json.dumps({"config": low}))
    assert guidance_passes_of(root, TOPOLOGY, 0.5, False) == 2
    (root / "components" / "low" / "profile.json").write_text(json.dumps({"config": {**low, "cfg_active_above": "one"}}))
    with pytest.raises(ContractRefusal, match="cfg_active_above"):
        guidance_passes_of(root, TOPOLOGY, 0.5, False)


def test_each_expert_s_own_bound_is_asked_at_its_own_scale(tmp_path):
    """The high-noise expert guides above 3 and the low-noise one above 1: a scale handed to the wrong one is counted wrong."""
    from neurobrix.core.cfg_steps import guidance_passes_of
    root = _container(tmp_path, cfg_formula=ABOVE, cfg_active_above=3.0)
    (root / "components" / "low" / "profile.json").write_text(json.dumps(
        {"config": {"guidance_mode": "cfg", "cfg_formula": ABOVE, "cfg_active_above": 1.0}}))
    assert guidance_passes_of(root, EXPERTS, 2.0, False, 0.5) == 1
    assert guidance_passes_of(root, EXPERTS, 0.5, False, 2.0) == 2


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_second_scale_is_asked_only_of_denoisers_that_guide_by_passes_of_their_own(branch, tmp_path):
    """Two experts told their scale as an input, and a token decode that has no denoiser: neither states a second scale."""
    from neurobrix.core.guidance_cascade import low_noise_scale_of
    root = _container(tmp_path, cfg_formula=SUM)
    assert _engine_guides(branch, root, 5.0, topology=AR)
    embedded = _container(tmp_path / "told", guidance_mode="embedded")
    assert low_noise_scale_of(embedded, EXPERTS, {"guidance_scale": 5.0, "boundary_ratio": 0.9}, {}) is None
    assert low_noise_scale_of(root, EXPERTS, {"boundary_ratio": 0.9, "guidance_scale_2": 3.0}, {}) == 3.0
