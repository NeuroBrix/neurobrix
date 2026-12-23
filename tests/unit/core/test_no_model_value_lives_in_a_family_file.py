"""Red line 23: the container is the only source of a model value; a value it lacks is a refusal by name. No family file
(`config/families/*.yml`) holds one, and no engine reader falls back to one.

What this test would do if the code were wrong:
  - a family file that holds a sampling value, a size, a step count, a guidance key or a negative prompt again: RED by
    file and key path;
  - `runtime_values.resolve` given back a family layer: RED (its signature names its sources);
  - `resolve_sampling` reading a family layer before refusing: RED (a key the request and the container leave out is
    refused by name even when a family layer would carry it);
  - the plan's guidance passes or the CFG cascade deciding a diffusion loop by its scale instead of its denoiser's
    contract 2.2 `config.guidance_mode`: RED (`cfg` is two passes at scale 1.0, `embedded` and `none` one pass at 4.5),
    and a denoiser that declares no `guidance_mode` is refused by name, never planned on a guess.
No card, no container on disk beyond a temporary profile.json.
"""
from __future__ import annotations

import inspect
import json
import pathlib
from types import SimpleNamespace

import pytest
import yaml

FAMILIES = pathlib.Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config" / "families"
TWINS = ["neurobrix.pytorch.prism.request_config", "neurobrix.triton.prism.request_config"]

#: the model values contract 2.7 places in a container's runtime/defaults.json (and 2.2's guidance fact): sampling,
#: sizes, steps, guidance, negative prompt, and the vq and audio facts the family files carried
MODEL_VALUE_KEYS = {
    "temperature", "top_k", "top_p", "min_p", "repetition_penalty", "max_tokens", "max_new_tokens",
    "height", "width", "num_frames", "fps", "num_inference_steps",
    "guidance_scale", "guidance_scale_2", "cfg_scale", "cfg_weight", "cfg_threshold", "guidance_mode",
    "negative_prompt", "patch_size", "codebook_size", "sample_rate", "pass_through",
}
#: the sections that describe a REQUEST the engine's own tools send (calibration stimulus, census probe, confirmation
#: and gate requests: tools/container_request.py, tools/certified_census.py, cli/commands/calibrate.py), never a value
#: a model runs with
REQUEST_SECTIONS = {"calibration", "census", "confirmation", "gate"}


def _model_value_paths(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            here = path + (str(key),)
            if key in MODEL_VALUE_KEYS:
                yield ".".join(here)
            yield from _model_value_paths(value, here)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _model_value_paths(value, path + (str(i),))


def test_no_family_file_holds_a_model_value():
    files = sorted(FAMILIES.glob("*.yml"))
    assert files, FAMILIES
    found = []
    for f in files:
        doc = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for section, body in doc.items():
            if section in REQUEST_SECTIONS:
                continue
            found += [f"{f.name}: {p}" for p in _model_value_paths({section: body})]
    assert not found, "model values in family files (red line 23: the container's only):\n  " + "\n  ".join(found)


def test_the_runtime_value_resolver_has_no_family_source():
    from neurobrix.core.runtime_values import resolve
    assert list(inspect.signature(resolve).parameters) == ["name", "request", "container", "extra", "default", "why"]


def test_sampling_is_refused_by_name_when_the_request_and_the_container_both_lack_it():
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.module.sampling_contract import resolve_sampling
    # a resolver that still carries a family layer: nothing may read it
    resolver = SimpleNamespace(resolved={}, family_defaults={"top_k": 50})
    container = {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.0}
    with pytest.raises(ContractRefusal, match="'top_k'"):
        resolve_sampling(resolver, container, "a text decode")
    resolver.resolved["global.top_k"] = 7
    assert resolve_sampling(resolver, container, "a text decode")["top_k"] == 7


def _diffusion(tmp_path, guidance_mode, formula="uncond_plus_scale_diff"):
    """A diffusion container's topology and cache: its denoiser declares `guidance_mode` (absent when None)."""
    comp = tmp_path / "components" / "transformer"
    comp.mkdir(parents=True)
    config = {} if guidance_mode is None else {"guidance_mode": guidance_mode, "cfg_formula": formula}
    (comp / "profile.json").write_text(json.dumps({"config": config}))
    return {"flow": {"type": "iterative_process", "loop": {"components": ["transformer"]}}}, tmp_path


@pytest.mark.parametrize("mod", TWINS)
@pytest.mark.parametrize("mode, scale, passes", [("cfg", 1.0, None), ("cfg", 4.5, 2), ("cfg", 0.5, 2), ("embedded", 4.5, None),
                                                 ("none", 4.5, None)])
def test_a_diffusion_plan_s_guidance_passes_are_its_denoiser_s_guidance_mode(mod, mode, scale, passes, tmp_path):
    import importlib
    topology, cache = _diffusion(tmp_path, mode)
    plan = importlib.import_module(mod).request_batch(
        None, {"guidance_scale": scale}, 1, topology, cache)
    assert plan == ((2 if passes else 1), passes)


@pytest.mark.parametrize("mode, scale, guided", [("cfg", 4.5, True), ("cfg", 1.0, False), ("embedded", 4.5, False),
                                                 ("none", 4.5, False)])
def test_the_cfg_cascade_decides_a_diffusion_loop_by_its_guidance_mode(mode, scale, guided, tmp_path):
    from neurobrix.core.guidance_cascade import guidance_cascade
    topology, cache = _diffusion(tmp_path, mode)
    assert guidance_cascade(topology, {"guidance_scale": scale}, None, cache) == (scale, guided)


@pytest.mark.parametrize("mod", TWINS)
def test_a_diffusion_denoiser_without_a_guidance_mode_is_refused_by_name(mod, tmp_path):
    import importlib
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.guidance_cascade import guidance_cascade
    topology, cache = _diffusion(tmp_path, None)
    with pytest.raises(ContractRefusal, match="components/transformer/profile.json config has no 'guidance_mode'"):
        importlib.import_module(mod).request_batch(None, {"guidance_scale": 4.5}, 1, topology, cache)
    with pytest.raises(ContractRefusal, match="'guidance_mode'"):
        guidance_cascade(topology, {"guidance_scale": 4.5}, None, cache)
