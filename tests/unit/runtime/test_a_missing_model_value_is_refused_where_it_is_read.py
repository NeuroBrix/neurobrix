"""A model value the container leaves out is refused by name at the reader that needs it, in both branches.

Every reader below once filled the gap itself: a speech latent scale of 1.0 and bias of 0.0, a scheduler with no class,
the defaults' old `vocab_size` copy, a VAE scale of 8, a temporal ratio of 4, a guidance scale of 1.3, the old
`ddpm_num_inference_steps` key, a plan that lost its decoder. Each cell takes the value away (or leaves only the old
copy) and asks for the refusal, or for the declared value where the old copy says another one.

What these cells would do if the code were wrong: a default put back answers instead of raising, and an old copy read
again answers its own value.
"""
from __future__ import annotations

import importlib
import json
from types import SimpleNamespace as NS

import pytest

import neurobrix.core.runtime  # noqa: F401  (pre-resolve the cfg<->runtime import cycle)
from neurobrix.core.config.container_contract import ContractRefusal

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def _of(branch, compiled, triton):
    return importlib.import_module(compiled if branch == "pytorch" else triton)


def _write(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return root


def _vae(root, **config):
    return _write(root, "components/vae/profile.json", {"config": config})


# the speech latent facts
_SPEECH = {"latent_channels": 64, "speech_scaling_factor": 0.25, "speech_bias_factor": -0.5}


def test_the_speech_latent_facts_are_the_acoustic_tokenizer_s(tmp_path):
    from neurobrix.core.flow.shared_steps import speech_latent_facts
    _write(tmp_path, "components/acoustic/profile.json", {"config": _SPEECH})
    assert speech_latent_facts(tmp_path, "acoustic", "m") == (64, 0.25, -0.5)


@pytest.mark.parametrize("key", sorted(_SPEECH))
def test_a_missing_speech_latent_fact_is_refused_by_name(tmp_path, key):
    from neurobrix.core.flow.shared_steps import speech_latent_facts
    _write(tmp_path, "components/acoustic/profile.json", {"config": {k: v for k, v in _SPEECH.items() if k != key}})
    with pytest.raises(ContractRefusal, match=key):
        speech_latent_facts(tmp_path, "acoustic", "m")


# the scheduler
def test_a_scheduler_config_that_names_no_class_is_refused_by_name(tmp_path):
    from neurobrix.core.flow.shared_steps import declared_scheduler_config
    _write(tmp_path, "modules/scheduler/scheduler_config.json", {"num_train_timesteps": 1000})
    with pytest.raises(ContractRefusal, match="_class_name"):
        declared_scheduler_config(tmp_path, "m")


# the audio token span
_AR = {"flow": {"type": "autoregressive_generation", "generation": {"lm_component": "language_model"}}}


def test_the_audio_span_ends_at_the_decoder_s_vocabulary_not_at_the_defaults_old_copy():
    from neurobrix.core.flow.audio_utils import audio_token_span
    defaults = {"audio_token_start": 100, "vocab_size": 7, "lm_config": {"vocab_size": 900}}
    assert audio_token_span(defaults, _AR, ["language_model"], "m") == (100, 900)


def test_the_defaults_old_vocabulary_copy_does_not_stand_in_for_the_decoder_s():
    from neurobrix.core.flow.audio_utils import audio_token_span
    with pytest.raises(ContractRefusal, match="vocab_size"):
        audio_token_span({"audio_token_start": 100, "vocab_size": 900, "lm_config": {}}, _AR, ["language_model"], "m")


# the latent extents of a request
def _extents(branch, root, request):
    executor = _of(branch, "neurobrix.pytorch.core.runtime.executor", "neurobrix.triton.core.runtime.executor")
    ex = object.__new__(executor.RuntimeExecutor)
    ex.pkg = NS(topology={"flow": {"type": "iterative_process"}}, manifest={}, defaults={}, cache_path=root)
    return ex._inject_dynamic_latent_dimensions(dict(request))


_VIDEO = {"num_frames": 49, "height": 256, "width": 512}


@BRANCHES
def test_the_latent_extents_divide_by_the_declared_compressions(branch, tmp_path):
    out = _extents(branch, _vae(tmp_path, vae_scale_factor=32, temporal_compression_ratio=8), _VIDEO)
    assert (out["latent_frames"], out["latent_height"], out["latent_width"]) == (7, 8, 16)


@BRANCHES
def test_a_vae_that_declares_no_scale_gives_no_spatial_extent(branch, tmp_path):
    out = _extents(branch, _vae(tmp_path, temporal_compression_ratio=8), _VIDEO)
    assert out["latent_frames"] == 7 and "latent_height" not in out and "latent_width" not in out


@BRANCHES
def test_a_vae_that_declares_no_temporal_ratio_gives_no_latent_frames(branch, tmp_path):
    out = _extents(branch, _vae(tmp_path, vae_scale_factor=32), _VIDEO)
    assert (out["latent_height"], out["latent_width"]) == (8, 16) and "latent_frames" not in out


# a component's own VAE scale
def _handler(root):
    from neurobrix.core.components.base import ComponentConfig, ComponentHandler
    plain = type("Plain", (ComponentHandler,), {n: (lambda self, *a, **k: None)
                                                for n in ComponentHandler.__abstractmethods__})
    return plain(ComponentConfig(class_name="AVae", component_type="vae"), str(root))


def test_a_component_reads_the_declared_vae_scale(tmp_path):
    assert _handler(_vae(tmp_path, vae_scale_factor=32)).get_latent_scale() == 32


def test_a_component_whose_container_declares_no_vae_scale_is_refused_by_name(tmp_path):
    with pytest.raises(ContractRefusal, match="vae_scale_factor"):
        _handler(_vae(tmp_path, latent_channels=4)).get_latent_scale()


# the next-token-diffusion flow
@BRANCHES
@pytest.mark.parametrize("defaults, missing", [
    ({"num_inference_steps": 10}, "guidance_scale"),
    ({"guidance_scale": 1.5}, "num_inference_steps"),
    ({"guidance_scale": 1.5, "ddpm_num_inference_steps": 10}, "num_inference_steps"),
], ids=["no guidance", "no steps", "only the old steps key"])
def test_a_next_token_diffusion_refuses_the_request_value_its_container_leaves_out(
        branch, defaults, missing, monkeypatch, tmp_path):
    from neurobrix.core.module.tokenizer import contract
    flow = _of(branch, "neurobrix.pytorch.core.flow.next_token_diffusion", "neurobrix.triton.flow.next_token_diffusion")
    monkeypatch.setattr(contract, "facts_of", lambda *a: NS(require_one=lambda key: 4, bos_token_id=None))
    if branch == "triton":
        monkeypatch.setattr(flow._nbx_device, "select", lambda *a: None)
    engine = object.__new__(flow.TritonNextTokenDiffusionEngine if branch == "triton"
                            else flow.NextTokenDiffusionEngine)
    ids = {"speech_start_id": 1, "speech_end_id": 2, "speech_diffusion_id": 3}
    engine.ctx = NS(pkg=NS(defaults=dict(ids, **defaults), cache_path=tmp_path, topology={},
                           manifest={"model_name": "m"}),
                    primary_device="cuda:0", compute_dtype=lambda component: None, executors={}, modules={"tokenizer": object()},
                    variable_resolver=NS(resolved={"global.prompt": "a line"}))
    with pytest.raises(RuntimeError, match=f"'{missing}' missing"):
        engine.execute()


# the plan's decoder
@BRANCHES
def test_the_plan_names_the_decoder_of_the_flow_and_refuses_it_without_its_facts(branch, tmp_path):
    solver = _of(branch, "neurobrix.pytorch.prism.solver", "neurobrix.triton.prism.solver").PrismSolver
    _write(tmp_path, "topology.json", dict(_AR, components={"vision": {}, "language_model": {}}))
    _write(tmp_path, "runtime/defaults.json", {"max_tokens": 8})
    container, plan = NS(cache_path=tmp_path), object.__new__(solver)
    assert plan._decoder_component(container) == "language_model"
    with pytest.raises(ContractRefusal, match="lm_config.*language_model|language_model.*lm_config"):
        plan._read_lm_config(container)


# the run's plan
def test_a_run_plans_with_the_vae_s_declared_compressions_not_the_defaults_old_copies(tmp_path):
    from neurobrix.cli.commands.run import request_input_config
    _vae(tmp_path, vae_scale_factor=32, temporal_compression_ratio=8)
    _write(tmp_path, "runtime/defaults.json",
           {"height": 480, "width": 832, "dtype": "float16", "batch_size": 1, "num_frames": 81, "fps": 16,
            "num_inference_steps": 50, "guidance_scale": 5.0, "vae_scale_factor": 8, "temporal_compression_ratio": 4})
    plan = request_input_config(NS(prompt="a cat"), {"family": "video", "model_name": "m"}, "video", tmp_path)
    assert (plan.vae_scale, plan.temporal_compression) == (32, 8)


# the temporal census
@pytest.mark.parametrize("config, expected", [({"temporal_compression_ratio": 8}, 8), ({"vae_scale_factor": 8}, None)],
                         ids=["declared", "undeclared"])
def test_the_temporal_census_divides_by_the_declared_ratio_or_reports_its_absence(config, expected, tmp_path,
                                                                                  monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    tool = importlib.import_module("temporal_unroll_census")
    _vae(tmp_path / "m", **config)
    _write(tmp_path / "m", "components/vae/graph.json",
           {"ops": {}, "symbolic_context": {"symbols": {"s0": {"name": "num_frames", "trace_value": 17}}}})
    (row,) = tool.census(tmp_path, None)
    if expected is None:
        assert "temporal_compression_ratio" in row["error"] and "compression" not in row
    else:
        assert (row["compression"], row["k_trace"]) == (8, 3)
