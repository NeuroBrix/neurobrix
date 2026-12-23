"""A VAE's latents, brought to its decoder's space as its creator brings them (contract 2.2): the statistics of the
channels by the flow, the scale and the shift by the engine or by the component's own graph, each once.

What this file does if the code is wrong: a container that declares statistics is decoded at `(x*std + mean)*std + mean`;
a graph that scales already is scaled twice; a silent container is decoded unscaled."""
import json

import numpy as np
import pytest

from neurobrix.core.components.base import ComponentHandler
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution.latent_statistics import (
    LatentScale, decoded_latents, encoded_latents, latent_affine, latent_scale)
from tests.unit.flow.denoising_loop import BRANCHES, numbers, put_under_the_triton_flows, tensor

FACTS = {"vae_scale_factor": 8, "latent_channels": 3, "scaling_factor": 0.5, "shift_factor": 0.25,
         "scaling_applied_by": "engine", "latents_mean": None, "latents_std": None}
MEAN, STD = [-0.75, 0.1, 0.3], [2.8, 1.4, 0.9]


@pytest.fixture(params=BRANCHES)
def branch(request, monkeypatch):
    put_under_the_triton_flows(monkeypatch)
    return request.param


def _root(tmp_path, name="vae", without=None, **changed):
    config = {k: v for k, v in {**FACTS, **changed}.items() if k != without}
    (tmp_path / "components" / name).mkdir(parents=True)
    (tmp_path / "components" / name / "profile.json").write_text(json.dumps({"config": config}))
    return str(tmp_path)


def _latent(shape=(1, 3, 2, 4, 5)):
    return np.random.default_rng(0).standard_normal(shape).astype(np.float32)


@pytest.mark.parametrize("shape", [(1, 3, 4, 5), (1, 3, 2, 4, 5)])
@pytest.mark.parametrize("name", ["z", "anything"])
def test_the_decoded_latent_is_divided_by_the_scale_then_shifted(branch, tmp_path, shape, name):
    x = _latent(shape)
    fed = {"step": tensor(branch, np.ones(1, np.float32)), name: tensor(branch, x)}
    got = ComponentHandler(_root(tmp_path), "vae").transform_inputs(fed, "post_loop")
    np.testing.assert_allclose(numbers(got[name]), x / 0.5 + 0.25, rtol=1e-6)
    assert got["step"] is fed["step"] and set(got) == set(fed)


def test_a_graph_that_scales_is_not_scaled_again(branch, tmp_path):
    x = _latent()
    got = ComponentHandler(_root(tmp_path, scaling_applied_by="graph"), "vae").transform_inputs(
        {"z": tensor(branch, x)}, "post_loop")
    assert np.array_equal(numbers(got["z"]), x)


def test_the_statistics_are_the_flow_s_step(branch, tmp_path):
    x = _latent()
    root = _root(tmp_path, scaling_factor=1.0, shift_factor=None, latents_mean=MEAN, latents_std=STD)
    got = ComponentHandler(root, "vae").transform_inputs({"z": tensor(branch, x)}, "post_loop")
    assert np.array_equal(numbers(got["z"]), x)
    assert latent_affine(root, "vae") == (STD, MEAN)


def test_only_a_vae_after_the_loop_is_handed_another_latent(branch, tmp_path):
    fed = {"z": tensor(branch, _latent())}
    assert ComponentHandler(_root(tmp_path), "vae").transform_inputs(fed, "loop") is fed
    other = _root(tmp_path / "o", "upsampler", without="vae_scale_factor")
    assert ComponentHandler(other, "upsampler").transform_inputs(fed, "post_loop") is fed


def test_a_sequence_beside_the_latent_is_not_one(branch, tmp_path):
    states = tensor(branch, np.ones((1, 7, 8), np.float32))
    got = ComponentHandler(_root(tmp_path), "vae").transform_inputs({"states": states, "z": tensor(branch, _latent())}, "post_loop")
    assert got["states"] is states


@pytest.mark.parametrize("names", [(), ("a", "b")])
def test_a_decoder_handed_no_latent_or_two_is_refused(branch, tmp_path, names):
    fed = {"step": tensor(branch, np.ones(1, np.float32)), **{n: tensor(branch, _latent()) for n in names}}
    with pytest.raises(RuntimeError, match="decodes one latent"):
        ComponentHandler(_root(tmp_path), "vae").transform_inputs(fed, "post_loop")


@pytest.mark.parametrize("key", [k for k in FACTS if k != "vae_scale_factor"])
def test_a_fact_the_container_does_not_state_is_refused_by_its_name(tmp_path, key):
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        latent_scale(_root(tmp_path, without=key), "vae")


@pytest.mark.parametrize("changed", [{"latents_mean": MEAN}, {"latents_std": STD}, {"scaling_factor": 0.0},
                                     {"latents_mean": MEAN[:2], "latents_std": STD[:2]},
                                     {"latents_mean": MEAN, "latents_std": STD[:2]}, {"scaling_applied_by": "both"}])
def test_facts_that_do_not_agree_are_refused(tmp_path, changed):
    with pytest.raises(ContractRefusal):
        latent_scale(_root(tmp_path, **changed), "vae")


def test_encoding_is_the_reverse_of_decoding():
    x, scale = _latent(), LatentScale(3, 0.5, 0.25, None, None)
    np.testing.assert_allclose(decoded_latents(encoded_latents(x, scale), scale), x, atol=1e-6)
    np.testing.assert_allclose(encoded_latents(x, scale), (x - 0.25) * 0.5, atol=1e-6)
