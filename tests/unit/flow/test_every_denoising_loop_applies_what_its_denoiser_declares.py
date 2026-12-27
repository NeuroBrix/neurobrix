"""The legs that step a denoiser on their own, run in both branches without a card: the unified image leg and the speech
diffusion head draw their noise from the run's stream in the declared dtype, feed the declared timestep, sign the
declared prediction and combine the two passes by the declared formula; the image leg reads each of its values where the
contract places it, the request first. The diffusion loop's cells are in
`test_the_denoising_loop_steps_on_what_its_container_declares`.

Every expected value is computed here in plain numpy from the convention, never through the brick under test, and one
expectation serves both branches (their tensors: `tests.unit.flow.denoising_loop`)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core import cfg_steps
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution.latent_statistics import LatentScale
from neurobrix.core.flow import image_gen as IG
from tests.unit.decoder_facts import decoding
from tests.unit.flow.denoising_loop import (
    BRANCHES, FLOW, NEGATED, PLAIN, dtype_of, flow_sigmas, guided, model_t, numbers, put_under_the_triton_flows, tensor)
from tests.unit.run_draws import Stream, unarmed  # noqa: F401
from tests.unit.scheduler.scheduler_configs import config

CONVENTIONS = pytest.mark.parametrize("conv", [
    NEGATED, PLAIN, {**PLAIN, "guidance_schedule": "cogvideox_cosine_pow5"}], ids=["negated", "plain", "moving"])
SIDES = pytest.mark.parametrize("side", BRANCHES)


@pytest.fixture(autouse=True)
def _host_tensors(monkeypatch, unarmed):  # noqa: F811
    put_under_the_triton_flows(monkeypatch)
    monkeypatch.setattr(cfg_steps, "step_guidance_scale", moved)


def moved(schedule, scale, step, raw, steps):
    """A scale that tells the step, its raw timestep and the count of steps apart. The creators' own arithmetic is held in
    `test_the_guidance_moves_as_its_creator_moves_it`."""
    return scale if schedule == "constant" else scale + step + raw / 1000.0 / steps


def scale_at(conv, scale, step, raw, steps):
    return moved(conv["guidance_schedule"], scale, step, raw, steps)


# ── the unified image leg ─────────────────────────────────────────────────────────────────────────────────────────

VAE = {"vae_scale_factor": 8, "latent_channels": 4, "scaling_factor": 0.5, "shift_factor": 0.25,
       "scaling_applied_by": "engine", "latents_mean": None, "latents_std": None}
DEFAULTS = {"num_inference_steps": 3, "guidance_scale": 5.0, "height": 16, "width": 32}


def _leg_ctx(root, conv=NEGATED, vae=VAE, defaults=DEFAULTS, scheduler=FLOW,
             components=("connector", "denoiser", "vae"), resolved=None, seed=7):
    for name, declared in (("the_denoiser", conv), ("the_vae", vae)):
        (root / "components" / name).mkdir(parents=True)
        (root / "components" / name / "profile.json").write_text(json.dumps({"config": declared}))
    (root / "modules" / "scheduler").mkdir(parents=True)
    (root / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps(scheduler))
    topology = {"flow": {"image_gen": {"components": {role: f"the_{role}" for role in components}}}}
    pkg = SimpleNamespace(cache_path=root, topology=topology, defaults=dict(defaults), manifest={"model_name": "M"})
    return SimpleNamespace(pkg=pkg, variable_resolver=SimpleNamespace(resolved={"global.seed": seed, **(resolved or {})}))


def _facts(ctx):
    return IG.image_gen_facts(ctx, ctx.variable_resolver.resolved)


def test_the_image_leg_reads_each_value_at_its_contract_place(tmp_path):
    assert _facts(_leg_ctx(tmp_path)) == {
        "connector": "the_connector", "denoiser": "the_denoiser", "vae": "the_vae", "steps": 3, "guidance_scale": 5.0,
        "height": 16, "width": 32, "seed": 7, "scheduler": (FLOW, "M modules/scheduler/scheduler_config.json"),
        "convention": NEGATED, "vae_scale_factor": 8, "latents": LatentScale(4, 0.5, 0.25, None, None)}


def test_an_image_run_with_no_seed_is_refused(tmp_path):
    with pytest.raises(ContractRefusal, match="seed"):
        _facts(_leg_ctx(tmp_path, seed=None))


def test_the_request_wins_over_the_container_s_defaults(tmp_path):
    asked = {"steps": 9, "guidance_scale": 0.0, "height": 64, "width": 48, "seed": 0}
    named = {"steps": "num_inference_steps"}                       # the input `--steps` is bound to
    facts = _facts(_leg_ctx(tmp_path, resolved={f"global.{named.get(k, k)}": v for k, v in asked.items()}))
    assert {k: facts[k] for k in asked} == asked


@pytest.mark.parametrize("key", sorted(DEFAULTS))
def test_a_default_neither_the_request_nor_the_container_gives_is_refused_by_name(tmp_path, key):
    left = {k: v for k, v in DEFAULTS.items() if k != key}
    with pytest.raises((ContractRefusal, RuntimeError), match=key):
        _facts(_leg_ctx(tmp_path, defaults=left))


@pytest.mark.parametrize("key", sorted(VAE))
def test_a_vae_value_the_container_does_not_declare_is_refused_by_name(tmp_path, key):
    with pytest.raises(ContractRefusal, match=key):
        _facts(_leg_ctx(tmp_path, vae={k: v for k, v in VAE.items() if k != key}))


@pytest.mark.parametrize("key", ["vae_scale_factor", "latent_channels", "scaling_factor", "scaling_applied_by"])
def test_a_null_vae_value_is_refused_where_the_contract_types_a_number(tmp_path, key):
    with pytest.raises(ContractRefusal, match=key):
        _facts(_leg_ctx(tmp_path, vae={**VAE, key: None}))


def test_a_null_shift_is_the_creator_s_no_shift(tmp_path):
    assert _facts(_leg_ctx(tmp_path, vae={**VAE, "shift_factor": None}))["latents"].shift is None


@pytest.mark.parametrize("key", sorted(NEGATED))
def test_a_step_convention_the_denoiser_does_not_declare_is_refused_by_name(tmp_path, key):
    with pytest.raises(ContractRefusal, match=key):
        _facts(_leg_ctx(tmp_path, conv={k: v for k, v in NEGATED.items() if k != key}))


@pytest.mark.parametrize("role", ["connector", "denoiser", "vae"])
def test_a_component_role_the_topology_does_not_name_is_refused(tmp_path, role):
    with pytest.raises(RuntimeError, match=role):
        _facts(_leg_ctx(tmp_path, components=[r for r in ("connector", "denoiser", "vae") if r != role]))


def test_a_container_without_the_leg_is_refused(tmp_path):
    ctx = _leg_ctx(tmp_path)
    ctx.pkg.topology = {"flow": {}}
    with pytest.raises(RuntimeError, match="image_gen"):
        _facts(ctx)


def test_the_two_passes_combine_by_the_declared_formula_and_sign():
    neg, pos = np.array([1.0, 4.0]), np.array([3.0, -2.0])
    got = IG.guided_prediction(neg, pos, {"convention": NEGATED, "guidance_scale": 5.0, "steps": 3}, 0, 999.0)
    np.testing.assert_allclose(got, [-13.0, 32.0])               # -(pos + 5 (pos - neg))
    got = IG.guided_prediction(neg, pos, {"convention": PLAIN, "guidance_scale": 5.0, "steps": 3}, 0, 999.0)
    np.testing.assert_allclose(got, [11.0, -26.0])               # neg + 5 (pos - neg)


DTYPES = pytest.mark.parametrize("noise, latents", [("float32", "float32"), ("bfloat16", "float32")])


@SIDES
@CONVENTIONS
@DTYPES
def test_the_image_leg_denoises_as_its_container_declares(monkeypatch, tmp_path, side, conv, noise, latents):
    ctx = _leg_ctx(tmp_path, conv=conv, scheduler={**FLOW, "noise_dtype": noise, "latents_dtype": latents})
    hidden = np.full((1, 4, 6), 2.0, dtype=np.float32)
    state = {"gen_hidden": tensor(side, hidden), "device": "cpu"}
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.image_gen import ImageGenLeg
        ctx.compute_dtype = {"the_denoiser": torch.float32}.__getitem__
    else:
        from neurobrix.triton.flow.image_gen import ImageGenLeg
    timesteps = []

    def run(self, comp, **inputs):
        if comp == "the_connector":
            return inputs["hidden_states"] * 1.5                  # the positive condition is 3, the negative 0
        if comp == "the_vae":
            return inputs["sample"]
        t = numbers(inputs["timestep"])
        timesteps.append(t.tolist())
        rows = numbers(inputs["encoder_hidden_states"])[:, :1, :1]
        predicted = numbers(inputs["hidden_states"]) * 0.5 + rows.reshape(2, 1, 1, 1) + t.reshape(2, 1, 1, 1)
        return tensor(side, predicted.astype(np.float32))

    monkeypatch.setattr(ImageGenLeg, "_run", run)
    ctx.persistent_mode, ctx.primary_device = False, None
    leg = ImageGenLeg(SimpleNamespace(ctx=ctx, unload_component_weights=lambda comp: None))
    Stream(side).arm(7)
    leg.run(state)

    sigmas, latent = flow_sigmas(3), _vendor_draw((1, 4, 2, 4), 7, noise)
    for i in range(3):
        t = model_t(1000.0 * sigmas[i], conv)
        np.testing.assert_allclose(timesteps[i], [t, t], atol=1e-6)
        latent = latent + guided(0.5 * latent + t, 0.5 * latent + 3.0 + t,
                                 scale_at(conv, 5.0, i, 1000.0 * sigmas[i], 3), conv) * (sigmas[i + 1] - sigmas[i])
    assert len(timesteps) == 3
    np.testing.assert_allclose(numbers(leg.resolved["global.output_image"]), latent / 0.5 + 0.25, rtol=1e-4, atol=1e-4)


def _vendor_draw(shape, seed, dtype="float32", skipped=()):
    """The creator's next draw from its one CPU generator, after the shapes `skipped`."""
    import torch
    generator = torch.Generator().manual_seed(seed)
    for before in skipped:
        torch.randn(before, generator=generator, dtype=getattr(torch, dtype))
    return torch.randn(shape, generator=generator, dtype=getattr(torch, dtype)).double().numpy()


# ── the speech diffusion head ─────────────────────────────────────────────────────────────────────────────────────

@SIDES
@CONVENTIONS
@DTYPES
def test_the_speech_head_samples_as_its_container_declares(tmp_path, side, conv, noise, latents):
    """Two tokens in a row: each takes the stream's next draw, of its two rows. The scheduler is a flow one, whose
    second timestep (750 at shift 3 over 2 steps) has a value bfloat16 rounds."""
    member = tmp_path / "components" / "model.prediction_head" / "profile.json"
    member.parent.mkdir(parents=True)
    member.write_text(json.dumps({"config": {**conv, "timestep_dtype": "bfloat16"}}))
    member = tmp_path / "modules" / "scheduler" / "scheduler_config.json"
    member.parent.mkdir(parents=True)
    member.write_text(json.dumps(config("FlowMatchEulerDiscreteScheduler", shift=2.0, noise_dtype=noise,
                                        latents_dtype=latents)))
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.next_token_diffusion import NextTokenDiffusionEngine as Engine
    else:
        from neurobrix.triton.flow.next_token_diffusion import TritonNextTokenDiffusionEngine as Engine
    flow, seen = Engine.__new__(Engine), []
    flow.ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=tmp_path, manifest={}, topology=decoding("next_token_diffusion", "lm")))

    def head_forward(noisy, timesteps, condition):
        assert dtype_of(noisy) == "float32"
        t = numbers(timesteps)
        seen.append(t.tolist())
        return tensor(side, (numbers(noisy) * 0.5 + numbers(condition) + t.reshape(2, 1)).astype(np.float32))

    flow._head_forward = head_forward
    pos, neg = (tensor(side, np.full((1, 4), value, dtype=np.float32)) for value in (3.0, 1.0))
    where = ()
    if side == "pytorch":
        flow.ctx.compute_dtype = {"model.prediction_head": torch.float32}.__getitem__
        where = ("cpu",)
    Stream(side).arm(5)
    sigmas = flow_sigmas(2, shift=2.0)                       # 1, 2/3
    raw = [1000.0, 668.0]                                    # 666.67 in bfloat16 is 668
    for token in range(2):
        seen.clear()
        got = flow._sample_speech_tokens(pos, neg, 2.0, 2, 4, *where)
        x = _vendor_draw((2, 4), 5, noise, skipped=[(2, 4)] * token)[:1]
        for i, t in enumerate(model_t(r, conv) for r in raw):
            scale = scale_at(conv, 2.0, i, 1000.0 * sigmas[i], 2)
            np.testing.assert_allclose(seen[i], [t, t], atol=2e-3)
            t = seen[i][0]
            x = x + guided(0.5 * x + 1.0 + t, 0.5 * x + 3.0 + t, scale, conv) * (sigmas[i + 1] - sigmas[i])
        np.testing.assert_allclose(numbers(got), x, rtol=1e-5, atol=1e-5)
