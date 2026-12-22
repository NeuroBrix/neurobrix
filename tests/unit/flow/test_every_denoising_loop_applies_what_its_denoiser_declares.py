"""The loops that step a denoiser, run in both branches without a card: the unified image leg, the speech diffusion
head and the diffusion loop feed the declared timestep, sign the declared prediction and combine the two passes by the
declared formula; the image leg reads each of its values where the contract places it, the request first.

The Triton files reach their tensors through operators and a few methods, so a numpy array carrying those methods
(`Host`) stands for the library's tensor. Every expected value is computed here in plain numpy from the convention, never
through the brick under test, and one expectation serves both branches."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import image_gen as IG

NEGATED = {"timestep_scale": 1.0, "timestep_convention": "one_minus_t_over_1000", "output_sign": -1,
           "cfg_formula": "pos_plus_scale_diff"}
PLAIN = {"timestep_scale": 0.001, "timestep_convention": "identity", "output_sign": 1,
         "cfg_formula": "uncond_plus_scale_diff"}
CONVENTIONS = pytest.mark.parametrize("conv", [NEGATED, PLAIN], ids=["negated", "plain"])
SIDES = pytest.mark.parametrize("side", ["pytorch", "triton"])


class Host(np.ndarray):
    """A numpy array with the tensor methods the Triton loops call."""

    @classmethod
    def from_numpy(cls, arr, device=None, dtype=None):
        return np.array(arr).view(cls)

    device = SimpleNamespace(index=0, type="cpu")
    nbx_dtype = "a host array"

    def to(self, *_a, **_k):
        return self

    def dim(self):
        return self.ndim

    def contiguous(self):
        return self.copy()

    def numpy(self):
        return np.asarray(self)

    def narrow(self, dim, start, length):
        return self[(slice(None),) * dim + (slice(start, start + length),)]

    def unsqueeze(self, dim):
        return np.expand_dims(self, dim).view(Host)

    def squeeze(self, dim):
        return np.squeeze(np.asarray(self), axis=dim).view(Host)


def _cat(parts, dim=0):
    return np.concatenate([np.asarray(p) for p in parts], axis=dim).view(Host)


def _np(x):
    return np.asarray(x.detach().numpy() if hasattr(x, "detach") else x, dtype=np.float64)


def _model_t(raw, conv):
    return (1000.0 - raw) / 1000.0 if conv is NEGATED else raw / 1000.0


def _guided(neg, pos, scale, conv):
    return -(pos + scale * (pos - neg)) if conv is NEGATED else neg + scale * (pos - neg)


# ── the unified image leg ─────────────────────────────────────────────────────────────────────────────────────────

VAE = {"vae_scale_factor": 8, "latent_channels": 4, "scaling_factor": 0.5, "shift_factor": 0.25}
DEFAULTS = {"num_inference_steps": 3, "guidance_scale": 5.0, "height": 16, "width": 32, "seed": 7}
SCHEDULER = {"_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 3.0}


def _leg_ctx(root, conv=NEGATED, vae=VAE, defaults=DEFAULTS, scheduler=SCHEDULER,
             components=("connector", "denoiser", "vae"), resolved=None):
    for name, config in (("the_denoiser", conv), ("the_vae", vae)):
        (root / "components" / name).mkdir(parents=True)
        (root / "components" / name / "profile.json").write_text(json.dumps({"config": config}))
    (root / "modules" / "scheduler").mkdir(parents=True)
    (root / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps(scheduler))
    topology = {"flow": {"image_gen": {"components": {role: f"the_{role}" for role in components}}}}
    pkg = SimpleNamespace(cache_path=root, topology=topology, defaults=dict(defaults), manifest={"model_name": "M"})
    return SimpleNamespace(pkg=pkg, variable_resolver=SimpleNamespace(resolved=dict(resolved or {})))


def _facts(ctx):
    return IG.image_gen_facts(ctx, ctx.variable_resolver.resolved)


def test_the_image_leg_reads_each_value_at_its_contract_place(tmp_path):
    assert _facts(_leg_ctx(tmp_path)) == {
        "connector": "the_connector", "denoiser": "the_denoiser", "vae": "the_vae", "steps": 3, "guidance_scale": 5.0,
        "height": 16, "width": 32, "seed": 7, "scheduler_config": SCHEDULER, "convention": NEGATED, **VAE}


def test_the_request_wins_over_the_container_s_defaults(tmp_path):
    asked = {"steps": 9, "guidance_scale": 0.0, "height": 64, "width": 48, "seed": 0}
    facts = _facts(_leg_ctx(tmp_path, resolved={f"global.{k}": v for k, v in asked.items()}))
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


@pytest.mark.parametrize("key", ["vae_scale_factor", "latent_channels", "scaling_factor"])
def test_a_null_vae_value_is_refused_where_the_contract_types_a_number(tmp_path, key):
    with pytest.raises(ContractRefusal, match=key):
        _facts(_leg_ctx(tmp_path, vae={**VAE, key: None}))


def test_a_null_shift_is_the_creator_s_no_shift(tmp_path):
    assert _facts(_leg_ctx(tmp_path, vae={**VAE, "shift_factor": None}))["shift_factor"] is None


@pytest.mark.parametrize("key", sorted(NEGATED))
def test_a_step_convention_the_denoiser_does_not_declare_is_refused_by_name(tmp_path, key):
    with pytest.raises(ContractRefusal, match=key):
        _facts(_leg_ctx(tmp_path, conv={k: v for k, v in NEGATED.items() if k != key}))


@pytest.mark.parametrize("role", ["connector", "denoiser", "vae"])
def test_a_component_role_the_topology_does_not_name_is_refused(tmp_path, role):
    with pytest.raises(RuntimeError, match=role):
        _facts(_leg_ctx(tmp_path, components=[r for r in ("connector", "denoiser", "vae") if r != role]))


def test_a_container_without_the_leg_or_without_its_scheduler_class_is_refused(tmp_path):
    ctx = _leg_ctx(tmp_path, scheduler={"shift": 3.0})
    with pytest.raises(ContractRefusal, match="_class_name"):
        _facts(ctx)
    ctx.pkg.topology = {"flow": {}}
    with pytest.raises(RuntimeError, match="image_gen"):
        _facts(ctx)


def test_the_two_passes_combine_by_the_declared_formula_and_sign():
    neg, pos = np.array([1.0, 4.0]), np.array([3.0, -2.0])
    got = IG.guided_prediction(neg, pos, {"convention": NEGATED, "guidance_scale": 5.0})
    np.testing.assert_allclose(got, [-13.0, 32.0])               # -(pos + 5 (pos - neg))
    got = IG.guided_prediction(neg, pos, {"convention": PLAIN, "guidance_scale": 5.0})
    np.testing.assert_allclose(got, [11.0, -26.0])               # neg + 5 (pos - neg)


@SIDES
@CONVENTIONS
def test_the_image_leg_denoises_as_its_denoiser_declares(monkeypatch, tmp_path, side, conv):
    ctx = _leg_ctx(tmp_path, conv=conv)
    hidden = np.full((1, 4, 6), 2.0, dtype=np.float32)
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.image_gen import ImageGenLeg
        from neurobrix.pytorch.seeded_draw import seeded_gaussian
        state = {"gen_hidden": torch.from_numpy(hidden), "device": "cpu"}
        ctx.compute_dtype = {"the_denoiser": torch.float32}.__getitem__
    else:
        import neurobrix.triton.flow.image_gen as leg_module
        import neurobrix.triton.scheduler.flow_euler as FE
        from nbxtensor.random import seeded_gaussian
        ImageGenLeg = leg_module.ImageGenLeg
        monkeypatch.setattr(leg_module, "Tensor", Host)
        monkeypatch.setattr(leg_module, "nbxtensor", SimpleNamespace(cat=_cat))
        monkeypatch.setattr(FE, "Tensor", Host)
        state = {"gen_hidden": Host.from_numpy(hidden)}
    timesteps = []

    def run(self, comp, **inputs):
        if comp == "the_connector":
            return inputs["hidden_states"] * 1.5                  # the positive condition is 3, the negative 0
        if comp == "the_vae":
            return inputs["sample"]
        timesteps.append(_np(inputs["timestep"]).tolist())
        rows = inputs["encoder_hidden_states"][:, :1, :1]
        return inputs["hidden_states"] * 0.5 + rows.reshape(2, 1, 1, 1) + inputs["timestep"].reshape(2, 1, 1, 1)

    monkeypatch.setattr(ImageGenLeg, "_run", run)
    leg = ImageGenLeg(SimpleNamespace(ctx=ctx))
    leg.run(state)

    base = np.linspace(1.0, 0.0, 4)[:-1]
    sigmas = np.append(3.0 * base / (1.0 + 2.0 * base), 0.0)
    latent = np.asarray(seeded_gaussian(7, (1, 4, 2, 4)), dtype=np.float64)
    for i in range(3):
        t = _model_t(1000.0 * sigmas[i], conv)
        np.testing.assert_allclose(timesteps[i], [t, t], atol=1e-6)
        latent = latent + _guided(0.5 * latent + t, 0.5 * latent + 3.0 + t, 5.0, conv) * (sigmas[i + 1] - sigmas[i])
    assert len(timesteps) == 3
    np.testing.assert_allclose(_np(leg.resolved["global.output_image"]), latent / 0.5 + 0.25, rtol=1e-4, atol=1e-4)


# ── the speech diffusion head ─────────────────────────────────────────────────────────────────────────────────────

@SIDES
@CONVENTIONS
def test_the_speech_head_samples_as_it_declares(monkeypatch, tmp_path, side, conv):
    head = tmp_path / "components" / "model.prediction_head"
    head.mkdir(parents=True)
    (head / "profile.json").write_text(json.dumps({"config": {**conv, "timestep_dtype": "bfloat16"}}))
    (tmp_path / "modules" / "scheduler").mkdir(parents=True)
    (tmp_path / "modules" / "scheduler" / "scheduler_config.json").write_text(json.dumps({"_class_name": "S"}))
    raw, seen = [999.0, 400.0], []

    class Scheduler:
        _ts_np = np.array(raw)

        def set_timesteps(self, steps, device=None):
            assert steps == len(raw)

        def step(self, prediction, t, sample):
            return {"prev_sample": sample - prediction * 0.1}

    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.next_token_diffusion import NextTokenDiffusionEngine as Engine
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory as Factory
        up = torch.from_numpy
        Scheduler.timesteps = torch.tensor(raw)
    else:
        import neurobrix.triton.flow.next_token_diffusion as NTD
        Engine, Factory, up = NTD.TritonNextTokenDiffusionEngine, NTD.TritonSchedulerFactory, Host.from_numpy
        monkeypatch.setattr(NTD, "Tensor", Host)
        monkeypatch.setattr(NTD, "nbxtensor", SimpleNamespace(cat=_cat))
        Scheduler.timesteps = raw
    monkeypatch.setattr(Factory, "create", staticmethod(lambda config: Scheduler()))
    flow = Engine.__new__(Engine)
    flow.ctx = SimpleNamespace(pkg=SimpleNamespace(cache_path=tmp_path, manifest={}))

    def head_forward(noisy, timesteps, condition):
        seen.append(_np(timesteps).tolist())
        return noisy * 0.5 + condition + timesteps.reshape(2, 1)

    flow._head_forward = head_forward
    pos, neg = up(np.full((1, 4), 3.0, dtype=np.float32)), up(np.full((1, 4), 1.0, dtype=np.float32))
    if side == "pytorch":
        flow.ctx.compute_dtype = {"model.prediction_head": torch.float32}.__getitem__
        got = flow._sample_speech_tokens(pos, neg, 2.0, 2, 4, "cpu", gen=np.random.RandomState(5))
    else:
        flow._rng = np.random.RandomState(5)
        got = flow._sample_speech_tokens(pos, neg, 2.0, 2, 4, {})

    x = np.random.RandomState(5).standard_normal((2, 4)).astype(np.float32)[:1].astype(np.float64)
    for i, t in enumerate(_model_t(r, conv) for r in (1000.0, 400.0)):      # 999 in bfloat16 is 1000
        np.testing.assert_allclose(seen[i], [t, t], atol=1e-6)
        x = x - 0.1 * _guided(0.5 * x + 1.0 + t, 0.5 * x + 3.0 + t, 2.0, conv)
    np.testing.assert_allclose(_np(got), x, rtol=1e-5, atol=1e-5)


# ── the Triton diffusion loop (its PyTorch twin: test_list_batched_nextdit_flow) ──────────────────────────────────

@CONVENTIONS
def test_the_triton_diffusion_loop_steps_as_its_denoiser_declares(monkeypatch, tmp_path, conv):
    import nbxtensor
    from neurobrix import branch_door
    import neurobrix.triton.flow.iterative_process as IP
    import neurobrix.triton.scheduler.flow_euler as FE
    from neurobrix.core.flow.base import FlowContext
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    monkeypatch.setattr(nbxtensor, "Tensor", Host)                # what the list-batched twin asks for at its calls
    for module in (IP, FE, IP._torch_interop):
        monkeypatch.setattr(module, "Tensor", Host)
    (tmp_path / "components" / "transformer").mkdir(parents=True)
    (tmp_path / "components" / "transformer" / "profile.json").write_text(json.dumps({"config": conv}))
    names = ["x.0", "x.1", "cap_feats.0", "cap_feats.1", "t"]
    shapes = [[4, 1, 2, 2]] * 2 + [[3, 8]] * 2 + [[2]]
    dag = {"tensors": {**{f"input::{n}": {"input_name": n, "shape": s} for n, s in zip(names, shapes)},
                       "o0": {"output_name": "output_0", "shape": shapes[0]},
                       "o1": {"output_name": "output_1", "shape": shapes[0]}},
           "input_tensor_ids": [f"input::{n}" for n in names], "output_tensor_ids": ["o0", "o1"]}
    topology = {
        "components": {"text_encoder": {"type": "neural", "interface": {"outputs": ["last_hidden_state"]}},
                       "transformer": {"type": "neural", "interface": {"inputs": ["t"], "outputs": ["output_0"]},
                                       "shapes": {"t": [2]}}},
        "connections": [{"from": "global.t", "to": "transformer.t"}],
        "flow": {"type": "iterative_process", "pre_loop": ["text_encoder"], "post_loop": [],
                 "loop": {"driver": "scheduler", "components": ["transformer"], "state_variable": "global.x",
                          "state_input": "x", "index_variable": "global.t"}},
        "extracted_values": {}}
    start = np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2) / 8.0
    caption = np.arange(48, dtype=np.float32).reshape(1, 6, 8)

    class Resolver:
        def __init__(self):
            self.mode, self.loop_state = "triton", {}
            self.resolved = {
                "global.latents": Host.from_numpy(start), "global.x": Host.from_numpy(start),
                "global.num_inference_steps": 4, "text_encoder.last_hidden_state": Host.from_numpy(caption),
                "global.attention_mask": Host.from_numpy(np.array([[1, 1, 1, 0, 0, 0]]))}

        def get(self, key, default=None):
            return self.resolved.get(key, default)

        def set(self, key, value):
            self.resolved[key] = value

    vr = Resolver()
    driver = FE.TritonFlowEulerScheduler({"num_train_timesteps": 1000, "shift": 3.0})
    ctx = FlowContext(
        pkg=SimpleNamespace(topology=topology, manifest={"family": "image", "model_name": "M"}, defaults={},
                            cache_path=tmp_path, variables={}),
        plan=SimpleNamespace(components={}), strategy=None, modules={"scheduler": driver},
        executors={"transformer": SimpleNamespace(_dag=dag)}, variable_resolver=vr, connections_index={},
        loop_id="primary_loop", primary_device="cpu", nbx_path_str="")
    seen = []

    def execute(comp, phase, timestep=None):
        x, t = vr.resolved["transformer.x.0"], vr.resolved["transformer.t"]
        seen.append((_np(t).tolist(), tuple(vr.resolved["transformer.cap_feats.0"].shape)))
        return {"output_0": x * 2.0, "output_1": x * 2.0}

    handler = IP.TritonIterativeProcessHandler(
        ctx, execute, lambda comp, out: out["output_0"] if isinstance(out, dict) else out,
        unload_weights_fn=lambda *a, **k: None)
    monkeypatch.setattr(handler, "_get_encoder_dtype", lambda: "float32")
    monkeypatch.setattr(handler, "_open_checkpoint", lambda steps: None)
    handler._execute_main_loop("scheduler", ["transformer"], do_cfg=False, guidance_scale=0.0)

    base = np.linspace(1.0, 0.0, 5)[:-1]
    sigmas = np.append(3.0 * base / (1.0 + 2.0 * base), 0.0)
    latent = start.astype(np.float64)
    assert len(seen) == 4
    for i in range(4):
        t = _model_t(1000.0 * sigmas[i], conv)
        np.testing.assert_allclose(seen[i][0], [t, t], atol=1e-6)
        assert seen[i][1] == (3, 8)
        latent = latent + conv["output_sign"] * 2.0 * latent * (sigmas[i + 1] - sigmas[i])
    np.testing.assert_allclose(_np(vr.get("global.x")), latent, rtol=1e-5)
