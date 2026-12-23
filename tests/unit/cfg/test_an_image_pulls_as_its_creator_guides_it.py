"""A denoiser its creator guides by an image too runs three passes a step, [blank, negative, prompt], and combines them
as the creator does (hpcaitech/Open-Sora@7ad6a96a `opensora/utils/sampling.py:120-133,187-219`); the pull of the image is
the creator's at every step and latent frame.

What each test would do if the code were wrong: a pull that is not `torch.linspace`'s, an oscillation
that starts at another step, a pass fed the wrong text or the image it must not see, or two passes combined in another
order, all fail here."""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurobrix.core import cfg_steps
from neurobrix.core.config.container_contract import ContractRefusal

RAMP = "opensora_oscillation_10_ramp"
COND, TEXT = "global.cond", "text_encoder.last_hidden_state"
MASK = "global.encoder_attention_mask"
BRANCHES = ("pytorch", pytest.param("triton", marks=pytest.mark.skipif(
    not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs a card")))


def _creators_pull(guidance_img: float, i: int, steps: int, t: int):
    """The creator's lines, for the `steps + 1` timesteps of a run and `t` latent frames."""
    image_gs = guidance_img if (i < 10 or i % 2 == 0) else 1.0
    if image_gs > 1.0:
        step_upper_image_gs = torch.linspace(image_gs, 1.0, steps + 1)[i]
        return torch.linspace(1.0, step_upper_image_gs, t)
    return torch.full((t,), image_gs)


@pytest.mark.parametrize("steps", [1, 12, 50])
@pytest.mark.parametrize("frames", [2, 7, 16, 33])
@pytest.mark.parametrize("scale", [3.0, 7.3, 1.0, 0.5])
def test_the_pull_is_the_creators_at_every_step_and_frame(scale, frames, steps):
    for i in range(steps):
        ours = cfg_steps.image_guidance_factors(RAMP, scale, i, steps, frames)
        assert ours.dtype == np.float32 and ours.shape == (frames,)
        np.testing.assert_allclose(ours, _creators_pull(scale, i, steps, frames).numpy(), rtol=2.5e-7, atol=0)


def test_a_ramp_starts_at_one_and_one_frame_is_its_start():
    first = cfg_steps.image_guidance_factors(RAMP, 3.0, 0, 50, 5)
    assert first.tolist() == [1.0, 1.5, 2.0, 2.5, 3.0]
    assert cfg_steps.image_guidance_factors(RAMP, 3.0, 11, 50, 5).tolist() == [1.0] * 5
    assert cfg_steps.image_guidance_factors(RAMP, 3.0, 9, 50, 5)[-1] > 2.5
    assert cfg_steps.image_guidance_factors(RAMP, 3.0, 0, 50, 1).tolist() == [1.0]


def test_an_unknown_schedule_is_refused():
    with pytest.raises(ContractRefusal, match="image_guidance_schedule 'other' is not in .*opensora_oscillation_10_ramp.*'opensora_oscillation_10'"):
        cfg_steps.image_guidance_factors("other", 3.0, 0, 50, 5)


def _container(root, **config):
    folder = root / "components" / "transformer"
    folder.mkdir(parents=True)
    config = {"cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant", "guidance_mode": "cfg", **config}
    (folder / "profile.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    return str(root)


TOPOLOGY = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder"],
                     "loop": {"components": ["transformer"], "state_variable": "global.img"}},
            "connections": [{"from": TEXT, "to": "transformer.txt"}, {"from": COND, "to": "transformer.cond"},
                            {"from": "global.img", "to": "transformer.img"}]}


def test_the_schedule_is_the_containers_and_adds_a_pass_with_an_image(tmp_path):
    plain, pulled = _container(tmp_path / "a"), _container(tmp_path / "b", image_guidance_schedule=RAMP)
    assert cfg_steps.image_guidance_schedule_of(plain, "transformer") is None
    assert cfg_steps.image_guidance_schedule_of(pulled, "transformer") == RAMP
    assert [cfg_steps.guidance_passes_of(root, TOPOLOGY, 7.5, image) for root in (plain, pulled) for image in (False, True)] == \
        [2, 2, 2, 3]
    assert [cfg_steps.guidance_passes_of(root, TOPOLOGY, 1.0, image) for root in (plain, pulled) for image in (False, True)] == \
        [1, 1, 1, 3]                                              # the image pulls whatever the prompt's scale
    with pytest.raises(ContractRefusal, match="image_guidance_schedule"):
        cfg_steps.image_guidance_schedule_of(_container(tmp_path / "c", image_guidance_schedule="other"), "transformer")


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_plan_prices_the_pass_an_image_adds(tmp_path, branch):
    config = importlib.import_module(f"neurobrix.{branch}.prism.request_config")
    pulled, plain = _container(tmp_path / "a", image_guidance_schedule=RAMP), _container(tmp_path / "b")
    defaults = {"guidance_scale": 7.5}

    def batch(root, **asked):
        return config.request_batch(SimpleNamespace(batch_size=None, cfg=None, **asked), defaults, 1, TOPOLOGY, root)
    assert batch(pulled) == (2, 2)
    assert batch(pulled, input_image="a.png") == batch(pulled, last_image="b.png") == batch(pulled, video="c.mp4") == (3, 3)
    assert batch(plain, input_image="a.png") == (2, 2)
    assert config.served_plan_fields(defaults, TOPOLOGY, pulled) == {"batch_size": 2, "guidance_passes": 2}


@pytest.mark.parametrize("image", ["image_path", "last_image_path"])
def test_a_daemon_plans_again_for_a_request_with_an_image(tmp_path, monkeypatch, image):
    from neurobrix.cli.commands import run
    from neurobrix.serving import request_plan
    monkeypatch.setattr(run, "planned_size", lambda asked, defaults, cache_path: (192, 336))

    @dataclasses.dataclass
    class Planned:
        height: int = 192
        width: int = 336
        num_frames: int = 51
        batch_size: int = 2
        guidance_passes: int = 2
        told_frames: Optional[int] = None
    root = _container(tmp_path, image_guidance_schedule=RAMP)

    def plan(**params):
        return request_plan.input_config_of(params, Planned(), {"guidance_scale": 7.5, "num_frames": 51}, TOPOLOGY, root, False)
    assert plan() is None
    asked = plan(**{image: "a.png"})
    assert (asked.batch_size, asked.guidance_passes) == (3, 3)


class _Resolver:
    def __init__(self, values):
        self.resolved, self.loop_state = dict(values), {}

    def get(self, key, default=None):
        return self.resolved.get(key, default)

    def set(self, key, value):
        self.resolved[key] = value


def _host(t):
    return t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t.numpy())


def _guided(branch, root, split, pull, masks=()):
    """One guided step of the branch's engine over a denoiser that adds what it is fed; ({key: what each pass was fed},
    the labels, the step's result, the resolver, the values). `masks`: the text masks of the prompt and of the negative, for a denoiser that reads one."""
    if branch == "pytorch":
        from neurobrix.pytorch.core.cfg.engine import CFGEngine as Engine
        dtype, place = torch.float32, torch.from_numpy
    else:
        from nbxtensor import DType, Tensor
        from neurobrix.triton.cfg.engine import TritonCFGEngine as Engine
        dtype, place = DType.float32, (lambda a: Tensor.from_numpy(a, device=0))
    draw = np.random.default_rng(0)
    host = {name: draw.standard_normal((1, 6, 4), dtype=np.float32) for name in ("global.img", COND)}
    host.update({TEXT: np.full((1, 3, 4), 2, np.float32),
                 "text_encoder.negative_hidden_state": np.full((1, 3, 4), 5, np.float32)})
    host.update(zip(("global.attention_mask", "text_encoder.negative_attention_mask"), masks))
    topology = {**TOPOLOGY, "connections": TOPOLOGY["connections"] + (
        [{"from": MASK, "to": "transformer.encoder_attention_mask"}] if masks else [])}
    values = {name: place(value) for name, value in host.items()}
    resolver = _Resolver(values)
    ctx = SimpleNamespace(variable_resolver=resolver, pkg=SimpleNamespace(topology=topology, cache_path=root), loop_id="loop",
                          compute_dtype=lambda name: dtype,
                          plan=SimpleNamespace(cfg_split_components=["transformer"] if split else []))
    fed, labels = {name: [] for name in ("global.img", TEXT, COND, *([MASK] if masks else []))}, []

    def execute(comp, label, still=None):
        labels.append(label)
        for name in fed:
            fed[name].append(_host(resolver.get(name)))
        assert resolver.loop_state["loop"].shape[0] == resolver.get("global.img").shape[0]
        return {"out": resolver.get("global.img") * resolver.get(TEXT).narrow(1, 0, 1) + resolver.get(COND)}

    engine = Engine(ctx, execute, lambda comp, out: out["out"], guidance_scale=7.5)
    when = place(np.asarray([0.5], dtype=np.float32))
    out = engine.execute_component_with_cfg("transformer", values["global.img"], when, 7.5, pull)
    return {k: np.concatenate(v) for k, v in fed.items()}, labels, _host(out["output_0"]), resolver, (host, values)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_three_passes_are_fed_and_combined_as_the_creator_does(tmp_path, branch, split):
    pull = np.repeat(np.asarray([1.0, 2.0, 3.0], np.float32), 2)
    fed, labels, out, resolver, (host, values) = _guided(
        branch, _container(tmp_path, image_guidance_schedule=RAMP), split, pull)
    assert labels == (["cfg_uncond", "cfg_uncond", "cfg_cond"] if split else ["loop_cfg_batched"])
    assert [row[0, 0] for row in fed[TEXT]] == [5, 5, 2]
    assert not fed[COND][0].any() and all((row == host[COND][0]).all() for row in fed[COND][1:])
    assert all((row == host["global.img"][0]).all() for row in fed["global.img"])
    x, c = host["global.img"], host[COND]
    blank, uncond, cond = x * 5, x * 5 + c, x * 2 + c
    np.testing.assert_allclose(out, blank + pull.reshape(1, -1, 1) * (uncond - blank) + 7.5 * (cond - uncond),
                               rtol=1e-5, atol=1e-5)
    assert resolver.get(COND) is values[COND] and resolver.get(TEXT) is values[TEXT]


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_two_passes_without_the_prompt_read_the_mask_of_the_negative(tmp_path, branch, split):
    prompt, negative = np.asarray([[1, 1, 0]], np.int64), np.asarray([[1, 0, 0]], np.int64)
    fed, *_ = _guided(branch, _container(tmp_path, image_guidance_schedule=RAMP), split, np.ones(6, np.float32),
                      (prompt, negative))
    assert fed[MASK].tolist() == [[1, 0, 0], [1, 0, 0], [1, 1, 0]]


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_step_with_no_image_keeps_its_two_passes(tmp_path, branch):
    fed, labels, out, _, (host, _) = _guided(branch, _container(tmp_path, image_guidance_schedule=RAMP), False, None)
    assert [row[0, 0] for row in fed[TEXT]] == [5, 2]
    x, c = host["global.img"], host[COND]
    np.testing.assert_allclose(out, x * 5 + c + 7.5 * (x * 2 - x * 5), rtol=1e-5, atol=1e-5)
