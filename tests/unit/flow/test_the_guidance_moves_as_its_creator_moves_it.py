"""The guidance scale of each step is what the denoiser's creator gives that step (contract 2.2
`config.guidance_schedule`), read by name in its closed set, in the diffusion loop of both branches. The image leg and
the speech head run the same schedules in `test_every_denoising_loop_applies_what_its_denoiser_declares`."""
import json
import math

import numpy as np
import pytest

from neurobrix.core.cfg_steps import GUIDANCE_SCHEDULES, guidance_schedule_of, step_guidance_scale
from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.flow.denoising_loop import BRANCHES, PLAIN, Loop, put_under_the_triton_flows, tensor
from tests.unit.run_draws import unarmed  # noqa: F401


def _cogvideox(scale, i, t, steps):
    """huggingface/diffusers `pipeline_cogvideox_image2video.py`, `use_dynamic_cfg`: `t` is the timestep's value."""
    return 1 + scale * ((1 - math.cos(math.pi * ((steps - t) / steps) ** 5.0)) / 2)


def _open_sora(scale, i, t, steps, force_num=10):
    """hpcaitech/Open-Sora 7ad6a96a `opensora/utils/sampling.py:120-133`, `get_oscillation_gs`."""
    if i < force_num or (i >= force_num and i % 2 == 0):
        return scale
    return 1.0


CREATORS = {"constant": lambda scale, i, t, steps: scale, "cogvideox_cosine_pow5": _cogvideox,
            "opensora_oscillation_10": _open_sora}


def test_the_schedules_are_the_contract_s_closed_set():
    assert set(GUIDANCE_SCHEDULES) == set(CREATORS)


@pytest.mark.parametrize("schedule", GUIDANCE_SCHEDULES)
def test_each_schedule_is_its_creator_s_arithmetic(schedule):
    steps = 50
    for i, t in enumerate(np.linspace(999, 19, steps).round()):
        assert step_guidance_scale(schedule, 6.0, i, float(t), steps) == CREATORS[schedule](6.0, i, float(t), steps)


def test_an_unknown_schedule_is_refused_at_the_step():
    with pytest.raises(ContractRefusal, match="cosine"):
        step_guidance_scale("cosine", 6.0, 0, 999.0, 50)


@pytest.mark.parametrize("config", [{}, {"guidance_schedule": "cosine"}, {"guidance_schedule": None}])
def test_an_absent_or_unknown_schedule_is_refused_by_name(tmp_path, config):
    member = tmp_path / "components" / "transformer" / "profile.json"
    member.parent.mkdir(parents=True)
    member.write_text(json.dumps({"config": config}))
    with pytest.raises(ContractRefusal, match="guidance_schedule"):
        guidance_schedule_of(tmp_path, "transformer")


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("schedule", GUIDANCE_SCHEDULES)
def test_the_loop_guides_each_step_at_its_creator_s_scale(monkeypatch, unarmed, tmp_path, branch, schedule):  # noqa: F811
    put_under_the_triton_flows(monkeypatch)
    start, steps, guided = np.ones((1, 4, 2, 2), dtype=np.float32), 14, []
    loop = Loop(branch, tmp_path, lambda name, x, t: {"output_0": x * 0.5}, start=tensor(branch, start), steps=steps,
                profile={**PLAIN, "guidance_mode": "cfg", "guidance_schedule": schedule, "out_channels": 4, "latent_packing": None})
    step = loop.handler._run_loop_step_component

    def seen(comp, key, state, t, do_cfg, scale, *rest):
        guided.append(scale)
        return step(comp, key, state, t, do_cfg, scale, *rest)

    monkeypatch.setattr(loop.handler, "_run_loop_step_component", seen)
    loop.handler._execute_main_loop("scheduler", ["transformer"], do_cfg=False, guidance_scale=7.5)
    raw = [float(t) for t in loop.driver.timesteps]
    assert guided == [CREATORS[schedule](7.5, i, t, steps) for i, t in enumerate(raw)] and len(guided) == steps


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_loop_joins_its_image_once_before_its_first_step(monkeypatch, unarmed, tmp_path, branch):  # noqa: F811
    put_under_the_triton_flows(monkeypatch)
    did = []
    loop = Loop(branch, tmp_path, lambda name, x, t: did.append("step") or {"output_0": x * 0.5}, steps=2,
                start=tensor(branch, np.ones((1, 4, 2, 2), dtype=np.float32)),
                profile={**PLAIN, "guidance_mode": "cfg", "guidance_schedule": GUIDANCE_SCHEDULES[0], "out_channels": 4})
    monkeypatch.setattr(loop.handler, "_join_image_condition", lambda components, build: did.append((components, build.__name__)))
    loop.run()
    assert did == [(["transformer"], "build_condition"), "step", "step"]
