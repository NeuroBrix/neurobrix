"""Every key its class takes is read from the container's scheduler_config.json, in both branches: a missing one, one of
another type or outside its closed set, and an option this engine does not compute, are each refused by name."""
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.scheduler import config as decl
from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
from tests.unit.scheduler.scheduler_configs import CONFIGS, config

BRANCHES = {"pytorch": SchedulerFactory.create, "triton": TritonSchedulerFactory.create}
ALL = [(name, key) for name in CONFIGS for key in CONFIGS[name]]
ON_REQUEST = [(name, asks, key) for (name, asks), keys in decl.ASKED.items() for key in keys]
DYNAMIC = {"base_shift": 0.5, "max_shift": 1.15, "base_image_seq_len": 256, "max_image_seq_len": 4096,
           "time_shift_type": "linear", "dynamic_shift_length": {"family": "total"}, "flow_shift": 3.0, "flow_sigma_start": "last_train_step"}


@pytest.fixture(params=sorted(BRANCHES))
def create(request):
    return lambda cfg: BRANCHES[request.param](cfg, "toy modules/scheduler/scheduler_config.json")


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_a_whole_declaration_is_taken(create, name):
    assert set(CONFIGS[name]) == set(decl.FACTS[name])
    assert create(config(name)).num_train_timesteps == 1000


@pytest.mark.parametrize("name,key", ALL, ids=lambda v: v)
def test_a_missing_key_is_refused_by_name(create, name, key):
    cfg = config(name)
    del cfg[key]
    with pytest.raises(ContractRefusal, match=f"toy modules/scheduler/scheduler_config.json has no '{key}'"):
        create(cfg)


@pytest.mark.parametrize("name,asks,key", ON_REQUEST, ids=lambda v: v)
def test_a_key_another_one_asks_for_is_refused_when_missing(create, name, asks, key):
    cfg = config(name, **{asks: True}, **{k: v for k, v in DYNAMIC.items() if k in decl.ASKED[name, asks]})
    del cfg[key]
    with pytest.raises(ContractRefusal, match=f"has no '{key}'"):
        create(cfg)


def test_a_class_name_is_required_and_known(create):
    cfg = config("DDIMScheduler")
    for name in (None, "DDPMScheduler", "ddim", "LCMScheduler"):
        with pytest.raises(ContractRefusal, match="_class_name"):
            create({**cfg, "_class_name": name})
    del cfg["_class_name"]
    with pytest.raises(ContractRefusal, match="has no '_class_name'"):
        create(cfg)


@pytest.mark.parametrize("name,changes,said", (
    ("DDIMScheduler", {"num_train_timesteps": "1000"}, "num_train_timesteps"),
    ("DDIMScheduler", {"num_train_timesteps": 0}, "positive"),
    ("DDIMScheduler", {"beta_start": None}, "beta_start"),
    ("DDIMScheduler", {"timestep_spacing": "even"}, "closed set"),
    ("DDIMScheduler", {"noise_dtype": "float64"}, "noise_dtype"),
    ("DDIMScheduler", {"latents_dtype": "int64"}, "latents_dtype"),
    ("DDIMScheduler", {"scheduler_state_dtype": "bfloat16"}, "computes only"),
    ("DDIMScheduler", {"thresholding": True}, "thresholding"),
    ("DDIMScheduler", {"trained_betas": [0.1, 0.2]}, "2 values for 1000"),
    ("EulerAncestralDiscreteScheduler", {"use_karras_sigmas": True}, "use_karras_sigmas"),
    ("EulerAncestralDiscreteScheduler", {"sigma_min": 0.1}, "sigma_min"),
    ("EulerAncestralDiscreteScheduler", {"sigma_max": 10.0}, "sigma_max"),
    ("DPMSolverMultistepScheduler", {"algorithm_type": "sde-dpmsolver++"}, "algorithm_type"),
    ("DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver"}, "final sigma"),
    ("DPMSolverMultistepScheduler", {"use_lu_lambdas": True}, "use_lu_lambdas"),
    ("DPMSolverMultistepScheduler", {"use_exponential_sigmas": True}, "use_exponential_sigmas"),
    ("DPMSolverMultistepScheduler", {"use_beta_sigmas": True}, "use_beta_sigmas"),
    ("DPMSolverMultistepScheduler", {"variance_type": "learned_range"}, "variance_type"),
    ("DPMSolverMultistepScheduler", {"use_dynamic_shifting": True, "time_shift_type": "linear"},
     "use_dynamic_shifting"),
    ("UniPCMultistepScheduler", {"solver_type": "bh1"}, "stays finite"),
    ("UniPCMultistepScheduler", {"predict_x0": False}, "stays finite"),
    ("UniPCMultistepScheduler", {"solver_p": 3}, "solver_p"),
    ("UniPCMultistepScheduler", {"use_dynamic_shifting": True, "time_shift_type": "linear"}, "use_dynamic_shifting"),
    ("FlowMatchEulerDiscreteScheduler", {"custom_sigmas": [1.0, 0.5]}, "custom_sigmas"),
    ("FlowMatchEulerDiscreteScheduler", {"sigma_schedule": {"family": "cosine"}}, "family"),
    ("FlowMatchEulerDiscreteScheduler", {"sigma_schedule": {}}, "sigma_schedule has no 'family'"),
    ("FlowMatchEulerDiscreteScheduler", {"sigma_schedule": {"family": "linear_quadratic", "linear_steps": None}},
     "threshold_noise"),
    ("FlowMatchEulerDiscreteScheduler", {"sigma_schedule": {"family": "linear_quadratic", "threshold_noise": 0.025}},
     "linear_steps"),
    ("FlowMatchEulerDiscreteScheduler", {"use_dynamic_shifting": True, **DYNAMIC,
                                         "dynamic_shift_length": {"family": "sqrt"}}, "family"),
    ("FlowMatchEulerDiscreteScheduler", {"use_dynamic_shifting": True, **DYNAMIC,
                                         "dynamic_shift_length": {"family": "per_frame_sqrt_frames"}}, "frames"),
    ("FlowMatchEulerDiscreteScheduler", {"use_dynamic_shifting": True, **DYNAMIC, "dynamic_shift_length": {
        "family": "per_frame_sqrt_frames", "frames": "component.vae.config.frames"}}, "runtime pointer"),
), ids=lambda v: v if isinstance(v, str) else "-".join(v))
def test_a_value_out_of_its_set_or_not_computed_is_refused(create, name, changes, said):
    with pytest.raises(ContractRefusal, match=said):
        create(config(name, **changes))


def test_what_a_shift_needs_from_the_flow_is_refused_when_absent(create):
    frames = {**DYNAMIC, "dynamic_shift_length": {"family": "per_frame_sqrt_frames", "frames": "runtime.latent_frames"}}
    cfg = config("FlowMatchEulerDiscreteScheduler", use_dynamic_shifting=True, **frames)
    with pytest.raises(ContractRefusal, match="no packed latent length"):
        create(cfg).set_timesteps(4)
    with pytest.raises(ContractRefusal, match="runtime.latent_frames"):
        create(cfg).set_timesteps(4, image_seq_len=3276)
    with pytest.raises(ContractRefusal, match="do not split"):
        create(cfg).set_timesteps(4, image_seq_len=3277, frames=13)
    quadratic = config("FlowMatchEulerDiscreteScheduler", sigma_schedule={
        "family": "linear_quadratic", "threshold_noise": 0.025, "linear_steps": None})
    with pytest.raises(ContractRefusal, match="linear_steps"):
        create(quadratic).set_timesteps(1)                               # the creator divides by zero here


def test_a_stepper_refuses_a_step_before_or_past_its_schedule(create):
    scheduler = create(config("DDIMScheduler"))
    with pytest.raises(RuntimeError, match="set_timesteps"):
        scheduler.timesteps
    scheduler.set_timesteps(4)
    with pytest.raises(ValueError, match="out of range"):
        scheduler.set_begin_index(5)
    scheduler.set_begin_index(4)
    assert scheduler.timesteps == []                                     # a run that starts from its image and keeps all of it
    scheduler.set_begin_index(3)
    assert len(scheduler.timesteps) == 1
    scheduler.solver.advance()
    with pytest.raises(RuntimeError, match="already taken"):
        scheduler.solver.plan()
    with pytest.raises(ValueError, match="at least one step"):
        scheduler.set_timesteps(0)
