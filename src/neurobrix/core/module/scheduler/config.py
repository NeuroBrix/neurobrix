"""What a container declares of its scheduler (`modules/scheduler/scheduler_config.json`, contract 2.4), read class by
class: every key its class takes is required, typed and closed; a missing one is refused by name, no value is supplied.

An option the class knows and this engine does not compute (`NOT_COMPUTED`) is refused when the container turns it on:
its creator's solver would step otherwise than ours, and a run never says so by itself."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

DDIM = "DDIMScheduler"
COGVIDEOX_DDIM = "CogVideoXDDIMScheduler"
COGVIDEOX_DPM = "CogVideoXDPMScheduler"
DPM_MULTISTEP = "DPMSolverMultistepScheduler"
UNIPC = "UniPCMultistepScheduler"
EULER_ANCESTRAL = "EulerAncestralDiscreteScheduler"
FLOW_EULER = "FlowMatchEulerDiscreteScheduler"
SA_SOLVER = "SASolverScheduler"
IDDPM = "IDDPMScheduler"

Spec = Dict[str, Any]          # read_fact's `kind`, `allowed`, `nullable`, plus `positive`


def _of(kind, allowed=None, nullable=False, positive=False) -> Spec:
    return {"kind": kind, "allowed": allowed, "nullable": nullable, "positive": positive}


#: every class: the length of the training schedule, what the denoiser predicts, the dtype of the solver's own tables,
#: the dtype the creator draws the starting noise in, and the one the latents hold from that draw to the last step
COMMON = {
    "num_train_timesteps": _of(int, positive=True),
    "scheduler_state_dtype": _of(str, ("float32", "float64", "bfloat16", "float16")),
    "noise_dtype": _of(str, ("float32", "bfloat16", "float16")),
    "latents_dtype": _of(str, ("float32", "bfloat16", "float16")),
}
#: the classes that walk a table of betas
BETAS = {
    "beta_start": _of(float, positive=True),
    "beta_end": _of(float, positive=True),
    "beta_schedule": _of(str, ("linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid")),
    "trained_betas": _of(list, nullable=True),
    "timestep_spacing": _of(str, ("linspace", "leading", "trailing")),
    "steps_offset": _of(int),
    "rescale_betas_zero_snr": _of(bool),
}
_THRESHOLD = {"thresholding": _of(bool), "dynamic_thresholding_ratio": _of(float, positive=True)}
_MULTISTEP = {
    **_THRESHOLD,
    "sample_max_value": _of(float, positive=True),
    "solver_order": _of(int, (1, 2, 3)),
    "lower_order_final": _of(bool),
    "final_sigmas_type": _of(str, ("zero", "sigma_min")),
    "use_karras_sigmas": _of(bool),
    "use_exponential_sigmas": _of(bool),
    "use_beta_sigmas": _of(bool),
    "use_flow_sigmas": _of(bool),
    "use_dynamic_shifting": _of(bool),
}
_THREE = ("epsilon", "v_prediction", "sample")
_COGVIDEOX = {**COMMON, **BETAS, "prediction_type": _of(str, _THREE), "set_alpha_to_one": _of(bool),
              "snr_shift_scale": _of(float, positive=True)}
_SHIFT_FORMULA = {"time_shift_type": _of(str, ("exponential", "linear"))}

#: the keys each class takes
FACTS: Dict[str, Dict[str, Spec]] = {
    DDIM: {
        **COMMON, **BETAS, **_THRESHOLD,
        "prediction_type": _of(str, _THREE),
        "set_alpha_to_one": _of(bool),
        "clip_sample": _of(bool),
        "clip_sample_range": _of(float, positive=True),
        "sample_max_value": _of(float, positive=True),
        "eta": _of(float),
    },
    COGVIDEOX_DDIM: _COGVIDEOX,
    COGVIDEOX_DPM: _COGVIDEOX,
    DPM_MULTISTEP: {
        **COMMON, **BETAS, **_MULTISTEP,
        "prediction_type": _of(str, _THREE + ("flow_prediction",)),
        "solver_type": _of(str, ("midpoint", "heun")),
        "algorithm_type": _of(str, ("dpmsolver++", "sde-dpmsolver++", "dpmsolver", "sde-dpmsolver")),
        "euler_at_final": _of(bool),
        "use_lu_lambdas": _of(bool),
        "lambda_min_clipped": _of(float),
        "variance_type": _of(str, ("fixed_small", "fixed_large", "learned", "learned_range"), nullable=True),
    },
    UNIPC: {
        **COMMON, **BETAS, **_MULTISTEP,
        "prediction_type": _of(str, _THREE + ("flow_prediction",)),
        "solver_type": _of(str, ("bh1", "bh2")),
        "predict_x0": _of(bool),
        "disable_corrector": _of(list),
        "solver_p": _of(int, nullable=True),
        "sigma_min": _of(float, nullable=True, positive=True),
    },
    EULER_ANCESTRAL: {
        **COMMON, **BETAS,
        "prediction_type": _of(str, ("epsilon", "v_prediction")),
        "use_karras_sigmas": _of(bool),
        "sigma_min": _of(float, nullable=True, positive=True),
        "sigma_max": _of(float, nullable=True, positive=True),
    },
    FLOW_EULER: {
        **COMMON,
        "prediction_type": _of(str, ("flow_prediction",)),
        "shift": _of(float, positive=True),
        "use_dynamic_shifting": _of(bool),
        "invert_sigmas": _of(bool),
        "sigma_schedule": _of(dict),
        "custom_sigmas": _of(list, nullable=True),
    },
    SA_SOLVER: {
        **COMMON, **_THRESHOLD,
        "beta_start": _of(float, positive=True),
        "beta_end": _of(float, positive=True),
        "beta_schedule": _of(str, ("linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid")),
        "timestep_spacing": _of(str, ("linspace", "leading", "trailing")),
        "steps_offset": _of(int),
        "sample_max_value": _of(float, positive=True),
        "prediction_type": _of(str, _THREE + ("flow_prediction",)),
        "predictor_order": _of(int, (1, 2, 3)),
        "corrector_order": _of(int, (1, 2, 3, 4)),
        "predictor_corrector_mode": _of(str, ("PEC",)),
        "tau": _of(dict),
        "algorithm_type": _of(str, ("data_prediction", "noise_prediction")),
        "lower_order_final": _of(bool),
        "use_karras_sigmas": _of(bool),
        "lambda_min_clipped": _of(float),
        "variance_type": _of(str, ("fixed_small", "fixed_large", "learned", "learned_range"), nullable=True),
    },
    IDDPM: {
        **COMMON,
        "beta_start": _of(float, positive=True),
        "beta_end": _of(float, positive=True),
        "beta_schedule": _of(str, ("linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid")),
        "prediction_type": _of(str, _THREE),
        "clip_sample": _of(bool),
        "variance_type": _of(str, ("fixed_small", "fixed_large", "learned_range")),
        "guided_channels": _of(int, nullable=True),
        "noise_batch": _of(str, ("single", "pair"), nullable=True),
        "text_mask": _of(bool, nullable=True),
    },
}
#: the keys a class takes only when another one is true: (class, key that asks) -> keys asked
ASKED = {
    (DPM_MULTISTEP, "use_flow_sigmas"): {"flow_shift": _of(float, positive=True),
                                          "flow_sigma_start": _of(str, ("last_train_step", "one"))},
    (UNIPC, "use_flow_sigmas"): {"flow_shift": _of(float, positive=True),
                                  "flow_sigma_start": _of(str, ("last_train_step", "one"))},
    (DPM_MULTISTEP, "use_dynamic_shifting"): _SHIFT_FORMULA,
    (UNIPC, "use_dynamic_shifting"): _SHIFT_FORMULA,
    (FLOW_EULER, "use_dynamic_shifting"): {
        **_SHIFT_FORMULA,
        "base_shift": _of(float, positive=True),
        "max_shift": _of(float, positive=True),
        "base_image_seq_len": _of(int, positive=True),
        "max_image_seq_len": _of(int, positive=True),
        "dynamic_shift_length": _of(dict),
    },
}
#: the options no solver here computes: key -> the values that leave them off
NOT_COMPUTED: Dict[str, Tuple[Any, ...]] = {
    "scheduler_state_dtype": ("float32", "float64"),
    "thresholding": (False,),
    "use_karras_sigmas": (False,),
    "use_exponential_sigmas": (False,),
    "use_beta_sigmas": (False,),
    "use_lu_lambdas": (False,),
    "solver_p": (None,),
    "sigma_min": (None,),
    "sigma_max": (None,),
    "custom_sigmas": (None,),
    "algorithm_type": ("dpmsolver++", "dpmsolver"),
    "variance_type": (None, "fixed_small", "fixed_large"),
}
#: the same, for one class: the dynamic shift of a multistep solver
NOT_COMPUTED_BY = {
    DPM_MULTISTEP: {"use_dynamic_shifting": (False,)},
    UNIPC: {"use_dynamic_shifting": (False,)},
    SA_SOLVER: {"algorithm_type": ("data_prediction", "noise_prediction")},
    IDDPM: {"variance_type": ("fixed_small", "fixed_large", "learned_range")},
}


def refuse(where: str, reason: str) -> ContractRefusal:
    return ContractRefusal(f"ZERO FALLBACK (red line 23): {where} {reason}")


def _read(config: Mapping[str, Any], keys: Mapping[str, Spec], where: str) -> Dict[str, Any]:
    facts = {}
    for key, spec in keys.items():
        value = read_fact(config, key, where=where, kind=spec["kind"], allowed=spec["allowed"],
                          nullable=spec["nullable"])
        if spec["positive"] and value is not None and not value > 0:
            raise refuse(where, f"'{key}' = {value!r}; the contract requires a positive value.")
        facts[key] = float(value) if spec["kind"] is float and value is not None else value
    return facts


def scheduler_facts(config: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """The facts of the scheduler `config` declares, its class under `_class_name`, each refused by name when absent,
    mistyped or out of its set; `where` names the container and the member in the refusal."""
    name = read_fact(config, "_class_name", where=where, kind=str, allowed=tuple(FACTS))
    facts = _read(config, FACTS[name], where)
    for (owner, asks), keys in ASKED.items():
        if owner == name and facts[asks]:
            facts.update(_read(config, keys, where))
    for key, off in {**NOT_COMPUTED, **NOT_COMPUTED_BY.get(name, {})}.items():
        if key in facts and facts[key] not in off:
            raise refuse(where, f"'{key}' = {facts[key]!r}: this engine's {name} computes only "
                                f"{' or '.join(map(repr, off))}.")
    if facts.get("algorithm_type") == "dpmsolver":
        if facts["final_sigmas_type"] == "zero" or facts["prediction_type"] == "flow_prediction":
            raise refuse(where, "'algorithm_type' = 'dpmsolver' integrates the noise: it takes neither a final sigma "
                                "of zero nor a flow prediction.")
    if name == UNIPC and facts["final_sigmas_type"] == "zero" and not (
            facts["predict_x0"] and facts["solver_type"] == "bh2"):
        raise refuse(where, "'final_sigmas_type' = 'zero' with "
                            f"'solver_type' = {facts['solver_type']!r} and 'predict_x0' = {facts['predict_x0']}: only "
                            "bh2 on the clean sample stays finite at a final sigma of zero.")
    betas = facts.get("trained_betas")
    if betas is not None and len(betas) != facts["num_train_timesteps"]:
        raise refuse(where, f"'trained_betas' holds {len(betas)} values for {facts['num_train_timesteps']} training "
                            f"steps.")
    return {"_class_name": name, **facts}
