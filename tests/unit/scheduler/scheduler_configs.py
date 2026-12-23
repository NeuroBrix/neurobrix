"""Whole scheduler configurations as a container carries them, one per class (contract 2.4)."""

COMMON = {"num_train_timesteps": 1000, "scheduler_state_dtype": "float32", "noise_dtype": "float32",
          "latents_dtype": "float32"}
BETAS = {"beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear", "trained_betas": None,
         "timestep_spacing": "linspace", "steps_offset": 0, "rescale_betas_zero_snr": False}
MULTISTEP = {"thresholding": False, "dynamic_thresholding_ratio": 0.995, "sample_max_value": 1.0, "solver_order": 2,
             "lower_order_final": True, "final_sigmas_type": "zero", "use_karras_sigmas": False,
             "use_exponential_sigmas": False, "use_beta_sigmas": False, "use_flow_sigmas": False,
             "use_dynamic_shifting": False}
COGVIDEOX = {**COMMON, **BETAS, "set_alpha_to_one": True, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear",
             "timestep_spacing": "trailing", "rescale_betas_zero_snr": True, "prediction_type": "v_prediction",
             "snr_shift_scale": 3.0}

CONFIGS = {
    "DDIMScheduler": {
        **COMMON, **BETAS, "clip_sample": False, "clip_sample_range": 1.0, "set_alpha_to_one": True,
        "sample_max_value": 1.0, "eta": 0.0, "thresholding": False, "dynamic_thresholding_ratio": 0.995,
        "prediction_type": "epsilon"},
    "CogVideoXDDIMScheduler": COGVIDEOX,
    "CogVideoXDPMScheduler": {**COGVIDEOX, "snr_shift_scale": 1.0},
    "DPMSolverMultistepScheduler": {
        **COMMON, **BETAS, **MULTISTEP, "prediction_type": "epsilon", "solver_type": "midpoint",
        "algorithm_type": "dpmsolver++", "euler_at_final": False, "use_lu_lambdas": False,
        "lambda_min_clipped": float("-inf"), "variance_type": None},
    "UniPCMultistepScheduler": {
        **COMMON, **BETAS, **MULTISTEP, "prediction_type": "epsilon", "solver_type": "bh2", "predict_x0": True,
        "disable_corrector": [], "solver_p": None, "sigma_min": None},
    "EulerAncestralDiscreteScheduler": {
        **COMMON, **BETAS, "prediction_type": "epsilon", "use_karras_sigmas": False, "sigma_min": None,
        "sigma_max": None},
    "FlowMatchEulerDiscreteScheduler": {
        **COMMON, "prediction_type": "flow_prediction", "shift": 3.0, "use_dynamic_shifting": False,
        "invert_sigmas": False, "sigma_schedule": {"family": "linspace"}, "custom_sigmas": None},
    "SASolverScheduler": {
        **COMMON, "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
        "timestep_spacing": "linspace", "steps_offset": 0, "thresholding": False,
        "dynamic_thresholding_ratio": 0.995, "sample_max_value": 1.0, "prediction_type": "epsilon",
        "predictor_order": 2, "corrector_order": 2, "predictor_corrector_mode": "PEC",
        "tau": {"value": 1.0, "from_timestep": 200, "to_timestep": 800},
        "algorithm_type": "data_prediction", "lower_order_final": True, "use_karras_sigmas": False,
        "lambda_min_clipped": float("-inf"), "variance_type": None},
    "IDDPMScheduler": {
        **COMMON, "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
        "prediction_type": "epsilon", "clip_sample": False, "variance_type": "learned_range",
        "guided_channels": 3, "noise_batch": "pair", "text_mask": False},
}


def config(name, **changes):
    return {"_class_name": name, **CONFIGS[name], **changes}
