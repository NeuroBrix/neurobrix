"""Scheduler utilities."""


# SEP-b scaffold: names of submodules split between the branches, read through the branch door on first use (the process's branch)
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, members={"get_beta_schedule": "noise_schedules", "betas_to_alphas": "noise_schedules", "alphas_to_sigmas": "noise_schedules", "sigmas_to_alphas": "noise_schedules", "get_timesteps": "timestep_utils", "karras_sigmas": "timestep_utils", "flow_timesteps": "timestep_utils", "init_step_index": "helpers", "threshold_sample": "helpers"})
