"""Scheduler utilities."""
# SEP-b scaffold: names whose module moved to the PyTorch branch, read through the branch door on first use
from neurobrix.branch_door import forward  # noqa: E402
__getattr__ = forward(__name__, "pytorch", members={"get_beta_schedule": "noise_schedules", "betas_to_alphas": "noise_schedules", "alphas_to_sigmas": "noise_schedules", "sigmas_to_alphas": "noise_schedules", "get_timesteps": "timestep_utils", "karras_sigmas": "timestep_utils", "flow_timesteps": "timestep_utils", "init_step_index": "helpers", "threshold_sample": "helpers"})
