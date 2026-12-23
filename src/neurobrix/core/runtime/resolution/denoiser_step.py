"""A denoiser's step convention, read where the contract places it (2.2, `components/<denoiser>/profile.json`
`config`): how the scheduler's raw timestep becomes the denoiser's input, the sign of its prediction, and how its two
guidance passes combine.

Every scheduler emits its raw timestep `t` in `[0, num_train_timesteps]` (a flow-matching scheduler emits
`sigma * num_train_timesteps` and keeps `sigma` for its own step). The creator casts it to `timestep_dtype` (int64
drops the fraction of a flow-matching step); the denoiser then receives:
- `timestep_convention: identity`: `t * timestep_scale` (Flux declares 0.001, the creator's `timestep / 1000`);
- `timestep_convention: one_minus_t_over_1000`: `(1000 - t) / 1000`, which the contract allows only with
  `timestep_scale == 1.0` (Z-Image's creator pipeline).
Its prediction is multiplied by `output_sign` (-1 or 1) before the scheduler steps, and its guidance passes combine
by `cfg_formula`, at the scale `guidance_schedule` gives the step. A denoiser that declares none of these is refused by name: no default convention, no guess from
the graph, the model family or the scheduler class.

Pure Python (no tensor import): one copy for both engine branches. The arithmetic runs on either branch's tensors
through their operators alone."""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, Tuple

#: contract 2.2 `config.timestep_convention` (closed set)
TIMESTEP_CONVENTIONS = ("identity", "one_minus_t_over_1000")
#: contract 2.2 `config.output_sign` (closed set)
OUTPUT_SIGNS = (-1, 1)


#: contract 2.2 `config.timestep_dtype` (closed set)
TIMESTEP_DTYPES = ("float32", "bfloat16", "float16", "int64")


def timestep_in(dtype: str, timestep: float) -> float:
    """The scheduler's raw `timestep` as the creator's cast to `dtype` leaves it, whatever dtype the card computes in:
    bfloat16 keeps 8 significant bits, ties to even (999 becomes 1000), int64 drops the fraction."""
    if dtype == "int64":
        return float(int(timestep))
    if dtype == "bfloat16":
        mantissa, exponent = math.frexp(timestep)
        return math.ldexp(round(math.ldexp(mantissa, 8)), exponent - 8)
    code = {"float32": "f", "float16": "e"}[dtype]
    return struct.unpack(code, struct.pack(code, timestep))[0]


def creator_timestep_dtype(cache_path: Any, component: str) -> str:
    """The dtype the creator gives the step `component` receives (`config.timestep_dtype`), refused by name when absent
    or outside its closed set: an image or video denoiser, a speech head's, a sound flow decoder's."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, where = component_config(cache_path, component)
    return read_fact(config, "timestep_dtype", where=where, kind=str, allowed=TIMESTEP_DTYPES)


def denoiser_step_convention(cache_path: Any, component: str) -> Dict[str, Any]:
    """The step convention `component` declares: `timestep_dtype`, `timestep_scale`, `timestep_convention`,
    `output_sign`, `cfg_formula`, `guidance_schedule`, each refused by name when absent, mistyped or outside its closed set."""
    from neurobrix.core.cfg_steps import cfg_formula_of, guidance_schedule_of
    from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact
    config, where = component_config(cache_path, component)
    scale = float(read_fact(config, "timestep_scale", where=where, kind=float))
    if not scale > 0.0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} 'timestep_scale' = {scale!r}; the contract "
                              f"requires a positive multiplier.")
    convention = read_fact(config, "timestep_convention", where=where, kind=str, allowed=TIMESTEP_CONVENTIONS)
    if convention == "one_minus_t_over_1000" and scale != 1.0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} declares timestep_convention "
                              f"one_minus_t_over_1000 with timestep_scale {scale!r}; the contract requires 1.0 with it.")
    return {
        "timestep_dtype": creator_timestep_dtype(cache_path, component),
        "timestep_scale": scale,
        "timestep_convention": convention,
        "output_sign": read_fact(config, "output_sign", where=where, kind=int, allowed=OUTPUT_SIGNS),
        "cfg_formula": cfg_formula_of(cache_path, component),
        "guidance_schedule": guidance_schedule_of(cache_path, component),
    }


def model_timestep(timestep: float, convention: Dict[str, Any]) -> Tuple[float, str]:
    """(value, dtype) of the denoiser's timestep input from the scheduler's raw `timestep`: cast to the creator's
    dtype, then scaled in it. An int64 step the creator feeds unscaled enters as an integer; every other one enters as
    a float32 holding the creator's value, whatever dtype the card computes in."""
    dtype = convention["timestep_dtype"]
    value = timestep_in(dtype, float(timestep))
    inverted, scale = convention["timestep_convention"] == "one_minus_t_over_1000", convention["timestep_scale"]
    if dtype == "int64" and not inverted and scale == 1.0:
        return value, "int64"
    width = "float32" if dtype == "int64" else dtype          # an integer divided or scaled is a float32
    value = timestep_in(width, 1000.0 - value) / 1000.0 if inverted else value * scale
    return timestep_in(width, value), "float32"


def signed_prediction(model_output: Any, convention: Dict[str, Any]) -> Any:
    """The denoiser's prediction as the scheduler steps on it: multiplied by its declared `output_sign`."""
    return model_output if convention["output_sign"] == 1 else -model_output
