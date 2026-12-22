"""A denoiser's step convention, read where the contract places it (2.2, `components/<denoiser>/profile.json`
`config`): how the scheduler's raw timestep becomes the denoiser's input, the sign of its prediction, and how its two
guidance passes combine.

Every scheduler emits its raw timestep `t` in `[0, num_train_timesteps]` (a flow-matching scheduler emits
`sigma * num_train_timesteps` and keeps `sigma` for its own step). The denoiser receives:
- `timestep_convention: identity`: `t * timestep_scale` (Flux declares 0.001, the creator's `timestep / 1000`);
- `timestep_convention: one_minus_t_over_1000`: `(1000 - t) / 1000`, which the contract allows only with
  `timestep_scale == 1.0` (Z-Image's creator pipeline).
Its prediction is multiplied by `output_sign` (-1 or 1) before the scheduler steps, and its guidance passes combine
by `cfg_formula`. A denoiser that declares none of these is refused by name: no default convention, no guess from
the graph, the model family or the scheduler class.

Pure Python (no tensor import): one copy for both engine branches. The arithmetic runs on either branch's tensors
through their operators alone."""
from __future__ import annotations

import math
import struct
from typing import Any, Dict

#: contract 2.2 `config.timestep_convention` (closed set)
TIMESTEP_CONVENTIONS = ("identity", "one_minus_t_over_1000")
#: contract 2.2 `config.output_sign` (closed set)
OUTPUT_SIGNS = (-1, 1)


#: contract 2.2 `config.timestep_dtype` (closed set)
TIMESTEP_DTYPES = ("float32", "bfloat16", "float16", "int64")


def declared_timestep_dtype(cache_path: Any, component: str) -> str:
    """The dtype the creator gives the timestep it feeds `component` (contract 2.2), refused by name when absent."""
    from neurobrix.core.config.container_contract import component_config, read_fact
    config, where = component_config(cache_path, component)
    return read_fact(config, "timestep_dtype", where=where, kind=str, allowed=TIMESTEP_DTYPES)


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


def denoiser_step_convention(cache_path: Any, component: str) -> Dict[str, Any]:
    """The step convention `component` declares: `timestep_scale`, `timestep_convention`, `output_sign`,
    `cfg_formula`, each refused by name when absent, mistyped or outside its closed set."""
    from neurobrix.core.cfg_steps import cfg_formula_of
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
        "timestep_scale": scale,
        "timestep_convention": convention,
        "output_sign": read_fact(config, "output_sign", where=where, kind=int, allowed=OUTPUT_SIGNS),
        "cfg_formula": cfg_formula_of(cache_path, component),
    }


def model_timestep(timestep: Any, convention: Dict[str, Any]) -> Any:
    """The denoiser's timestep input from the scheduler's raw `timestep` (a number or a tensor)."""
    if convention["timestep_convention"] == "one_minus_t_over_1000":
        return (1000.0 - timestep) / 1000.0
    scale = convention["timestep_scale"]
    return timestep if scale == 1.0 else timestep * scale


def signed_prediction(model_output: Any, convention: Dict[str, Any]) -> Any:
    """The denoiser's prediction as the scheduler steps on it: multiplied by its declared `output_sign`."""
    return model_output if convention["output_sign"] == 1 else -model_output
