"""Triton-branch execution for ``custom::gated_delta_rule`` (zero torch, zero fallback).

Delegates directly to ``nbxtensor.nn.functional.gated_delta_rule``
with float32 compute precision. CPU operands (CPU ``NBXTensor`` or NumPy
``ndarray``) are explicitly refused (ZERO FALLBACK).
"""
from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np
from nbxtensor import DType
from nbxtensor.nn import functional as _F


def execute_gated_delta_rule(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Optional[Any] = None,
    *,
    qk_l2norm: bool = True,
    eps: float = 1e-6,
    scale: Optional[float] = None,
    return_state: bool = False,
) -> Union[Any, Tuple[Any, Any]]:
    """Execute ``custom::gated_delta_rule`` on GPU via ``nbxtensor.nn.functional.gated_delta_rule``."""
    operands = (q, k, v, g, beta) if state is None else (q, k, v, g, beta, state)
    for operand in operands:
        if (
            isinstance(operand, np.ndarray)
            or getattr(operand, "is_cpu", False)
            or getattr(getattr(operand, "device", None), "kind", None) == "cpu"
        ):
            raise RuntimeError(
                "ZERO FALLBACK: custom::gated_delta_rule on the Triton branch requires "
                "GPU Tensor operands (CPU fallback is refused)"
            )

    # ZERO FALLBACK: DtypeEngine precision contract guarantees decay `g` and
    # recurrent `state` arrive in float32 (core/dtype/calibration.FP32_INPUT_SLOT_CONSUMERS).
    g_dt = getattr(g, "nbx_dtype", getattr(g, "dtype", None))
    if g_dt is not None and g_dt != DType.float32:
        raise RuntimeError(
            f"ZERO FALLBACK: custom::gated_delta_rule requires float32 decay g, got {g_dt} "
            "(DtypeEngine precision contract violated)"
        )
    if state is not None:
        st_dt = getattr(state, "nbx_dtype", getattr(state, "dtype", None))
        if st_dt is not None and st_dt != DType.float32:
            raise RuntimeError(
                f"ZERO FALLBACK: custom::gated_delta_rule requires float32 recurrent state, got {st_dt} "
                "(DtypeEngine precision contract violated)"
            )

    dk = int(q.shape[-1])
    eff_scale = float(dk ** -0.5) if scale is None else float(scale)

    out, state_out = _F.gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state,
        qk_l2norm=bool(qk_l2norm),
        eps=float(eps),
        scale=eff_scale,
        compute_dtype=DType.float32,
    )
    return (out, state_out) if return_state else out


execute_gated_delta_rule.self_manages_dtype = True  # type: ignore[attr-defined]
