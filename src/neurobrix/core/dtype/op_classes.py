"""Common pure-Python op-class policy readers for both PyTorch and Triton branches.

Zero torch / zero nbxtensor imports (RED_LINES 1-4): both branches read the
same YAML data through this single brick so their fp16-only fp32-output
protection sets can never diverge.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import FrozenSet

import yaml

_AUTOCAST_OP_CLASSES_YML = Path(__file__).resolve().parents[2] / "config" / "autocast_op_classes.yml"


@lru_cache(maxsize=1)
def _load_autocast_doc() -> dict:
    with open(_AUTOCAST_OP_CLASSES_YML, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def autocast_class(name: str) -> FrozenSet[str]:
    """The ops of one autocast class (`classes:`), by base op name; a class the file does not state raises."""
    return frozenset(str(op) for op in _load_autocast_doc()["classes"][name])


def fp16_gemm_ops() -> FrozenSet[str]:
    """Matmul/linear ops that hold fp32 outputs on fp16-only hardware unless activations_fp16_safe=True."""
    return frozenset(_load_autocast_doc()["fp16_gemm_fp32_out"])


def fp16_need_fp32_always_ops() -> FrozenSet[str]:
    """Ops that always compute in fp32 on fp16-only hardware (e.g. div epsilon protection)."""
    return frozenset(_load_autocast_doc()["fp16_need_fp32_always"])


def fp16_need_fp32_ops() -> FrozenSet[str]:
    """Full set of AMP_FP16_OPS that require fp32 output protection on fp16-only hardware."""
    return fp16_gemm_ops() | fp16_need_fp32_always_ops()


def fp16_conv_wider_graph_ops() -> FrozenSet[str]:
    """Convolution contractions that store fp32 on fp16-only hardware when a wider-dtype graph runs without calibration."""
    return frozenset(_load_autocast_doc()["fp16_conv_wider_graph_fp32_out"])
