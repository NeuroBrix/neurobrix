"""Unit tests for container-declared VLM embed_scale / ple_embed_scale resolution."""

import base64
import math
import struct
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.shared_steps import VLMSteps


class _FakeSteps(VLMSteps):
    def __init__(self, executors):
        self.ctx = SimpleNamespace(executors=executors, pkg=SimpleNamespace(defaults={}))


class _Scalar0D:
    ndim = 0

    def __init__(self, value: float):
        self._value = value

    def item(self) -> float:
        return self._value


def _b64_bf16(val: float) -> str:
    raw = struct.pack("<f", float(val))[2:4]
    return base64.b64encode(raw).decode("ascii")


def _b64_f32(val: float) -> str:
    return base64.b64encode(struct.pack("<f", float(val))).decode("ascii")


def _b64_f16(val: float) -> str:
    return base64.b64encode(struct.pack("<e", float(val))).decode("ascii")


def test_non_ple_reads_declared_bf16_inline_embed_scale():
    # Exact constant_inline payload from gemma-4-26B-A4B-it (bf16(sqrt(2816)) == 53.0)
    exec_lm = SimpleNamespace(
        _dag={
            "tensors": {
                "param::token_embed.embed_scale": {
                    "shape": [],
                    "dtype": "bfloat16",
                    "weight_name": "token_embed.embed_scale",
                    "constant": True,
                    "constant_inline": "VEI=",
                }
            }
        },
        _weights={},
    )
    steps = _FakeSteps({"model.language_model": exec_lm})
    assert steps._get_embed_scale("model.language_model", 2816, has_ple=False) == pytest.approx(53.0)
    assert steps._get_ple_embed_scale("model.language_model", 0, has_ple=False) == 1.0


@pytest.mark.parametrize(
    ("dtype", "payload", "expected"),
    [
        ("bfloat16", _b64_bf16(73.5), 73.5),
        ("float32", _b64_f32(62.0), 62.0),
        ("float16", _b64_f16(48.0), 48.0),
    ],
)
def test_inline_constant_dtypes(dtype, payload, expected):
    exec_lm = SimpleNamespace(
        _dag={
            "tensors": {
                "param::token_embed.embed_scale": {
                    "shape": [],
                    "dtype": dtype,
                    "weight_name": "token_embed.embed_scale",
                    "constant": True,
                    "constant_inline": payload,
                }
            }
        },
        _weights={},
    )
    steps = _FakeSteps({"lm": exec_lm})
    assert steps._get_embed_scale("lm", 4096, has_ple=False) == pytest.approx(expected)


def test_scalar_weight_in_executor_weights():
    exec_lm = SimpleNamespace(
        _dag={"tensors": {}},
        _weights={
            "token_embed.embed_scale": _Scalar0D(64.0),
            "ple_token_embed.embed_scale": _Scalar0D(16.0),
        },
    )
    steps = _FakeSteps({"lm": exec_lm})
    assert steps._get_embed_scale("lm", 4096, has_ple=False) == pytest.approx(64.0)
    assert steps._get_ple_embed_scale("lm", 256, has_ple=True) == pytest.approx(16.0)


def test_fallback_when_undeclared():
    exec_lm = SimpleNamespace(_dag={"tensors": {}}, _weights={})
    steps = _FakeSteps({"lm": exec_lm})
    assert steps._get_embed_scale("lm", 2816, has_ple=False) == 1.0
    assert steps._get_embed_scale("lm", 2560, has_ple=True) == pytest.approx(math.sqrt(2560.0))
    assert steps._get_ple_embed_scale("lm", 256, has_ple=True) == pytest.approx(16.0)
