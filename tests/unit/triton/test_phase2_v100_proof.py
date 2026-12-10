"""Card-gated V100 proofs for Task #2327 / QA #2332-4 (R6)."""
from __future__ import annotations

import copy
import logging
import os

import numpy as np
import pytest

from neurobrix.core.optim.passes.fusion_vertical import PLAN_KEY, plan_fusion_vertical


def _require_cuda():
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        pytest.skip("CUDA_VISIBLE_DEVICES is empty (card-less run)")
    import nbxtensor
    if not nbxtensor.device.available():
        pytest.skip("No CUDA device available")
    from neurobrix.triton.dtype import declare_hardware_profile
    from neurobrix.triton.prism import load_profile
    from neurobrix.triton.prism.autodetect import get_or_create_default_profile
    declare_hardware_profile(load_profile(get_or_create_default_profile()))


def test_v100_unary_epilogue_byte_parity(monkeypatch):
    """QA #2332-4(b): real TritonSequence fused vs unfused byte-identity for relu/tanh/sigmoid."""
    _require_cuda()
    import nbxtensor
    from nbxtensor import DType
    from neurobrix.triton.sequence import TritonSequence

    rng = np.random.RandomState(0)
    a_np = rng.randn(8, 16).astype(np.float16)
    w_np = rng.randn(16, 16).astype(np.float16)

    for op_type in ("aten::relu", "aten::tanh", "aten::sigmoid"):
        base_dag = {
            "component_name": f"v100_probe_{op_type.split('::')[-1]}",
            "tensors": {
                "a": {"shape": [8, 16], "dtype": "float16"},
                "w": {"shape": [16, 16], "dtype": "float16"},
                "m": {"shape": [8, 16], "dtype": "float16"},
                "e": {"shape": [8, 16], "dtype": "float16"},
                "out": {"shape": [8, 16], "dtype": "float16", "is_output": True},
            },
            "ops": {
                "mm": {
                    "op_type": "aten::mm",
                    "input_tensor_ids": ["a", "w"],
                    "output_tensor_ids": ["m"],
                    "attributes": {"args": [{"type": "tensor", "tensor_id": "a"}, {"type": "tensor", "tensor_id": "w"}]},
                },
                "ep": {
                    "op_type": op_type,
                    "input_tensor_ids": ["m"],
                    "output_tensor_ids": ["e"],
                    "attributes": {"args": [{"type": "tensor", "tensor_id": "m"}]},
                },
                "tail": {
                    "op_type": "aten::neg",
                    "input_tensor_ids": ["e"],
                    "output_tensor_ids": ["out"],
                    "attributes": {"args": [{"type": "tensor", "tensor_id": "e"}]},
                },
            },
            "execution_order": ["mm", "ep", "tail"],
            "output_tensor_ids": ["out"],
        }

        # Unfused baseline
        dag_off = copy.deepcopy(base_dag)
        seq_off = TritonSequence(dag_off, device_idx=0, compute_dtype=DType.float16, stores_fp64=True)
        seq_off.compile()
        seq_off.bind_inputs({
            "a": nbxtensor.from_numpy(a_np).to("cuda"),
            "w": nbxtensor.from_numpy(w_np).to("cuda"),
        })
        seq_off.run()
        out_off = seq_off._arena[seq_off._tid_to_slot["out"]].numpy().copy()

        # Fused (vertical plan attached)
        dag_on = copy.deepcopy(base_dag)
        dag_on[PLAN_KEY] = plan_fusion_vertical(dag_on)
        assert dag_on[PLAN_KEY] is not None
        monkeypatch.delenv("NBX_DISABLE_FUSION_VERTICAL", raising=False)
        seq_on = TritonSequence(dag_on, device_idx=0, compute_dtype=DType.float16, stores_fp64=True)
        seq_on.compile()
        assert dag_on["ops"]["mm"]["op_type"] == "custom::mm_epilogue"
        seq_on.bind_inputs({
            "a": nbxtensor.from_numpy(a_np).to("cuda"),
            "w": nbxtensor.from_numpy(w_np).to("cuda"),
        })
        seq_on.run()
        out_on = seq_on._arena[seq_on._tid_to_slot["out"]].numpy().copy()

        np.testing.assert_array_equal(out_on, out_off)


def test_v100_unseeded_rng_replay_draws_distinct_noise(monkeypatch, caplog):
    """QA #2332-4(a): real TritonSequence + replay captures unseeded randn and draws distinct noise per step."""
    _require_cuda()
    from nbxtensor import DType
    from neurobrix.triton import replay
    from neurobrix.triton.sequence import TritonSequence

    caplog.set_level(logging.DEBUG, logger="neurobrix.triton.replay")
    monkeypatch.delenv("NBX_FORCE_RAND_SEED", raising=False)
    dag = {
        "component_name": "v100_rng_replay_probe",
        "tensors": {
            "x": {"shape": [1024, 1024], "dtype": "float32"},
            "out": {"shape": [1024, 1024], "dtype": "float32", "is_output": True},
        },
        "ops": {
            "r": {
                "op_type": "aten::randn",
                "input_tensor_ids": [],
                "output_tensor_ids": ["out"],
                "attributes": {"args": [[1024, 1024]], "kwargs": {"dtype": {"type": "dtype", "value": "float32"}}},
            },
        },
        "execution_order": ["r"],
        "output_tensor_ids": ["out"],
    }
    seq = TritonSequence(dag, device_idx=0, compute_dtype=DType.float16, stores_fp64=True)
    seq.compile()
    sig = replay.signature(seq)
    assert sig is not None

    # Drive MEASURE -> RECORD -> VERIFY -> REPLAY x2
    draws = []
    for _ in range(5):
        seq.run()
        draws.append(seq._arena[seq._tid_to_slot["out"]].numpy().copy())

    assert isinstance(seq._replay_plans[sig], replay.FrozenPlan), caplog.text
    assert not np.array_equal(draws[-2], draws[-1])
