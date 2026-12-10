"""Unit tests for Task #2327: real is_rng_graph_capturable() replay gate, unary vertical epilogues, and bf16 AMP wrapping."""
from __future__ import annotations

from types import SimpleNamespace

import nbxtensor
from nbxtensor import DType
from nbxtensor.random import set_run_seed

from neurobrix.core.optim.passes.fusion_vertical import plan_fusion_vertical
from neurobrix.triton import replay
from neurobrix.triton.dtype import TritonDtypeEngine
from neurobrix.triton.fusion_vertical_lower import lower_fusion_vertical_groups


def test_replay_captures_unpinned_rng_and_declines_pinned_rng(monkeypatch):
    monkeypatch.delenv("NBX_FORCE_RAND_SEED", raising=False)
    set_run_seed(None)
    seq = SimpleNamespace(
        dag={"component_name": "decoder"},
        _is_multi_device=False,
        _replay_ineligible=False,
        _op_uid_interceptors={},
        _op_interceptors={},
        _num_weights=0,
        _num_inputs=0,
        _arena=[],
        _symbol_resolver=None,
        _invariant=None,
        _ops=[SimpleNamespace(op_type="aten::randn")],
    )
    assert replay.signature(seq) is not None
    monkeypatch.setenv("NBX_FORCE_RAND_SEED", "42")
    assert replay.signature(seq) is None


def test_vertical_unary_relu_tanh_sigmoid_and_lowering():
    for op_type, name in (("aten::relu", "relu"), ("aten::tanh", "tanh"), ("aten::sigmoid", "sigmoid")):
        dag = {
            "tensors": {
                "a": {"shape": [4, 8]},
                "b": {"shape": [8, 8], "is_parameter": True},
                "m": {"shape": [4, 8]},
                "e": {"shape": [4, 8]},
                "out": {"shape": [4, 8], "is_output": True},
            },
            "ops": {
                "mm": {"op_type": "aten::mm", "input_tensor_ids": ["a", "b"], "output_tensor_ids": ["m"]},
                "ep": {"op_type": op_type, "input_tensor_ids": ["m"], "output_tensor_ids": ["e"]},
                "tail": {"op_type": "aten::neg", "input_tensor_ids": ["e"], "output_tensor_ids": ["out"]},
            },
            "execution_order": ["mm", "ep", "tail"],
            "output_tensor_ids": ["out"],
        }
        plan = plan_fusion_vertical(dag)
        assert plan is not None and len(plan["groups"]) == 1
        assert plan["groups"][0]["epilogue"] == name
        rewire, drops, fused, skipped = lower_fusion_vertical_groups(
            plan, {"out"}, dag["tensors"], dag["ops"], dag["execution_order"]
        )
        assert fused == 1 and skipped == 0
        assert drops == {"ep"} and rewire == {"e": "m"}
        assert dag["ops"]["mm"]["op_type"] == "custom::mm_epilogue"
        assert dag["ops"]["mm"]["attributes"]["kwargs"]["epilogue"]["value"] == name


def test_sync_verify_rng_aligns_seed_for_nondet_only(monkeypatch):
    seen = []
    monkeypatch.setattr(replay._nbx_device, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(nbxtensor, "manual_seed", lambda seed, device=None: seen.append((seed, device)))

    det_seq = SimpleNamespace(device_idx=0, _replay_has_nondet=False)
    assert replay._sync_verify_rng(det_seq) is None
    assert seen == []

    rng_seq = SimpleNamespace(device_idx=1, _replay_has_nondet=True)
    chosen = replay._sync_verify_rng(rng_seq)
    assert isinstance(chosen, int)
    replay._sync_verify_rng(rng_seq, chosen)
    assert seen == [(chosen, "cuda:1"), (chosen, "cuda:1")]


def test_triton_dtype_engine_wraps_mm_epilogue_like_mm_under_native_bf16():
    engine = TritonDtypeEngine(compute_dtype=DType.bfloat16, has_native_bf16=True, stores_fp64=True)

    def _raw(*args, **kwargs):
        return None

    mm_wrapped = engine.wrap_op("mm", _raw, op_uid="u0", op_record={"op_uid": "u0", "op_type": "aten::mm"})
    for short, full in (("mm", "aten::mm"), ("mm_epilogue", "custom::mm_epilogue"), ("addmm", "aten::addmm"), ("addmm_epilogue", "custom::addmm_epilogue")):
        wrapped = engine.wrap_op(short, _raw, op_uid="u1", op_record={"op_uid": "u1", "op_type": full})
        assert wrapped is not _raw, f"{full} was not wrapped under bf16 + native bf16"
        assert wrapped.__name__ == mm_wrapped.__name__
