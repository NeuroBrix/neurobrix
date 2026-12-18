"""Unit tests for Qwen2VLImageProcessorFast, CPU UniPC solve, and vectorized 3D index MoE detection."""
import inspect

from neurobrix.core.module.vision.input_processor import ImageInputProcessor
from neurobrix.core.runtime.graph.moe_fusion import unfused_routers
from neurobrix.pytorch.core.module.scheduler.diffusion.unipc_multistep import UniPCMultistepScheduler


def test_qwen2vl_image_processor_fast_is_supported():
    assert "Qwen2VLImageProcessorFast" in ImageInputProcessor.SUPPORTED


def test_unipc_solves_small_linear_system_on_cpu():
    for fn in (UniPCMultistepScheduler.multistep_uni_p_bh_update, UniPCMultistepScheduler.multistep_uni_c_bh_update):
        src = inspect.getsource(fn)
        assert ".cpu()" in src, f"{fn.__name__} must solve tiny R/b system on CPU"


def test_unfused_routers_recognizes_vectorized_3d_index_bmm_moe():
    base_ops = {
        "aten.topk::0": {
            "op_type": "aten::topk",
            "input_tensor_ids": ["logits"],
            "output_tensor_ids": ["w", "idx"],
            "attributes": {"k": 8},
        },
        "aten.view::0": {"op_type": "aten::view", "input_tensor_ids": ["idx"], "output_tensor_ids": ["idx_flat"]},
        "aten.clamp::0": {"op_type": "aten::clamp", "input_tensor_ids": ["idx_flat"], "output_tensor_ids": ["idx_clamped"]},
        "aten.index::0": {
            "op_type": "aten::index",
            "input_tensor_ids": ["param::block.0.expert.ffn_gate_up", "idx_clamped"],
            "output_tensor_ids": ["gathered"],
        },
    }
    dag_no_bmm = {
        "execution_order": ["aten.topk::0", "aten.view::0", "aten.clamp::0", "aten.index::0"],
        "tensors": {"param::block.0.expert.ffn_gate_up": {"shape": [128, 1408, 2816]}},
        "ops": dict(base_ops),
    }
    assert unfused_routers(dag_no_bmm) == ["aten.topk::0"]

    dag_with_bmm = {
        "execution_order": ["aten.topk::0", "aten.view::0", "aten.clamp::0", "aten.index::0", "aten.bmm::0"],
        "tensors": {"param::block.0.expert.ffn_gate_up": {"shape": [128, 1408, 2816]}},
        "ops": {
            **base_ops,
            "aten.bmm::0": {
                "op_type": "aten::bmm",
                "input_tensor_ids": ["gathered", "x_exp"],
                "output_tensor_ids": ["out"],
            },
        },
    }
    assert unfused_routers(dag_with_bmm) == []
