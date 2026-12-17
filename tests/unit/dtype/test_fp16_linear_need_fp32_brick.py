"""The fp16-only fp32-output op sets come from one pure-Python brick in core/dtype/op_classes.py.

Verifies:
1. core/dtype/op_classes.py imports with neither torch nor nbxtensor (RED_LINES 1-4).
2. PyTorch DtypeEngine (compute_dtype=float16, activations_fp16_safe=False) holds fp32 output
   for aten::linear and aten::matmul, matching the Triton/nbxtensor path, and lifts to fp16
   when activations_fp16_safe=True.
3. aten::randn_like compiled after aten::linear on an uncertified float32 graph produces
   float32 on PyTorch when activations_fp16_safe=False (Chatterbox s3gen/t3_cfg parity).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from neurobrix.core.dtype.op_classes import (
    fp16_gemm_ops,
    fp16_need_fp32_always_ops,
    fp16_need_fp32_ops,
)
from neurobrix.pytorch.core.dtype.engine import DtypeEngine, _FP16_GEMM_OPS, _FP16_NEED_FP32


def test_op_classes_brick_imports_without_torch_or_nbxtensor():
    src = str(Path(__file__).resolve().parents[3] / "src")
    code = (
        f"import sys; sys.path.insert(0, {src!r}); "
        "sys.modules['torch'] = None; sys.modules['nbxtensor'] = None; "
        "from neurobrix.core.dtype.op_classes import fp16_gemm_ops, fp16_need_fp32_ops; "
        "assert 'linear' in fp16_gemm_ops() and 'matmul' in fp16_gemm_ops(); "
        "assert 'div' in fp16_need_fp32_ops()"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_pytorch_dtype_engine_reads_brick_and_holds_fp32_on_linear_and_matmul():
    assert _FP16_GEMM_OPS == fp16_gemm_ops()
    assert _FP16_NEED_FP32 == fp16_need_fp32_ops()
    assert "div" in fp16_need_fp32_always_ops()

    x = torch.randn(1, 4, 8, dtype=torch.float32)
    w = torch.randn(8, 8, dtype=torch.float32)

    eng_safe_false = DtypeEngine(torch.float16, graph_dtype=torch.float32, activations_fp16_safe=False)
    fn_lin_fp32 = eng_safe_false.compile_op("aten::linear", torch.nn.functional.linear, {})
    fn_mm_fp32 = eng_safe_false.compile_op("aten::matmul", torch.matmul, {})
    fn_randn = eng_safe_false.compile_op("aten::randn_like", torch.randn_like, {})
    lin_out = fn_lin_fp32(x, w)
    assert lin_out.dtype == torch.float32
    assert fn_mm_fp32(x, w.t()).dtype == torch.float32
    assert fn_randn(lin_out).dtype == torch.float32

    x_fp16 = x.half()
    w_fp16 = w.half()
    assert fn_lin_fp32(x_fp16, w_fp16).dtype == torch.float32
    assert fn_mm_fp32(x_fp16, w_fp16.t()).dtype == torch.float32

    eng_safe_true = DtypeEngine(torch.float16, graph_dtype=torch.float32, activations_fp16_safe=True)
    fn_lin_fp16 = eng_safe_true.compile_op("aten::linear", torch.nn.functional.linear, {})
    fn_mm_fp16 = eng_safe_true.compile_op("aten::matmul", torch.matmul, {})
    assert fn_lin_fp16(x, w).dtype == torch.float16
    assert fn_mm_fp16(x, w.t()).dtype == torch.float16


def test_pytorch_dtype_engine_holds_fp32_on_wider_graph_convolution_conservative_path():
    from neurobrix.core.dtype.op_classes import fp16_conv_wider_graph_ops
    assert "convolution" in fp16_conv_wider_graph_ops()
    assert "conv2d" in fp16_conv_wider_graph_ops()

    x = torch.randn(1, 4, 8, 8, dtype=torch.float16)
    w = torch.randn(4, 4, 3, 3, dtype=torch.float16)

    # Wider graph (fp32 or bf16) on fp16 conservative path -> fp32
    eng_fp32 = DtypeEngine(torch.float16, graph_dtype=torch.float32, activations_fp16_safe=False)
    assert eng_fp32.compile_op("aten::conv2d", torch.nn.functional.conv2d, {})(x, w).dtype == torch.float32
    eng_bf16 = DtypeEngine(torch.float16, graph_dtype=torch.bfloat16, activations_fp16_safe=False)
    assert eng_bf16.compile_op("aten::conv2d", torch.nn.functional.conv2d, {})(x, w).dtype == torch.float32

    # Native fp16 graph stays fp16 (VRAM-preserving)
    eng_native = DtypeEngine(torch.float16, graph_dtype=torch.float16, activations_fp16_safe=False)
    assert eng_native.compile_op("aten::conv2d", torch.nn.functional.conv2d, {})(x, w).dtype == torch.float16

    # Calibrated fp32 graph narrows back to fp16
    eng_cal = DtypeEngine(torch.float16, graph_dtype=torch.float32, activations_fp16_safe=True)
    assert eng_cal.compile_op("aten::conv2d", torch.nn.functional.conv2d, {})(x, w).dtype == torch.float16
