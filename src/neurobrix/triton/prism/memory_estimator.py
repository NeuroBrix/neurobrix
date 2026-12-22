"""
NeuroBrix Prism - Memory Estimator
Tensor memory calculation utilities.

Dtype widths come from the tensor library's dtype table (`nbxtensor.dtype.itemsize`).
"""

from typing import List, Optional


def estimate_op_workspace_bytes(
    mode: str,
    op_type: str,
    input_shapes: List[List[int]],
    output_shapes: List[List[int]],
    dtype_bytes: int,
    vram_per_gpu_bytes: Optional[int] = None,
) -> int:
    """Bound for the workspace memory an op needs ON TOP of its output tensor.

    Modeled per op class. The cuDNN workspace for conv with implicit-gemm
    on large feature maps grows ~2 × im2col matrix bytes (input × kh × kw
    × out_h × out_w), but cuDNN itself caps it at the largest algorithm
    that fits in VRAM. We bound by the smaller of the theoretical 2× im2col
    and 0.75 × VRAM (R3-style: hardware-driven, no global hardcoded
    ceiling).

    Triton mode = ~0 workspace (kernels write direct to output, no im2col
    matrix materialized) → returns 0.

    Used by ActivationProfiler.overflow_ops to flag ops Prism must tile.
    """
    if mode in ("triton", "triton_sequential"):
        return 0  # Triton kernels stream, no extra workspace

    cl = op_type.split("::")[-1]

    if cl in ("convolution", "conv2d", "conv1d", "_convolution"):
        # cuDNN implicit-gemm on large feature maps:
        # im2col matrix = (N × out_h × out_w) × (in_c × kh × kw) bytes
        # Worst-case workspace ~ 2 × im2col, capped by 0.75 × VRAM.
        if not input_shapes or not output_shapes:
            return 0
        in_shape = input_shapes[0]    # Conv1D/2D/3D: [N, in_c, *spatial]
        weight_shape = input_shapes[1] if len(input_shapes) > 1 else None
        out_shape = output_shapes[0]  # [N, out_c, *spatial_out]
        # Rank-discriminated (3D=Conv1D, 4D=Conv2D, 5D=Conv3D video). The im2col
        # matrix is (N × prod(out_spatial)) × (in_c × prod(kernel_spatial)).
        # Branch on tensor rank, never on model family (R34).
        rank = len(in_shape)
        if (out_shape is None or weight_shape is None
                or len(out_shape) != rank or len(weight_shape) != rank
                or rank not in (3, 4, 5)):
            return 0
        n, in_c = in_shape[0], in_shape[1]
        out_spatial = 1
        kernel_spatial = 1
        for ax in range(2, rank):
            out_spatial *= out_shape[ax]
            kernel_spatial *= weight_shape[ax]
        im2col_bytes = n * out_spatial * in_c * kernel_spatial * dtype_bytes
        workspace_upper = 2 * im2col_bytes
        if vram_per_gpu_bytes is not None and vram_per_gpu_bytes > 0:
            workspace_upper = min(workspace_upper, int(0.75 * vram_per_gpu_bytes))
        return int(workspace_upper)

    if "scaled_dot_product_attention" in cl:
        # The build toolchain forces the MEM-EFFICIENT SDPA backend at build (R20:
        # enable_flash=False, enable_mem_efficient=True, enable_math=True), so the
        # runtime executes aten::_scaled_dot_product_efficient_attention. That
        # backend STREAMS attention block-wise and NEVER materialises the full
        # [B, H, T_q, T_k] score matrix - its only extra scratch is an
        # O(B*H*T_q) fp32 logsumexp (+ a tiny per-CUDA-block tile, negligible at
        # estimate granularity). The previous full-score estimate
        # (B*H*T_q*T_k*4) over-counted by T_k× and forced unnecessary
        # block_scatter / tiling on large-sequence video DiTs (Mochi masked
        # attention over ~2.4k tokens at batch=2 -> ~2.8 GB phantom workspace per
        # block, pushing a 20 GB transformer past a 32 GB GPU). Model the real
        # mem-efficient workspace instead. R34: branch on op semantics + the
        # doctrine-fixed backend, never on model family.
        if not input_shapes:
            return 0
        q_shape = input_shapes[0]
        if len(q_shape) < 4:
            return 0
        b, h, t_q = q_shape[0], q_shape[1], q_shape[2]
        # mem-efficient inference workspace: fp32 logsumexp [B, H, T_q].
        return int(b * h * t_q * 4)

    # upsample / element-wise / norms: kernels stream output, ~no workspace
    return 0
