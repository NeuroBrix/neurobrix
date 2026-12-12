"""Single-kernel CUDA implementations for the PyTorch Kernel Fusion Store."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import threading
from typing import Optional, Tuple

import torch

from neurobrix.core.paths import engine_home

_log = logging.getLogger(__name__)
_EXT_LOCK = threading.Lock()
_EXT_MOD = None
_EXT_FAILED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

template <typename scalar_t>
__global__ void swiglu_kernel(
    const scalar_t* __restrict__ gate,
    const scalar_t* __restrict__ up,
    scalar_t* __restrict__ out,
    int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < n; i += stride) {
    float g = static_cast<float>(gate[i]);
    float u = static_cast<float>(up[i]);
    float silu = g / (1.0f + expf(-g));
    out[i] = static_cast<scalar_t>(silu * u);
  }
}

template <typename scalar_t>
__global__ void geglu_kernel(
    const scalar_t* __restrict__ gate,
    const scalar_t* __restrict__ up,
    scalar_t* __restrict__ out,
    int64_t n,
    bool approx_tanh) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  constexpr float kSqrt2OverPi = 0.79788456080286535588f;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < n; i += stride) {
    float g = static_cast<float>(gate[i]);
    float u = static_cast<float>(up[i]);
    float gelu = approx_tanh
        ? 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g)))
        : 0.5f * g * (1.0f + erff(g * kInvSqrt2));
    out[i] = static_cast<scalar_t>(gelu * u);
  }
}

template <typename scalar_t>
__global__ void residual_rms_norm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ normed,
    scalar_t* __restrict__ updated_res,
    int64_t cols,
    float eps) {
  __shared__ float s_warp[32];
  int64_t row = blockIdx.x;
  int64_t base = row * cols;
  float sum_sq = 0.0f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float r = static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]);
    scalar_t r_cast = static_cast<scalar_t>(r);
    updated_res[base + c] = r_cast;
    float rf = static_cast<float>(r_cast);
    sum_sq += rf * rf;
  }
  unsigned mask = 0xffffffffu;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(mask, sum_sq, offset);
  }
  int warp_id = threadIdx.x >> 5;
  int lane_id = threadIdx.x & 31;
  if (lane_id == 0) {
    s_warp[warp_id] = sum_sq;
  }
  __syncthreads();
  int num_warps = (blockDim.x + 31) >> 5;
  if (warp_id == 0) {
    float val = (lane_id < num_warps) ? s_warp[lane_id] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      val += __shfl_xor_sync(mask, val, offset);
    }
    if (lane_id == 0) {
      s_warp[0] = rsqrtf(val / static_cast<float>(cols) + eps);
    }
  }
  __syncthreads();
  float inv_rms = s_warp[0];
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float rf = static_cast<float>(updated_res[base + c]);
    float wf = static_cast<float>(weight[c]);
    normed[base + c] = static_cast<scalar_t>(rf * inv_rms * wf);
  }
}

}  // namespace

torch::Tensor swiglu_cuda(torch::Tensor gate, torch::Tensor up) {
  auto out = torch::empty_like(gate);
  int64_t n = gate.numel();
  if (n == 0) return out;
  const int threads = 256;
  int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, gate.scalar_type(), "swiglu_cuda", [&] {
        swiglu_kernel<scalar_t><<<blocks, threads>>>(
            gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n);
      });
  return out;
}

torch::Tensor geglu_cuda(torch::Tensor gate, torch::Tensor up, bool approx_tanh) {
  auto out = torch::empty_like(gate);
  int64_t n = gate.numel();
  if (n == 0) return out;
  const int threads = 256;
  int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, gate.scalar_type(), "geglu_cuda", [&] {
        geglu_kernel<scalar_t><<<blocks, threads>>>(
            gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, approx_tanh);
      });
  return out;
}

std::vector<torch::Tensor> residual_rms_norm_cuda(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps) {
  int64_t cols = x.size(-1);
  int64_t rows = cols > 0 ? (x.numel() / cols) : 0;
  auto normed = torch::empty_like(x);
  auto updated_res = torch::empty_like(x);
  if (rows == 0 || cols == 0) return {normed, updated_res};
  const int threads = 256;
  int64_t blocks = rows;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "residual_rms_norm_cuda", [&] {
        residual_rms_norm_kernel<scalar_t><<<blocks, threads>>>(
            x.data_ptr<scalar_t>(),
            residual.data_ptr<scalar_t>(),
            weight.data_ptr<scalar_t>(),
            normed.data_ptr<scalar_t>(),
            updated_res.data_ptr<scalar_t>(),
            cols,
            static_cast<float>(eps));
      });
  return {normed, updated_res};
}
"""

_CPP_DECL = """
torch::Tensor swiglu_cuda(torch::Tensor gate, torch::Tensor up);
torch::Tensor geglu_cuda(torch::Tensor gate, torch::Tensor up, bool approx_tanh);
std::vector<torch::Tensor> residual_rms_norm_cuda(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps);
"""


def _ensure_cuda_in_path() -> None:
    cuda_bin = Path("/usr/local/cuda/bin")
    if cuda_bin.is_dir():
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
        path = os.environ.get("PATH", "")
        if str(cuda_bin) not in path.split(os.pathsep):
            os.environ["PATH"] = f"{cuda_bin}{os.pathsep}{path}" if path else str(cuda_bin)


def _load_cuda_extension():
    global _EXT_MOD, _EXT_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_FAILED or os.environ.get("NBX_DISABLE_CUDA_FUSION") == "1" or not torch.cuda.is_available():
        return None
    with _EXT_LOCK:
        if _EXT_MOD is not None:
            return _EXT_MOD
        if _EXT_FAILED:
            return None
        try:
            _ensure_cuda_in_path()
            from torch.utils.cpp_extension import load_inline
            src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:16]
            build_dir = engine_home() / "cache" / "cuda_fusion" / src_hash
            build_dir.mkdir(parents=True, exist_ok=True)
            _EXT_MOD = load_inline(
                name=f"nbx_pytorch_fusion_cuda_{src_hash}",
                cpp_sources=[_CPP_DECL],
                cuda_sources=[_CUDA_SRC],
                functions=["swiglu_cuda", "geglu_cuda", "residual_rms_norm_cuda"],
                build_directory=str(build_dir),
                verbose=False,
            )
            return _EXT_MOD
        except Exception as exc:
            _EXT_FAILED = True
            _log.warning(f"[FusionStore:pytorch] CUDA extension unavailable, falling back to eager PyTorch: {exc}")
            return None


def _eligible_pair(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.is_cuda and b.is_cuda
        and a.device == b.device
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and a.shape == b.shape
        and a.is_contiguous() and b.is_contiguous()
    )


def try_cuda_swiglu(gate: torch.Tensor, up: torch.Tensor) -> Optional[torch.Tensor]:
    """Run single-kernel CUDA SwiGLU when eligible, else return ``None``."""
    if not _eligible_pair(gate, up):
        return None
    ext = _load_cuda_extension()
    return ext.swiglu_cuda(gate, up) if ext is not None else None


def try_cuda_geglu(gate: torch.Tensor, up: torch.Tensor, approximate: str = "none") -> Optional[torch.Tensor]:
    """Run single-kernel CUDA GeGLU when eligible, else return ``None``."""
    if approximate not in ("none", "tanh") or not _eligible_pair(gate, up):
        return None
    ext = _load_cuda_extension()
    return ext.geglu_cuda(gate, up, approximate == "tanh") if ext is not None else None


def try_cuda_residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run single-kernel CUDA residual+RMSNorm when eligible, else return ``None``."""
    if not _eligible_pair(x, residual):
        return None
    if not (weight.is_cuda and weight.device == x.device and weight.dtype == x.dtype):
        return None
    if x.ndim < 1 or weight.ndim != 1 or weight.shape[0] != x.shape[-1] or not weight.is_contiguous():
        return None
    ext = _load_cuda_extension()
    if ext is None:
        return None
    normed, updated_res = ext.residual_rms_norm_cuda(x, residual, weight, float(eps))
    return normed, updated_res
