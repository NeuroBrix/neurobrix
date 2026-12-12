"""Single-kernel CUDA implementations for the PyTorch Kernel Fusion Store (nvcc + TORCH_LIBRARY, zero ninja)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Optional, Set, Tuple

import torch

from neurobrix.core.paths import engine_home

_EXT_LOCK = threading.Lock()
_LOADED_KEYS: Set[str] = set()
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_CUDA_SRC = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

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
    out[i] = static_cast<scalar_t>((g / (1.0f + expf(-g))) * u);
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
  int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float sum_sq = 0.0f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    scalar_t r_cast = static_cast<scalar_t>(static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]));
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

static int grid_1d(int64_t n, int threads) {
  int64_t b = (n + threads - 1) / threads;
  return static_cast<int>(b > 65535 ? 65535 : b);
}

torch::Tensor swiglu_cuda(const torch::Tensor& gate, const torch::Tensor& up) {
  auto out = torch::empty_like(gate);
  int64_t n = gate.numel();
  if (n == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream(gate.device().index());
  const int threads = 256;
  int blocks = grid_1d(n, threads);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, gate.scalar_type(), "nbx_swiglu_cuda", [&] {
        swiglu_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n);
      });
  return out;
}

torch::Tensor geglu_cuda(const torch::Tensor& gate, const torch::Tensor& up, bool approx_tanh) {
  auto out = torch::empty_like(gate);
  int64_t n = gate.numel();
  if (n == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream(gate.device().index());
  const int threads = 256;
  int blocks = grid_1d(n, threads);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, gate.scalar_type(), "nbx_geglu_cuda", [&] {
        geglu_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            gate.data_ptr<scalar_t>(), up.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, approx_tanh);
      });
  return out;
}

std::vector<torch::Tensor> residual_rms_norm_cuda(
    const torch::Tensor& x,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  int64_t cols = x.size(-1);
  int64_t rows = cols > 0 ? (x.numel() / cols) : 0;
  auto normed = torch::empty_like(x);
  auto updated_res = torch::empty_like(x);
  if (rows == 0 || cols == 0) return {normed, updated_res};
  auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
  const int threads = 256;
  int blocks = static_cast<int>(rows);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "nbx_residual_rms_norm_cuda", [&] {
        residual_rms_norm_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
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

}  // namespace

TORCH_LIBRARY(nbx_pytorch_fusion, m) {
  m.def("swiglu(Tensor gate, Tensor up) -> Tensor");
  m.impl("swiglu", c10::DispatchKey::CUDA, swiglu_cuda);
  m.def("geglu(Tensor gate, Tensor up, bool approx_tanh) -> Tensor");
  m.impl("geglu", c10::DispatchKey::CUDA, geglu_cuda);
  m.def("residual_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) -> Tensor[]");
  m.impl("residual_rms_norm", c10::DispatchKey::CUDA, residual_rms_norm_cuda);
}
"""


def _find_nvcc() -> str:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12/bin/nvcc"):
        if Path(cand).is_file():
            return cand
    raise RuntimeError("ZERO FALLBACK: nvcc not found for single-kernel CUDA fusion")


def _build_nvcc_cmd(cu_path: Path, out_so: Path, sm: str) -> list[str]:
    from torch.utils.cpp_extension import include_paths, library_paths
    cmd = [
        _find_nvcc(), "-O3", "-std=c++17", f"-arch={sm}", "--shared", "-Xcompiler", "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
    ]
    for inc in include_paths(cuda=True):
        cmd.extend(["-I", inc])
    cmd.extend([str(cu_path), "-o", str(out_so)])
    for lib_dir in library_paths(cuda=True):
        cmd.extend(["-L", lib_dir, "-Xlinker", f"-rpath={lib_dir}"])
    cmd.extend(["-lc10", "-lc10_cuda", "-ltorch_cpu", "-ltorch_cuda", "-ltorch"])
    return cmd


def _load_cuda_ops(device: torch.device):
    major, minor = torch.cuda.get_device_capability(device)
    sm = f"sm_{major}{minor}"
    src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:16]
    ver_tag = torch.__version__.replace("+", "_")
    key = f"{src_hash}_{sm}_{ver_tag}"
    if key in _LOADED_KEYS:
        return torch.ops.nbx_pytorch_fusion
    with _EXT_LOCK:
        if key in _LOADED_KEYS:
            return torch.ops.nbx_pytorch_fusion
        cache_dir = engine_home() / "cache" / "cuda_fusion"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"nbx_fusion_{key}.so"
        if not so_path.is_file():
            cu_path = cache_dir / f"nbx_fusion_{src_hash}.cu"
            cu_path.write_text(_CUDA_SRC, encoding="utf-8")
            tmp_so = cache_dir / f"nbx_fusion_{key}.{os.getpid()}.tmp.so"
            proc = subprocess.run(_build_nvcc_cmd(cu_path, tmp_so, sm), capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ZERO FALLBACK: nvcc failed compiling {cu_path.name} ({sm}): {proc.stderr.strip()}")
            os.replace(tmp_so, so_path)
        torch.ops.load_library(str(so_path))
        _LOADED_KEYS.add(key)
        return torch.ops.nbx_pytorch_fusion


def _eligible_pair(a: torch.Tensor, b: torch.Tensor) -> bool:
    if os.environ.get("NBX_DISABLE_CUDA_FUSION") == "1":
        return False
    return (
        a.is_cuda and b.is_cuda
        and a.device == b.device
        and a.dtype == b.dtype
        and a.dtype in _SUPPORTED_DTYPES
        and a.shape == b.shape
        and a.is_contiguous() and b.is_contiguous()
    )


def try_cuda_swiglu(gate: torch.Tensor, up: torch.Tensor) -> Optional[torch.Tensor]:
    """Run single-kernel CUDA SwiGLU when eligible, else return ``None``."""
    if not _eligible_pair(gate, up):
        return None
    return _load_cuda_ops(gate.device).swiglu(gate, up)


def try_cuda_geglu(gate: torch.Tensor, up: torch.Tensor, approximate: str = "none") -> Optional[torch.Tensor]:
    """Run single-kernel CUDA GeGLU when eligible, else return ``None``."""
    if approximate not in ("none", "tanh") or not _eligible_pair(gate, up):
        return None
    return _load_cuda_ops(gate.device).geglu(gate, up, approximate == "tanh")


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
    cols = x.shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    if rows > 65535:
        return None
    normed, updated_res = _load_cuda_ops(x.device).residual_rms_norm(x, residual, weight, float(eps))
    return normed, updated_res
