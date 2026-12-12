"""KV cache quantization for Triton flows (mode=none|int8|int4_asymmetric, zero torch)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

import nbxtensor

ALLOWED_KV_QUANT_MODES = ("none", "int8", "fp8", "int4_asymmetric")
_NP_OUT_DTYPES = {"float32": np.float32, "float16": np.float16}


def _to_numpy(tensor) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        return tensor
    if isinstance(tensor, nbxtensor.Tensor):
        return tensor.numpy()
    raise TypeError(f"Unsupported tensor type for KVQuantAdapter: {type(tensor).__name__}")


def _device_kind(tensor) -> str:
    if isinstance(tensor, np.ndarray):
        return "cpu"
    if isinstance(tensor, nbxtensor.Tensor):
        return tensor.device.kind
    raise TypeError(f"Unsupported tensor type for KVQuantAdapter: {type(tensor).__name__}")


def _to_nbxtensor(arr: np.ndarray, dev: str):
    from nbxtensor.device import device_names as _device_names
    t = nbxtensor.from_numpy(np.ascontiguousarray(arr), device="cpu")
    return _device_names().to_named_device(t, dev) if dev != "cpu" else t


def _pack_int4(q4: np.ndarray) -> np.ndarray:
    flat = np.ascontiguousarray(q4, dtype=np.uint8).ravel()
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    return (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)


def _unpack_int4(packed: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    p = np.ascontiguousarray(packed, dtype=np.uint8).ravel()
    out = np.empty(p.size * 2, dtype=np.uint8)
    out[0::2] = p & 0x0F
    out[1::2] = (p >> 4) & 0x0F
    need = int(np.prod(shape))
    return out[:need].reshape(shape)


class KVQuantAdapter:
    """KV cache quantization adapter (`none`, `int8`, `fp8`, `int4_asymmetric`; 2-bit refused)."""

    def __init__(self, mode: str = "none", *, residual_window: int = 32):
        if mode not in ALLOWED_KV_QUANT_MODES:
            raise ValueError(f"Unsupported KVQuantAdapter mode {mode!r}; expected one of {ALLOWED_KV_QUANT_MODES}")
        if residual_window < 0:
            raise ValueError(f"residual_window must be >= 0, got {residual_window}")
        self.mode = mode
        self.residual_window = int(residual_window)

    def quantize(self, k, v) -> Dict[str, Any]:
        """Quantize `(k, v)` pair according to `self.mode`."""
        if self.mode == "none":
            return {"mode": "none", "k": k, "v": v}
        if self.mode in ("int8", "fp8"):
            kq, ks = self._quantize_int8(k, fp8=(self.mode == "fp8"))
            vq, vs = self._quantize_int8(v, fp8=(self.mode == "fp8"))
            return {"mode": self.mode, "k": kq, "k_scale": ks, "v": vq, "v_scale": vs}
        kq, kmeta = self._quantize_kivi_int4(k, role="key")
        vq, vmeta = self._quantize_kivi_int4(v, role="value")
        return {"mode": "int4_asymmetric", "k": kq, "k_meta": kmeta, "v": vq, "v_meta": vmeta}

    def _quantize_int8(self, tensor, *, fp8: bool = False) -> Tuple[object, np.ndarray]:
        arr_f32 = _to_numpy(tensor).astype(np.float32, copy=False)
        abs_max = np.max(np.abs(arr_f32), axis=-1, keepdims=True) if arr_f32.ndim >= 1 else np.abs(arr_f32)
        qmax = 448.0 if fp8 else 127.0
        scale = np.where(abs_max > 0.0, abs_max / qmax, 1.0).astype(np.float32)
        q_np = np.clip(np.rint((arr_f32 / scale) * (127.0 / qmax)), -127, 127).astype(np.int8)
        return _to_nbxtensor(q_np, _device_kind(tensor)), (scale * (qmax / 127.0)).astype(np.float32)

    def _quantize_kivi_int4(self, tensor, *, role: str) -> Tuple[object, Dict[str, Any]]:
        arr = _to_numpy(tensor).astype(np.float32, copy=False)
        dev = _device_kind(tensor)
        seq_axis = -2 if arr.ndim >= 2 else 0
        seq_len = arr.shape[seq_axis] if arr.ndim >= 1 else 0
        res_len = min(self.residual_window, seq_len) if self.residual_window > 0 else 0
        split_at = seq_len - res_len
        if split_at <= 0:
            empty = _to_nbxtensor(np.zeros((0,), dtype=np.uint8), dev)
            return empty, {"mode": "int4_asymmetric", "role": role, "q_shape": (0,), "residual": arr.copy(), "seq_axis": seq_axis}
        q_part = np.take(arr, range(0, split_at), axis=seq_axis)
        res_part = np.take(arr, range(split_at, seq_len), axis=seq_axis) if res_len > 0 else None
        reduce_axis = seq_axis if role == "key" else -1
        vmin = np.min(q_part, axis=reduce_axis, keepdims=True)
        vmax = np.max(q_part, axis=reduce_axis, keepdims=True)
        scale = np.where((vmax - vmin) > 0.0, (vmax - vmin) / 15.0, 1.0).astype(np.float32)
        q4 = np.clip(np.rint((q_part - vmin) / scale), 0, 15).astype(np.uint8)
        packed = _pack_int4(q4)
        meta = {
            "mode": "int4_asymmetric",
            "role": role,
            "scale": scale.astype(np.float32),
            "zero_point": vmin.astype(np.float32),
            "q_shape": q_part.shape,
            "residual": res_part.astype(np.float32) if res_part is not None else None,
            "seq_axis": seq_axis,
        }
        return _to_nbxtensor(packed, dev), meta

    def dequantize(self, payload: Dict[str, Any], out_dtype: Optional[str] = None) -> Tuple[Any, Any]:
        """Dequantize `payload` dict back to `(k, v)`."""
        mode = payload["mode"]
        dtype = out_dtype or "float32"
        if mode == "none":
            return payload["k"], payload["v"]
        out_dt = _NP_OUT_DTYPES.get(dtype)
        if out_dt is None:
            raise ValueError(f"Unsupported out_dtype {dtype!r}")
        if mode in ("int8", "fp8"):
            k_arr = _to_numpy(payload["k"]).astype(np.float32) * payload["k_scale"]
            v_arr = _to_numpy(payload["v"]).astype(np.float32) * payload["v_scale"]
            return (
                _to_nbxtensor(k_arr.astype(out_dt), _device_kind(payload["k"])),
                _to_nbxtensor(v_arr.astype(out_dt), _device_kind(payload["v"])),
            )
        return (
            self._dequantize_kivi_int4(payload["k"], payload["k_meta"], out_dt, _device_kind(payload["k"])),
            self._dequantize_kivi_int4(payload["v"], payload["v_meta"], out_dt, _device_kind(payload["v"])),
        )

    def _dequantize_kivi_int4(self, q_tensor, meta: Dict[str, Any], out_dt, dev: str):
        q_shape = meta["q_shape"]
        if q_shape == (0,):
            return _to_nbxtensor(meta["residual"].astype(out_dt), dev)
        q4 = _unpack_int4(_to_numpy(q_tensor), q_shape).astype(np.float32)
        q_deq = q4 * meta["scale"] + meta["zero_point"]
        if meta["residual"] is not None:
            full = np.concatenate([q_deq, meta["residual"]], axis=meta["seq_axis"])
        else:
            full = q_deq
        return _to_nbxtensor(full.astype(out_dt), dev)
