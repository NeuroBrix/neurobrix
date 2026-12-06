"""Parse transformer block sizes from safetensors headers or `weights_index.json` without loading weights."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any, Dict, List

import torch

_SAFETENSORS_TORCH_DTYPES: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_TORCH_DTYPE_NAMES: Dict[str, torch.dtype] = {
    "float64": torch.float64,
    "double": torch.float64,
    "float32": torch.float32,
    "float": torch.float32,
    "tfloat32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "half": torch.float16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint64": torch.uint64,
    "uint32": torch.uint32,
    "uint16": torch.uint16,
    "uint8": torch.uint8,
    "byte": torch.uint8,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}

_BLOCK_PATTERNS = [
    r'^blocks?\.(\d+)\.', r'^layers?\.(\d+)\.',
    r'\.blocks?\.(\d+)\.', r'\.layers?\.(\d+)\.',
    r'^\w+_blocks?\.(\d+)\.', r'^\w+_layers?\.(\d+)\.',
]


def _dtype_width(dtype: str, *, safetensors: bool = False) -> int:
    if safetensors:
        torch_dtype = _SAFETENSORS_TORCH_DTYPES.get(dtype)
    else:
        name = dtype[6:] if isinstance(dtype, str) and dtype.startswith("torch.") else dtype
        torch_dtype = _TORCH_DTYPE_NAMES.get(name) or _SAFETENSORS_TORCH_DTYPES.get(name)
    if torch_dtype is None:
        raise ValueError(f"Unknown dtype {dtype!r}")
    return torch.empty((), dtype=torch_dtype).element_size()


def _read_safetensors_header(path: Path) -> Dict[str, Any]:
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header_bytes = f.read(header_size)
    return json.loads(header_bytes)


def _tally_block_keys(key_sizes: Dict[str, int]) -> Dict[str, Any]:
    blocks: Dict[int, List[str]] = {}
    non_block_keys: List[str] = []
    for key in key_sizes:
        matched = False
        for pattern in _BLOCK_PATTERNS:
            m = re.search(pattern, key)
            if m:
                blocks.setdefault(int(m.group(1)), []).append(key)
                matched = True
                break
        if not matched:
            non_block_keys.append(key)
    block_sizes = {n: sum(key_sizes[k] for k in keys) / 1024**2 for n, keys in blocks.items()}
    non_block_mb = sum(key_sizes[k] for k in non_block_keys) / 1024**2
    return {
        'blocks': blocks,
        'block_sizes': block_sizes,
        'avg_block_mb': sum(block_sizes.values()) / len(block_sizes) if block_sizes else 0,
        'non_block_keys': non_block_keys,
        'non_block_mb': non_block_mb,
        'key_sizes': key_sizes,
    }


def parse_blocks_from_index(container: Any, comp_name: str) -> Dict[str, Any]:
    """Parse transformer block sizes from `weights_index.json` on pre-download plan containers."""
    empty: Dict[str, Any] = {'blocks': {}, 'block_sizes': {}, 'non_block_keys': [], 'non_block_mb': 0}
    try:
        comp = container.get_component(comp_name)
    except (KeyError, AttributeError):
        return empty
    wi = getattr(comp, 'weights_index', None) or {}
    tensors = wi.get('tensors') if isinstance(wi, dict) else None
    if not isinstance(tensors, dict) or not tensors:
        return empty
    key_sizes: Dict[str, int] = {}
    for key, meta in tensors.items():
        if not isinstance(meta, dict):
            continue
        if 'size_bytes' in meta:
            sz = int(meta['size_bytes'])
        else:
            numel = 1
            for dim in meta.get('shape') or []:
                numel *= dim
            sz = numel * _dtype_width(meta['dtype'])
        key_sizes[key] = sz
    return _tally_block_keys(key_sizes)


def parse_blocks(container: Any, comp_name: str) -> Dict[str, Any]:
    """Parse transformer block sizes from local `.safetensors` headers (main `run` behavior)."""
    cache_path = container.cache_path
    if not cache_path:
        return {'blocks': {}, 'block_sizes': {}, 'non_block_keys': [], 'non_block_mb': 0}
    weights_path = cache_path / 'components' / comp_name / 'weights'
    shards = list(weights_path.glob('*.safetensors')) if weights_path.exists() else []
    if not shards:
        return {'blocks': {}, 'block_sizes': {}, 'non_block_keys': [], 'non_block_mb': 0}
    key_sizes: Dict[str, int] = {}
    for shard in shards:
        header = _read_safetensors_header(shard)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype_bytes = _dtype_width(meta["dtype"], safetensors=True)
            numel = 1
            for dim in meta.get("shape", []):
                numel *= dim
            key_sizes[key] = numel * dtype_bytes
    return _tally_block_keys(key_sizes)
