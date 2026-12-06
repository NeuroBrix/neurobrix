"""Parse transformer block sizes from safetensors headers or `weights_index.json` without loading weights."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any, Dict, List

from nbxtensor.dtype.itemsize import from_safetensors, itemsize

_BLOCK_PATTERNS = [
    r'^blocks?\.(\d+)\.', r'^layers?\.(\d+)\.',
    r'\.blocks?\.(\d+)\.', r'\.layers?\.(\d+)\.',
    r'^\w+_blocks?\.(\d+)\.', r'^\w+_layers?\.(\d+)\.',
]


def _dtype_width(dtype: str, *, safetensors: bool = False) -> int:
    return itemsize(from_safetensors(dtype) if safetensors else dtype)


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
