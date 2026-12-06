"""Parse transformer block sizes from safetensors headers or `weights_index.json` without loading weights.

Every key's stored dtype is read through the ONE dtype table, by the reader the solver hands in (`dtypes`: the
solver's `_itemsize`, its `from_safetensors`, `canonical_name` and `itemsize`; an unknown dtype is refused by name),
and returned beside its size (`key_dtypes`): `zero3_window.held_blocks` prices each weight at the dtype its loader
HOLDS it in from it, on both paths alike. This brick holds no dtype table of its own and imports no tensor library."""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Dict, List

_BLOCK_PATTERNS = [
    r'^blocks?\.(\d+)\.', r'^layers?\.(\d+)\.',
    r'\.blocks?\.(\d+)\.', r'\.layers?\.(\d+)\.',
    r'^\w+_blocks?\.(\d+)\.', r'^\w+_layers?\.(\d+)\.',
]


def _empty() -> Dict[str, Any]:
    return {'blocks': {}, 'block_sizes': {}, 'non_block_keys': [], 'non_block_mb': 0}


def _read_safetensors_header(path: Path) -> Dict[str, Any]:
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header_bytes = f.read(header_size)
    return json.loads(header_bytes)


def _tally_block_keys(key_sizes: Dict[str, int], key_dtypes: Dict[str, str]) -> Dict[str, Any]:
    blocks: Dict[int, List[str]] = {}
    non_block_keys: List[str] = []
    for key in key_sizes:
        # the first block pattern the key matches names its block; none: a weight outside every block
        m = next(filter(None, (re.search(pattern, key) for pattern in _BLOCK_PATTERNS)), None)
        (blocks.setdefault(int(m.group(1)), []) if m else non_block_keys).append(key)
    block_sizes = {n: sum(key_sizes[k] for k in keys) / 1024**2 for n, keys in blocks.items()}
    non_block_mb = sum(key_sizes[k] for k in non_block_keys) / 1024**2
    return {
        'blocks': blocks,
        'block_sizes': block_sizes,
        'avg_block_mb': sum(block_sizes.values()) / len(block_sizes) if block_sizes else 0,
        'non_block_keys': non_block_keys,
        'non_block_mb': non_block_mb,
        'key_sizes': key_sizes,
        'key_dtypes': key_dtypes,
    }


def parse_blocks_from_index(container: Any, comp_name: str, dtypes: Any) -> Dict[str, Any]:
    """Parse transformer block sizes from `weights_index.json` on pre-download plan containers."""
    try:
        comp = container.get_component(comp_name)
    except (KeyError, AttributeError):
        return _empty()
    wi = getattr(comp, 'weights_index', None) or {}
    tensors = wi.get('tensors') if isinstance(wi, dict) else None
    if not isinstance(tensors, dict) or not tensors:
        return _empty()
    key_sizes: Dict[str, int] = {}
    key_dtypes: Dict[str, str] = {}
    for key, meta in tensors.items():
        if not isinstance(meta, dict):
            continue
        # its stored dtype: the tensor's, else the index's (`summarize_weights_index` reads it so); an unknown or
        # missing one is refused by name
        dtype = meta.get('dtype') or wi.get('dtype')
        if not dtype:
            raise ValueError(f"ZERO FALLBACK: weights_index of {comp_name!r} states no dtype for tensor {key!r}")
        key_dtypes[key] = dtypes.canonical_name(dtype)
        width = dtypes.itemsize(key_dtypes[key])
        key_sizes[key] = (int(meta['size_bytes']) if 'size_bytes' in meta
                          else math.prod(meta.get('shape') or []) * width)
    return _tally_block_keys(key_sizes, key_dtypes)


def parse_blocks(container: Any, comp_name: str, dtypes: Any) -> Dict[str, Any]:
    """Parse transformer block sizes from local `.safetensors` headers (main `run` behavior). A placement with no
    container behind it (a cell's) has no cache path: no blocks."""
    cache_path = getattr(container, 'cache_path', None)
    if not cache_path:
        return _empty()
    weights_path = Path(cache_path) / 'components' / comp_name / 'weights'
    shards = list(weights_path.glob('*.safetensors')) if weights_path.exists() else []
    if not shards:
        return _empty()
    key_sizes: Dict[str, int] = {}
    key_dtypes: Dict[str, str] = {}
    for shard in shards:
        for key, meta in _read_safetensors_header(shard).items():
            if key == "__metadata__":
                continue
            # its size from shape x width: the header's code -> the table's dtype -> its width (an unknown code is
            # refused); the stored dtype kept, the loader's held width is read from it (`_zero3_blocks`)
            key_dtypes[key] = dtypes.from_safetensors(meta["dtype"])
            key_sizes[key] = math.prod(meta.get("shape", [])) * dtypes.itemsize(key_dtypes[key])
    return _tally_block_keys(key_sizes, key_dtypes)
