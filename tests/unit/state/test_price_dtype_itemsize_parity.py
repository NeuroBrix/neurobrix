"""Drift and isolation tests for core/state/price.py dtype byte-width table."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nbxtensor.dtype import itemsize as lib_itemsize
from nbxtensor.dtype.nbx_dtype import NBXDtype
from neurobrix.core.state import price

REPO = Path(__file__).resolve().parents[3]


def test_price_dtype_widths_match_library_across_all_known_dtypes():
    lib_table = lib_itemsize.itemsize_table()
    assert set(price._DTYPE_BYTES) == set(lib_table)
    for name in lib_itemsize.known_dtypes():
        assert price._dtype_bytes(name) == lib_itemsize.itemsize(name)
        assert price._dtype_bytes(f"torch.{name}") == lib_itemsize.itemsize(f"torch.{name}")
        nbx_member = getattr(NBXDtype, "bool_" if name == "bool" else name, None)
        if nbx_member is not None:
            assert price._dtype_bytes(nbx_member) == lib_itemsize.itemsize(nbx_member)
        torch_dt = getattr(torch, name, None)
        if isinstance(torch_dt, torch.dtype):
            assert price._dtype_bytes(torch_dt) == lib_itemsize.itemsize(torch_dt)


def test_price_dtype_widths_refuse_unknown_and_invalid_types():
    for bad in ("int4-g128-asym", "unknown_dtype"):
        with pytest.raises(ValueError):
            price._dtype_bytes(bad)
    with pytest.raises(TypeError):
        price._dtype_bytes(123)


def test_price_imports_without_torch_or_nbxtensor():
    script = """
import importlib.abc
import sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockTorch())
import neurobrix
pre_nbxt = {k for k in sys.modules if k == "nbxtensor" or k.startswith("nbxtensor.")}

class _BlockNbxt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == "nbxtensor" or fullname.startswith("nbxtensor.")) and fullname not in pre_nbxt:
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockNbxt())
from neurobrix.core.state.price import kv_token_bytes, paged_cache_params, session_chunk_attention_bytes
assert kv_token_bytes({"layers": 2, "kv_heads": 4, "k_dim": 8, "v_dim": 8}, "bfloat16", 1) == 2 * 4 * 16 * 2
assert paged_cache_params(4, 8, 8, "float16", {"state_page_granule_bytes": 4096, "async_release": False}, 10**6, [8, 16]) == (32, False)
assert session_chunk_attention_bytes(16, 64, "bfloat16", "compiled") == 16 * 64 * 2
assert session_chunk_attention_bytes(16, 64, "bfloat16", "triton") == 16 * 64 * 4
print("OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK" in proc.stdout
