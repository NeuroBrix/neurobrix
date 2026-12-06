"""Parity and isolation tests for PyTorch-side `oom_advice`, `device`, `compiled_sequence`, and `expert_files`."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from nbxtensor.memory.allocator import DeviceOOMError
from nbxtensor.memory.oom_advice import annotate as lib_annotate, what_would_have_fit as lib_what
from neurobrix.pytorch.oom_advice import annotate as pt_annotate, what_would_have_fit as pt_what

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
_GB = 1024 ** 3


def _oom(requested, free, total=16 * _GB):
    return DeviceOOMError(
        "GPU malloc failed",
        requested=requested,
        device_idx=0,
        live=8242 * 1024 * 1024,
        pool_cached=0,
        pool_blocks=0,
        driver_free=free,
        driver_total=total,
    )


@pytest.mark.parametrize("oom", [
    _oom(8589934592, 7598 * 1024 * 1024),
    _oom(10 * _GB, 3 * _GB),
    _oom(40 * _GB, 2 * _GB, total=16 * _GB),
    DeviceOOMError("GPU malloc failed", requested=8 * _GB, driver_free=None),
    _oom(8 * _GB, 0),
])
def test_pytorch_oom_advice_matches_library(oom):
    assert pt_what(oom) == lib_what(oom)
    assert pt_annotate("Failed at op x", oom) == lib_annotate("Failed at op x", oom)


def test_unrelated_exceptions_pass_through_untouched():
    err = ValueError("shape mismatch")
    assert pt_annotate("Failed at op x", err) == "Failed at op x"
    assert pt_annotate("Failed at op x", RuntimeError("CUDA out of memory")) == "Failed at op x"


def test_pytorch_oom_advice_and_device_import_with_all_nbxtensor_blocked():
    probe = """
import importlib.abc
import sys

class _BlockAllLib(importlib.abc.MetaPathFinder):
    def __init__(self, block_triton=False):
        self.block_triton = block_triton
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top == "nbxtensor" or fullname == "neurobrix.triton" or fullname.startswith("neurobrix.triton.") or fullname == "neurobrix.kernels" or fullname.startswith("neurobrix.kernels."):
            raise ImportError(f"blocked: {fullname}")
        if self.block_triton and top == "triton":
            raise ImportError(f"blocked: {fullname}")
        return None

blocker = _BlockAllLib(block_triton=False)
sys.meta_path.insert(0, blocker)
import torch
blocker.block_triton = True

from neurobrix.pytorch.oom_advice import annotate as _oom_annotate
from neurobrix.pytorch.device import set_torch_device
from neurobrix.pytorch import mapped_pages

class _OOM(RuntimeError):
    def __init__(self):
        super().__init__("oom")
        self.requested = 8 * 1024 ** 3
        self.driver_free = 3 * 1024 ** 3
        self.driver_total = 16 * 1024 ** 3
        self.shortfall = 5 * 1024 ** 3

msg = _oom_annotate("Failed at op x", _OOM())
assert "what would have fit:" in msg and "3 bands" in msg, msg
set_torch_device(torch.device("cpu"))
set_torch_device(0)
assert isinstance(mapped_pages.ShardMaps(), mapped_pages.ShardMaps)
assert "nbxtensor" not in sys.modules
assert "triton" not in sys.modules
print("PYTORCH_HELPERS_OK")
"""
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "PYTORCH_HELPERS_OK" in proc.stdout


def test_compiled_sequence_and_expert_files_compiled_path_avoid_moved_library_modules():
    for rel in (
        "src/neurobrix/core/runtime/graph/compiled_sequence.py",
        "src/neurobrix/pytorch/oom_advice.py",
        "src/neurobrix/pytorch/device.py",
    ):
        tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("nbxtensor", "neurobrix.kernels", "neurobrix.triton")), (rel, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("nbxtensor", "neurobrix.kernels", "neurobrix.triton")), (rel, alias.name)

    probe = """
import importlib.abc
import sys

class _Block(importlib.abc.MetaPathFinder):
    def __init__(self, block_triton=False):
        self.block_triton = block_triton
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("nbxtensor.memory", "nbxtensor.backend", "nbxtensor.io", "nbxtensor.ops", "nbxtensor.host", "nbxtensor.terminal", "nbxtensor.dtype.nbx_dtype", "neurobrix.kernels", "neurobrix.triton")):
            raise ImportError(f"blocked: {fullname}")
        if self.block_triton and fullname.split(".")[0] == "triton":
            raise ImportError(f"blocked: {fullname}")
        return None

blocker = _Block(block_triton=False)
sys.meta_path.insert(0, blocker)
import torch
blocker.block_triton = True

from neurobrix.core.runtime.graph.compiled_sequence import CompiledSequence, _oom_annotate, _set_torch_device
from neurobrix.core.runtime import expert_files

held = expert_files.held_dtype("bfloat16", "float16", "compiled")
assert held.name == "float16"
assert expert_files.is_stored_in_held_dtype("float16", "float16", "compiled") is True
assert expert_files.is_stored_in_held_dtype("bfloat16", "float16", "compiled") is False
import importlib.util as _ilu, os as _os
_es_path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(expert_files.__file__))), "pytorch", "strategies", "expert_store.py")
_es_spec = _ilu.spec_from_file_location("_isolated_expert_store", _es_path)
_es_mod = _ilu.module_from_spec(_es_spec)
_es_spec.loader.exec_module(_es_mod)
expert_file_view_builder = _es_mod.expert_file_view_builder
_vb, _note = expert_file_view_builder(torch.float16)
held_as, _build, _access = _vb()
assert held_as("BF16") == "F16"
assert held_as("F16") == "F16"
assert "nbxtensor.dtype.nbx_dtype" not in sys.modules
assert "nbxtensor.memory" not in sys.modules
assert "nbxtensor.io" not in sys.modules
assert "neurobrix.kernels" not in sys.modules
print("COMPILED_PATH_OK")
"""
    env = {"PYTHONPATH": f"/tmp/nbxt_26c475c/src:{SRC}", "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "COMPILED_PATH_OK" in proc.stdout


def test_import_neurobrix_and_compiled_door_load_no_nbxtensor_while_triton_install_is_idempotent():
    probe = """
import sys
import neurobrix
from neurobrix import branch_door

assert "nbxtensor" not in sys.modules
assert branch_door.choose("compiled") == "pytorch"
assert "nbxtensor" not in sys.modules

branch_door._CHOSEN[0] = None
assert branch_door.choose("triton") == "triton"
assert "nbxtensor" in sys.modules

import neurobrix._nbxtensor_host as host
assert host._INSTALLED is True
calls = []
import nbxtensor.host
orig_provide = nbxtensor.host.provide
nbxtensor.host.provide = lambda *a, **kw: (calls.append(a), orig_provide(*a, **kw))[-1]
host.install()
assert calls == []
host._INSTALLED = False
host.install()
assert len(calls) == 1
print("HOST_IDEMPOTENT_OK")
"""
    env = {"PYTHONPATH": f"/tmp/nbxt_26c475c/src:{SRC}", "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "HOST_IDEMPOTENT_OK" in proc.stdout



def test_pytorch_mapped_pages_matches_library(tmp_path):
    import mmap
    import torch
    from nbxtensor.io import mapped_shards as lib_shards
    from neurobrix.pytorch import mapped_pages as pt_pages

    assert pt_pages.can_drop_pages() == lib_shards.can_drop_pages()
    shard = tmp_path / "weights.bin"
    shard.write_bytes(b"\x00" * 8192)

    m_pt = pt_pages.ShardMaps(mmap.ACCESS_COPY)
    m_lib = lib_shards.ShardMaps(mmap.ACCESS_COPY)
    t = torch.empty(16, dtype=torch.float32)
    m_pt.note(t, str(shard), 0, 64)
    m_lib.note(t, str(shard), 0, 64)
    assert len(m_pt) == len(m_lib) == 1
    assert m_pt.give_back(t) == m_lib.give_back(t)
