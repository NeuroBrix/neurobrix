"""Isolation and parity tests for PyTorch-side `device`, `compiled_sequence`, `mapped_pages`, and `expert_files`."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.unit.child_env import child_env

REPO = Path(__file__).resolve().parents[3]


def test_pytorch_device_and_mapped_pages_import_with_all_nbxtensor_blocked():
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

from neurobrix.pytorch.device import set_torch_device
from neurobrix.pytorch import mapped_pages

import os as _env_os
set_torch_device(torch.device("cpu"))
seen_devices = []
orig_set_device = torch.cuda.set_device
orig_backend = _env_os.environ.get("NBX_GPU_BACKEND")
torch.cuda.set_device = lambda dev: seen_devices.append(dev)
try:
    _env_os.environ["NBX_GPU_BACKEND"] = "cpu"
    set_torch_device(0)
    assert seen_devices == []
    _env_os.environ["NBX_GPU_BACKEND"] = "cuda"
    set_torch_device(0)
    assert seen_devices == [0]
finally:
    torch.cuda.set_device = orig_set_device
    if orig_backend is None:
        _env_os.environ.pop("NBX_GPU_BACKEND", None)
    else:
        _env_os.environ["NBX_GPU_BACKEND"] = orig_backend
assert isinstance(mapped_pages.ShardMaps(), mapped_pages.ShardMaps)
assert "nbxtensor" not in sys.modules
assert "triton" not in sys.modules
print("PYTORCH_HELPERS_OK")
"""
    env = child_env({"PYTHONPATH": os.pathsep.join(sys.path), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""})
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "PYTORCH_HELPERS_OK" in proc.stdout


def test_compiled_sequence_and_expert_files_compiled_path_avoid_moved_library_modules():
    for rel in (
        "src/neurobrix/pytorch/core/runtime/graph/compiled_sequence.py",
        "src/neurobrix/pytorch/device.py",
        "src/neurobrix/pytorch/mapped_pages.py",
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

from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence, _set_torch_device
from neurobrix.core.runtime import expert_files

assert CompiledSequence is not None
assert callable(_set_torch_device)
import importlib.util as _ilu, os as _os
_es_path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(expert_files.__file__))), "pytorch", "strategies", "expert_store.py")
_es_spec = _ilu.spec_from_file_location("_isolated_expert_store", _es_path)
_es_mod = _ilu.module_from_spec(_es_spec)
_es_spec.loader.exec_module(_es_mod)
_dr = _es_mod.expert_dtype_reader()
held = expert_files.held_dtype("bfloat16", "float16", _dr)
assert _dr.name(held) == "float16"
assert expert_files.is_stored_in_held_dtype("float16", "float16", _dr) is True
assert expert_files.is_stored_in_held_dtype("bfloat16", "float16", _dr) is False
expert_file_view_builder = _es_mod.expert_file_view_builder
import mmap as _mmap
_vb, _note = expert_file_view_builder(torch.float16)
if hasattr(_mmap.mmap, "madvise"):
    held_as, _build, _access, _shard_maps = _vb()
    assert held_as("BF16") == "F16"
    assert held_as("F16") == "F16"
else:
    try:
        _vb()
    except RuntimeError as exc:
        assert "ZERO FALLBACK" in str(exc)
    else:
        raise AssertionError("expected ZERO FALLBACK when mmap.madvise is unavailable")
assert "nbxtensor.dtype.nbx_dtype" not in sys.modules
assert "nbxtensor.memory" not in sys.modules
assert "nbxtensor.io" not in sys.modules
assert "neurobrix.kernels" not in sys.modules
print("COMPILED_PATH_OK")
"""
    env = child_env({"PYTHONPATH": os.pathsep.join(sys.path), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""})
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

import neurobrix.triton._nbxtensor_host as host
assert host._INSTALLED is True
calls = []
from nbxtensor.tuning import autotune_settings
_ats = autotune_settings()
orig_set_store = _ats.set_store
_ats.set_store = lambda *a, **kw: (calls.append(a), orig_set_store(*a, **kw))[-1]
host.install()
assert calls == []
host._INSTALLED = False
host.install()
assert len(calls) == 1
print("HOST_IDEMPOTENT_OK")
"""
    env = child_env({"PYTHONPATH": os.pathsep.join(sys.path), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""})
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
    if pt_pages.can_drop_pages():
        assert m_pt.give_back(t) == m_lib.give_back(t)
    else:
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            m_pt.give_back(t)
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            m_lib.give_back(t)

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        m_pt.note(object(), str(shard), 0, 64)
