"""The PyTorch (--compiled) branch must run serve/daemon setup, KV host tier, and Prism
hardware profiling completely without `triton` installed (the default Windows install).
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _run_without_triton(snippet: str) -> subprocess.CompletedProcess:
    repo_src = str(Path(__file__).resolve().parents[3] / "src")
    extra_py = os.environ.get("PYTHONPATH", "")
    py_path = os.pathsep.join(p for p in (repo_src, extra_py) if p)
    prelude = """
import importlib.abc
import sys

class _BlockTriton(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockTriton())
sys.modules["triton"] = None
sys.modules["triton.language"] = None
"""
    env = {**os.environ, "PYTHONPATH": py_path}
    return subprocess.run([sys.executable, "-c", prelude + snippet], capture_output=True, text=True, env=env)


def test_compiled_serve_daemon_and_kv_tier_import_without_triton():
    proc = _run_without_triton("""
import types
from neurobrix import branch_door
from neurobrix.cli.commands.serve import _resolve_serve_mode
from neurobrix.serving.server import ServingDaemon
from neurobrix.core.state.kv_tier import KVTier
from nbxtensor.memory.kv_host_pages import HostPages

args = types.SimpleNamespace(compiled=True, sequential=False, triton=False, triton_sequential=False)
mode = _resolve_serve_mode(args)
assert mode == "compiled"
daemon = ServingDaemon("fake/model", hardware_id=None, mode=mode)
assert daemon._engine.mode == "compiled"
assert branch_door.side() == "pytorch"
assert KVTier is not None and HostPages is not None
print("SERVE_NO_TRITON_OK")
""")
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SERVE_NO_TRITON_OK" in proc.stdout


def test_compiled_prism_profiling_helpers_run_without_triton():
    proc = _run_without_triton("""
from neurobrix import branch_door
branch_door.choose("compiled")
from neurobrix.pytorch.prism import autodetect, facts_probe, kept_launch_facts, loader, solver
from nbxtensor.memory import chunk_rule
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import _configs

assert DeviceAllocator._stashed_hardware_profile() is None
assert DeviceAllocator._vmm_chunk_fact(0) == 0
assert callable(facts_probe.ruled_chunk)
assert callable(chunk_rule.vmm_chunk_bytes)
assert callable(_configs.active_vendor_profile)
assert callable(autodetect.runtime_card_facts)
assert callable(loader.launch_profile)
assert solver.PrismSolver is not None
print("PRISM_NO_TRITON_OK")
""")
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PRISM_NO_TRITON_OK" in proc.stdout
