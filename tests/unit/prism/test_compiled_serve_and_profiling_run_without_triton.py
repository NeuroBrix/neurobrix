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


def test_compiled_prism_modules_import_without_triton():
    proc = _run_without_triton("""
from neurobrix import branch_door
branch_door.choose("compiled")
from neurobrix.pytorch.prism import autodetect, facts_probe, kept_launch_facts, loader, solver
from nbxtensor.memory import chunk_rule
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import _configs

assert DeviceAllocator._stashed_hardware_profile() is None
assert DeviceAllocator._vmm_chunk_fact(0) == 0
assert facts_probe is not None and kept_launch_facts is not None
assert chunk_rule is not None and _configs is not None
assert autodetect is not None and loader is not None
assert solver.PrismSolver is not None
print("PRISM_IMPORT_NO_TRITON_OK")
""")
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PRISM_IMPORT_NO_TRITON_OK" in proc.stdout


def test_compiled_prism_profiling_helpers_run_without_triton():
    proc = _run_without_triton("""
from pathlib import Path
import tempfile
import yaml

from neurobrix import branch_door
branch_door.choose("compiled")
from neurobrix.pytorch.prism import autodetect, loader
from nbxtensor.backend import process_memory as pm

# 1. Invoke autodetect.runtime_card_facts with controlled measure_runtime_context
seen_indices = []
orig_measure = pm.measure_runtime_context
def _fake_measure_runtime_context(index: int):
    seen_indices.append(index)
    return (12 * 1024 * 1024 * 1024, 320 * 1024 * 1024)

pm.measure_runtime_context = _fake_measure_runtime_context
try:
    facts = autodetect.runtime_card_facts(0)
finally:
    pm.measure_runtime_context = orig_measure

assert seen_indices == [0]
assert facts == {"runtime_total_mb": 12288, "runtime_context_mb": 320}, facts

# 2. Invoke loader.launch_profile with a controlled YAML profile and ensure_measured_facts stub
ensure_calls = []
orig_profile_path = loader.profile_path
orig_ensure = autodetect.ensure_measured_facts
with tempfile.TemporaryDirectory() as tmpdir:
    prof_file = Path(tmpdir) / "synthetic_ada_12g.yaml"
    prof_file.write_text(
        yaml.safe_dump({
            "id": "synthetic_ada_12g",
            "name": "Synthetic Ada 12GB",
            "host": {"ram_mb": 32768, "cpu_cores": 8},
            "devices": [{
                "index": 0,
                "name": "Synthetic Ada 12GB",
                "memory_mb": 12288,
                "compute_capability": "8.9",
                "architecture": "ada",
                "brand": "nvidia",
                "supports_dtypes": ["float16", "bfloat16", "float32"],
            }],
        }),
        encoding="utf-8",
    )
    loader.profile_path = lambda hw_id: prof_file
    autodetect.ensure_measured_facts = lambda hw_id, engine, container_dir=None: ensure_calls.append(
        (hw_id, engine, container_dir)
    )
    try:
        profile = loader.launch_profile("synthetic_ada_12g", "compiled")
    finally:
        loader.profile_path = orig_profile_path
        autodetect.ensure_measured_facts = orig_ensure

assert autodetect.ACTIVE_HARDWARE_ID == "synthetic_ada_12g"
assert ensure_calls == [("synthetic_ada_12g", "compiled", None)], ensure_calls
assert profile.id == "synthetic_ada_12g"
assert profile.devices[0].name == "Synthetic Ada 12GB"
assert len(profile.devices) == 1
assert profile.devices[0].memory_mb == 12288
assert profile.devices[0].architecture == "ada"
print("PRISM_NO_TRITON_OK")
""")
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PRISM_NO_TRITON_OK" in proc.stdout
