"""Verify PyTorch/common engine modules import without `nbxtensor`, `neurobrix.triton`, `neurobrix.kernels`, or `triton`."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tools.rl4_import_without_triton import discover_modules, run_stripped_copy
from tests.unit.child_env import child_env

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
TOOL = REPO / "tools" / "rl4_import_without_triton.py"

COMMON_AND_PYTORCH_UNHOOKED_MODULES = [
    "neurobrix",
    "neurobrix.branch_door",
    "neurobrix.cli",
    "neurobrix.cli.terminal",
    "neurobrix.serving.session",
    "neurobrix.core.state.kv_session",
    "neurobrix.core.state.kv_tier",
    "neurobrix.core.state.price",
    "neurobrix.core.flow.shared_steps",
    "neurobrix.core.flow.speech",
    "neurobrix.core.flow.speech_cfm",
    "neurobrix.core.flow.image_gen",
    "neurobrix.core.runtime.expert_files",
    "neurobrix.core.runtime.symbols",
    "neurobrix.pytorch.device",
    "neurobrix.pytorch.kv_host_tier",
    "neurobrix.pytorch.kv_session",
    "neurobrix.pytorch.mapped_pages",
    "neurobrix.pytorch.seeded_draw",
]


def test_discovered_module_list_covers_pytorch_and_common_packages():
    names = discover_modules(SRC)
    assert "neurobrix.pytorch.device" in names
    assert "neurobrix.cli" in names
    assert "neurobrix.serving.session" in names
    assert all(not n.startswith(("neurobrix.triton", "neurobrix.kernels")) for n in names)


def test_unhooked_modules_import_in_stripped_tree_without_nbxtensor_triton_or_kernels():
    proc = run_stripped_copy(SRC, COMMON_AND_PYTORCH_UNHOOKED_MODULES, [])
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr[-3000:]}"
    n = len(COMMON_AND_PYTORCH_UNHOOKED_MODULES)
    assert f"{n}/{n} imported without nbxtensor/triton/kernels; leaked=0" in proc.stdout, proc.stdout


def test_the_reverse_walk_is_seen_failing_on_an_nbxtensor_importer(tmp_path):
    pkg = tmp_path / "rl4probe"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "good.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "bad_nbx.py").write_text(textwrap.dedent("""
        import nbxtensor  # forbidden on the PyTorch path
    """), encoding="utf-8")
    env = child_env({"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""})
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--in-place", "--src", str(tmp_path), "rl4probe.good", "rl4probe.bad_nbx"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 1, proc.stdout
    assert "FAIL rl4probe.bad_nbx" in proc.stdout, proc.stdout
    assert "1/2 imported without nbxtensor/triton/kernels" in proc.stdout, proc.stdout


def test_a_probe_is_a_reach_from_an_engine_file_and_none_from_torch(tmp_path):
    """torch 2.14 asks `importlib.util.find_spec("triton")` at its own start-up (an availability question that imports
    nothing): the walk reads that as the module not installed, never as a reach. The same question asked by a file of
    the walked tree is a reach, and named."""
    pkg = tmp_path / "rl4probe"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "asks.py").write_text("import importlib.util\nFOUND = importlib.util.find_spec('triton')\n", encoding="utf-8")
    (pkg / "torch_user.py").write_text("import torch\n", encoding="utf-8")
    env = child_env({"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": ""})

    def run(*names):
        return subprocess.run([sys.executable, str(TOOL), "--in-place", "--src", str(tmp_path), *names],
                              capture_output=True, text=True, env=env, check=False)
    asks = run("rl4probe.asks")
    assert asks.returncode == 1 and "LEAKED blocked modules in sys.modules: ['triton']" in asks.stdout, asks.stdout
    pytest.importorskip("torch")
    torch_user = run("rl4probe.torch_user")
    assert torch_user.returncode == 0 and "1/1 imported without nbxtensor/triton/kernels; leaked=0" in torch_user.stdout, \
        torch_user.stdout + torch_user.stderr[-2000:]
