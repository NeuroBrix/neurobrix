"""Subprocess & unit tests for #3523: arena_probe binds branch_door before core imports."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_pytorch_arena_probe_reloads_binds_pytorch_and_never_imports_nbxtensor():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    code = (
        "import sys\n"
        "from neurobrix import branch_door\n"
        "from neurobrix.pytorch.prism import arena_probe\n"
        "assert branch_door.chosen() is None\n"
        "try:\n"
        "    arena_probe.reloads(\"/nonexistent/container\", \"comp\", \"hw\", \"compiled\")\n"
        "except Exception:\n"
        "    pass\n"
        "assert branch_door.side() == \"pytorch\", f\"got {branch_door.side()!r}\"\n"
        "assert \"nbxtensor\" not in sys.modules, \"nbxtensor leaked into pytorch arena_probe!\"\n"
        "assert not any(m == \"neurobrix.triton\" or m.startswith(\"neurobrix.triton.\") for m in sys.modules), \"triton leaked!\"\n"
        "print(\"OK_PYTORCH_ARENA_PROBE_ISOLATED\")\n"
    )
    src_dir = str(Path(__file__).resolve().parents[3] / "src")
    env = dict(os.environ, PYTHONPATH=src_dir + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, f"stderr={r.stderr}\nstdout={r.stdout}"
    assert "OK_PYTORCH_ARENA_PROBE_ISOLATED" in r.stdout


def test_triton_arena_probe_measure_binds_triton_without_torch():
    code = (
        "import sys\n"
        "from neurobrix import branch_door\n"
        "from neurobrix.triton.prism import arena_probe\n"
        "try:\n"
        "    arena_probe.measure(\"/nonexistent/container\", \"comp\", \"hw\", 1)\n"
        "except Exception:\n"
        "    pass\n"
        "assert branch_door.side() == \"triton\", f\"got {branch_door.side()!r}\"\n"
        "assert \"torch\" not in sys.modules, \"torch leaked into triton arena_probe!\"\n"
        "print(\"OK_TRITON_ARENA_PROBE_ISOLATED\")\n"
    )
    src_dir = str(Path(__file__).resolve().parents[3] / "src")
    env = dict(os.environ, PYTHONPATH=src_dir + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, f"stderr={r.stderr}\nstdout={r.stdout}"
    assert "OK_TRITON_ARENA_PROBE_ISOLATED" in r.stdout
