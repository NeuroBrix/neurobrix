"""Pre-choice CLI errors must not import neurobrix.triton or nbxtensor."""
from __future__ import annotations

import os
import subprocess
import sys


def test_cli_fail_without_chosen_branch_leaves_triton_and_nbxtensor_unloaded():
    code = """
import sys
from neurobrix import branch_door, cli

assert branch_door.chosen() is None
try:
    cli.fail(ValueError("boom"))
except SystemExit as exc:
    assert exc.code == 1
else:
    raise AssertionError("cli.fail did not exit(1)")

assert "nbxtensor" not in sys.modules, "nbxtensor was imported"
assert "nbxtensor.tuning" not in sys.modules, "nbxtensor.tuning was imported"
assert "neurobrix.triton" not in sys.modules, "neurobrix.triton was imported"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
