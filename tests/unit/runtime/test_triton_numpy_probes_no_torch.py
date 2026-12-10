"""Regression test for QA #2261 minor: Triton numpy probes must never import torch."""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch not installed (torch-lane sys.modules guard)",
)


def test_triton_numpy_probes_do_not_load_torch(tmp_path, monkeypatch):
    for mod_name in list(sys.modules):
        if mod_name == "torch" or mod_name.startswith("torch."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    from neurobrix import branch_door
    from neurobrix.core.runtime.graph_executor import GraphExecutor, _SAVED_INPUTS, _save_inputs_if_asked

    branch_door.choose("triton_sequential")
    _SAVED_INPUTS.discard(("probe_comp", "triton_sequential"))
    monkeypatch.setenv("NBX_SAVE_INPUTS", f"probe_comp:{tmp_path}")

    arr = np.zeros((2, 3), dtype=np.float32)
    _save_inputs_if_asked("probe_comp", {"x": arr}, "triton_sequential")
    assert "torch" not in sys.modules

    ex = object.__new__(GraphExecutor)
    ex.mode = "triton_sequential"
    fp = ex._value_fingerprint(arr)
    assert fp and "torch" not in sys.modules
