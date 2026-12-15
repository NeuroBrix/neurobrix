"""`MemoryManager.unload_weights` hands the weights to the library's release on a Triton run, and a release that FAILS
is raised, never swallowed: a table that could not release its pins keeps the unloaded weights in memory, which is the
defect the step exists to remove (deepseek-moe-16b streamed on the Mac, 2026-10-04: swap 3.4 -> 10.2 GB while the
second segment loaded). The step first landed inside `except Exception: pass`.

The pinned pointer tables are the library's: `nbxtensor.memory.release_weights` releases them and lets a failed release
raise (the library's own test, nbxtensor's `tests/test_releasing_a_weight_set_releases_the_pinned_pointer_tables.py`, pins
that half). This file pins the engine's half of the contract: on the Triton branch the unload reaches that release
through the branch's own device module (`neurobrix.triton.device_ops`, reached by the branch door since 2026-12-09),
whatever it raises reaches the caller, and a PyTorch-side unload never reaches the library.

What these tests would do if the code were wrong: an unload that skipped the library on a Triton run leaves `calls`
empty; an unload that caught the release's error does not raise; a PyTorch-side unload that reached the library fills
`calls`; an unload that imported the library in a run that never loaded it puts it in sys.modules."""
import sys
import types

import pytest

from neurobrix import branch_door
from neurobrix.core.memory.manager import MemoryManager


def _on_side(monkeypatch, side, release):
    """This process on `side`, with `release` as the library's `release_weights` the Triton branch's device module
    holds (the module imports `nbxtensor.memory` once, at its own import)."""
    import neurobrix.triton.device_ops as device_ops
    monkeypatch.setattr(branch_door, "side", lambda: side)
    monkeypatch.setattr(device_ops, "_nbx_memory", types.SimpleNamespace(release_weights=release))


def test_the_unload_hands_the_weights_to_the_library_release(monkeypatch):
    calls = []
    weights = {"w": object()}
    _on_side(monkeypatch, "triton", lambda table: calls.append(table) or True)
    MemoryManager.unload_weights(weights)
    assert calls == [weights]


def test_a_release_that_fails_is_raised(monkeypatch):
    def boom(_table):
        raise RuntimeError("a pin would not exit")
    _on_side(monkeypatch, "triton", boom)
    with pytest.raises(RuntimeError, match="a pin would not exit"):
        MemoryManager.unload_weights({})


def test_a_pytorch_side_unload_never_reaches_the_library(monkeypatch):
    calls = []
    _on_side(monkeypatch, "pytorch", lambda table: calls.append(table) or True)
    MemoryManager.unload_weights({})
    assert calls == []


def test_a_run_that_never_loaded_the_library_imports_nothing(monkeypatch):
    for name in [m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, "neurobrix.triton.moe", raising=False)
    MemoryManager.unload_weights({})
    assert "nbxtensor.tensor" not in sys.modules and "neurobrix.triton.moe" not in sys.modules
