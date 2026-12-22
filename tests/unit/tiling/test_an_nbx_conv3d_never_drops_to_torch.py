"""A chunked rank-5 convolution of a Tensor runs the Triton branch's wrapper or fails by name: an import that fails
there is raised, never answered by the torch path below it (`tiling_engine.conv3d_chunked` caught ImportError and
fell through to F.conv3d on the Tensor - a silent fallback, and torch on the Triton branch).

What this test would do if the code were wrong: the ImportError swallowed - the torch path runs (or fails with a
torch error) instead of the import error (red). The Tensors are allocated on the device (`from_numpy`): with no card
the test is a skip (tests/_no_device.py).

The import is blocked where the engine reads it: the public name `nbxtensor.nn.functional.conv3d_chunked` is taken
away, so the engine's own import line fails."""
import numpy as np
import pytest


def test_a_failing_triton_import_is_raised_not_answered_by_torch(monkeypatch):
    from nbxtensor import Tensor
    from neurobrix.triton.core.module import tiling_engine as TE
    x = Tensor.from_numpy(np.zeros((1, 2, 3, 4, 4), dtype=np.float32))
    w = Tensor.from_numpy(np.zeros((2, 2, 1, 1, 1), dtype=np.float32))
    import nbxtensor.nn.functional as F
    monkeypatch.delattr(F, "conv3d_chunked")      # the engine's import of it now fails
    with pytest.raises(ImportError):
        TE.conv3d_chunked(x, w)
