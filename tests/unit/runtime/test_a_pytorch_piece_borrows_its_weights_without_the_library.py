"""A PyTorch layer-streaming piece borrows the weights its base already holds without loading the tensor library.

`GraphExecutor._borrow` asks `_held_as` under which name the lender holds each key the piece loads. A key the lender
does not hold under its own name may be one leaf of an encoded build (`.qweight` / `.scales` / `.qmins`), which the
library assembles into one tensor (`nbxtensor.quant.quantized_tensor.STORAGE_LEAVES`). Encoded builds run on the
Triton engine only, so a PyTorch run (`--compiled`, `--sequential`) answers "not held" before that import (red line 34:
no nbxtensor on a PyTorch path). Reached by `pytorch/strategies/layer_streaming` (`_borrow_from` -> `_borrow` ->
`_load_weights_native`, and `load_flow_read_weights`).

What this test does if the code is wrong: a child process where nbxtensor and neurobrix.triton cannot be imported
borrows on the PyTorch path a key its base does not hold; the import of the library fails the child.

Run: CUDA_VISIBLE_DEVICES= python -m pytest -q tests/unit/runtime/test_a_pytorch_piece_borrows_its_weights_without_the_library.py
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"

#: `import neurobrix` itself still registers the engine's hooks on the library (`_nbxtensor_host.install`, its own
#: row): the child takes that package import first and refuses every library module the borrow would load beyond it
_CHILD = r"""
import sys
import neurobrix
before = {m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor.")}
class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name == "nbxtensor" or name.startswith("nbxtensor.") or name.startswith("neurobrix.triton"):
            raise ImportError("refused on a PyTorch path: " + name)
        return None
sys.meta_path.insert(0, Refuse())
from neurobrix.core.runtime.graph_executor import GraphExecutor
lender = {"head.weight": object(), "norm.weight": object()}
piece = GraphExecutor.__new__(GraphExecutor)
piece.mode = sys.argv[1]
piece._borrow_from = type("Base", (), {"_weights": lender})()
keep, taken = piece._borrow({"norm.weight", "block.0.w.weight", "head.qweight"})
assert keep == {"block.0.w.weight", "head.qweight"}, keep
assert set(taken) == {"norm.weight"}, taken
assert {m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor.")} == before
print("OK")
"""


@pytest.mark.parametrize("mode", ["compiled", "sequential"])
def test_a_pytorch_piece_borrows_without_loading_the_library(mode):
    out = subprocess.run([sys.executable, "-c", _CHILD, mode], capture_output=True, text=True, timeout=300,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                              "PYTHONPATH": os.pathsep.join(p for p in (str(SRC), os.environ.get("PYTHONPATH")) if p)})
    assert out.returncode == 0 and out.stdout.strip().endswith("OK"), out.stderr[-3000:]
