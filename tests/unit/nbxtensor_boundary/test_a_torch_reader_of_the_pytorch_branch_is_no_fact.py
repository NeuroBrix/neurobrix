"""A torch reader of the PyTorch branch is the fact's torch twin, not the fact recomputed (red line R34, qa 1808f).

The PyTorch branch never reaches nbxtensor (R34), so a fact it needs is read from torch itself: the PyTorch solver hands
its block parser `pytorch/torch_dtypes.py`, whose `itemsize` is a weight's width from `torch.dtype.itemsize`. The fact
rule read that definition as the library's `itemsize` recomputed. A module under `pytorch/` that imports torch and
never nbxtensor is a TORCH READER (`engine_slim_scan._torch_branch_reader`); one that also imports nbxtensor, one that
imports no torch, and any module outside `pytorch/` keep the fact rule.

What would this file do if the rule were wrong? No rule: the torch reader's `itemsize` is a finding (RED). Too wide:
the same definition beside an nbxtensor import, without torch, or outside `pytorch/` is no longer found (RED)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

_DEF = "def itemsize(dtype):\n    width = {'a': 1}.get(str(dtype), 2)\n    return width * 1 + 0\n"


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _facts(tmp_path: Path) -> set:
    lib, repo = tmp_path / "lib" / "nbxtensor", tmp_path / "repo"
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(lib, "dtype/__init__.py", "")
    # the engine's body (ruling 07/12: a fact finding is the same name AND the same body)
    _write(lib, "dtype/itemsize.py", _DEF)
    for rel, head in (("pytorch/torch_dtypes.py", "import torch\n"),
                      ("pytorch/mixed.py", "import torch\nimport nbxtensor.dtype\n"),
                      ("pytorch/plain.py", "import json\n"),
                      ("runtime/widths.py", "import torch\n")):
        _write(repo, f"src/neurobrix/{rel}", head + "\n\n" + _DEF + "\n\ndef entry():\n    return itemsize('a')\n")
    return {(p, s) for k, p, s, _ in S.scan(repo, lib) if k == "fact"}


def test_a_torch_reader_of_the_pytorch_branch_is_no_fact(tmp_path):
    assert ("src/neurobrix/pytorch/torch_dtypes.py", "itemsize") not in _facts(tmp_path)


def test_a_pytorch_module_reaching_the_library_or_no_torch_and_any_other_module_keep_the_rule(tmp_path):
    facts = _facts(tmp_path)
    for rel in ("pytorch/mixed.py", "pytorch/plain.py", "runtime/widths.py"):
        assert (f"src/neurobrix/{rel}", "itemsize") in facts, rel
