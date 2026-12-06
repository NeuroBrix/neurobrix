"""A torch reader of the PyTorch branch holding a body the library also holds is the library's torch twin, not a
duplicate (red line R34).

The PyTorch branch never reaches nbxtensor (R34): `pytorch/prism/hardware_facts.py` resolves a vendor-file key by its
own twin of the library's `device_files.merged`, and reads a dotted key of a device description with a three-line walk
the library writes as `device_files._at`. The duplicate rule read that walk as the library's body copied into the
engine; the one cure it asks (import the library's) is the one R34 forbids. A module under `pytorch/` that imports torch
and never nbxtensor is a TORCH READER (`engine_slim_scan._torch_branch_reader`, the fact rule's reading): a body of one
that ONLY the library also holds is no duplicate when a test imports both modules, the drift test holding them equal
(`engine_slim_scan._r34_twin`, the one R34 TWIN rule). The same body held by another engine function stays a duplicate
(the engine can share it), and a module that also imports nbxtensor, has no drift test, or lives outside `pytorch/`
keeps the rule whole.

What would this file do if the rule were wrong? No rule: the torch reader's walk is a duplicate of the library's (RED).
Too wide: the same walk beside an nbxtensor import, without a drift test, outside `pytorch/`, or in a torch reader that
another engine module also holds, is no longer found (RED)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

_WALK = ("def {name}(desc, dotted):\n"
         "    node = desc\n"
         "    for part in dotted.split('.'):\n"
         "        if not isinstance(node, dict) or part not in node:\n"
         "            return False, None\n"
         "        node = node[part]\n"
         "    return True, node\n")


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _module(head: str, name: str) -> str:
    return head + "\n\n" + _WALK.format(name=name) + f"\n\ndef entry():\n    return {name}({{}}, 'a.b')\n"


def _duplicates(root: Path, modules, drift=()) -> set:
    """The duplicate findings of a repository holding `modules` ({engine path under src/neurobrix: its imports}), each
    defining the walk, beside a library holding it as `backend/device_files._at`; `drift` names the engine paths a test
    under `tests/` imports beside the library's module (the drift test)."""
    lib, repo = root / "lib" / "nbxtensor", root / "repo"
    for n, rel in enumerate(drift):
        mod = "neurobrix." + rel[:-3].replace("/", ".")
        _write(repo, f"tests/test_drift_{n}.py", f"import {mod}\nimport nbxtensor.backend.device_files\n")
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(lib, "backend/__init__.py", "")
    _write(lib, "backend/device_files.py", _WALK.format(name="_at") + "\n\ndef use():\n    return _at({}, 'a')\n")
    for rel, head in modules.items():
        _write(repo, f"src/neurobrix/{rel}", _module(head, "_value"))
    return {(p, s) for k, p, s, _ in S.scan(repo, lib) if k == "duplicate"}


READER = "pytorch/prism/facts.py"


def test_a_torch_reader_s_body_only_the_library_holds_is_no_duplicate(tmp_path):
    found = _duplicates(tmp_path, {READER: "import torch\n"}, drift=(READER,))
    assert (f"src/neurobrix/{READER}", "_value") not in found, found


def test_a_torch_reader_without_a_drift_test_keeps_the_rule(tmp_path):
    found = _duplicates(tmp_path, {READER: "import torch\n"})
    assert (f"src/neurobrix/{READER}", "_value") in found, found


def test_a_body_the_engine_holds_elsewhere_and_every_other_module_keep_the_rule(tmp_path):
    for n, (rel, head) in enumerate((("pytorch/prism/mixed.py", "import torch\nimport nbxtensor.backend\n"),
                                     ("core/config/contract.py", "import torch\n"))):
        assert (f"src/neurobrix/{rel}", "_value") in _duplicates(tmp_path / str(n), {rel: head}, drift=(rel,)), rel
    shared = _duplicates(tmp_path / "shared", {READER: "import torch\n", "pytorch/prism/other.py": "import torch\n"},
                         drift=(READER, "pytorch/prism/other.py"))
    assert (f"src/neurobrix/{READER}", "_value") in shared, shared


def test_a_pytorch_module_without_torch_held_by_a_drift_test_is_the_same_twin(tmp_path):
    """The PyTorch branch's own tables of pure arithmetic (its tiling sizes) import no torch: the rule reads the drift
    test and the absent nbxtensor import, not a torch import."""
    plain = "pytorch/prism/plain.py"
    assert (f"src/neurobrix/{plain}", "_value") not in _duplicates(tmp_path, {plain: "import json\n"}, drift=(plain,))
