"""A PyTorch run (compiled or sequential) reads every dtype rule - widths, promotion, operand rules, op classes - from
its own module (`neurobrix/pytorch/torch_dtypes`), never from the tensor library or the Triton branch (R34).

What this test does if the code is wrong:
1. a module of the compiled runtime's dtype path, or one both branches share, imports the tensor library, the Triton
   branch or the kernels package anywhere in its text (module top or inside a function): red, the line named;
2. a planner module of the PyTorch branch imports a dtype rule from them: red, the line named;
3. one of those runtime modules cannot be imported in a process where the tensor library, the Triton branch and the
   kernels package cannot be imported: red;
4. a module both branches share imports torch (the Triton branch would load it, R33): red;
5. the KV host tier's policy, which both branches' flows import, imports one branch's package to price a session
   chunk instead of taking the width reader from its caller: red, the line named.

Run: python -m pytest tests/unit/dtype/test_a_pytorch_run_reads_no_dtype_rule_from_the_other_branch.py
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"
PKG = SRC / "neurobrix"

#: the compiled runtime's dtype path and the modules both branches share: no import of the other branch at all
OTHER_BRANCH = ("nbxtensor", "neurobrix.triton", "neurobrix.kernels", "triton")
RUNTIME_MODULES = (
    "pytorch/torch_dtypes.py", "core/aten_names.py", "core/dtype/__init__.py", "core/dtype/built_island.py",
    "core/dtype/calibration.py", "core/dtype/config.py", "pytorch/core/dtype/converter.py", "core/dtype/drift.py",
    "pytorch/core/dtype/engine.py", "core/dtype/entry_width.py", "core/state/price.py",
)
#: of them, those the Triton branch imports too: no torch at their top (R33)
SHARED_MODULES = ("core/aten_names.py", "core/dtype/entry_width.py", "core/dtype/built_island.py", "core/state/price.py")

#: shared modules that take the branch's reader from their caller: no import of either branch's package
BRANCH_PACKAGES = ("neurobrix.pytorch", "neurobrix.triton")
CALLER_FED_MODULES = ("core/state/kv_tier.py", "core/state/price.py", "core/dtype/entry_width.py")

#: the PyTorch planner's modules that read a dtype rule: none from the tensor library or the Triton branch
DTYPE_RULE_SOURCES = ("nbxtensor.dtype", "nbxtensor.ops.launch_keys", "neurobrix.triton.dtype", "neurobrix.kernels")
PLANNER_MODULES = (
    "pytorch/prism/attention_scratch.py", "pytorch/prism/expert_topology.py", "pytorch/prism/layer_partition.py",
    "pytorch/prism/memory_estimator.py", "pytorch/prism/profiler.py", "pytorch/prism/runtime_widths.py",
    "pytorch/prism/served_prefill.py", "pytorch/prism/solver.py", "pytorch/prism/structure.py",
)


def _imports(path: Path, src: Path = SRC):
    """(line, dotted module[.name]) of every import in the file, wherever it is written."""
    package = ".".join(path.relative_to(src).with_suffix("").parts[:-1])
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = package.split(".")[:len(package.split(".")) - (node.level - 1)]
                base = ".".join(parent + ([base] if base else []))
            yield node.lineno, base
            for alias in node.names:
                yield node.lineno, f"{base}.{alias.name}"


def _reaches(path: Path, roots):
    return [f"{path.relative_to(SRC)}:{line}: {name}" for line, name in _imports(path)
            if any(name == root or name.startswith(root + ".") for root in roots)]


@pytest.mark.parametrize("rel", RUNTIME_MODULES)
def test_a_module_of_the_compiled_dtype_path_imports_nothing_of_the_other_branch(rel):
    assert _reaches(PKG / rel, OTHER_BRANCH) == []


@pytest.mark.parametrize("rel", PLANNER_MODULES)
def test_a_planner_module_reads_no_dtype_rule_from_the_other_branch(rel):
    assert _reaches(PKG / rel, DTYPE_RULE_SOURCES) == []


@pytest.mark.parametrize("rel", SHARED_MODULES)
def test_a_module_both_branches_share_imports_no_torch(rel):
    assert _reaches(PKG / rel, ("torch",)) == []


@pytest.mark.parametrize("rel", CALLER_FED_MODULES)
def test_a_shared_module_takes_the_width_reader_from_its_caller(rel):
    assert _reaches(PKG / rel, BRANCH_PACKAGES) == []


def test_the_scan_sees_an_import_written_inside_a_function(tmp_path):
    """Seen failing: the reader names a lazy import and a relative one."""
    module = tmp_path / "src" / "neurobrix" / "core" / "dtype" / "x.py"
    module.parent.mkdir(parents=True)
    module.write_text("def f():\n    from nbxtensor.dtype import itemsize\n    from ...kernels import classification\n")
    found = [name for _line, name in _imports(module, tmp_path / "src")]
    assert "nbxtensor.dtype.itemsize" in found and "neurobrix.kernels.classification" in found


_CHILD = r"""
import importlib, importlib.abc, sys
import neurobrix            # the package's own start-up, before the door closes
BLOCKED = ("nbxtensor", "neurobrix.triton", "neurobrix.kernels", "triton")
def blocked(name):
    return any(name == root or name.startswith(root + ".") for root in BLOCKED)
for name in [m for m in sys.modules if blocked(m)]:
    del sys.modules[name]
class Closed(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if blocked(name):   # absent, as a module not installed is: torch's start-up asks find_spec("triton")
            raise ModuleNotFoundError("CLOSED: " + name, name=name)
sys.meta_path.insert(0, Closed())
for module in sys.argv[1:]:
    importlib.import_module(module)
import torch
from neurobrix.pytorch.core.dtype.engine import DtypeEngine
from neurobrix.core.state.price import session_chunk_attention_bytes
from neurobrix.pytorch import torch_dtypes
engine = DtypeEngine(torch.float16)
assert engine.accumulation_dtype(torch.float16) == torch.float32
assert engine.storage_dtype(torch.float64) in (torch.float32, torch.float64)
assert session_chunk_attention_bytes(4, 8, "float16", "compiled", torch_dtypes.itemsize, masks=1) == 64
assert not [m for m in sys.modules if blocked(m)], [m for m in sys.modules if blocked(m)]
print("IMPORTED", len(sys.argv) - 1)
"""


def test_the_compiled_dtype_path_imports_with_the_other_branch_closed():
    modules = ["neurobrix." + rel[:-3].replace("/", ".").removesuffix(".__init__") for rel in RUNTIME_MODULES]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SRC)] + [p for p in sys.path if p]), CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([sys.executable, "-c", _CHILD, *modules], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    assert f"IMPORTED {len(modules)}" in done.stdout
