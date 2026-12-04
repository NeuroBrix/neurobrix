"""No engine module loads a device runtime itself: the engine reaches the GPU through nbxtensor only.

Porting to a new GPU runtime stays bounded because one seam, in the library, talks to the driver. The library pins its
own side of that seam (nbxtensor's `tests/test_the_device_runtime_is_reached_from_one_seam.py`); this file pins the
engine's: a `libcudart` or `libamdhip64` load anywhere in the `neurobrix` package would give the port a second coupling
point, invisible in review, that breaks on ROCm and Apple where those libraries do not exist.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

RUNTIME_LIBRARIES = ("libcudart", "libamdhip64")


def _docstring_lines(text: str) -> set:
    """The line numbers covered by DOCSTRINGS, which are prose and may name a runtime.

    Only docstrings, never every string literal: the name this gate hunts appears as a
    string literal in the load it is hunting (`CDLL("libcudart.so")`), so skipping all
    strings would blind it to the one thing it exists to catch. A grep gate that fires on
    prose is a false-positive generator — this one did, on a sentence in `metal_device.py`
    describing the CUDA rack (2026-09-22) — and a gate people learn to ignore is worse than
    no gate.
    """
    out = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                and isinstance(first.value.value, str):
            out.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return out




def _offenders(root: Path) -> list:
    offenders = []
    for path in root.rglob("*.py"):
        if "cpu_backend" in path.name:
            continue                      # its whole job is probing for runtimes
        text = path.read_text(errors="replace")
        prose = _docstring_lines(text)    # a docstring naming a runtime is prose, like a comment
        for number, line in enumerate(text.split("\n"), start=1):
            code = line.split("#", 1)[0]
            if number in prose or not any(lib in code for lib in RUNTIME_LIBRARIES):
                continue
            offenders.append(f"{path.relative_to(root)}:{number}  {code.strip()[:70]}")
    return offenders


def test_no_engine_module_loads_a_device_runtime():
    import neurobrix
    offenders = _offenders(Path(inspect.getfile(neurobrix)).resolve().parent)
    assert not offenders, (
        "engine modules loading a device runtime directly instead of going through nbxtensor (they break on ROCm and "
        "Apple, where libcudart does not exist):\n  " + "\n  ".join(offenders))


def test_the_guard_sees_a_runtime_load(tmp_path):
    """Seen failing: a planted `CDLL("libcudart.so")` in code is caught; the same name in a docstring or a comment
    is not."""
    (tmp_path / "planted.py").write_text('"""Talks about libcudart in prose."""\nimport ctypes\n'
                                         '# libcudart in a comment\nlib = ctypes.CDLL("libcudart.so")\n')
    assert _offenders(tmp_path) == ['planted.py:4  lib = ctypes.CDLL("libcudart.so")']
