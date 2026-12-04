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




def _code_lines_naming_a_runtime(text: str) -> list:
    """(line, source) of every string CONSTANT or name in CODE that names a device runtime: read from the tokens, so a
    comment is skipped by what it is (a `#` inside a string is not a comment), and a docstring is skipped by its own
    token, never by its whole line (code after a docstring on the same line is still read)."""
    import io
    import tokenize
    prose = _docstring_lines(text)
    found = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT or not any(lib in tok.string for lib in RUNTIME_LIBRARIES):
            continue
        if tok.type == tokenize.STRING and tok.start[0] in prose and _is_docstring_token(text, tok):
            continue
        found.append((tok.start[0], text.splitlines()[tok.start[0] - 1].strip()[:70]))
    return found


def _is_docstring_token(text: str, tok) -> bool:
    """The token is the first statement of a module, class or function body: a docstring."""
    for node in ast.walk(ast.parse(text)):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                    and isinstance(first.value.value, str) \
                    and (first.lineno, first.col_offset) == tok.start:
                return True
    return False


def _offenders(root: Path) -> list:
    """Every file of `root` with a line of code naming a device runtime; no file is exempt by its name."""
    offenders = []
    for path in sorted(root.rglob("*.py")):
        for number, line in _code_lines_naming_a_runtime(path.read_text(errors="replace")):
            offenders.append(f"{path.relative_to(root)}:{number}  {line}")
    return offenders


def test_no_engine_module_loads_a_device_runtime():
    import neurobrix
    offenders = _offenders(Path(inspect.getfile(neurobrix)).resolve().parent)
    assert not offenders, (
        "engine modules loading a device runtime directly instead of going through nbxtensor (they break on ROCm and "
        "Apple, where libcudart does not exist):\n  " + "\n  ".join(offenders))


def test_the_guard_sees_a_runtime_load(tmp_path):
    """Seen failing: a planted load is caught on its own line, after a docstring on the same line, after a `#` inside a
    string, and in a file whose name says it probes; the same name in a docstring or a comment is not."""
    (tmp_path / "planted.py").write_text('"""Talks about libcudart in prose."""\nimport ctypes\n'
                                         '# libcudart in a comment\nlib = ctypes.CDLL("libcudart.so")\n')
    (tmp_path / "same_line.py").write_text('"""Prose."""; import ctypes; ctypes.CDLL("libamdhip64.so")\n')
    (tmp_path / "hash_in_string.py").write_text('import ctypes\nmarker = "#"; ctypes.CDLL("libcudart.so")\n')
    (tmp_path / "cpu_backend.py").write_text('import ctypes\nctypes.CDLL("libcudart.so")\n')
    assert _offenders(tmp_path) == [
        'cpu_backend.py:2  ctypes.CDLL("libcudart.so")',
        'hash_in_string.py:2  marker = "#"; ctypes.CDLL("libcudart.so")',
        'planted.py:4  lib = ctypes.CDLL("libcudart.so")',
        'same_line.py:1  """Prose."""; import ctypes; ctypes.CDLL("libamdhip64.so")',
    ]
