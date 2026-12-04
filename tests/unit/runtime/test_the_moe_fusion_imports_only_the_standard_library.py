"""core/runtime/graph/moe_fusion.py imports nothing of the engine (red line 28): standard library only, so that it can
be kept byte for byte where no engine is installed. Its NeuroTax tokens are given by the caller, from the NeuroTax
engine of the caller's own branch; an entry point called without them is refused by name.

The fusion is one unit of two files since the choice-score routers were split out: moe_fusion.py imports its sibling
moe_choice_fusion.py (same package). The rule holds for the UNIT: every import of either file is the standard library
or a sibling of the unit, whose own imports obey the same rule; an import of neurobrix, nbxtensor or any third-party
module, lazy or not, in any file of the unit, is red.

What it would do if the claim were wrong: an import of neurobrix or nbxtensor anywhere in the unit, lazy ones included
(red: the walk below names it, the planted case proves the walk reaches a sibling); a call with no tokens, or with one
of the six words missing, fused with tokens of its own choosing (red: the refusal is asserted)."""
import ast
import sys
from pathlib import Path

import pytest

from neurobrix.core.runtime.graph import moe_fusion as MF
from neurobrix.pytorch import neurotax as pytorch_neurotax

FILE = Path(MF.__file__)


def _imported_roots(tree):
    """Every module the file imports, top level and inside functions alike, as its first dotted segment."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield "." if node.level else node.module.split(".")[0]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                "import_module", "__import__"):
            yield "<dynamic import>"


def _foreign_imports(entry: Path) -> dict:
    """{file: [imports outside the standard library]} over `entry` and the siblings it imports relatively, transitively.
    A relative import is followed to its sibling file in `entry`'s package; anything else not in the standard library
    is foreign."""
    seen, todo, foreign = set(), [entry], {}
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        tree = ast.parse(path.read_text())
        assert any(True for _ in _imported_roots(tree)), f"{path.name}: the walk found no import at all"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.level != 1 or not node.module:
                    foreign.setdefault(path.name, []).append("." * node.level + (node.module or ""))
                    continue
                sibling = path.parent / (node.module.split(".")[0] + ".py")
                if not sibling.is_file():
                    foreign.setdefault(path.name, []).append(f".{node.module}")
                    continue
                todo.append(sibling)
        bad = sorted(r for r in set(_imported_roots(tree)) if r != "." and r not in sys.stdlib_module_names)
        if bad:
            foreign.setdefault(path.name, []).extend(bad)
    return foreign


def test_the_file_imports_only_the_standard_library():
    """Every import of the fusion unit (moe_fusion.py and the siblings it imports), lazy ones included, is a
    standard-library module or a sibling of the unit."""
    foreign = _foreign_imports(FILE)
    assert not foreign, f"the MoE fusion imports outside the standard library: {foreign}"


def test_the_walk_reaches_a_sibling_and_names_its_foreign_import(tmp_path):
    """Seen failing: a sibling that imports the engine makes the unit red, through the relative import."""
    (tmp_path / "fusion.py").write_text("import re\nfrom .helper import x\n")
    (tmp_path / "helper.py").write_text("import os\nfrom neurobrix.core import paths\n")
    assert _foreign_imports(tmp_path / "fusion.py") == {"helper.py": ["neurobrix"]}


def test_an_entry_point_called_without_tokens_is_refused_by_name():
    """No tokens, or one vendor word missing: refused, the missing name in the message."""
    with pytest.raises(TypeError, match="tokens"):
        MF.detect_and_fuse_moe({"ops": {}, "execution_order": []}, "llm")
    partial = dict(pytorch_neurotax.moe_tokens())
    partial.pop("down_proj")
    with pytest.raises(ValueError, match="down_proj"):
        MF.detect_and_fuse_moe({"ops": {}, "execution_order": []}, "llm", tokens=partial)


def test_both_branches_give_the_same_six_tokens():
    """The PyTorch and Triton NeuroTax twins hand the fusion the same six tokens."""
    from neurobrix.triton import neurotax as triton_neurotax
    assert pytorch_neurotax.moe_tokens() == triton_neurotax.moe_tokens()
    assert set(pytorch_neurotax.moe_tokens()) == set(MF._VENDOR_WORDS)
