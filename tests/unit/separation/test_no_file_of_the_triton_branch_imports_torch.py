"""No file of the Triton branch imports torch, not even inside a function or for its annotations.

The Triton branch computes with the library's tensors alone; a torch path in one of its files is either dead (a Triton
run never holds a torch tensor) or a crossing, and the torch side of every such path lives in the PyTorch branch's
copy of the file. `STILL_IMPORTING` is the debt being paid file by file: it only shrinks, and it is empty at the end.

What this test does if the code is wrong: a torch import anywhere under `triton/` (at the top, inside a function or
under TYPE_CHECKING) in a file not on the list is named, red; a listed file that no longer imports torch is named too,
so the list follows the code down."""
import ast
from pathlib import Path

TRITON = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "triton"

STILL_IMPORTING: set = set()   # paid off: no file of the Triton branch imports torch


def _imports_torch(path: Path) -> bool:
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import) and any(a.name == "torch" or a.name.startswith("torch.") for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and (n.module == "torch" or n.module.startswith("torch.")):
            return True
    return False


def test_no_triton_file_imports_torch_beyond_the_shrinking_list():
    importing = {p.relative_to(TRITON).as_posix() for p in TRITON.rglob("*.py") if _imports_torch(p)}
    assert importing - STILL_IMPORTING == set(), "new torch import under triton/"
    assert STILL_IMPORTING - importing == set(), "cleaned: take these off STILL_IMPORTING"


def test_the_triton_audio_output_runs_no_torch_codec():
    """A container's audio tokens are decoded on the Triton branch only by the codec built into it; no vendor codec
    decode is in the Triton copy (nor in the PyTorch one)."""
    text = (TRITON / "core" / "module" / "audio" / "output_processor.py").read_text(encoding="utf-8")
    assert "decode_snac_tokens" not in text and "import snac" not in text
    flow = (TRITON / "core" / "flow" / "audio_utils.py").read_text(encoding="utf-8")
    assert "decode_snac_tokens" not in flow and "import snac" not in flow


def test_the_triton_branch_splits_operations_with_its_own_operation_splitter():
    """The common operation-splitter module holds only the plan both branches read; the Triton callers import the Triton splitter."""
    assert not (TRITON.parent / "core" / "module" / "tiling_engine.py").exists()
    common = ast.parse((TRITON.parent / "core" / "module" / "operation_splitter.py").read_text(encoding="utf-8"))
    assert [n.name for n in common.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))] == ["OperationSplitPlan"]
    for rel in ("core/runtime/executor.py", "prism/solver.py"):
        text = (TRITON / rel).read_text(encoding="utf-8")
        assert "from neurobrix.core.module.operation_splitter import" not in text, rel
        assert "from neurobrix.pytorch." not in text, rel
        assert "from neurobrix.triton.core.module.operation_splitter import" in text, rel
