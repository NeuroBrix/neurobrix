"""No file of the Triton branch takes a name that the shared code forwards to the PyTorch branch.

A shared module whose names moved into a branch answers them through the branch door (`__getattr__ =
forward(__name__, ...)`). A forward pinned to the PyTorch side (`forward(__name__, "pytorch", ...)` or
`fixed_side="pytorch"`) hands every name it forwards (its `members`, else every name the module does not define
itself) from `neurobrix.pytorch`: a Triton file importing such a name reaches the PyTorch branch, and its torch,
through a door that reads as shared code. The direct imports of `neurobrix.pytorch` in the Triton step-c copies are
tracked apart (`sepc_copy_modules.json`, `torch_import_under_triton`); this test is about the forwarded ones, which no
list holds.

The check is static (the forward's own arguments, read from the shared module's source): it needs no library and
runs everywhere. Every import statement of a Triton file is read, at module level and inside functions.

Before: `triton/core/flow/image_gen.py` and the Triton executor's scheduler setup took `SchedulerFactory` from
`neurobrix.core.module.scheduler`, whose forward is pinned to the PyTorch side.

What this test does if the code is wrong: a Triton file imports a name a PyTorch-pinned forward hands over (red, the
file, line and name listed)."""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "src"
TRITON = SRC / "neurobrix" / "triton"


def _source_of(module: str):
    """The file of a neurobrix module (a module file or a package's `__init__.py`), or None."""
    base = SRC.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _pytorch_forward(path: Path):
    """(members or None, names the module defines) when the module's `__getattr__` is a forward pinned to the PyTorch
    side, else None."""
    defined, pinned, members = set(), False, None
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            defined.update(names)
            call = node.value
            if "__getattr__" in names and isinstance(call, ast.Call) and getattr(call.func, "id", None) == "forward":
                keywords = {k.arg: k.value for k in call.keywords}
                side = call.args[1] if len(call.args) > 1 else keywords.get("fixed_side")
                if isinstance(side, ast.Constant) and side.value == "pytorch":
                    pinned = True
                    listed = keywords.get("members")
                    if isinstance(listed, ast.Dict):
                        members = {k.value for k in listed.keys if isinstance(k, ast.Constant)}
    return (members, defined) if pinned else None


def _forwarded_to_pytorch():
    """(file:line, module, name) of every name a Triton file imports from a shared module whose PyTorch-pinned forward
    hands it over."""
    found = []
    for path in sorted(TRITON.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            module = node.module
            if not module.startswith("neurobrix.") or module.startswith(("neurobrix.triton", "neurobrix.pytorch")):
                continue
            source = _source_of(module)
            forward = _pytorch_forward(source) if source is not None else None
            if forward is None:
                continue
            members, defined = forward
            for alias in node.names:
                name = alias.name
                if (name in members) if members is not None else (name not in defined and name != "*"):
                    found.append(f"{path.relative_to(SRC)}:{node.lineno} {module}.{name}")
    return found


def test_no_triton_file_takes_a_name_the_shared_code_forwards_to_pytorch():
    found = _forwarded_to_pytorch()
    assert found == [], ("these Triton files take a name the shared code forwards to the PyTorch branch (take the "
                         "Triton branch's own, e.g. TritonSchedulerFactory):\n  " + "\n  ".join(found))


def test_the_scan_sees_the_pytorch_pinned_forward_it_guards(tmp_path):
    """The guard is not vacuous: a shared module's pytorch-pinned forward is read with its forwarded members."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from neurobrix.branch_door import forward\n"
        '__getattr__ = forward(__name__, "pytorch", members={"WeightLoader": "weight_loader"})\n',
        encoding="utf-8",
    )
    forward = _pytorch_forward(probe)
    assert forward is not None and forward[0] is not None and "WeightLoader" in forward[0]
