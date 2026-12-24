"""Guard test: Python class names cited in public architecture/design/sub-engine docs
must exist in `src/neurobrix/`.

Prevents stale or invented class names (for example `TritonRuntimeExecutor` or
`SequentialDispatcher`) from drifting into `docs/architecture/runtime.md`,
`docs/design/*.md`, or `src/neurobrix/**/README.md`.
"""
from __future__ import annotations

import ast
import builtins
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = ROOT / "src" / "neurobrix"

# Standard CamelCase class names (e.g. RuntimeExecutor, NativeATenDispatcher, TritonCFGEngine).
CAMEL_CLASS_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+)\b")
BACKTICK_RE = re.compile(r"`([^`]+)`")

# Well-known external/non-engine proper nouns or third-party class names that may appear
# in code blocks or backticks in public docs.
EXTERNAL_TERMS = frozenset(
    {
        "PyTorch",
        "OpenAI",
        "MoE",
        "NumPy",
        "FastAPI",
        "Triton",
        "HuggingFace",
        "SafeTensors",
        "CoreML",
        "AppleSilicon",
    }
)


def _defined_engine_classes() -> set[str]:
    classes: set[str] = set(dir(builtins))
    for py_path in SRC_ROOT.rglob("*.py"):
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes.add(node.name)
    return classes


def _target_markdown_files() -> list[Path]:
    files: list[Path] = []
    runtime_doc = ROOT / "docs" / "architecture" / "runtime.md"
    if runtime_doc.is_file():
        files.append(runtime_doc)
    design_dir = ROOT / "docs" / "design"
    if design_dir.is_dir():
        files.extend(sorted(design_dir.glob("*.md")))
    if SRC_ROOT.is_dir():
        files.extend(sorted(SRC_ROOT.rglob("README.md")))
    return files


def _find_missing_classes(md_files: list[Path], defined: set[str]) -> list[str]:
    missing: list[str] = []
    for md_path in md_files:
        rel = md_path.relative_to(ROOT).as_posix()
        in_fence = False
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            candidates: set[str] = set()
            for bt in BACKTICK_RE.findall(line):
                for part in re.split(r"[^A-Za-z0-9_]+", bt):
                    if CAMEL_CLASS_RE.fullmatch(part):
                        candidates.add(part)
            if in_fence:
                for match in CAMEL_CLASS_RE.finditer(line):
                    candidates.add(match.group(1))
            for name in sorted(candidates):
                if name in defined or name in EXTERNAL_TERMS:
                    continue
                missing.append(f"{rel}:{lineno}: `{name}` not found in src/neurobrix/")
    return missing


def test_doc_cited_classes_exist_in_src():
    defined = _defined_engine_classes()
    missing = _find_missing_classes(_target_markdown_files(), defined)
    assert missing == [], (
        "Found cited class names in public docs/READMEs that do not exist in src/neurobrix/:\n"
        + "\n".join(missing)
    )
