#!/usr/bin/env python3
"""Import PyTorch/common engine modules with `nbxtensor`, `neurobrix.triton`, `neurobrix.kernels`, and `triton` BLOCKED.

Copies `src/` (unless `--in-place` is passed) to a temporary directory, removes `neurobrix/triton/` and
`neurobrix/kernels/`, places a MetaPathFinder blocker at the head of `sys.meta_path`, and imports every
target module so any hidden reach into the Triton branch or `nbxtensor` fails loudly with its call site.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.abc
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

class _Blocker(importlib.abc.MetaPathFinder):
    def __init__(self, src_dir: Path):
        self.blocked: list[str] = []
        self.src_dir = str(src_dir.resolve())

    def _third_party_probe(self) -> bool:
        """Whether this lookup is `importlib.util.find_spec` asked by code outside the engine's tree: a question
        whether the module exists, which imports nothing (torch's own start-up asks it of `triton`)."""
        frame = sys._getframe(2)
        while frame is not None:
            code = frame.f_code
            if code.co_name == "find_spec" and code.co_filename.replace("\\", "/").endswith(
                    ("importlib/util.py", "<frozen importlib.util>")):
                caller = frame.f_back
                return caller is not None and not str(Path(caller.f_code.co_filename).resolve()).startswith(self.src_dir)
            frame = frame.f_back
        return False

    def find_spec(self, fullname, path=None, target=None):
        head = fullname.split(".", 1)[0]
        if head in ("nbxtensor", "triton") or fullname == "neurobrix.triton" or fullname.startswith("neurobrix.triton.") or fullname == "neurobrix.kernels" or fullname.startswith("neurobrix.kernels."):
            if not self._third_party_probe():
                self.blocked.append(fullname)
            # absent, as a module that is not installed is (ModuleNotFoundError, which a probe reads as "not
            # installed"); an import of it still fails here, and an engine file's probe is recorded as a reach
            raise ModuleNotFoundError(f"RL4: {fullname!r} is blocked on the PyTorch/common import path", name=fullname)
        return None


def _is_blocked_loaded() -> list[str]:
    found = []
    for mod in list(sys.modules):
        if sys.modules[mod] is None:
            continue
        if mod == "nbxtensor" or mod.startswith("nbxtensor.") or mod == "triton" or mod.startswith("triton.") or mod == "neurobrix.triton" or mod.startswith("neurobrix.triton.") or mod == "neurobrix.kernels" or mod.startswith("neurobrix.kernels."):
            found.append(mod)
    return sorted(found)


def discover_modules(src_root: Path) -> list[str]:
    """Walk `neurobrix`, `neurobrix.pytorch.*`, `cli`, `serving`, `nbx`, `processors`, and non-Triton `core`."""
    roots = [
        src_root / "neurobrix" / "pytorch",
        src_root / "neurobrix" / "cli",
        src_root / "neurobrix" / "serving",
        src_root / "neurobrix" / "nbx",
        src_root / "neurobrix" / "processors",
        src_root / "neurobrix" / "core",
    ]
    out = ["neurobrix", "neurobrix.branch_door"]
    seen = set(out)
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*.py")):
            rel = f.relative_to(src_root).with_suffix("")
            parts = list(rel.parts)
            if "__pycache__" in parts:
                continue
            if parts[:2] == ["neurobrix", "triton"] or parts[:2] == ["neurobrix", "kernels"]:
                continue
            if parts[-1] == "__init__":
                parts = parts[:-1]
            mod = ".".join(parts)
            if mod not in seen:
                seen.add(mod)
                out.append(mod)
    return out


def _run_child_walk(src_dir: Path, names: list[str], extra_paths: list[str]) -> int:
    blocker = _Blocker(src_dir)
    sys.meta_path.insert(0, blocker)
    for ep in extra_paths:
        if ep not in sys.path:
            sys.path.insert(0, ep)
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    failed = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - intentionally report full importer location
            frames = [f for f in traceback.extract_tb(exc.__traceback__) if "/neurobrix/" in f.filename or f.filename.endswith(".py")]
            where = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "?"
            failed.append((name, where, f"{type(exc).__name__}: {exc}"))
    leaked = sorted(set(_is_blocked_loaded()) | set(blocker.blocked))
    for name, where, err in failed:
        print(f"FAIL {name} <- {where}: {err}")
    if leaked:
        print(f"LEAKED blocked modules in sys.modules: {leaked[:10]}")
    print(f"{len(names) - len(failed)}/{len(names)} imported without nbxtensor/triton/kernels; leaked={len(leaked)}")
    return 1 if failed or leaked else 0


def run_stripped_copy(repo_src: Path, names: list[str], extra_paths: list[str]) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="rl4_notriton_") as tmp:
        copy_src = Path(tmp) / "src"
        shutil.copytree(repo_src, copy_src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for dead_dir in ("triton", "kernels"):
            target = copy_src / "neurobrix" / dead_dir
            if target.exists():
                shutil.rmtree(target)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": os.pathsep.join([str(copy_src), *extra_paths]),
        }
        # The engine home a caller isolated follows the walk: an import that builds its cache at import
        # (nbx/cache.py) created ~/.neurobrix/cache in the real home otherwise.
        env.update({k: os.environ[k] for k in ("NEUROBRIX_HOME", "NEUROBRIX_REPLAY_CACHE") if k in os.environ})
        cmd = [sys.executable, str(Path(__file__).resolve()), "--in-place", "--src", str(copy_src), *names]
        return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify PyTorch/common imports without nbxtensor/triton/kernels")
    parser.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[1] / "src")
    parser.add_argument("--in-place", action="store_true", help="Run import walk directly without stripping a temp copy")
    parser.add_argument("--extra-path", action="append", default=[])
    parser.add_argument("modules", nargs="*", help="Explicit module list (defaults to full PyTorch+common discovery)")
    args = parser.parse_args(argv)

    names = list(args.modules) if args.modules else discover_modules(args.src)
    if args.in_place:
        return _run_child_walk(args.src, names, list(args.extra_path))
    proc = run_stripped_copy(args.src, names, list(args.extra_path))
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
