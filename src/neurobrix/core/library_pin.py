"""The library this engine is pinned to, and the one this process imports: a run on another is refused by name.

The engine names the nbxtensor it was written against in its own dependencies (`pyproject.toml`: a git commit while the
two move together; once they ship, the oldest release it is proven with, `>=X.Y.Z`, or an exact one). A process that imports another library computes with code the
engine was not proven on, and nothing in its output says so: from 2026-12-17 a shared library tree was moved under
running engines and 380 recorded runs carry a library their engine did not pin. So the Triton branch reads both before
it starts and refuses a difference, naming the two.

Pure Python, shared by both branches; it imports neither torch nor the library (`importlib.util.find_spec` locates the
library without running it). Three readings, each a fact, never a guess:

* the PIN, from the engine's own dependency list: the source tree's `pyproject.toml` when the imported engine is a
  source tree, else the installed distribution's `Requires-Dist` - only when that distribution's files are the
  imported ones, so a stray install beside a source tree is never read in its place;
* the IMPORTED library's commit: what pip recorded of a git install (`direct_url.json`, `vcs_info.commit_id`, when that
  distribution's files are the imported ones), else the git tree that TRACKS the imported package (`git rev-parse
  HEAD`, refused when a tracked file differs from that commit), else none: a published wheel records no commit, and a
  virtual environment inside a user's own git project is not that project's commit. A wheel answers to a version pin
  and is refused under a commit pin;
* its version, the library's own `__version__` line, read from its source without importing it.

Nothing found is a refusal naming what was looked for: a calculator does not start on an unknown library.
"""
from __future__ import annotations

import json
import re
import subprocess
from importlib import metadata, util
from pathlib import Path
from typing import Dict, Optional, Tuple

LIBRARY = "nbxtensor"
ENGINE = "neurobrix"

_PIN_GIT = re.compile(r"^\s*nbxtensor\s*@\s*git\+\S+?@([0-9a-f]{7,40})\s*$")
_PIN_VERSION = re.compile(r"^\s*nbxtensor\s*==\s*([0-9][0-9A-Za-z.+-]*)\s*$")
_PIN_FLOOR = re.compile(r"^\s*nbxtensor\s*>=\s*(\d+\.\d+\.\d+)\s*$")
_THREE_NUMBERS = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_VERSION_LINE = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.M)


class LibraryPinError(RuntimeError):
    """The imported library is not the one the engine pins, or one of the two cannot be read."""


def _package_dir(name: str) -> Optional[Path]:
    spec = util.find_spec(name)
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve().parent


def _owning_distribution(name: str, package_dir: Path):
    """The installed distribution whose files ARE the imported package `name`, else None."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    try:
        located = Path(str(dist.locate_file(f"{name}/__init__.py"))).resolve()
    except OSError:
        return None
    return dist if located.parent == package_dir else None


def _pin_of(requirement: str) -> Optional[Tuple[str, str]]:
    req = requirement.split(";", 1)[0]
    m = _PIN_GIT.match(req)
    if m:
        return "commit", m.group(1)
    m = _PIN_VERSION.match(req)
    if m:
        return "version", m.group(1)
    m = _PIN_FLOOR.match(req)
    if m:
        return "floor", m.group(1)
    return None


def _version_at_least(have: str, floor: str) -> bool:
    """Whether `have` is `floor` or newer in PEP 440 order. A pre-release or a development release is refused under a
    released floor, above it too (what pip does by default); a version that cannot be read is refused."""
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        read = [_THREE_NUMBERS.fullmatch(v) for v in (have, floor)]
        if None in read:
            return False
        numbers = [tuple(map(int, m.groups())) for m in read if m]
        return numbers[0] >= numbers[1]
    try:
        got, least = Version(have), Version(floor)
    except InvalidVersion:
        return False
    return got >= least and (least.is_prerelease or not got.is_prerelease)


def _requirements_in_pyproject(text: str) -> list:
    """The quoted entries of `[project] dependencies` (the engine's own list: no TOML parser needed for strings)."""
    m = re.search(r"^\[project\]\s*$(.*?)(?=^\[)", text + "\n[", re.M | re.S)
    if not m:
        return []
    deps = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", m.group(1), re.M | re.S)
    if not deps:
        return []
    return re.findall(r'^\s*"([^"]+)"', deps.group(1), re.M)


def engine_pin(engine_dir: Optional[Path] = None) -> Tuple[str, str, str]:
    """(kind, value, where): kind "commit", "version" (exactly it) or "floor" (it or a later release), the value the
    engine pins, and where it was read."""
    engine_dir = engine_dir or _package_dir(ENGINE)
    if engine_dir is None:
        raise LibraryPinError("the engine package itself cannot be located, so its library pin cannot be read")
    pyproject = engine_dir.parent.parent / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8")
        if re.search(r'^name\s*=\s*"neurobrix"\s*$', text, re.M):
            found = [p for p in map(_pin_of, _requirements_in_pyproject(text)) if p]
            if len(found) == 1:
                return found[0][0], found[0][1], str(pyproject)
            raise LibraryPinError(f"{pyproject} pins {LIBRARY} {len(found)} times in [project] dependencies "
                                  f"(one 'nbxtensor @ git+...@<commit>', 'nbxtensor==<version>' or "
                                  f"'nbxtensor>=<version>' is read)")
    dist = _owning_distribution(ENGINE, engine_dir)
    if dist is not None:
        found = [p for p in map(_pin_of, dist.requires or []) if p]
        if len(found) == 1:
            return found[0][0], found[0][1], f"{ENGINE} {dist.version} Requires-Dist"
        raise LibraryPinError(f"the installed {ENGINE} {dist.version} names {LIBRARY} {len(found)} times in its "
                              f"Requires-Dist with a commit, an exact version or a floor (one is read)")
    raise LibraryPinError(f"the engine at {engine_dir} is neither a source tree with its pyproject.toml nor the "
                          f"files of an installed {ENGINE}: its library pin cannot be read")


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True,
                          timeout=30).stdout.strip()


def library_identity(library_dir: Optional[Path] = None) -> Dict[str, str]:
    """{"version", "commit", "how", "path"} of the library this process imports; "commit" is empty for a published
    wheel, which records none."""
    library_dir = library_dir or _package_dir(LIBRARY)
    if library_dir is None:
        raise LibraryPinError(f"{LIBRARY} is not importable in this environment")
    init = library_dir / "__init__.py"
    m = _VERSION_LINE.search(init.read_text(encoding="utf-8")) if init.is_file() else None
    if m is None:
        raise LibraryPinError(f"{init} carries no __version__ line")
    version = m.group(1)
    dist = _owning_distribution(LIBRARY, library_dir)
    if dist is not None:
        record = next((Path(str(f.locate())) for f in (dist.files or ()) if f.name == "direct_url.json"), None)
        raw = record.read_text(encoding="utf-8") if record is not None and record.is_file() else ""
        commit = ((json.loads(raw) if raw else {}).get("vcs_info") or {}).get("commit_id")
        if commit:
            return {"version": version, "commit": commit, "how": "pip direct_url.json", "path": str(library_dir)}
    try:
        _git(library_dir, "ls-files", "--error-unmatch", "__init__.py")    # the tree that holds it, not one around it
        commit = _git(library_dir, "rev-parse", "HEAD")
        dirty = _git(library_dir, "status", "--porcelain", "--untracked-files=no", "--", ".")
    except (OSError, subprocess.SubprocessError) as exc:
        if dist is not None:
            return {"version": version, "commit": "", "how": "installed distribution", "path": str(library_dir)}
        raise LibraryPinError(f"{LIBRARY} at {library_dir} records no commit (no pip git record, and no git tree: "
                              f"{type(exc).__name__})") from exc
    if dirty:
        raise LibraryPinError(f"{LIBRARY} at {library_dir} is git commit {commit} with tracked files changed "
                              f"({len(dirty.splitlines())}): the code imported is no commit")
    return {"version": version, "commit": commit, "how": "git tree", "path": str(library_dir)}


def pin_refusal(engine_dir: Optional[Path] = None, library_dir: Optional[Path] = None) -> Optional[str]:
    """None when the imported library is the one the engine pins; else the refusal naming both."""
    try:
        kind, pinned, where = engine_pin(engine_dir)
        lib = library_identity(library_dir)
    except LibraryPinError as exc:
        return f"the library pin cannot be checked: {exc}"
    have = lib["commit"] if kind == "commit" else lib["version"]
    if kind == "floor":
        same = _version_at_least(have, pinned)
    elif kind == "commit":
        same = bool(have) and (have.startswith(pinned) or pinned.startswith(have))
    else:
        same = have == pinned
    if same:
        return None
    return (f"the engine pins {LIBRARY} {kind} {pinned} ({where}) and this process imports {_named(lib)} "
            f"from {lib['path']}: install the pinned library or run the engine whose pin it is")


def _named(lib: Dict[str, str]) -> str:
    """The library as a line names it: its version, its commit when it records one, and how that was read."""
    commit = f" at commit {lib['commit']}" if lib["commit"] else ""
    return f"{LIBRARY} {lib['version']}{commit} ({lib['how']})"


def identity_line(library_dir: Optional[Path] = None) -> str:
    """The run log's line naming the library this run computes with."""
    return f"library: {_named(library_identity(library_dir))}"
