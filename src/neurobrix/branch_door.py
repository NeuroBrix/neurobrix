"""THE BRANCH DOOR: which of the engine's two branches this process runs, and that branch's own module of a doubled
brick (owner 23/11/2026, orders row 248; RED_LINES.md lines 16-22).

The two branches share no code: a doubled brick lives at `neurobrix.pytorch.<brick>` and `neurobrix.triton.<brick>`
under the same name. Code common to both (the command line, the serving daemon, the container reader) and the shared
files not yet doubled import NEITHER side at their top: they ask here, and receive the side of the branch this process
runs. A file that belongs to one branch imports its own side directly, never through the door.

Contract:
  * `choose(mode)` — the engine mode this process runs (`compiled`, `sequential`, `triton`, `triton_sequential`),
    said once by the command that chose it (`cli/engine_choice.choose_engine`, the serving engine). A second, different
    choice in the same process is refused by name ("BRANCH ALREADY CHOSEN"): one process runs one branch.
  * `side()` — "triton" or "pytorch": the chosen mode's branch; before any choice, the branch a run that names no
    mode would take (`core/runtime/engines.default_mode`: Triton, the default engine).
How a name resolves (for a reader that follows imports, not strings): `names("prism", "solver", "PrismSolver")` is
`importlib.import_module("neurobrix.<side>.prism.solver").PrismSolver`, <side> being `side()`; a member that is a
submodule is imported as `neurobrix.<side>.prism.<member>`. Only the chosen side is ever imported, never both.
  * `module(brick, sub="")` — `neurobrix.<side>.<brick>[.<sub>]`, imported.
  * `names(brick, sub, *names)` — the named members of that module (a member that is a submodule is imported).
  * `forward(module_name, fixed_side=None, members=None, fallback=None)` — the PEP 562 `__getattr__` of a common path whose
    names live in a branch (`members`: the re-exports of a common package whose submodule moved to one branch).
  * `library(module_name, *members)` — what a function-local `import` / `from ... import` of a library or branch module
    in common code returns, read at that point (step-b scaffold, counted by the release gate).
Nothing here holds tensor or memory logic; nothing here imports either side at its top.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import Any, Optional, Tuple

#: the modes that run the Triton branch, and those that run the PyTorch branch; any other mode is refused by name
TRITON_MODES = frozenset({"triton", "triton_sequential"})
PYTORCH_MODES = frozenset({"compiled", "sequential"})

def package_installed(name: str) -> bool:
    """Whether top-level distribution/package `name` is importable without importing it."""
    return importlib.util.find_spec(name) is not None


class BranchNotInstalled(RuntimeError):
    """A branch whose directory this install does not hold: raised by `module()` so a caller that can do without the
    branch (doctor's VC++ check looks in System32 alone) catches exactly this, never every RuntimeError."""


_CHOSEN: list = [None]       # the side this process runs, once a command chose it


def side_of(mode: str) -> str:
    """The branch a mode runs: "triton" for the Triton modes, "pytorch" for the PyTorch modes; an unknown mode is
    refused by name, never sent to a side by default (review finding-3)."""
    if str(mode) in TRITON_MODES:
        return "triton"
    if str(mode) in PYTORCH_MODES:
        return "pytorch"
    raise ValueError(f"branch door: unknown engine mode {mode!r}: one of {sorted(TRITON_MODES | PYTORCH_MODES)}")


_SIDE_ENGINE = {"triton": "triton", "pytorch": "compiled"}


def engine_of(mode: str) -> str:
    """The runtime engine name (`"triton"` or `"compiled"`) for `mode`, delegated to `side_of`."""
    return _SIDE_ENGINE[side_of(mode)]


def choose(mode: str) -> str:
    """Record the branch this process runs (from its engine mode) and return it; refuse a different second choice."""
    side = side_of(mode)
    if _CHOSEN[0] is not None and _CHOSEN[0] != side:
        raise RuntimeError(f"BRANCH ALREADY CHOSEN: this process runs the {_CHOSEN[0]} branch; mode {mode!r} asks for the {side} "
                                  f"branch: one process runs one branch (start another process for it)")
    first, _CHOSEN[0] = _CHOSEN[0] is None, side
    if first and side == "triton":
        try:
            _nbxtensor_host = library("neurobrix.triton._nbxtensor_host")
            _nbxtensor_host.install()
        except BaseException:
            _CHOSEN[0] = None          # a refused choice chooses nothing
            raise
    elif first and side == "pytorch":
        # the PyTorch branch runs the torch it is validated with: refused at the CHOICE, before any Prism solve, probe
        # or weight load of a first launch (review finding-1); the Triton branch never imports torch and never reaches it
        try:
            module("torch_version").require_validated_torch()
        except BaseException:
            _CHOSEN[0] = None          # a refused choice chooses nothing
            raise
    return side


def chosen():
    """The branch a command chose for this process ("triton" or "pytorch"), None before any choice."""
    return _CHOSEN[0]


def side() -> str:
    """The branch this process runs: the chosen one, else the one a run that names no mode would take."""
    if chosen() is not None:
        return chosen()
    from neurobrix.core.runtime.engines import default_mode
    return side_of(default_mode()[0])


def module(brick: str, sub: str = "", *, mode: Optional[str] = None) -> Any:
    """`neurobrix.<side>.<brick>[.<sub>]` imported, for `mode` (or this process's branch); a branch whose directory
    this install does not hold is refused by name (review finding-1), never a bare ModuleNotFoundError."""
    where = side_of(mode) if mode is not None else side()
    try:
        return importlib.import_module(f"neurobrix.{where}.{brick}" + (f".{sub}" if sub else ""))
    except ModuleNotFoundError as exc:
        if exc.name in (f"neurobrix.{where}", f"neurobrix.{where}.{brick}"):
            raise BranchNotInstalled(f"BRANCH NOT INSTALLED: the {where} branch is not installed here (no neurobrix/{where}/{brick}): "
                                     f"run a mode of the other branch "
                                     f"({'--compiled or --sequential' if where == 'triton' else '--triton or --triton-sequential'}), "
                                     f"or install the {where} branch") from exc
        raise


def names(brick: str, sub: str, *members: str, mode: Optional[str] = None) -> Tuple[Any, ...]:
    """The members `members` of `module(brick, sub)`, in order; a member that is a submodule is imported."""
    mod = module(brick, sub, mode=mode)
    out = []
    for name in members:
        if hasattr(mod, name):
            out.append(getattr(mod, name))
        else:
            out.append(importlib.import_module(f"{mod.__name__}.{name}"))
    return tuple(out)


def library(module_name: str, *members: str) -> Any:
    """A library (torch, nbxtensor, triton) or branch module that common code reads inside a function, at that read:
    `import X` is `library("X")`, `from X import a, b` is `library("X", "a", "b")` (one member: that member, several:
    the tuple in order). It does what the import statement did, no more: `importlib.import_module(module_name)` (a
    missing or blocked module raises the same ModuleNotFoundError), a member read off the module else imported as its
    submodule, a member that is neither refused with the statement's ImportError. It picks no side: the module named is
    the module read. Step-b scaffold: the release gate counts these calls outside this file, step c
    moves each read into its branch, to zero."""
    mod = importlib.import_module(module_name)
    if not members:
        return mod
    out = []
    for name in members:
        if hasattr(mod, name):
            out.append(getattr(mod, name))
            continue
        try:
            out.append(importlib.import_module(f"{module_name}.{name}"))
        except ModuleNotFoundError as exc:
            if exc.name != f"{module_name}.{name}":
                raise
            raise ImportError(f"cannot import name {name!r} from {module_name!r}", name=module_name) from None
    return out[0] if len(out) == 1 else tuple(out)


def forward(module_name: str, fixed_side: Optional[str] = None, members: Optional[dict] = None, fallback=None):
    """The PEP 562 module `__getattr__` of the common module `module_name` (`neurobrix.<rest>`) whose names now live
    in a branch: a name the common module lacks is read from `neurobrix.<side>.<rest>`, imported at that first read
    through `module()` (never at import time, so the common module imports with every library blocked). <side> is
    `fixed_side` ("pytorch" or "triton") for a file that moved to one branch, else `side()`, the branch this process
    runs. A package keeps its own common submodules: `from <package> import <submodule>` imports the common
    submodule, never the branch. Dunder names other than `__all__` are not forwarded (introspection stays local).
    `members` ({name: submodule}) is the re-export form of a common package whose submodule moved to a branch: only
    those names are forwarded, each read from `neurobrix.<side>.<rest>.<submodule>`; any other name goes to
    `fallback` (the package's own `__getattr__`, when it has one), else is refused."""
    if not module_name.startswith("neurobrix."):
        raise ValueError(f"branch door: forward() serves neurobrix modules, not {module_name!r}")
    if fixed_side is not None and fixed_side not in _SIDE_ENGINE:
        raise ValueError(f"branch door: unknown side {fixed_side!r}: one of {sorted(_SIDE_ENGINE)}")
    rest = module_name[len("neurobrix."):]
    mode = _SIDE_ENGINE[fixed_side] if fixed_side is not None else None

    def __getattr__(name: str) -> Any:
        if members is not None:
            if name in members:
                return getattr(module(rest, members[name], mode=mode), name)
            if fallback is not None:
                return fallback(name)
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        if name.startswith("__") and name.endswith("__") and name != "__all__":
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        here = sys.modules.get(module_name)
        if getattr(here, "__path__", None) is not None and importlib.util.find_spec(f"{module_name}.{name}") is not None:
            return importlib.import_module(f"{module_name}.{name}")
        target = module(rest, mode=mode)
        try:
            return getattr(target, name)
        except AttributeError:
            raise AttributeError(f"module {module_name!r} (forwarded to {target.__name__!r}) has no attribute "
                                 f"{name!r}") from None

    return __getattr__
