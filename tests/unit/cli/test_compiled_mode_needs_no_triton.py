"""A machine with no Triton wheel must still start the engine.

macOS has no Triton wheel. The PyTorch (compiled) path needs nothing from
Triton, yet `cli/commands/run.py` imported `kernels.wrappers` unconditionally
to configure a capability surface that belongs to the Triton wrappers — and
that import pulls the kernel op modules, which carry real @triton.jit
decorators and cannot exist without the wheel.

Measured 2026-09-10 by blocking the module on a machine that has it: a
compiled run died with `No module named 'triton'` AFTER Prism had chosen
`single_gpu` and the engine had printed `Engine: COMPILED`. A fresh Mac could
not start the engine in any mode.

These tests block the module the way a Mac's absent wheel does, rather than
asserting on the source, because the defect was never visible in the source:
every import site looked ordinary.
"""
import importlib
import importlib.abc
import sys

import pytest


class _NoTriton(importlib.abc.MetaPathFinder):
    """The wheel that isn't there."""

    def find_spec(self, name, path=None, target=None):
        if name == "triton" or name.startswith("triton."):
            raise ModuleNotFoundError(f"No module named '{name}'")
        return None


@pytest.fixture
def without_triton():
    """Block the module, and put the module table back exactly as it was.

    The first version restored only `triton.*`. The `neurobrix.*` modules that
    these tests delete and re-import were left in sys.modules in the state
    they took WHILE Triton was blocked — and a later test in the same session
    then read that state: `test_ampere_profile_does_not_clamp` saw its budget
    clamped to 2 stages instead of 5. Measured 2026-09-10; the test passed
    alone and failed in the battery, which is the signature.

    A test that reaches into sys.modules owes the session the table it found — and the package
    attributes: a re-import rebinds `neurobrix.cli.commands.run` on its package, and restoring the
    table alone left `commands.run` (the fresh module) and `sys.modules[...run]` (the old one) two
    objects. A later test patched one and the code read the other: the calibrate test passed alone
    and failed after any earlier import of `run` (2026-09-29, the merge-queue-14 battery).

    What each package attribute WAS is saved before the deletion and put back as it was, not
    rebound to the module of the same name: a package attribute may legitimately be another
    object than its submodule — `triton.runtime.driver` is the DriverConfig instance, not the
    `triton.runtime.driver` module — and rebinding it to the module broke every later Triton
    launch of the session (`module 'triton.runtime.driver' has no attribute 'active'`, the
    spilled K/V decode test, 2026-11-22 unit run). Read through the module's own dict, so a
    module-level `__getattr__` is not called.
    """
    saved = dict(sys.modules)
    missing = object()
    saved_attrs = {}
    for name in saved:
        parent, _, child = name.rpartition(".")
        attrs = getattr(saved.get(parent), "__dict__", None) if parent else None
        if attrs is not None:
            saved_attrs[(parent, child)] = attrs.get(child, missing)
    for k in [k for k in sys.modules
              if k == "triton" or k.startswith("triton.")]:
        del sys.modules[k]
    finder = _NoTriton()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        # Drop anything imported during the block, then restore what was here.
        for k in [k for k in sys.modules if k not in saved]:
            dropped = sys.modules.pop(k)
            parent, _, child = k.rpartition(".")
            attrs = getattr(saved.get(parent), "__dict__", None) if parent else None
            if attrs is not None and attrs.get(child, missing) is dropped:
                attrs.pop(child)                    # a package attribute the block bound
        sys.modules.update(saved)
        for (parent, child), was in saved_attrs.items():
            attrs = saved[parent].__dict__
            if was is missing:
                attrs.pop(child, None)
            elif attrs.get(child, missing) is not was:
                attrs[child] = was


def _fresh(module: str):
    """Import `module` as a process that has never imported it would."""
    for k in [k for k in sys.modules if k == module or k.startswith(module + ".")]:
        del sys.modules[k]
    return importlib.import_module(module)


def test_the_cli_imports(without_triton):
    _fresh("neurobrix.cli")


def test_the_runtime_imports(without_triton):
    _fresh("neurobrix.core.runtime.executor")


def test_the_serving_engine_imports(without_triton):
    _fresh("neurobrix.serving.engine")


def test_the_compiled_run_path_does_not_reach_the_triton_wrappers(without_triton):
    """The one that would have caught it.

    `cmd_run` configures the Triton wrapper surface only when the mode is not
    compiled. Reading the source is not enough — the guard is exercised by
    importing the module that carries it and checking the gate is there in
    the compiled branch, then by the absence tests above which prove the
    chain it protects.
    """
    run = _fresh("neurobrix.cli.commands.run")
    choice = _fresh("neurobrix.cli.engine_choice")
    import inspect
    src = inspect.getsource(run.cmd_run)
    assert "declare_hardware_profile" not in src and "declare_for(execution_mode" in src, (
        "cmd_run declares the profile to the Triton surface itself instead of through the one gate "
        "(cli/engine_choice.declare_for)")
    gate = inspect.getsource(choice.declare_for)
    i = gate.rindex("declare_hardware_profile(")    # the call: the engine's declaration of the profile to the Triton surface
    assert "if mode in TRITON_ENGINES:" in gate[:i], (
        "the Triton wrapper surface is configured without asking the mode; "
        "on a machine with no Triton wheel that import is fatal and the "
        "compiled path never needed it")
