"""The engine provides nbxtensor with what the library does not own: its
certified autotune store (`ops.autotune_settings.set_store`), its replay cache directory (`ops.autotune_cache.
set_replay_cache_dir`: the Triton branch's part of the engine home's cache, `replay.replay_cache_dir`), launch census observer (`ops.launch_observer.set_launch_observer`),
miss explainer (`ops.autotune_settings.set_miss_explainer`), and, when `NBX_PRISM_BUDGET_MB` is set, the imposed
memory limit (`nbxtensor.memory.set_limit` via `triton.prism.memory_budget.apply_imposed_rung`).

Every service resolves its engine function AT CALL TIME, in the module that owns it, so a value or a function the
engine changes later - a test's monkeypatch included - is the one read. Installed idempotently on Triton entry
(`triton/__init__.py`, `kernels/__init__.py`, `branch_door.choose`), never at `import neurobrix`.
Torch-free (R33).
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path


def _call(module: str, attr: str):
    def service(*args, **kwargs):
        return getattr(importlib.import_module(module), attr)(*args, **kwargs)
    service.__qualname__ = f"{module}.{attr}"
    return service


def _config_dir(name: str):
    def service() -> Path:
        return Path(importlib.import_module("neurobrix.core.config.loader").CONFIG_ROOT) / name
    service.__qualname__ = f"CONFIG_ROOT/{name}"
    return service


class _CensusObserver:
    """The engine's census (its state `neurobrix.kernels.census`, its record `neurobrix.triton.census`) as the library's
    launch observer, resolved at call time: the census installs itself before any kernel is defined, and a test that
    replaces it is the one consulted. What stands behind a dry launch is the library's shadow
    (`nbxtensor.memory.shadow.shadow_launch`)."""

    @staticmethod
    def active() -> bool:
        return importlib.import_module("neurobrix.kernels.census").active()

    @staticmethod
    def record(tuned, key) -> None:
        return importlib.import_module("neurobrix.triton.census").record(tuned, key)

    @staticmethod
    def shadow_run(*args, **kwargs):
        from nbxtensor.memory import shadow_launch
        return shadow_launch(*args, **kwargs)


_INSTALLED = False


def install() -> None:
    """Register the engine's host providers and hooks on `nbxtensor` (idempotent); a requested census shadow first.

    When the internal environment variable `NBX_PRISM_BUDGET_MB` is set (used by
    certification census and rung proofs to drive the Triton allocator), this
    function imports `neurobrix.triton.prism.memory_budget` and calls
    `apply_imposed_rung()` so `nbxtensor.memory.set_limit` enforces that rung.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    census = importlib.import_module("neurobrix.kernels.census")
    if census.requested() and not census.active():
        # A census the command line requested (NBX_CENSUS=1) is installed here, at the branch's start-up, and first:
        # the library's shadow before any host service; the shadow installs these services in its turn
        # (`neurobrix/triton/census.install`), then shadows the run.
        importlib.import_module("neurobrix.triton.census").install(census.requested_hardware())
        return
    from nbxtensor.tuning import autotune_cache, autotune_settings, launch_observer
    autotune_cache().set_replay_cache_dir(_call("neurobrix.triton.replay", "replay_cache_dir"))   # read when used
    _ats = autotune_settings()
    _ats.set_store(_config_dir("autotune"))          # the engine's committed certified directory, resolved when asked
    # the certification census: the library's launch observer (a dry run that records every key) and the account of a
    # confirmation run's miss (the census row that should hold it) - both the library's optional hooks, read at call time
    launch_observer().set_launch_observer(_CensusObserver())
    _ats.set_miss_explainer(_call("neurobrix.triton.kernels.census_table", "census_row"))
    # A rung imposed on this process holds the Triton allocator to that card, through the library's public limit;
    # without one the library's default (the physical card) is already in force, and the allocator is not imported.
    # (the variable is the branch Prism memory_budget.door_mb's; read here on Triton entry so a process without a rung
    # imports neither the engine's planner nor the allocator - the agent package's purity, tests/unit/agent)
    if os.environ.get("NBX_PRISM_BUDGET_MB"):
        importlib.import_module("neurobrix.triton.prism.memory_budget").apply_imposed_rung()
    _INSTALLED = True
