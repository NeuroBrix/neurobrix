"""The environment a CHILD process needs to compile anything on this machine.

Several tests spawn a subprocess with a hand-built `env={...}` rather than
inheriting `os.environ`. That is deliberate and worth keeping: a bare
environment is what proves the launch path does not quietly depend on something
the developer happens to have exported - R33's "no torch" checks are exactly
that shape.

What it must not strip is what the MACHINE needs to compile at all. Measured
2026-09-17 on this Mac, after the Metal backend became triton-ext:

  * without `TOOLCHAINS=Metal`, `xcrun metal` does not resolve here -
    "cannot execute tool 'metal' due to missing Metal Toolchain" - and
    triton-ext's compiler shells out to it, so every child compile died;
  * without the backend selection the child's profile lookup could land
    somewhere else entirely.

On the archived fork neither mattered: it was installed in the engine's own venv
and its compile path did not go through `xcrun metal` the same way. So these
tests passed for a reason that stopped being true, which is why this lives in
one place with the reason written down rather than as a line copied into each
file.

Nothing here adds torch, a GPU, or a model path. It adds the compiler's address.
"""
from __future__ import annotations

import os

#: Variables that say WHERE the toolchain and WHICH backend, and nothing else.
#: A child that inherits these can compile; one that does not, cannot.
_MACHINE_PREREQUISITES = ("TOOLCHAINS", "NEUROBRIX_METAL_BACKEND")

#: The engine home the suite isolates each test into (tests/conftest.py). A child given only HOME
#: resolved the real ~/.neurobrix and wrote there (a Triton CLI child created its cache directory).
_ISOLATED_HOME = ("NEUROBRIX_HOME", "NEUROBRIX_REPLAY_CACHE")


def pythonpath(*first) -> str:
    """`first`, then every entry of this process's own PYTHONPATH not already named.

    A child told only the repository's `src` lost the library where this process found it: on a
    host that reaches the pinned library through PYTHONPATH (not installed), the child imported
    whatever release the environment had installed instead (qa, 2026-12-15: 365 cells, "No module
    named nbxtensor.tuning" from a stale 0.1.17). The parent's entries follow the test's own, so
    the tree under test still wins. A relative entry is resolved against this process's directory:
    a child started elsewhere (a gate in a checkpointed repository) would read it from its own.
    """
    entries = [str(p) for p in first if p]
    for p in (os.environ.get("PYTHONPATH") or "").split(os.pathsep):
        p = os.path.abspath(p) if p else p
        if p and p not in entries:
            entries.append(p)
    return os.pathsep.join(entries)


def child_env(base: dict | None = None, **extra) -> dict:
    """`base` (default: a minimal env) plus this machine's compile prerequisites.

    Pass the same minimal dict the test built before; the prerequisites are
    added only when they are set in THIS process, so a machine that needs none
    of them gets exactly what it had.
    """
    env = dict(base) if base is not None else {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", ""),
    }
    for name in _MACHINE_PREREQUISITES + _ISOLATED_HOME:
        value = os.environ.get(name)
        if value:
            env.setdefault(name, value)
    env.update(extra)
    if "PYTHONPATH" in extra:
        env["PYTHONPATH"] = pythonpath(*extra["PYTHONPATH"].split(os.pathsep))
    return env


def the_callers_door(default: str) -> str:
    """The cards a child process may see: the caller's `CUDA_VISIBLE_DEVICES` when it set one,
    `default` only when it set none.

    A child told its own ordinal escapes the door the workshop runs the suite under. Measured
    2026-09-27: a gate told `CUDA_VISIBLE_DEVICES=3` put a TinyLlama child on physical card 2
    (the lazy-bind boundary test's "2") and a launch-path child on card 0 (the launcher's "0"),
    twice meeting a rebuild that owned card 2. An empty door holds no card, and the test says so
    instead of finding one.
    """
    import pytest

    door = os.environ.get("CUDA_VISIBLE_DEVICES")
    if door is None:
        return default
    if not door.strip():
        pytest.skip("the caller's door holds no card (CUDA_VISIBLE_DEVICES is empty)")
    return door


def the_pinned_profile(profile: str):
    """`profile` when the test runs on its OWN card, None under the caller's door.

    A pinned profile names a card class (`v100-32g`) and was chosen WITH the test's own ordinal;
    under the caller's door the card may be of another class, and a 32 GB profile on a 16 GB card
    plans memory the card does not have. Autodetect reads a masked card since 2026-09-20 (the note
    in tests/regression/test_serve_warm.py), so the caller's card is described by itself.
    """
    return profile if os.environ.get("CUDA_VISIBLE_DEVICES") is None else None


def missing_prerequisites() -> list:
    """Which of them this process does not have - for a test that wants to say
    'this machine cannot compile in a child' rather than fail obscurely."""
    return [n for n in _MACHINE_PREREQUISITES if not os.environ.get(n)]
