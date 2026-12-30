"""A card-less suite never writes the real home, whatever the caller sets.

Every test runs in a home of its own (`tests/conftest.py`, `_isolated_home`, autouse): the engine's home variables
point into it and every module constant computed from the real home is re-pointed into it. This cell takes a
snapshot of the real roots (`real_home_roots`: ~/.neurobrix, the configured home, the caller's variables), drives one
real write path of each per-user location the engine keeps, and asserts that every write landed in the test's home
and that the real roots are as they were (the same entries, the same modification times, or still absent).

Red without the isolation: with `_isolated_home` a no-op and HOME a scratch directory, the writes land in
<HOME>/.neurobrix and the snapshot comparison fails.
"""
from __future__ import annotations

import os
from pathlib import Path


def _snapshot(roots) -> dict:
    """{root: None when absent, else {relative path: (kind, mtime ns)}} of every entry under it, links not followed."""
    out = {}
    for root in roots:
        if not os.path.lexists(root):
            out[str(root)] = None
            continue
        entries = {".": ("d", os.lstat(root).st_mtime_ns)}
        for here, dirs, files in os.walk(root, followlinks=False):
            for name in dirs + files:
                p = os.path.join(here, name)
                st = os.lstat(p)
                kind = "l" if os.path.islink(p) else ("d" if os.path.isdir(p) else "f")
                entries[os.path.relpath(p, root)] = (kind, st.st_mtime_ns)
        out[str(root)] = entries
    return out


def _writes(home: Path) -> list:
    """One real write path of each location; returns the paths written."""
    written = []
    from neurobrix.core import paths
    written += [paths.neurobrix_home(), paths.cache_dir(), paths.store_dir()]          # the default dirs, created
    paths.write_config({"probe": "isolation"})                                         # the machine's configuration
    written.append(paths.CONFIG_FILE)
    from neurobrix.core.runtime import setup_resolver
    setup_resolver.detect_hardware_fast(force=True)                                    # the setup probe cache
    written.append(paths.config_dir() / setup_resolver.PROBE_CACHE_NAME)
    from neurobrix.cli import update_check
    update_check.write_cache({"checked_at": 0, "latest": {}})                          # the update check
    written.append(update_check.cache_path())
    from neurobrix.cli.commands import registry
    acc = registry.license_acceptances_file()                                          # the license acceptances
    acc.parent.mkdir(parents=True, exist_ok=True)
    acc.write_text("{\"org/model\": {}}", encoding="utf-8")
    written.append(acc)
    from neurobrix.serving import protocol
    spool = Path(protocol.DAEMON_DIR) / "spool" / str(os.getpid())                     # the daemon's request spool
    spool.mkdir(parents=True, exist_ok=True)
    written.append(spool)
    from neurobrix.core.dtype import calibration
    record = calibration.store_path("org/model", "component")                          # the calibration store
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("{}", encoding="utf-8")
    written.append(record)
    from neurobrix.core.runtime import render_checkpoint
    render_checkpoint.default_dir().mkdir(parents=True, exist_ok=True)                 # the render checkpoints
    written.append(render_checkpoint.default_dir())
    from neurobrix.core.state.quant_cache_layout import quant_cache_root
    quant = quant_cache_root("pytorch") / "isolation"                                   # the quantized weight cache
    quant.mkdir(parents=True, exist_ok=True)
    written.append(quant)
    from nbxtensor.ops import autotune_cache
    replay = Path(autotune_cache._dir())                                               # the library's replay cache
    replay.mkdir(parents=True, exist_ok=True)
    (replay / "isolation.json").write_text("{}", encoding="utf-8")
    written.append(replay / "isolation.json")
    return written


def test_every_per_user_write_lands_in_the_tests_own_home(_isolated_home, real_home_roots):
    before = _snapshot(real_home_roots)
    written = _writes(_isolated_home)
    assert before == _snapshot(real_home_roots), "a write reached the real home"
    missing = [str(p) for p in written if not Path(p).exists()]
    assert missing == [], f"a representative write did not happen: {missing}"
    from neurobrix.cli.commands import registry
    assert "org/model" in Path(registry.license_acceptances_file()).read_text(encoding="utf-8")
    outside = [str(p) for p in written if not Path(p).resolve().is_relative_to(Path(_isolated_home).resolve())]
    assert outside == [], f"written outside the test's home: {outside}"
