"""A Prism test plans on the container and the pinned facts, never on the machine's own calibration store.

The store (`core/dtype/calibration.store_dir`, `~/.neurobrix/.cache/<branch>/calibration`, in the engine home's work
cache) holds what this machine's runs measured -
precision records and, since 2026-11-08, every compiled run's runtime growth (`core/runtime/runtime_growth`, read from
the same root). A record there moves a plan: the Mac's mochi-1-preview growth record of RUN 82 (10 033 MB) turned
`test_a_stream_chunk_is_priced_at_what_the_driver_holds` red on the Mac only. `tests/unit/prism/conftest.py` pins the
store empty for every test of this directory; a test that wants a record writes its own.

What this test would do if the code were wrong: with no pin, the store is the engine home's - red at the first assert;
a growth record planted in the real home's layout would be read - red at the second.
"""
from __future__ import annotations

from pathlib import Path


def test_the_store_a_prism_test_reads_is_not_the_machine_s():
    import neurobrix.core.dtype.calibration as calibration
    from neurobrix.core.runtime import runtime_growth
    from neurobrix.core.paths import work_cache
    # the engine home's work cache as this process resolves it, and the default home's: a pinned store is inside neither
    for real in {work_cache(), Path.home() / ".neurobrix" / ".cache"}:
        assert not Path(calibration.STORE_ROOT).is_relative_to(real), (calibration.STORE_ROOT, real)
        assert not Path(runtime_growth.path("mochi-1-preview", "compiled")).is_relative_to(real)
